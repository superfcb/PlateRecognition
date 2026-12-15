"""Command line interface for batch plate recognition.

Examples::

    python app/cli.py --input imgs --output results
    python app/cli.py --input 2.mp4 --stride 2 --no-color --json results/video.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app_paths import default_output_dir
from media import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, is_image_path, is_video_path
from pipeline import (
    RecognitionPipeline,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="中文车牌检测与识别（批量图片/视频）")
    parser.add_argument("--input", required=True, help="图片/视频文件，或包含它们的目录")
    parser.add_argument(
        "--output", default=None, help=f"输出目录（默认：{default_output_dir()}）"
    )
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda"], help="运行设备"
    )
    color_group = parser.add_mutually_exclusive_group()
    color_group.add_argument(
        "--is-color",
        dest="is_color",
        action="store_true",
        default=True,
        help="识别车牌颜色（默认开启）",
    )
    color_group.add_argument(
        "--no-color",
        "--no-is-color",
        dest="is_color",
        action="store_false",
        help="不识别车牌颜色",
    )
    parser.add_argument("--img-size", type=int, default=640, help="检测输入尺寸")
    parser.add_argument("--conf-thres", type=float, default=0.3, help="检测置信度阈值")
    parser.add_argument("--iou-thres", type=float, default=0.5, help="NMS IoU 阈值")
    parser.add_argument(
        "--stride", type=int, default=1, help="视频每隔多少帧进行一次识别（默认 1）"
    )
    parser.add_argument(
        "--no-smooth", action="store_true", help="关闭视频结果时序平滑"
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="不过滤格式明显不合理的识别结果（默认会过滤“危险品”等误检）",
    )
    parser.add_argument("--json", default=None, help="把识别结果另存为 JSON 的路径")
    parser.add_argument(
        "--csv", default=None, help="把识别结果另存为 CSV 的路径（UTF-8-BOM）"
    )
    return parser


def collect_inputs(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"找不到输入路径：{input_path}")
    extensions = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
    return sorted(
        path
        for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )


def _format_plate(row: dict) -> str:
    color = row.get("plate_color") or "-"
    return f"{row['plate_no']} ({color}, {row['rec_conf'] * 100:.1f}%)"


def _write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["source", "output", "plate_no", "plate_color", "rec_conf", "detect_conf", "count", "plate_type"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_path = Path(args.input)
    output_dir = Path(args.output) if args.output else default_output_dir()
    try:
        sources = collect_inputs(input_path)
    except FileNotFoundError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    if not sources:
        print("没有找到可处理的图片或视频", file=sys.stderr)
        return 2

    try:
        pipeline = RecognitionPipeline(
            device=args.device,
            is_color=args.is_color,
            img_size=args.img_size,
            conf_thres=args.conf_thres,
            iou_thres=args.iou_thres,
            validate_plates=not args.no_validate,
        )
    except Exception as exc:
        print(f"初始化模型失败：{exc}", file=sys.stderr)
        return 2

    failures = 0
    results: list[dict] = []
    csv_rows: list[dict] = []
    print(f"设备：{pipeline.device_label}，共 {len(sources)} 个输入")
    for index, source in enumerate(sources, 1):
        try:
            if is_image_path(source):
                result = pipeline.process_image(source, output_dir=output_dir)
                print(f"[{index}/{len(sources)}] 图片 {source.name} -> {result.output.name}")
            elif is_video_path(source):
                print(f"[{index}/{len(sources)}] 视频 {source.name}")

                def show_progress(percent: float, done: int, total: int) -> None:
                    if not sys.stdout.isatty():
                        return
                    if total > 0:
                        print(
                            f"\r  识别中：{percent:5.1f}% ({done}/{total})",
                            end="",
                            flush=True,
                        )
                    else:
                        print(f"\r  识别中：第 {done} 帧", end="", flush=True)

                result = pipeline.process_video(
                    source,
                    output_dir=output_dir,
                    stride=args.stride,
                    smooth=not args.no_smooth,
                    progress=show_progress,
                )
                if sys.stdout.isatty():
                    print()
                if result.cancelled:
                    print("  已取消")
                else:
                    print(
                        f"  完成：{result.frame_count} 帧，耗时 {result.elapsed:.1f}s"
                        f" -> {result.output}"
                    )
            else:
                print(f"[{index}/{len(sources)}] 跳过不支持的格式：{source.name}")
                continue
            rows = result.summary
            for row in rows:
                print("    " + _format_plate(row))
                csv_rows.append(
                    {
                        "source": str(source),
                        "output": str(result.output) if result.output else "",
                        **row,
                    }
                )
            if not rows:
                print("    未识别到车牌")
            results.append(result.to_dict())
        except KeyboardInterrupt:
            print("\n已中断", file=sys.stderr)
            return 130
        except Exception as exc:
            failures += 1
            print(f"  失败：{exc}", file=sys.stderr)

    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"JSON 已保存：{json_path}")
    if args.csv:
        csv_path = Path(args.csv)
        _write_csv(csv_path, csv_rows)
        print(f"CSV 已保存：{csv_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
