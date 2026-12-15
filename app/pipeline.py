"""Reusable image/video recognition pipeline shared by the GUI and CLI."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import torch

from app_paths import default_output_dir, resource_path, unique_output_path
from detect_plate import detect_Recognition_plate, draw_result, load_model
from media import cv_imread, ensure_bgr
from plate_recognition.plate_rec import (
    init_model,
    is_plausible_plate,
    normalize_plate_text,
)
from tracking import PlateStabilizer, aggregate_results

ProgressCallback = Callable[[float, int, int], None]


@dataclass
class ImageRecognitionResult:
    source: Path
    output: Path
    annotated: np.ndarray
    detections: list[dict[str, Any]]
    summary: list[dict[str, Any]]
    elapsed: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": str(self.source),
            "output": str(self.output),
            "elapsed": round(self.elapsed, 3),
            "plates": self.summary,
        }


@dataclass
class VideoRecognitionResult:
    source: Path
    output: Optional[Path]
    annotated: Optional[np.ndarray]
    summary: list[dict[str, Any]]
    frame_count: int
    inferred_frames: int
    elapsed: float
    cancelled: bool = False
    fps: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": str(self.source),
            "output": str(self.output) if self.output else None,
            "elapsed": round(self.elapsed, 3),
            "frames": self.frame_count,
            "inferred_frames": self.inferred_frames,
            "cancelled": self.cancelled,
            "fps": round(self.fps, 2),
            "plates": self.summary,
        }


def _resolve_device(device):
    if device is None:
        device = "auto"
    if isinstance(device, torch.device):
        target = device
    else:
        value = str(device).strip().lower()
        if value in {"", "auto"}:
            target = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif value in {"cpu"}:
            target = torch.device("cpu")
        elif value in {"cuda", "gpu"} or value.startswith("cuda:"):
            if not torch.cuda.is_available():
                raise RuntimeError("请求使用 GPU，但当前 PyTorch 未检测到可用的 CUDA 设备")
            target = torch.device("cuda" if value == "gpu" else value)
        else:
            target = torch.device(value)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求使用 CUDA 设备，但当前环境没有可用的 GPU")
    return target


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        try:
            return f"GPU · {torch.cuda.get_device_name(device)}"
        except Exception:
            return "GPU"
    return "CPU"


def cv_imwrite(path, image) -> None:
    """Write an image safely even when the path contains non-ASCII characters."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower() or ".png"
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}:
        suffix = ".png"
        path = path.with_suffix(suffix)
    success, buffer = cv2.imencode(suffix, image)
    if not success:
        raise RuntimeError(f"无法编码输出图片：{path}")
    buffer.tofile(str(path))


class RecognitionPipeline:
    """Owns the models and turns images/videos into annotated results.

    A single instance can be reused for many runs.  Requests for a different
    colour-recognition setting transparently reload only the recognition model.
    """

    def __init__(
        self,
        *,
        device=None,
        is_color: bool = True,
        img_size: int = 640,
        conf_thres: float = 0.3,
        iou_thres: float = 0.5,
        weights_dir: Optional[Path] = None,
        validate_plates: bool = True,
    ):
        self.device = _resolve_device(device)
        self.is_color = bool(is_color)
        self.img_size = int(img_size)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.validate_plates = bool(validate_plates)
        self.weights_dir = Path(weights_dir) if weights_dir else resource_path("weights")
        self._detector = None
        self._recognizer = None
        self._recognizer_color: Optional[bool] = None
        self._loaded = False

    @property
    def device_label(self) -> str:
        return device_name(self.device)

    @property
    def loaded(self) -> bool:
        return self._loaded

    def configure(
        self,
        *,
        is_color: Optional[bool] = None,
        img_size: Optional[int] = None,
        conf_thres: Optional[float] = None,
        iou_thres: Optional[float] = None,
    ) -> None:
        if is_color is not None:
            self.is_color = bool(is_color)
        if img_size is not None:
            self.img_size = int(img_size)
        if conf_thres is not None:
            self.conf_thres = float(conf_thres)
        if iou_thres is not None:
            self.iou_thres = float(iou_thres)

    def load_models(self) -> None:
        if self._detector is None:
            detector_path = self.weights_dir / "plate_detect.pt"
            if not detector_path.is_file():
                raise FileNotFoundError(f"找不到车牌检测模型：{detector_path}")
            self._detector = load_model(str(detector_path), self.device)
        if self._recognizer is None or self._recognizer_color != self.is_color:
            rec_path = self.weights_dir / "plate_rec_color.pth"
            if not rec_path.is_file():
                raise FileNotFoundError(f"找不到车牌识别模型：{rec_path}")
            # Release the old model before loading the new colour head.
            self._recognizer = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self._recognizer = init_model(
                self.device, str(rec_path), is_color=self.is_color
            )
            self._recognizer_color = self.is_color
        self._loaded = True

    def recognize_array(self, image) -> list[dict[str, Any]]:
        """Run the models on an already-decoded BGR image."""
        self.load_models()
        image = ensure_bgr(image)
        if image is None:
            raise ValueError("输入图像无效或格式不受支持")
        results = detect_Recognition_plate(
            self._detector,
            image,
            self.device,
            self._recognizer,
            self.img_size,
            is_color=self.is_color,
            conf_thres=self.conf_thres,
            iou_thres=self.iou_thres,
        )
        if not self.validate_plates:
            for result in results:
                result["plate_no"] = normalize_plate_text(result.get("plate_no"))
            return results
        valid_results = []
        for result in results:
            text = normalize_plate_text(result.get("plate_no"))
            if not is_plausible_plate(text):
                continue
            result["plate_no"] = text
            valid_results.append(result)
        return valid_results

    def process_image(
        self,
        source: Path | str,
        *,
        output_dir: Optional[Path] = None,
        output_path: Optional[Path] = None,
        draw: bool = True,
    ) -> ImageRecognitionResult:
        source = Path(source)
        started = time.perf_counter()
        image = cv_imread(source)
        if image is None:
            raise RuntimeError(f"无法读取图片：{source}")
        detections = self.recognize_array(image)
        if output_path is None:
            directory = Path(output_dir) if output_dir else default_output_dir()
            output_path = unique_output_path(directory, source)
        else:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
        annotated = draw_result(image, detections, is_color=self.is_color) if draw else image
        cv_imwrite(output_path, annotated)
        summary = aggregate_results(detections)
        return ImageRecognitionResult(
            source=source,
            output=output_path,
            annotated=annotated,
            detections=detections,
            summary=summary,
            elapsed=time.perf_counter() - started,
        )

    def process_video(
        self,
        source: Path | str,
        *,
        output_dir: Optional[Path] = None,
        output_path: Optional[Path] = None,
        stride: int = 1,
        smooth: bool = True,
        draw: bool = True,
        progress: Optional[ProgressCallback] = None,
        cancel_event=None,
    ) -> VideoRecognitionResult:
        source = Path(source)
        started = time.perf_counter()
        stride = max(1, int(stride))
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise RuntimeError(f"无法打开视频：{source}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0
        frame_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        # Some containers report 0x0 until the first frame is decoded.
        first_frame = None
        if width <= 0 or height <= 0:
            ok, frame = capture.read()
            if not ok:
                capture.release()
                raise RuntimeError(f"视频中没有可读取的帧：{source}")
            first_frame = frame
            height, width = frame.shape[:2]
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

        if output_path is None:
            directory = Path(output_dir) if output_dir else default_output_dir()
            output_path = unique_output_path(directory, source, video=True)
        else:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

        writer = None
        completed = False
        cancelled = False
        frame_index = 0
        inferred_frames = 0
        last_annotated = None
        display_results: list[dict[str, Any]] = []
        all_results: list[dict[str, Any]] = []
        stabilizer = PlateStabilizer() if smooth else None
        try:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"无法创建输出视频：{output_path}")
            self.load_models()
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                ok, frame = capture.read()
                if not ok:
                    break
                if frame is None or frame.size == 0:
                    break
                should_infer = frame_index % stride == 0
                if should_infer:
                    raw_results = self.recognize_array(frame)
                    inferred_frames += 1
                    if stabilizer is not None:
                        display_results = stabilizer.update(raw_results, frame_index)
                    else:
                        display_results = raw_results
                all_results.extend(display_results)
                annotated = (
                    draw_result(frame, display_results, is_color=self.is_color)
                    if draw
                    else frame
                )
                writer.write(annotated)
                last_annotated = annotated
                frame_index += 1
                if progress is not None:
                    percent = (
                        min(100.0, frame_index / frame_total * 100.0)
                        if frame_total > 0
                        else 0.0
                    )
                    progress(percent, frame_index, frame_total)
            completed = not cancelled
        finally:
            capture.release()
            if writer is not None:
                writer.release()
            if not completed:
                cancelled = cancelled or (
                    cancel_event is not None and cancel_event.is_set()
                )
                # A partial/undecodable file is worse than no file.
                try:
                    output_path.unlink(missing_ok=True)
                except OSError:
                    pass
        if frame_index == 0 and not cancelled:
            raise RuntimeError(f"视频中没有可读取的帧：{source}")
        summary = aggregate_results(all_results)
        return VideoRecognitionResult(
            source=source,
            output=None if cancelled else output_path,
            annotated=last_annotated,
            summary=summary,
            frame_count=frame_index,
            inferred_frames=inferred_frames,
            elapsed=time.perf_counter() - started,
            cancelled=cancelled,
            fps=(frame_index / (time.perf_counter() - started))
            if time.perf_counter() > started
            else 0.0,
        )
