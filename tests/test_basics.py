"""Fast unit tests that do not load the neural networks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from app_paths import resource_path, unique_output_path  # noqa: E402
from media import cv_imread, ensure_bgr  # noqa: E402
from plate_recognition.plate_rec import (  # noqa: E402
    decodePlate,
    is_plausible_plate,
    normalize_plate_text,
)
from tracking import PlateStabilizer, aggregate_results, box_iou  # noqa: E402
from tmp_utils import workspace_tmp  # noqa: E402
from utils.cv_puttext import text_size  # noqa: E402


class PlateTextTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_plate_text(" 京E·a5331 "), "京EA5331")
        self.assertEqual(normalize_plate_text(None), "")

    def test_valid_plates(self):
        valid = [
            "京EA5331",
            "粤ZR066港",
            "沪AN9241",
            "鄂F8888警",
            "川A8H458",
            "沪AF71017",
            "WJ1693015",
            "WJ京12345",
            "琼A6716学",
            "使123456",
        ]
        for plate in valid:
            with self.subTest(plate=plate):
                self.assertTrue(is_plausible_plate(plate))

    def test_invalid_plates(self):
        for plate in ["粤L", "危险品", "", "京A123", "ABC1234"]:
            with self.subTest(plate=plate):
                self.assertFalse(is_plausible_plate(plate))

    def test_decode_greedy_ctc(self):
        preds = [0, 1, 1, 0, 2, 0, 2, 2]
        new_preds, index = decodePlate(preds)
        self.assertEqual(new_preds, [1, 2, 2])
        self.assertEqual(index, [1, 4, 6])


class TrackingTests(unittest.TestCase):
    def _det(self, text, rect, conf=0.9, plate_type=0, color="蓝色"):
        return {
            "plate_no": text,
            "rect": list(rect),
            "plate_type": plate_type,
            "plate_color": color,
            "rec_conf": [conf],
            "color_conf": conf,
            "detect_conf": 0.9,
        }

    def test_iou(self):
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertEqual(box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

    def test_stabilizer_keeps_majority_text_but_moves_box(self):
        stabilizer = PlateStabilizer(history=8, iou_threshold=0.3)
        first = stabilizer.update([self._det("京EA5331", [100, 100, 200, 130])], 0)
        self.assertEqual(first[0]["plate_no"], "京EA5331")
        second = stabilizer.update([self._det("京EA5332", [102, 100, 202, 130])], 1)
        self.assertEqual(second[0]["plate_no"], "京EA5331")
        self.assertEqual(second[0]["rect"], [102, 100, 202, 130])
        third = stabilizer.update([self._det("京EA5331", [104, 100, 204, 130])], 2)
        self.assertEqual(third[0]["plate_no"], "京EA5331")

    def test_stabilizer_switches_after_repeated_new_text(self):
        stabilizer = PlateStabilizer(history=8, iou_threshold=0.3)
        stabilizer.update([self._det("京EA5331", [100, 100, 200, 130])], 0)
        for index in range(1, 4):
            result = stabilizer.update(
                [self._det("京EA9999", [100 + index, 100, 200 + index, 130])], index
            )
        self.assertEqual(result[0]["plate_no"], "京EA9999")

    def test_aggregate_counts_and_best_confidence(self):
        rows = aggregate_results(
            [
                self._det("京EA5331", [0, 0, 1, 1], conf=0.5),
                self._det("京EA5331", [0, 0, 1, 1], conf=0.95),
                self._det("粤B6R678", [0, 0, 1, 1], conf=0.8),
            ]
        )
        by_text = {row["plate_no"]: row for row in rows}
        self.assertEqual(by_text["京EA5331"]["count"], 2)
        self.assertAlmostEqual(by_text["京EA5331"]["rec_conf"], 0.95)
        self.assertEqual(by_text["粤B6R678"]["count"], 1)


class FileTests(unittest.TestCase):
    def test_resources_exist(self):
        for relative in (
            ("assets", "plate_icon.png"),
            ("fonts", "platech.ttf"),
            ("weights", "plate_detect.pt"),
            ("weights", "plate_rec_color.pth"),
        ):
            self.assertTrue(resource_path(*relative).is_file(), relative)

    def test_unique_output_path_does_not_overwrite(self):
        with workspace_tmp() as root:
            source = root / "car.jpg"
            source.write_bytes(b"x")
            first = unique_output_path(root, source)
            first.write_bytes(b"a")
            second = unique_output_path(root, source)
            self.assertNotEqual(first, second)
            self.assertEqual(second.name, "car_recognized_2.jpg")

    def test_image_with_wrong_extension_and_chinese_path(self):
        with workspace_tmp() as directory:
            target = directory / "测试图片.jpg"
            target.write_bytes((ROOT / "imgs" / "police.jpg").read_bytes())
            image = cv_imread(target)
            self.assertIsNotNone(image)
            self.assertEqual(image.shape[2], 3)
            # BGRA input is converted to BGR.
            self.assertEqual(ensure_bgr(image).shape, image.shape)

    def test_chinese_font_metrics(self):
        width, height = text_size("鄂F8888警 白色", 21)
        self.assertGreater(width, 50)
        self.assertGreater(height, 10)


if __name__ == "__main__":
    unittest.main()
