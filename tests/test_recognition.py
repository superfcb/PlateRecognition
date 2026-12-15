"""Optional end-to-end model test.

Run with ``set PLATE_RUN_MODEL_TESTS=1`` (PowerShell:
``$env:PLATE_RUN_MODEL_TESTS='1'; python -m unittest discover -s tests -v``).
It is skipped by default so the normal test suite stays fast.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from tmp_utils import workspace_tmp  # noqa: E402


@unittest.skipUnless(
    os.environ.get("PLATE_RUN_MODEL_TESTS") == "1", "set PLATE_RUN_MODEL_TESTS=1"
)
class ModelIntegrationTest(unittest.TestCase):
    def test_recognizes_police_plate(self):
        from pipeline import RecognitionPipeline

        with workspace_tmp() as directory:
            pipeline = RecognitionPipeline(device="auto")
            result = pipeline.process_image(
                ROOT / "imgs" / "police.jpg", output_dir=directory
            )
            plates = [row["plate_no"] for row in result.summary]
            self.assertIn("鄂F8888警", plates)
            self.assertTrue(result.output.is_file())

    def test_no_color_mode(self):
        from pipeline import RecognitionPipeline

        with workspace_tmp() as directory:
            pipeline = RecognitionPipeline(device="auto", is_color=False)
            result = pipeline.process_image(
                ROOT / "imgs" / "single_green.jpg", output_dir=directory
            )
            plates = [row["plate_no"] for row in result.summary]
            self.assertIn("沪AF71017", plates)
            self.assertTrue(all(row["plate_color"] == "" for row in result.summary))


if __name__ == "__main__":
    unittest.main()
