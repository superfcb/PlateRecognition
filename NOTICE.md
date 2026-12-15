# Attribution and license

This folder contains a desktop application and command-line tool built around
Chinese license-plate detection and recognition models.

The detection/recognition code in `app/models/`, `app/utils/`,
`app/plate_recognition/` and the model files in `app/weights/` are derived from:

- **we0091234 / Chinese_license_plate_detection_recognition**
  <https://github.com/we0091234/Chinese_license_plate_detection_recognition>
  (GPL-3.0). The project describes itself as a YOLOv5-based Chinese plate
  detection and recognition project and supplied the plate detector,
  CRNN recognizer, colour head and `platech.ttf` font used here.

The GPL-3.0 license text is provided in [LICENSE](LICENSE). In accordance with
that license, the complete corresponding source for this distribution is in
the `app/` folder (and the reference application shell in `plate_ui.py` was
recovered from the previously shipped executable and reworked).

Local changes include: absolute resource/font resolution, Chinese label
rendering and batched text drawing, stricter plate-format validation,
video result stabilisation, a new application/Tkinter shell, a command-line
entry point, tests, build scripts, and lazy imports for optional
YOLOv5/training utilities. The original model weights in `app/weights/` are
included unchanged.

Third-party Python packages (PyTorch, OpenCV, Pillow, NumPy, Matplotlib,
Pandas, Seaborn, SciPy, etc.) remain under their own licenses.

No warranty is provided. See the GPL-3.0 text for details.
