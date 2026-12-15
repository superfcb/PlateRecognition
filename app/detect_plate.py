"""Plate detection + recognition primitives.

The neural network parts are kept close to the original project so that the
provided weights behave identically.  The surrounding code fixes a number of
practical issues:

* the bundled Chinese font is always resolved from an absolute path;
* drawing does not mutate the caller's detection dictionaries;
* labels are sized from the real rendered text width;
* empty/invalid crops are skipped instead of crashing a whole video.
"""

from __future__ import annotations

import copy

import cv2
import numpy as np
import torch

from models.experimental import attempt_load
from utils.cv_puttext import cv2ImgAddTexts, text_size
from utils.datasets import letterbox
from utils.general import check_img_size, non_max_suppression_face, scale_coords
from plate_recognition.double_plate_split_merge import get_split_merge
from plate_recognition.plate_rec import get_plate_result

LANDMARK_COLORS = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (0, 255, 255),
]


def load_model(weights, device):
    """Load the YOLOv5 plate detector checkpoint."""
    model = attempt_load(weights, map_location=device)
    if device.type == "cuda":
        model.half()
    model.eval()
    return model


def scale_coords_landmarks(img1_shape, coords, img0_shape, ratio_pad=None):
    """Map normalised landmark coordinates back to the original image."""
    if ratio_pad is None:
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        pad = (
            (img1_shape[1] - img0_shape[1] * gain) / 2,
            (img1_shape[0] - img0_shape[0] * gain) / 2,
        )
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]
    coords[:, [0, 2, 4, 6]] -= pad[0]
    coords[:, [1, 3, 5, 7]] -= pad[1]
    coords[:, :8] /= gain
    for index, limit in enumerate(
        (img0_shape[1], img0_shape[0]) * 4
    ):
        coords[:, index].clamp_(0, limit)
    return coords


def four_point_transform(image, pts):
    """Perspective-transform a plate quadrilateral into a straight rectangle."""
    rect = np.asarray(pts, dtype="float32").reshape(4, 2)
    (tl, tr, br, bl) = rect
    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(int(width_a), int(width_b))
    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(int(height_a), int(height_b))
    max_width = max(max_width, 1)
    max_height = max(max_height, 1)
    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def get_plate_rec_landmark(
    img,
    xyxy,
    conf,
    landmarks,
    class_num,
    device,
    plate_rec_model,
    is_color=False,
):
    """Crop one detected plate and run the CRNN recogniser on it."""
    if plate_rec_model is None:
        raise RuntimeError("车牌识别模型尚未加载")
    x1, y1, x2, y2 = (int(v) for v in xyxy[:4])
    rect = [x1, y1, x2, y2]
    landmarks_np = np.asarray(landmarks, dtype="float32").reshape(4, 2)
    class_label = int(class_num)
    roi_img = four_point_transform(img, landmarks_np)
    if roi_img.size == 0 or roi_img.shape[0] < 4 or roi_img.shape[1] < 4:
        return None
    if class_label:
        roi_img = get_split_merge(roi_img)
    if is_color:
        plate_number, rec_prob, plate_color, color_conf = get_plate_result(
            roi_img, device, plate_rec_model, is_color=True
        )
    else:
        plate_number, rec_prob = get_plate_result(
            roi_img, device, plate_rec_model, is_color=False
        )
        plate_color, color_conf = "", 0.0
    result = {
        "rect": rect,
        "detect_conf": float(conf),
        "landmarks": landmarks_np.tolist(),
        "plate_no": plate_number,
        "rec_conf": rec_prob,
        "roi_height": roi_img.shape[0],
        "plate_color": plate_color,
        "plate_type": class_label,
    }
    if is_color:
        result["color_conf"] = float(color_conf)
    return result


@torch.inference_mode()
def detect_Recognition_plate(
    model,
    orgimg,
    device,
    plate_rec_model,
    img_size=640,
    is_color=False,
    conf_thres=0.3,
    iou_thres=0.5,
):
    """Detect plates and recognise their text in one image.

    Returns a list of dictionaries with ``rect``, ``landmarks``, ``plate_no``,
    ``rec_conf`` (per-character probabilities), ``detect_conf``,
    ``plate_color``, ``plate_type`` and confidence values.
    """
    if orgimg is None:
        raise ValueError("输入图像为空")
    if model is None:
        raise RuntimeError("车牌检测模型尚未加载")
    if not (0.0 <= conf_thres <= 1.0 and 0.0 <= iou_thres <= 1.0):
        raise ValueError("conf_thres 和 iou_thres 必须在 0~1 之间")
    if img_size < 32:
        raise ValueError("img_size 过小")

    dict_list = []
    img0 = copy.deepcopy(orgimg)
    h0, w0 = orgimg.shape[:2]
    if h0 == 0 or w0 == 0:
        return dict_list
    ratio = img_size / max(h0, w0)
    if ratio != 1:
        interpolation = cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR
        img0 = cv2.resize(
            img0,
            (max(1, int(w0 * ratio)), max(1, int(h0 * ratio))),
            interpolation=interpolation,
        )
    imgsz = check_img_size(img_size, s=model.stride.max())
    img = letterbox(img0, new_shape=imgsz)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1).copy()
    img = torch.from_numpy(img).to(device)
    img = img.to(dtype=next(model.parameters()).dtype)
    img /= 255.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    prediction = model(img)[0]
    prediction = non_max_suppression_face(prediction, conf_thres, iou_thres)
    for det in prediction:
        if det is None or not len(det):
            continue
        det[:, :4] = scale_coords(img.shape[2:], det[:, :4], orgimg.shape).round()
        det[:, 5:13] = scale_coords_landmarks(
            img.shape[2:], det[:, 5:13], orgimg.shape
        ).round()
        for row in det:
            xyxy = row[:4].view(-1).tolist()
            conf = row[4].cpu().numpy()
            landmarks = row[5:13].view(-1).tolist()
            class_num = row[13].cpu().numpy()
            result = get_plate_rec_landmark(
                orgimg,
                xyxy,
                conf,
                landmarks,
                class_num,
                device,
                plate_rec_model,
                is_color=is_color,
            )
            if result is not None:
                dict_list.append(result)
    # Reading order makes overlays and exports deterministic.
    dict_list.sort(key=lambda item: (item["rect"][0], item["rect"][1]))
    return dict_list


def _label_text(result):
    text = result.get("plate_no", "")
    if not text:
        return ""
    label = text
    color = result.get("plate_color", "")
    if color:
        label += f" {color}"
    if result.get("plate_type"):
        label += " 双层"
    return label


def draw_result(orgimg, dict_list, is_color=True):
    """Draw boxes, landmarks and readable Chinese labels on a copy of the image."""
    image = orgimg.copy()
    text_items = []
    fallback_items = []
    for result in dict_list:
        rect = result.get("rect")
        if not rect or len(rect) < 4:
            continue
        x, y, w, h = rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1]
        padding_w = 0.05 * w
        padding_h = 0.11 * h
        x1 = max(0, int(x - padding_w))
        y1 = max(0, int(y - padding_h))
        x2 = min(image.shape[1], int(rect[2] + padding_w))
        y2 = min(image.shape[0], int(rect[3] + padding_h))
        if x2 <= x1 or y2 <= y1:
            continue

        landmarks = result.get("landmarks") or []
        for index, point in enumerate(landmarks[:4]):
            cv2.circle(
                image,
                (int(point[0]), int(point[1])),
                5,
                LANDMARK_COLORS[index % len(LANDMARK_COLORS)],
                -1,
            )
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)

        label = _label_text(result)
        if not label:
            continue
        text_width, text_height = text_size(label, 21)
        padding = 6
        label_width = min(text_width + padding * 2, image.shape[1])
        label_height = text_height + padding * 2 - 2
        label_x = min(max(x1, 0), max(image.shape[1] - label_width, 0))
        label_y = y1 - label_height - 2
        if label_y < 0:
            label_y = min(y2 + 2, max(image.shape[0] - label_height, 0))
        label_y = max(0, min(label_y, max(image.shape[0] - label_height, 0)))
        cv2.rectangle(
            image,
            (label_x, label_y),
            (min(label_x + label_width, image.shape[1] - 1), label_y + label_height),
            (255, 255, 255),
            cv2.FILLED,
        )
        text_items.append((label, label_x + padding, label_y + padding - 1, (0, 0, 0)))
        fallback_items.append((label, label_x + padding, label_y + label_height - 5))
    if text_items:
        try:
            image = cv2ImgAddTexts(image, text_items, 21)
        except (OSError, IOError):
            # Last-resort fallback for exotic systems without a usable font.
            for label, x, y in fallback_items:
                fallback = label.encode("ascii", "ignore").decode("ascii")
                cv2.putText(
                    image,
                    fallback,
                    (int(x), int(y)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )
    return image
