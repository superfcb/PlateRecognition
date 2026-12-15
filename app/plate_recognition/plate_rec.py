"""Plate-text recognition model helpers.

Contains the small utilities that were previously spread across the original
demo script.  Behaviour of the network and the character table is unchanged so
the bundled ``plate_rec_color.pth`` checkpoint keeps working.
"""

from __future__ import annotations

import os

import cv2
import numpy as np
import torch

from media import IMAGE_EXTENSIONS, cv_imread, ensure_bgr
from plate_recognition.plateNet import myNet_ocr_color
from utils.torch_utils import load_checkpoint

COLORS = ["黑色", "蓝色", "绿色", "白色", "黄色"]
PLATE_CHARS = (
    "#京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新"
    "学警港澳挂使领民航危0123456789ABCDEFGHJKLMNPQRSTUVWXYZ险品"
)
PROVINCES = set("京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新")
PLATE_SUFFIX_CHARS = set("警学港澳挂使领民航危险品")
MEAN_VALUE, STD_VALUE = (0.588, 0.193)


def device_default() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def allFilePath(rootPath, allFIleList):
    """Recursively collect image files in a stable order."""
    if not os.path.isdir(rootPath):
        return
    for temp in sorted(os.listdir(rootPath)):
        full_path = os.path.join(rootPath, temp)
        if os.path.isfile(full_path):
            if os.path.splitext(temp)[1].lower() in IMAGE_EXTENSIONS:
                allFIleList.append(full_path)
        else:
            allFilePath(full_path, allFIleList)


def decodePlate(preds):
    """CTC greedy decode: collapse repeats and drop the blank class (0)."""
    pre = 0
    new_preds = []
    index = []
    for i, pred in enumerate(preds):
        if pred != 0 and pred != pre:
            new_preds.append(pred)
            index.append(i)
        pre = pred
    return new_preds, index


def image_processing(img, device, dtype=torch.float32):
    """Normalise a plate crop into a 1x3x48x168 tensor."""
    img = ensure_bgr(img)
    if img is None:
        raise ValueError("无法将车牌裁剪图转换为 BGR 图像")
    img = cv2.resize(img, (168, 48))
    img = np.reshape(img, (48, 168, 3)).astype(np.float32)
    img = (img / 255.0 - MEAN_VALUE) / STD_VALUE
    img = img.transpose([2, 0, 1])
    tensor = torch.from_numpy(img).to(dtype=dtype)
    tensor = tensor.to(device)
    return tensor.view(1, *tensor.size())


@torch.inference_mode()
def get_plate_result(img, device, model, is_color=False):
    """Recognise plate text (and optionally plate colour) from a crop."""
    if model is None:
        raise RuntimeError("车牌识别模型尚未加载")
    model_dtype = next(model.parameters()).dtype
    tensor = image_processing(img, device, model_dtype)
    if is_color:
        preds, color_preds = model(tensor)
        color_preds = torch.softmax(color_preds, dim=-1)
        color_conf, color_index = torch.max(color_preds, dim=-1)
        color_conf = float(color_conf.item())
        color_index = int(color_index.item())
    else:
        preds = model(tensor)
    preds = torch.softmax(preds, dim=-1)
    prob, index = preds.max(dim=-1)
    index = index.view(-1).detach().cpu().numpy()
    prob = prob.view(-1).detach().cpu().numpy()

    new_preds, new_index = decodePlate(index)
    prob = prob[new_index]
    plate = "".join(PLATE_CHARS[int(i)] for i in new_preds if 0 <= int(i) < len(PLATE_CHARS))
    if is_color:
        color = COLORS[color_index] if 0 <= color_index < len(COLORS) else "未知"
        return plate, prob, color, color_conf
    return plate, prob


def init_model(device, model_path, is_color=False):
    """Initialise the CRNN recognition model."""
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"找不到车牌识别模型：{model_path}")
    check_point = load_checkpoint(model_path, map_location=device)
    model_state = check_point["state_dict"]
    cfg = check_point["cfg"]
    color_classes = 5 if is_color else 0
    model = myNet_ocr_color(
        num_classes=len(PLATE_CHARS),
        export=True,
        cfg=cfg,
        color_num=color_classes,
    )
    model.load_state_dict(model_state, strict=False)
    model.to(device)
    if device.type == "cuda":
        model.half()
    model.eval()
    return model


def plate_average_confidence(rec_conf) -> float:
    """Mean per-character probability, used for ranking and display."""
    try:
        values = [float(v) for v in rec_conf]
    except TypeError:
        return 0.0
    return sum(values) / len(values) if values else 0.0


def normalize_plate_text(text) -> str:
    """Remove separators the model does not emit and normalise whitespace."""
    if not text:
        return ""
    return "".join(str(text).split()).replace("·", "").replace(".", "").upper()


def is_plausible_plate(text) -> bool:
    """Reject obvious non-plates while accepting ordinary/special plates.

    The detector occasionally mistakes a "危险品" sign or a two-character
    watermark for a plate.  A few structural checks remove those cases without
    rejecting legitimate 7-character, 8-character new-energy, police, coach,
    cross-border or armed-police (WJ) plates.
    """
    text = normalize_plate_text(text)
    if not 6 <= len(text) <= 9:
        return False
    if text.startswith("WJ"):
        rest = text[2:]
        # Armed-police plates may include a province character, e.g. WJ京12345.
        if rest and rest[0] in PROVINCES:
            rest = rest[1:]
        return len(text) >= 7 and len(rest) >= 5 and rest.isalnum()
    if text[0] in PROVINCES:
        if len(text) < 7 or not ("A" <= text[1] <= "Z"):
            return False
        body = text[2:]
        if any(not ch.isalnum() and ch not in PLATE_SUFFIX_CHARS for ch in body):
            return False
        return sum(ch.isascii() and ch.isalnum() for ch in body) >= 4
    # Embassy / consulate style plates, e.g. 使123456 and 领123456.
    if text[0] in {"使", "领"}:
        return text[1:].isalnum() and len(text[1:]) >= 5
    if text.startswith("民航"):
        return text[2:].isalnum() and len(text[2:]) >= 5
    return False


if __name__ == "__main__":
    print(f"字符集大小：{len(PLATE_CHARS)}")
