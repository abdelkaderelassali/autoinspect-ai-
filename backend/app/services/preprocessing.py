"""Image ingestion & preprocessing (cahier des charges §2)."""
from __future__ import annotations

import cv2
import numpy as np


class ImageDecodeError(ValueError):
    pass


def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded bytes into a BGR uint8 image."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ImageDecodeError("Le fichier n'est pas une image valide (JPEG/PNG/BMP/TIFF).")
    return img


def denoise(img: np.ndarray) -> np.ndarray:
    """Reduce noise while preserving small defects before inference."""
    # A five-pixel filter softens more of the defect when a small photo is upscaled.
    diameter = 3 if max(img.shape[:2]) < 640 else 5
    return cv2.bilateralFilter(img, d=diameter, sigmaColor=40, sigmaSpace=40)


def limit_size(img: np.ndarray, max_side: int = 2048) -> np.ndarray:
    """Down-scale very high resolution inputs to keep latency bounded."""
    h, w = img.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return img
    scale = max_side / s
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def letterbox(img: np.ndarray, size: int = 640, color: int = 114) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping the aspect ratio and pad to ``size``×``size``.

    Returns the padded image, the scale factor and the (left, top) padding.
    """
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (size - nh) // 2
    left = (size - nw) // 2
    out = np.full((size, size, 3), color, dtype=np.uint8)
    out[top : top + nh, left : left + nw] = resized
    return out, r, (left, top)


def to_tensor(img_bgr_square: np.ndarray):
    """BGR uint8 HxWx3 -> float tensor 1x3xHxW in [0, 1], RGB."""
    import torch

    rgb = cv2.cvtColor(img_bgr_square, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255.0
    return t.unsqueeze(0)


def preprocess(img: np.ndarray, do_denoise: bool = True) -> np.ndarray:
    img = limit_size(img)
    if do_denoise:
        img = denoise(img)
    return img
