"""Rendering helpers: segmentation overlays and image encoding."""
from __future__ import annotations

import base64

import cv2
import numpy as np

# BGR colours per class
COLORS: dict[str, tuple[int, int, int]] = {
    "dent": (235, 140, 40),
    "scratch": (60, 200, 250),
    "crack": (40, 40, 230),
    "paint_flaking": (200, 90, 220),
    "corrosion": (30, 105, 190),
}
VERDICT_COLORS = {"CONFORME": (80, 175, 76), "NON_CONFORME": (54, 67, 244), "MANUAL_REVIEW": (0, 152, 255)}


def draw_detections(img_bgr: np.ndarray, detections: list[dict], alpha: float = 0.4) -> np.ndarray:
    out = img_bgr.copy()
    fill = img_bgr.copy()
    thick = max(1, round(min(img_bgr.shape[:2]) / 400))
    for d in detections:
        c = COLORS.get(d["class_name"], (255, 255, 255))
        if d.get("polygon"):
            pts = np.array(d["polygon"], dtype=np.int32)
            cv2.fillPoly(fill, [pts], c)
            cv2.polylines(out, [pts], True, c, thick, cv2.LINE_AA)
    out = cv2.addWeighted(fill, alpha, out, 1 - alpha, 0)
    for d in detections:
        c = COLORS.get(d["class_name"], (255, 255, 255))
        x1, y1, x2, y2 = map(int, d["bbox"])
        cv2.rectangle(out, (x1, y1), (x2, y2), c, thick, cv2.LINE_AA)
        label = f"#{d['id']} {d['class_name']} {d['confidence']:.2f}"
        fs = 0.4 + thick * 0.15
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        y0 = max(th + 4, y1)
        cv2.rectangle(out, (x1, y0 - th - 4), (x1 + tw + 4, y0), c, -1)
        cv2.putText(out, label, (x1 + 2, y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def anomaly_overlay(img_bgr: np.ndarray, amap: np.ndarray, vmax: float | None = None) -> np.ndarray:
    vmax = vmax or float(amap.max()) or 1.0
    norm = np.clip(amap / vmax, 0, 1)
    colored = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.addWeighted(img_bgr, 0.55, colored, 0.45, 0)


def encode_jpeg(img_bgr: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def to_data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
