"""Instance segmentation with Ultralytics YOLO-seg (cahier des charges §4.1)."""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from app import taxonomy

log = logging.getLogger(__name__)


class Segmenter:
    """Lazy wrapper around an Ultralytics segmentation model."""

    def __init__(self, weights: str, fallback: str, imgsz: int = 640, conf: float = 0.25,
                 iou: float = 0.5, device: str = "cpu"):
        self.weights = weights
        self.fallback = fallback
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        self._model = None
        self._lock = threading.Lock()
        self.fine_tuned = False
        self.source = None

    # ------------------------------------------------------------------ model
    @property
    def model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from ultralytics import YOLO

                    local_fallback = Path(self.weights).parent / self.fallback
                    if Path(self.weights).is_file():
                        self.source, self.fine_tuned = self.weights, True
                    elif local_fallback.is_file():
                        self.source, self.fine_tuned = str(local_fallback), False
                    else:
                        log.warning("Fine-tuned weights %s not found, falling back to %s "
                                    "(defect classes will not be detected until a trained "
                                    "model is provided).", self.weights, self.fallback)
                        self.source, self.fine_tuned = self.fallback, False
                    self._model = YOLO(self.source)
                    self.class_map = {i: taxonomy.normalize(n) for i, n in self._model.names.items()}
        return self._model

    def info(self) -> dict:
        m = self.model
        return {
            "weights": str(self.source),
            "fine_tuned": self.fine_tuned,
            "task": getattr(m, "task", None),
            "classes": {int(k): v for k, v in m.names.items()},
            "imgsz": self.imgsz,
            "device": self.device,
        }

    # -------------------------------------------------------------- inference
    def predict(self, img_bgr: np.ndarray) -> tuple[list[dict], float]:
        """Run segmentation on a BGR image. Returns (detections, inference_ms)."""
        model = self.model
        t0 = time.perf_counter()
        res = model.predict(img_bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                            device=self.device, verbose=False, retina_masks=False)[0]
        ms = (time.perf_counter() - t0) * 1000.0

        h, w = img_bgr.shape[:2]
        dets: list[dict] = []
        if res.boxes is None or len(res.boxes) == 0:
            return dets, ms

        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        polys = res.masks.xy if res.masks is not None else [None] * len(boxes)

        for i, (box, cf, c) in enumerate(zip(boxes, confs, clss)):
            cls_name = self.class_map.get(int(c))
            if cls_name is None:  # label outside the defect taxonomy (e.g. stock COCO model)
                continue
            poly = polys[i]
            if poly is not None and len(poly) >= 3:
                pts = np.round(poly).astype(np.int32)
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [pts], 1)
                area = int(mask.sum())
                polygon = pts.tolist()
            else:
                x1, y1, x2, y2 = box
                area = int(max(0, x2 - x1) * max(0, y2 - y1))
                polygon = []
            dets.append({
                "id": len(dets),
                "class_id": taxonomy.CLASSES.index(cls_name),
                "class_name": cls_name,
                "label_fr": taxonomy.LABELS_FR[cls_name],
                "severity": taxonomy.SEVERITY[cls_name],
                "confidence": round(float(cf), 4),
                "bbox": [round(float(v), 1) for v in box],
                "polygon": polygon,
                "area_pixels": area,
                "area_ratio": round(area / (h * w), 6),
            })
        return dets, ms
