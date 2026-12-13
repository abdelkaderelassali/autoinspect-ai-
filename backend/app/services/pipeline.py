"""End-to-end inspection pipeline: preprocessing → segmentation → PatchCore → XAI → decision."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np

from app.core.config import Settings
from app.services import preprocessing as pp
from app.services.anomaly import UNAVAILABLE, PatchCore
from app.services.decision import Decision, DecisionConfig, evaluate_conformance
from app.services.segmentation import Segmenter
from app.services.xai import CamExplainer


@dataclass
class InspectionResult:
    image: np.ndarray                      # preprocessed BGR image
    detections: list[dict]
    decision: Decision
    anomaly: dict
    heatmap: np.ndarray | None
    xai_method: str | None
    timings_ms: dict = field(default_factory=dict)


class Pipeline:
    def __init__(self, settings: Settings):
        self.s = settings
        self.segmenter = Segmenter(settings.yolo_weights, settings.yolo_fallback, settings.yolo_imgsz,
                                   settings.yolo_conf, settings.yolo_iou, settings.device)
        self.patchcore = PatchCore(settings.patchcore_bank, settings.patchcore_backbone, settings.device)
        self._explainer: CamExplainer | None = None
        self._lock = threading.Lock()
        self.decision_cfg = DecisionConfig(
            min_conf=settings.decision_min_conf,
            ignore_below=settings.decision_ignore_below,
            max_area_px=settings.decision_max_area_px,
            max_area_ratio=settings.decision_max_area_ratio,
            critical_classes=tuple(settings.decision_critical_classes),
        )

    @property
    def explainer(self) -> CamExplainer:
        if self._explainer is None:
            with self._lock:
                if self._explainer is None:
                    self._explainer = CamExplainer(self.segmenter.model, self.s.yolo_imgsz,
                                                   self.s.xai_layer, self.s.device)
        return self._explainer

    def warmup(self) -> None:
        dummy = np.full((self.s.yolo_imgsz, self.s.yolo_imgsz, 3), 127, np.uint8)
        self.segmenter.predict(dummy)
        self.explainer
        self.patchcore.info()

    def info(self) -> dict:
        return {
            "segmentation": self.segmenter.info(),
            "patchcore": self.patchcore.info(),
            "xai": {"default_method": self.s.xai_method,
                    "layers": self.explainer.layer_ids if self._explainer else None},
            "decision": self.decision_cfg.__dict__,
        }

    # ----------------------------------------------------------------- stages
    def prepare(self, data: bytes) -> np.ndarray:
        return pp.preprocess(pp.decode_image(data), self.s.denoise)

    def segment(self, img: np.ndarray) -> tuple[list[dict], float]:
        return self.segmenter.predict(img)

    def explain(self, img: np.ndarray, method: str | None = None, class_id: int | None = None):
        t0 = time.perf_counter()
        heat, used = self.explainer.explain(img, method or self.s.xai_method, class_id)
        return heat, used, (time.perf_counter() - t0) * 1000.0

    def inspect(self, img: np.ndarray, with_xai: bool = True, xai_method: str | None = None) -> InspectionResult:
        timings: dict[str, float] = {}
        t_all = time.perf_counter()

        dets, timings["segmentation"] = self.segment(img)

        t0 = time.perf_counter()
        anomaly = self.patchcore.score(img)
        timings["anomaly"] = (time.perf_counter() - t0) * 1000.0

        heat, used = None, None
        if with_xai:
            heat, used, timings["xai"] = self.explain(img, xai_method)

        h, w = img.shape[:2]
        decision = evaluate_conformance(dets, anomaly["status"] if anomaly["status"] != UNAVAILABLE else None,
                                        image_area=h * w, cfg=self.decision_cfg)
        timings["total"] = (time.perf_counter() - t_all) * 1000.0
        timings = {k: round(v, 1) for k, v in timings.items()}
        return InspectionResult(img, dets, decision, anomaly, heat, used, timings)
