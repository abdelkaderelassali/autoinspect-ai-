import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

_TMP = Path(tempfile.mkdtemp(prefix="autoinspect-test-"))
os.environ["AUTOINSPECT_DATABASE_URL"] = f"sqlite:///{_TMP / 'test.db'}"
os.environ["AUTOINSPECT_STORAGE_DIR"] = str(_TMP / "storage")
os.environ["AUTOINSPECT_WARMUP"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.services.decision import DecisionConfig, evaluate_conformance  # noqa: E402
from app.services.pipeline import InspectionResult  # noqa: E402


class FakeSegmenter:
    source = "fake-model.pt"
    fine_tuned = True

    def info(self):
        return {"weights": self.source, "fine_tuned": True}


class FakePipeline:
    """Deterministic stand-in for the deep-learning pipeline (no model download)."""

    def __init__(self):
        self.segmenter = FakeSegmenter()
        self.detections = []
        self.anomaly = {"status": "UNAVAILABLE", "score": None, "map": None}

    def prepare(self, data):
        from app.services.preprocessing import decode_image

        return decode_image(data)

    def segment(self, img):
        return list(self.detections), 12.3

    def explain(self, img, method=None, class_id=None):
        h, w = img.shape[:2]
        return np.linspace(0, 1, h * w, dtype=np.float32).reshape(h, w), method or "layercam", 5.0

    def inspect(self, img, with_xai=True, xai_method=None):
        h, w = img.shape[:2]
        st = self.anomaly["status"]
        d = evaluate_conformance(self.detections, None if st == "UNAVAILABLE" else st, h * w, DecisionConfig())
        heat = self.explain(img)[0] if with_xai else None
        return InspectionResult(img, list(self.detections), d, self.anomaly, heat,
                                "layercam" if with_xai else None, {"segmentation": 12.3, "total": 20.0})

    def info(self):
        return {"segmentation": self.segmenter.info()}


def make_det(cls="scratch", conf=0.9, area=30, i=0):
    return {"id": i, "class_id": 1, "class_name": cls, "label_fr": cls, "severity": "minor",
            "confidence": conf, "bbox": [10.0, 10.0, 40.0, 40.0],
            "polygon": [[10, 10], [40, 10], [40, 40], [10, 40]], "area_pixels": area, "area_ratio": 0.001}


@pytest.fixture
def image_bytes():
    img = np.full((120, 160, 3), 180, np.uint8)
    cv2.line(img, (20, 30), (120, 90), (40, 40, 40), 2)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    app.state.pipeline = FakePipeline()
    with TestClient(app) as c:
        yield c
