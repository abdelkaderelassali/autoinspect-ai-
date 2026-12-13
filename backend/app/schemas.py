"""Pydantic response/request schemas."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Verdict = Literal["CONFORME", "NON_CONFORME", "MANUAL_REVIEW"]


class DetectionOut(BaseModel):
    id: int
    class_id: int
    class_name: str
    label_fr: str | None = None
    severity: str
    confidence: float
    bbox: list[float] = Field(description="[x1, y1, x2, y2] in original image pixels")
    polygon: list[list[int]] = Field(description="Mask contour [[x, y], ...]")
    area_pixels: int
    area_ratio: float


class DecisionOut(BaseModel):
    verdict: Verdict
    reasons: list[str]
    confirmed: int
    ambiguous: int
    total_defect_area_px: int
    area_tolerance_px: float
    defect_area_ratio: float
    global_confidence: float


class AnomalyOut(BaseModel):
    status: str
    score: float | None = None
    thr_uncertain: float | None = None
    thr_anomaly: float | None = None


class SegmentResponse(BaseModel):
    width: int
    height: int
    detections: list[DetectionOut]
    inference_ms: float
    model: str
    fine_tuned: bool
    overlay: str | None = Field(None, description="JPEG data URL of the segmentation overlay")


class ImagesOut(BaseModel):
    original: str
    overlay: str | None = None
    heatmap: str | None = None
    anomaly: str | None = None


class InspectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: datetime
    filename: str
    part_type: str | None
    part_reference: str | None
    operator: str | None
    width: int
    height: int
    verdict: Verdict
    reasons: list[str]
    num_defects: int
    total_defect_area: int
    defect_area_ratio: float
    global_confidence: float
    anomaly_status: str | None
    anomaly_score: float | None
    xai_method: str | None
    model_version: str | None
    timings_ms: dict
    review_status: str | None
    review_comment: str | None
    detections: list[DetectionOut] = []
    images: ImagesOut | None = None
    report_url: str | None = None


class InspectionDetail(InspectionOut):
    decision: DecisionOut | None = None


class InspectionList(BaseModel):
    total: int
    items: list[InspectionOut]


class ReviewIn(BaseModel):
    review_status: Verdict
    review_comment: str | None = None


class StatisticsOut(BaseModel):
    total_inspections: int
    verdicts: dict[str, int]
    rejection_rate: float
    manual_review_rate: float
    conformity_rate: float
    defect_distribution: dict[str, int]
    severity_distribution: dict[str, int]
    avg_defects_per_part: float
    avg_inference_ms: float | None
    p95_inference_ms: float | None
    daily: list[dict]
    by_part_type: list[dict]
