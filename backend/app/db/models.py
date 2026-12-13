"""ORM models: inspection history and per-defect metadata."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


def _uuid() -> str:
    return uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Inspection(Base):
    __tablename__ = "inspections"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now, index=True)
    filename: Mapped[str] = mapped_column(String(255))
    part_type: Mapped[str | None] = mapped_column(String(64), index=True)   # portière, capot, aile...
    part_reference: Mapped[str | None] = mapped_column(String(128), index=True)
    operator: Mapped[str | None] = mapped_column(String(128))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)

    verdict: Mapped[str] = mapped_column(String(20), index=True)
    reasons: Mapped[list] = mapped_column(JSON, default=list)
    num_defects: Mapped[int] = mapped_column(Integer, default=0)
    total_defect_area: Mapped[int] = mapped_column(Integer, default=0)
    defect_area_ratio: Mapped[float] = mapped_column(Float, default=0.0)
    global_confidence: Mapped[float] = mapped_column(Float, default=1.0)

    anomaly_status: Mapped[str | None] = mapped_column(String(16))
    anomaly_score: Mapped[float | None] = mapped_column(Float)
    xai_method: Mapped[str | None] = mapped_column(String(16))

    model_version: Mapped[str | None] = mapped_column(String(255))
    timings_ms: Mapped[dict] = mapped_column(JSON, default=dict)

    original_path: Mapped[str] = mapped_column(String(512))
    overlay_path: Mapped[str | None] = mapped_column(String(512))
    heatmap_path: Mapped[str | None] = mapped_column(String(512))
    anomaly_path: Mapped[str | None] = mapped_column(String(512))
    review_status: Mapped[str | None] = mapped_column(String(20))           # operator override
    review_comment: Mapped[str | None] = mapped_column(Text)

    defects: Mapped[list["Defect"]] = relationship(
        back_populates="inspection", cascade="all, delete-orphan", lazy="selectin"
    )


class Defect(Base):
    __tablename__ = "defects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    inspection_id: Mapped[str] = mapped_column(ForeignKey("inspections.id", ondelete="CASCADE"), index=True)
    det_index: Mapped[int] = mapped_column(Integer)
    class_name: Mapped[str] = mapped_column(String(32), index=True)
    severity: Mapped[str] = mapped_column(String(16))
    confidence: Mapped[float] = mapped_column(Float)
    bbox: Mapped[list] = mapped_column(JSON)
    polygon: Mapped[list] = mapped_column(JSON)
    area_pixels: Mapped[int] = mapped_column(Integer)
    area_ratio: Mapped[float] = mapped_column(Float)

    inspection: Mapped[Inspection] = relationship(back_populates="defects")
