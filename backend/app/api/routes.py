"""REST API v1 (cahier des charges §6.1)."""
from __future__ import annotations

import logging
import uuid
from collections import Counter, defaultdict
from datetime import date, datetime, time as dtime, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import taxonomy
from app.core.config import get_settings
from app.db.models import Defect, Inspection
from app.db.session import get_db
from app.schemas import (InspectionDetail, InspectionList, InspectionOut, ReviewIn, SegmentResponse,
                         StatisticsOut)
from app.services import visualization as viz
from app.services.pipeline import Pipeline
from app.services.preprocessing import ImageDecodeError
from app.services.reporting import build_pdf
from app.services.xai import METHODS, overlay_heatmap

log = logging.getLogger(__name__)
router = APIRouter()
MAX_UPLOAD = 25 * 1024 * 1024
IMAGE_KINDS = ("original", "overlay", "heatmap", "anomaly")


def get_pipeline(request: Request) -> Pipeline:
    return request.app.state.pipeline


def _read_image(pipeline: Pipeline, file: UploadFile):
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Image trop volumineuse (max 25 Mo).")
    try:
        return pipeline.prepare(data)
    except ImageDecodeError as e:
        raise HTTPException(422, str(e)) from e


def _serialize(insp: Inspection, prefix: str) -> dict:
    base = f"{prefix}/inspections/{insp.id}"
    images = {k: f"{base}/images/{k}" for k in IMAGE_KINDS if getattr(insp, f"{k}_path")}
    return {
        **{c.name: getattr(insp, c.name) for c in Inspection.__table__.columns},
        "detections": [
            {"id": d.det_index, "class_id": taxonomy.CLASSES.index(d.class_name)
             if d.class_name in taxonomy.CLASSES else -1,
             "class_name": d.class_name, "label_fr": taxonomy.LABELS_FR.get(d.class_name),
             "severity": d.severity, "confidence": d.confidence, "bbox": d.bbox, "polygon": d.polygon,
             "area_pixels": d.area_pixels, "area_ratio": d.area_ratio}
            for d in sorted(insp.defects, key=lambda d: d.det_index)
        ],
        "images": images,
        "report_url": f"{base}/report.pdf",
    }


# --------------------------------------------------------------------- system
@router.get("/health", tags=["system"])
def health():
    return {"status": "ok", "time": datetime.now(timezone.utc).isoformat()}


@router.get("/model/info", tags=["system"])
def model_info(pipeline: Pipeline = Depends(get_pipeline)):
    return pipeline.info()


@router.get("/taxonomy", tags=["system"])
def get_taxonomy():
    return [{"id": i, "name": c, "label_fr": taxonomy.LABELS_FR[c], "severity": taxonomy.SEVERITY[c]}
            for i, c in enumerate(taxonomy.CLASSES)]


# ------------------------------------------------------------------ inference
@router.post("/inspect", response_model=InspectionDetail, tags=["inference"],
             summary="Pipeline complet : segmentation, PatchCore, XAI et moteur de décision")
def inspect(
    file: UploadFile = File(...),
    part_type: str | None = Form(None, description="portière, capot, aile, ..."),
    part_reference: str | None = Form(None),
    operator: str | None = Form(None),
    xai_method: Literal["gradcam", "layercam", "eigencam"] | None = Form(None),
    with_xai: bool = Form(True),
    pipeline: Pipeline = Depends(get_pipeline),
    db: Session = Depends(get_db),
):
    s = get_settings()
    img = _read_image(pipeline, file)
    res = pipeline.inspect(img, with_xai=with_xai, xai_method=xai_method)

    d = res.decision
    insp = Inspection(
        id=uuid.uuid4().hex, created_at=datetime.now(timezone.utc).replace(tzinfo=None),
        filename=file.filename or "upload", part_type=part_type, part_reference=part_reference,
        operator=operator, width=img.shape[1], height=img.shape[0],
        verdict=d.verdict, reasons=d.reasons, num_defects=len(res.detections),
        total_defect_area=d.total_defect_area_px, defect_area_ratio=d.defect_area_ratio,
        global_confidence=d.global_confidence, anomaly_status=res.anomaly["status"],
        anomaly_score=res.anomaly.get("score"), xai_method=res.xai_method,
        model_version=Path(str(pipeline.segmenter.source)).name, timings_ms=res.timings_ms,
    )

    folder = s.storage_dir / insp.created_at.strftime("%Y/%m/%d") / insp.id
    folder.mkdir(parents=True, exist_ok=True)

    def save(name: str, im) -> str:
        p = folder / f"{name}.jpg"
        p.write_bytes(viz.encode_jpeg(im))
        return str(p)

    insp.original_path = save("original", img)
    insp.overlay_path = save("overlay", viz.draw_detections(img, res.detections))
    if res.heatmap is not None:
        insp.heatmap_path = save("heatmap", overlay_heatmap(img, res.heatmap))
    if res.anomaly.get("map") is not None:
        insp.anomaly_path = save("anomaly", viz.anomaly_overlay(img, res.anomaly["map"],
                                                                res.anomaly.get("thr_anomaly")))
    for det in res.detections:
        insp.defects.append(Defect(det_index=det["id"], class_name=det["class_name"], severity=det["severity"],
                                   confidence=det["confidence"], bbox=det["bbox"], polygon=det["polygon"],
                                   area_pixels=det["area_pixels"], area_ratio=det["area_ratio"]))
    db.add(insp)
    db.commit()
    db.refresh(insp)
    out = _serialize(insp, s.api_prefix)
    out["decision"] = d.to_dict()
    return out


@router.post("/segment", response_model=SegmentResponse, tags=["inference"],
             summary="Masques de segmentation et bounding boxes uniquement")
def segment(
    file: UploadFile = File(...),
    with_overlay: bool = Query(False, description="Inclure l'overlay JPEG en data URL"),
    pipeline: Pipeline = Depends(get_pipeline),
):
    img = _read_image(pipeline, file)
    dets, ms = pipeline.segment(img)
    return {
        "width": img.shape[1], "height": img.shape[0], "detections": dets, "inference_ms": round(ms, 1),
        "model": str(pipeline.segmenter.source), "fine_tuned": pipeline.segmenter.fine_tuned,
        "overlay": viz.to_data_url(viz.encode_jpeg(viz.draw_detections(img, dets))) if with_overlay else None,
    }


@router.post("/explain", tags=["inference"], response_class=Response,
             responses={200: {"content": {"image/jpeg": {}, "image/png": {}}}},
             summary="Carte d'activation Grad-CAM / LayerCAM")
def explain(
    file: UploadFile = File(...),
    method: str = Query("layercam", description=" | ".join(METHODS)),
    class_id: int | None = Query(None, description="Classe ciblée (défaut : toutes)"),
    output: Literal["overlay", "heatmap"] = Query("overlay"),
    pipeline: Pipeline = Depends(get_pipeline),
):
    if method not in METHODS:
        raise HTTPException(422, f"method doit être parmi {METHODS}")
    img = _read_image(pipeline, file)
    heat, used, ms = pipeline.explain(img, method, class_id)
    if output == "heatmap":
        body = viz.encode_png((heat * 255).astype("uint8"))
        media = "image/png"
    else:
        body = viz.encode_jpeg(overlay_heatmap(img, heat))
        media = "image/jpeg"
    return Response(body, media_type=media, headers={"X-XAI-Method": used, "X-Inference-Ms": f"{ms:.1f}"})


# -------------------------------------------------------------------- history
@router.get("/inspections", response_model=InspectionList, tags=["history"])
def list_inspections(
    verdict: str | None = Query(None, description="CONFORME | NON_CONFORME | MANUAL_REVIEW"),
    part_type: str | None = None,
    part_reference: str | None = None,
    defect_class: str | None = Query(None, description="Contient au moins un défaut de cette classe"),
    date_from: date | None = None,
    date_to: date | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    q = select(Inspection)
    if verdict:
        q = q.where(Inspection.verdict == verdict)
    if part_type:
        q = q.where(Inspection.part_type == part_type)
    if part_reference:
        q = q.where(Inspection.part_reference.contains(part_reference))
    if defect_class:
        q = q.where(Inspection.defects.any(Defect.class_name == defect_class))
    if date_from:
        q = q.where(Inspection.created_at >= datetime.combine(date_from, dtime.min))
    if date_to:
        q = q.where(Inspection.created_at <= datetime.combine(date_to, dtime.max))
    total = db.scalar(select(func.count()).select_from(q.subquery()))
    rows = db.scalars(q.order_by(Inspection.created_at.desc()).limit(limit).offset(offset)).all()
    prefix = get_settings().api_prefix
    return {"total": total, "items": [_serialize(r, prefix) for r in rows]}


def _get(db: Session, inspection_id: str) -> Inspection:
    insp = db.get(Inspection, inspection_id)
    if not insp:
        raise HTTPException(404, "Inspection introuvable")
    return insp


@router.get("/inspections/{inspection_id}", response_model=InspectionOut, tags=["history"])
def get_inspection(inspection_id: str, db: Session = Depends(get_db)):
    return _serialize(_get(db, inspection_id), get_settings().api_prefix)


@router.get("/inspections/{inspection_id}/images/{kind}", tags=["history"])
def get_image(inspection_id: str, kind: str, db: Session = Depends(get_db)):
    if kind not in IMAGE_KINDS:
        raise HTTPException(404, "Type d'image inconnu")
    path = getattr(_get(db, inspection_id), f"{kind}_path")
    if not path or not Path(path).is_file():
        raise HTTPException(404, "Image indisponible")
    return FileResponse(path, media_type="image/jpeg")


@router.get("/inspections/{inspection_id}/report.pdf", tags=["history"])
def get_report(inspection_id: str, db: Session = Depends(get_db)):
    insp = _get(db, inspection_id)
    return Response(build_pdf(insp), media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="inspection_{insp.id}.pdf"'})


@router.patch("/inspections/{inspection_id}/review", response_model=InspectionOut, tags=["history"],
              summary="Validation opérateur (notamment après MANUAL_REVIEW)")
def review(inspection_id: str, body: ReviewIn, db: Session = Depends(get_db)):
    insp = _get(db, inspection_id)
    insp.review_status = body.review_status
    insp.review_comment = body.review_comment
    db.commit()
    return _serialize(insp, get_settings().api_prefix)


@router.delete("/inspections/{inspection_id}", status_code=204, tags=["history"])
def delete_inspection(inspection_id: str, db: Session = Depends(get_db)):
    insp = _get(db, inspection_id)
    for k in IMAGE_KINDS:
        p = getattr(insp, f"{k}_path")
        if p:
            Path(p).unlink(missing_ok=True)
    db.delete(insp)
    db.commit()


# ----------------------------------------------------------------- statistics
@router.get("/statistics", response_model=StatisticsOut, tags=["analytics"])
def statistics(
    date_from: date | None = None,
    date_to: date | None = None,
    db: Session = Depends(get_db),
):
    q = select(Inspection.verdict, Inspection.review_status, Inspection.created_at, Inspection.num_defects,
                 Inspection.timings_ms, Inspection.part_type)
    dq = select(Defect.class_name, Defect.severity).join(Inspection)
    if date_from:
        q = q.where(Inspection.created_at >= datetime.combine(date_from, dtime.min))
        dq = dq.where(Inspection.created_at >= datetime.combine(date_from, dtime.min))
    if date_to:
        q = q.where(Inspection.created_at <= datetime.combine(date_to, dtime.max))
        dq = dq.where(Inspection.created_at <= datetime.combine(date_to, dtime.max))
    rows = db.execute(q).all()
    defects = db.execute(dq).all()

    n = len(rows)
    verdicts = Counter({"CONFORME": 0, "NON_CONFORME": 0, "MANUAL_REVIEW": 0})
    daily: dict[str, Counter] = defaultdict(Counter)
    parts: dict[str, Counter] = defaultdict(Counter)
    times = []
    for v, rv, created, _nd, tm, part in rows:
        final = rv or v  # operator review overrides the automatic verdict
        verdicts[final] += 1
        daily[created.strftime("%Y-%m-%d")][final] += 1
        parts[part or "non renseigné"][final] += 1
        if tm and tm.get("total") is not None:
            times.append(float(tm["total"]))
    times.sort()

    dist = Counter({c: 0 for c in taxonomy.CLASSES})
    dist.update(c for c, _ in defects)
    sev = Counter(s for _, s in defects)
    rate = lambda k: round(verdicts[k] / n, 4) if n else 0.0  # noqa: E731
    return {
        "total_inspections": n,
        "verdicts": dict(verdicts),
        "rejection_rate": rate("NON_CONFORME"),
        "manual_review_rate": rate("MANUAL_REVIEW"),
        "conformity_rate": rate("CONFORME"),
        "defect_distribution": dict(dist),
        "severity_distribution": dict(sev),
        "avg_defects_per_part": round(len(defects) / n, 3) if n else 0.0,
        "avg_inference_ms": round(sum(times) / len(times), 1) if times else None,
        "p95_inference_ms": round(times[min(len(times) - 1, int(0.95 * len(times)))], 1) if times else None,
        "daily": [{"date": k, "total": sum(c.values()), **{x: c[x] for x in verdicts}}
                  for k, c in sorted(daily.items())],
        "by_part_type": [{"part_type": k, "total": sum(c.values()), **{x: c[x] for x in verdicts}}
                         for k, c in sorted(parts.items())],
    }
