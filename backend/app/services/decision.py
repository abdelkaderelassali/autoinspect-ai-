"""Decision engine (cahier des charges §5).

Turns raw model outputs (masks, boxes, confidences, PatchCore status) into an
operational verdict: CONFORME, NON_CONFORME or MANUAL_REVIEW.

Rules, evaluated in order:

1. Detections with confidence < ``ignore_below`` are considered noise and dropped.
2. Detections with confidence >= ``min_conf`` are *confirmed*; the rest
   (``ignore_below`` <= conf < ``min_conf``) are *ambiguous*.
3. NON_CONFORME if a confirmed detection belongs to a critical class, or if the
   total confirmed defect area exceeds the surface tolerance.
4. MANUAL_REVIEW if any detection is ambiguous, or if PatchCore flags the part
   (status ANOMALY / UNCERTAIN) — e.g. a defect outside the known taxonomy.
5. Otherwise CONFORME (no defect, or confirmed defects below tolerance).

A confirmed critical defect therefore rejects the part even when another region
is ambiguous: a human review would not change the outcome.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable

CONFORME = "CONFORME"
NON_CONFORME = "NON_CONFORME"
MANUAL_REVIEW = "MANUAL_REVIEW"


@dataclass
class DecisionConfig:
    min_conf: float = 0.65
    ignore_below: float = 0.40
    max_area_px: int = 50
    max_area_ratio: float = 0.005
    critical_classes: tuple[str, ...] = ("crack", "corrosion")


@dataclass
class Decision:
    verdict: str
    reasons: list[str] = field(default_factory=list)
    confirmed: int = 0
    ambiguous: int = 0
    total_defect_area_px: int = 0
    area_tolerance_px: float = 0.0
    defect_area_ratio: float = 0.0
    global_confidence: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def area_tolerance(cfg: DecisionConfig, image_area: int | None) -> float:
    if not image_area:
        return float(cfg.max_area_px)
    return max(float(cfg.max_area_px), cfg.max_area_ratio * image_area)


def evaluate_conformance(
    detections: Iterable[dict],
    anomaly_status: str | None = None,
    image_area: int | None = None,
    cfg: DecisionConfig | None = None,
) -> Decision:
    cfg = cfg or DecisionConfig()
    dets = [d for d in detections if float(d.get("confidence", 0.0)) >= cfg.ignore_below]
    confirmed = [d for d in dets if d["confidence"] >= cfg.min_conf]
    ambiguous = [d for d in dets if d["confidence"] < cfg.min_conf]

    total_area = int(sum(int(d.get("area_pixels", 0)) for d in confirmed))
    tol = area_tolerance(cfg, image_area)
    ratio = total_area / image_area if image_area else 0.0

    decision = Decision(
        verdict=CONFORME,
        confirmed=len(confirmed),
        ambiguous=len(ambiguous),
        total_defect_area_px=total_area,
        area_tolerance_px=round(tol, 1),
        defect_area_ratio=round(ratio, 6),
        global_confidence=round(min((d["confidence"] for d in dets), default=1.0), 4),
    )

    critical = [d for d in confirmed if d.get("class_name") in cfg.critical_classes]
    if critical:
        names = sorted({d["class_name"] for d in critical})
        decision.reasons.append(f"Défaut critique confirmé : {', '.join(names)}")
    if total_area > tol:
        decision.reasons.append(
            f"Surface endommagée {total_area} px² > tolérance {tol:.0f} px²"
        )
    if decision.reasons:
        decision.verdict = NON_CONFORME
        return decision

    if ambiguous:
        decision.reasons.append(
            f"{len(ambiguous)} détection(s) à confiance ambiguë "
            f"[{cfg.ignore_below:.2f}, {cfg.min_conf:.2f}["
        )
    if anomaly_status in ("ANOMALY", "UNCERTAIN"):
        decision.reasons.append(f"Alerte PatchCore (statut {anomaly_status})")
    if decision.reasons:
        decision.verdict = MANUAL_REVIEW
        return decision

    if confirmed:
        decision.reasons.append(
            f"{len(confirmed)} défaut(s) mineur(s) sous la tolérance ({total_area} px² ≤ {tol:.0f} px²)"
        )
    else:
        decision.reasons.append("Aucun défaut détecté")
    return decision
