"""Target defect taxonomy (cahier des charges §3.2) and source-dataset mappings."""
from __future__ import annotations

# Order defines the YOLO class index of the fine-tuned model.
CLASSES: list[str] = ["dent", "scratch", "crack", "paint_flaking", "corrosion"]

LABELS_FR: dict[str, str] = {
    "dent": "Bosse",
    "scratch": "Rayure",
    "crack": "Fissure",
    "paint_flaking": "Écaillage",
    "corrosion": "Rouille",
    "unknown_anomaly": "Anomalie inconnue",
}

SEVERITY: dict[str, str] = {
    "dent": "major",
    "scratch": "minor",
    "crack": "critical",
    "paint_flaking": "major",
    "corrosion": "critical",
}

# Source label (lower-cased) -> target class. ``None`` = drop the annotation.
SOURCE_MAPPING: dict[str, str | None] = {
    # CarDD
    "dent": "dent",
    "scratch": "scratch",
    "crack": "crack",
    "glass shatter": None,
    "lamp broken": None,
    "tire flat": None,
    "flat tire": None,
    # Car Parts and Car Damages
    "flaking": "paint_flaking",
    "paint flaking": "paint_flaking",
    "paint_flaking": "paint_flaking",
    "corrosion": "corrosion",
    "rust": "corrosion",
    "dislocation": None,
    "shatter": None,
}


def normalize(name: str) -> str | None:
    """Map an arbitrary dataset/model label to the target taxonomy (or None)."""
    key = name.strip().lower().replace("-", " ").replace("_", " ")
    if key in SOURCE_MAPPING:
        return SOURCE_MAPPING[key]
    key2 = key.replace(" ", "_")
    return key2 if key2 in CLASSES else None
