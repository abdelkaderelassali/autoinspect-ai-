"""Application configuration (environment-driven, see .env.example)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="AUTOINSPECT_", extra="ignore")

    app_name: str = "AutoInspect AI"
    api_prefix: str = "/api/v1"
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000", "http://localhost:8080"]

    # Storage -----------------------------------------------------------------
    # MySQL in production, e.g. mysql+pymysql://user:pass@db:3306/autoinspect
    database_url: str = f"sqlite:///{(BACKEND_DIR / 'autoinspect.db').as_posix()}"
    storage_dir: Path = BACKEND_DIR / "storage"

    # Models ------------------------------------------------------------------
    # Path to the fine-tuned YOLO segmentation weights (e.g. weights/autoinspect-yolo26s-seg.pt).
    # When missing, the stock COCO model name below is used so the pipeline still runs.
    yolo_weights: str = str(PROJECT_DIR / "weights" / "autoinspect-seg.pt")
    yolo_fallback: str = "yolo26n-seg.pt"
    yolo_imgsz: int = 640
    yolo_conf: float = 0.25          # raw detector threshold (filtered again by the decision engine)
    yolo_iou: float = 0.5
    device: str = "cpu"              # "cpu", "cuda:0", ...

    patchcore_bank: str = str(PROJECT_DIR / "weights" / "patchcore_bank.pt")
    patchcore_backbone: str = "wide_resnet50_2"

    xai_method: str = "layercam"      # gradcam | layercam | eigencam
    xai_layer: int = -1               # index into the YOLO module list; -1 = auto (last backbone/neck conv block)

    # Preprocessing -----------------------------------------------------------
    denoise: bool = True

    # Decision engine ---------------------------------------------------------
    decision_min_conf: float = 0.65          # >= : confirmed detection
    decision_ignore_below: float = 0.40      # <  : treated as noise
    decision_max_area_ratio: float = 0.005   # total defect area / image area tolerated (0.5 %)
    decision_max_area_px: int = 50           # absolute tolerance in pixels² (spec default)
    decision_critical_classes: list[str] = ["crack", "corrosion"]


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.storage_dir.mkdir(parents=True, exist_ok=True)
    return s
