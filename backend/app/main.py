"""FastAPI application entry point.

Run:  uvicorn app.main:app --reload   (from the ``backend`` directory)
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import get_settings
from app.db.session import init_db
from app.services.pipeline import Pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    if getattr(app.state, "pipeline", None) is None:
        app.state.pipeline = Pipeline(settings)
        if os.getenv("AUTOINSPECT_WARMUP", "1") == "1":
            try:
                app.state.pipeline.warmup()
            except Exception:  # noqa: BLE001 - keep the API up (history/statistics) even without models
                logging.getLogger(__name__).exception("Model warm-up failed")
    yield


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Agent intelligent de contrôle qualité visuel des pièces de carrosserie : "
                "segmentation d'instances YOLO-seg, détection d'anomalies PatchCore, "
                "explicabilité Grad-CAM/LayerCAM et moteur de décision de conformité.",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"], expose_headers=["X-XAI-Method", "X-Inference-Ms"])
app.include_router(router, prefix=settings.api_prefix)


@app.get("/", include_in_schema=False)
def root():
    return {"name": settings.app_name, "docs": "/docs", "api": settings.api_prefix}
