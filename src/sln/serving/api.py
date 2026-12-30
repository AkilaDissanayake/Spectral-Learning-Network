"""HTTP API around a trained run. Start it with `sln serve <run_dir>`."""

from __future__ import annotations

from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, FiniteFloat

from sln import __version__
from sln.serving.predictor import Predictor
from sln.utils import device_label

Frame = list[list[FiniteFloat]]


class PredictRequest(BaseModel):
    frames: Annotated[list[Frame], Field(min_length=1, max_length=1024)]
    """Raw I/Q frames, each 2x128 or 128x2."""
    snr_db: list[FiniteFloat] | None = None
    """One value per frame. Only used by models trained with snr_mode=oracle."""


class PredictionOut(BaseModel):
    modulation: str
    confidence: float
    probabilities: dict[str, float]


class PredictResponse(BaseModel):
    predictions: list[PredictionOut]


class Health(BaseModel):
    status: str
    version: str
    model: str
    device: str
    needs_snr: bool
    classes: list[str]


def create_app(predictor: Predictor) -> FastAPI:
    app = FastAPI(title="Spectral Learning Network", version=__version__)

    @app.get("/health")
    def health() -> Health:
        return Health(
            status="ok",
            version=__version__,
            model=predictor.cfg.model.name,
            device=device_label(predictor.device),
            needs_snr=predictor.needs_snr,
            classes=predictor.classes,
        )

    @app.post("/predict")
    def predict(req: PredictRequest) -> PredictResponse:
        try:
            frames = [np.array(f, dtype=np.float32) for f in req.frames]
            snr = None if req.snr_db is None else np.array(req.snr_db, dtype=np.float32)
            out = predictor.predict(frames, snr)
        except ValueError as e:  # wrong frame shape, or missing / mismatched SNR
            raise HTTPException(status_code=422, detail=str(e)) from e
        return PredictResponse(predictions=[PredictionOut(**vars(p)) for p in out])

    return app
