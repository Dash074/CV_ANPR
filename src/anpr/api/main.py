"""FastAPI application: prediction endpoints and analytics routes."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from anpr.analytics.dedup import find_duplicates
from anpr.analytics.monitoring import LatencyTracker, js_divergence
from anpr.api.schemas import DriftResponse, LatencyResponse, OccupancyResponse, PredictResponse
from anpr.config import load_config
from anpr.inference.pipeline import ANPRInferenceEngine

application = FastAPI(title="ANPR API", version="1.0.0")
cfg = load_config()

# ── Module-level singletons ────────────────────────────────────────────
_inference_engine: ANPRInferenceEngine | None = None
timing_tracker = LatencyTracker()
past_predictions: list[str] = []


def _get_or_create_engine() -> ANPRInferenceEngine:
    """Lazy-initialise the inference engine on first request."""
    global _inference_engine
    if _inference_engine is None:
        if not Path(cfg.weights_path).exists():
            raise RuntimeError(
                f"No checkpoint found at {cfg.weights_path}. "
                "Train a model first or point ANPR_MODEL_PATH to an existing file."
            )
        _inference_engine = ANPRInferenceEngine(
            model_path=cfg.weights_path,
            charset=cfg.character_set,
            image_size=cfg.input_resolution,
            max_label_length=cfg.sequence_max_len,
            device=cfg.compute_device,
        )
    return _inference_engine


def _bytes_to_image(upload: UploadFile) -> np.ndarray:
    """Decode an uploaded file into a BGR numpy array."""
    raw_bytes = upload.file.read()
    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image payload")
    return img


# ── Health check ───────────────────────────────────────────────────────

@application.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


# ── Single-image prediction ───────────────────────────────────────────

@application.post("/predict", response_model=PredictResponse)
def predict_single(file: UploadFile = File(...)) -> PredictResponse:
    engine = _get_or_create_engine()
    img = _bytes_to_image(file)
    t0 = time.perf_counter()
    output = engine.process_frame(img)
    timing_tracker.add(time.perf_counter() - t0)
    past_predictions.append(output["plate_text"])
    return PredictResponse(**output)


# ── Batch prediction ──────────────────────────────────────────────────

@application.post("/predict/batch")
def predict_batch(files: list[UploadFile] = File(...)) -> dict[str, object]:
    engine = _get_or_create_engine()
    results = []
    recognised_plates = []

    for f in files:
        img = _bytes_to_image(f)
        t0 = time.perf_counter()
        output = engine.process_frame(img)
        timing_tracker.add(time.perf_counter() - t0)
        results.append(output)
        recognised_plates.append(output["plate_text"])
        past_predictions.append(output["plate_text"])

    near_duplicates = find_duplicates(recognised_plates)
    return {"predictions": results, "duplicates": near_duplicates}


# ── Analytics routes ──────────────────────────────────────────────────

@application.get("/analytics/occupancy", response_model=OccupancyResponse)
def get_occupancy() -> OccupancyResponse:
    engine = _get_or_create_engine()
    return OccupancyResponse(occupancy=engine.zone_counts)


@application.get("/analytics/latency", response_model=LatencyResponse)
def get_latency() -> LatencyResponse:
    return LatencyResponse(**timing_tracker.summary())


@application.get("/analytics/drift", response_model=DriftResponse)
def get_drift() -> DriftResponse:
    if len(past_predictions) < 20:
        return DriftResponse(js_divergence=0.0)

    halfway = len(past_predictions) // 2
    baseline = past_predictions[:halfway]
    recent = past_predictions[halfway:]
    divergence = js_divergence(baseline, recent)
    return DriftResponse(js_divergence=divergence)
