import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .model import GaussianNB
from .registry import ModelRegistry
from .serving import Loaded, ServiceUnavailable, Serving

MODEL_NAME = os.getenv("MODEL_NAME", "fraud")
registry = ModelRegistry(os.getenv("MODEL_REGISTRY", "registry"))
serving = Serving.from_registry(registry, MODEL_NAME)

app = FastAPI(title="Fraud model serving (MLOps)", version="0.1.0")


class PredictIn(BaseModel):
    request_id: str = Field(min_length=1, max_length=128)
    amount: float = Field(ge=0)
    hour: int = Field(ge=0, le=23)
    country_mismatch: int = Field(ge=0, le=1)
    new_device: int = Field(ge=0, le=1)


class CanaryIn(BaseModel):
    version: int | None = None
    percent: int = Field(ge=0, le=100)


@app.post("/predict")
def predict(body: PredictIn) -> dict:
    raw = body.model_dump(exclude={"request_id"})
    try:
        return serving.predict(body.request_id, raw)
    except ServiceUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/metrics")
def metrics() -> dict:
    return {
        "production_version": serving.prod.version if serving.prod else None,
        "canary_version": serving.canary.version if serving.canary else None,
        "canary_percent": serving.canary_percent,
        "arms": {k: {"requests": v.requests, "errors": v.errors,
                     "avg_latency_ms": round(v.latency_ms_total / max(v.requests - v.errors, 1), 3)}
                 for k, v in serving.stats.items()},
        "events": serving.events[-20:],
    }


@app.get("/drift")
def drift() -> dict:
    return serving.drift_report()


@app.post("/admin/canary")
def set_canary(body: CanaryIn) -> dict:
    if body.version is None or body.percent == 0:
        serving.set_canary(None, 0)
        return {"canary_version": None, "canary_percent": 0}
    try:
        model_d, meta = registry.load(MODEL_NAME, body.version)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="version not found")
    serving.set_canary(Loaded(body.version, GaussianNB.from_dict(model_d), meta["reference"]), body.percent)
    return {"canary_version": body.version, "canary_percent": body.percent}


@app.post("/admin/rollback")
def rollback() -> dict:
    serving.set_canary(None, 0)
    return {"canary_version": None, "canary_percent": 0}
