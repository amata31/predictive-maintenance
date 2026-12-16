import logging
import time

from contextlib import asynccontextmanager
from datetime import datetime as DateTime

import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, FiniteFloat

from src.inference import load_model, predict_failure


# Load the model once at application startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.artifact = load_model()
    yield


app = FastAPI(
    title="Predictive Maintenance API",
    version="1.0.0",
    lifespan=lifespan
)


# Input schemas
class TelemetryRecord(BaseModel):
    datetime: DateTime
    volt: FiniteFloat
    rotate: FiniteFloat
    pressure: FiniteFloat
    vibration: FiniteFloat


class ErrorRecord(BaseModel):
    datetime: DateTime
    errorID: str


class PredictionRequest(BaseModel):
    machine_id: int
    telemetry: list[TelemetryRecord]
    errors: list[ErrorRecord]


@app.get("/health")
def health():
    """Check service availability."""

    return {
        "status": "healthy",
        "model_version": app.state.artifact["model_version"]
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    """Predict machine failure from recent observations."""

    telemetry = pd.DataFrame(
        [record.model_dump() for record in request.telemetry],
        columns=["datetime", "volt", "rotate",
                 "pressure", "vibration"]
    )

    errors = pd.DataFrame(
        [record.model_dump() for record in request.errors],
        columns=["datetime", "errorID"]
    )

    telemetry["machineID"] = request.machine_id
    errors["machineID"] = request.machine_id

    try:
        return predict_failure(
            telemetry,
            errors,
            app.state.artifact
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error



# Monitoring configuration
logger = logging.getLogger("uvicorn.error")

metrics = {
    "total_requests": 0,
    "successful_requests": 0,
    "failed_requests": 0,
    "total_latency_ms": 0.0
}


@app.middleware("http")
async def monitor_requests(request, call_next):
    """Monitor prediction requests and response times."""

    if request.url.path != "/predict":
        return await call_next(request)

    start_time = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        latency = (time.perf_counter() - start_time) * 1000

        metrics["total_requests"] += 1
        metrics["total_latency_ms"] += latency

        if 200 <= status_code < 300:
            metrics["successful_requests"] += 1
        else:
            metrics["failed_requests"] += 1

        logger.info(
            "Prediction request | status=%s | latency=%.2f ms",
            status_code,
            latency
        )


@app.get("/metrics")
def get_metrics():
    """Expose operational monitoring metrics."""

    total = metrics["total_requests"]

    return {
        "model_version": app.state.artifact["model_version"],
        "total_requests": total,
        "successful_requests": metrics["successful_requests"],
        "failed_requests": metrics["failed_requests"],
        "average_latency_ms": round(
            metrics["total_latency_ms"] / total, 2
        ) if total else 0.0
    }











