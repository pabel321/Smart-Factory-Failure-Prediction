from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .inference import MaintenancePredictor, ModelNotReadyError


class MachineReading(BaseModel):
    machine_type: Literal["L", "M", "H"] = Field(alias="Type")
    air_temperature_k: float = Field(alias="Air temperature [K]", ge=250, le=400)
    process_temperature_k: float = Field(alias="Process temperature [K]", ge=250, le=450)
    rotational_speed_rpm: float = Field(alias="Rotational speed [rpm]", ge=0, le=10000)
    torque_nm: float = Field(alias="Torque [Nm]", ge=0, le=500)
    tool_wear_min: float = Field(alias="Tool wear [min]", ge=0, le=10000)

    model_config = {"populate_by_name": True}


class PredictionRequest(BaseModel):
    records: list[MachineReading] = Field(min_length=1, max_length=500)
    include_explanation: bool = False


predictor = MaintenancePredictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor.reload()
    yield


app = FastAPI(
    title="Smart Factory Failure Prediction API",
    version="1.0.0",
    description="Educational predictive-maintenance API. Predictions require trained local artifacts.",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": predictor.ready}


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        rows = [record.model_dump(by_alias=True) for record in request.records]
        frame = pd.DataFrame(rows)
        results = predictor.predict(frame, include_explanation=request.include_explanation)
        return {"count": len(results), "predictions": results}
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
