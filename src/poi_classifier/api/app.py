"""FastAPI application entry point."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from poi_classifier.api.calibration import (
    CalibrationInspectionResponse,
    CalibrationRunRequest,
    run_calibration_inspection,
)


class HealthResponse(BaseModel):
    """Response returned by the health endpoint."""

    status: Literal["ok"]


app = FastAPI(
    title="POI Taxonomy API",
    version="0.1.0",
    description="Türkiye POI taksonomisi araştırma uygulaması API'si.",
)


@app.get("/api/health", response_model=HealthResponse, tags=["system"])
def read_health() -> HealthResponse:
    """Report whether the API process is responding."""

    return HealthResponse(status="ok")


@app.get(
    "/api/calibration/overview",
    response_model=CalibrationInspectionResponse,
    tags=["calibration"],
)
def read_calibration_overview() -> CalibrationInspectionResponse:
    """Return initial expert ontology, automatic discoveries, and default calibration."""

    return run_calibration_inspection()


@app.post(
    "/api/calibration/run",
    response_model=CalibrationInspectionResponse,
    tags=["calibration"],
)
def run_calibration(
    payload: CalibrationRunRequest,
) -> CalibrationInspectionResponse:
    """Re-run hybrid induction and discovery inspection with updated calibration."""

    return run_calibration_inspection(payload)
