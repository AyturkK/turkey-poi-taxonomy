"""FastAPI application entry point."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel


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
