"""FastAPI application entry point."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from poi_classifier.api.calibration import (
    CalibrationInspectionResponse,
    CalibrationRunRequest,
    run_calibration_inspection,
)
from poi_classifier.api.experiment_lab import (
    LabCatalogResponse,
    LabRunRequest,
    LabRunResponse,
    get_lab_catalog,
    run_lab_experiment,
)
from poi_classifier.api.phrase_analyzer import (
    CorpusDiscoveryRequest,
    CorpusDiscoveryResponse,
    PhraseAnalyzeRequest,
    PhraseAnalyzeResponse,
    analyze_turkish_phrase,
    discover_corpus_patterns,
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


@app.get(
    "/api/lab/catalog",
    response_model=LabCatalogResponse,
    tags=["experiment-lab"],
)
def read_lab_catalog() -> LabCatalogResponse:
    """Return available AnythingPOI partitions, quick presets, and pipeline stages."""

    return get_lab_catalog()


@app.post(
    "/api/lab/run",
    response_model=LabRunResponse,
    tags=["experiment-lab"],
)
def run_experiment(payload: LabRunRequest) -> LabRunResponse:
    """Execute a reproducible step-by-step pipeline run up to stop_after_stage."""

    return run_lab_experiment(payload)


@app.post(
    "/api/analyzer/parse",
    response_model=PhraseAnalyzeResponse,
    tags=["phrase-analyzer"],
)
def parse_turkish_phrase(payload: PhraseAnalyzeRequest) -> PhraseAnalyzeResponse:
    """Run live 4-layer Turkish morpho-syntactic and compositional meaning analysis."""

    return analyze_turkish_phrase(payload)


@app.post(
    "/api/analyzer/discover",
    response_model=CorpusDiscoveryResponse,
    tags=["phrase-analyzer"],
)
def discover_turkish_patterns(
    payload: CorpusDiscoveryRequest,
) -> CorpusDiscoveryResponse:
    """Discover recurring venue concepts, activity modifiers, and brand candidates across POIs."""

    return discover_corpus_patterns(payload)
