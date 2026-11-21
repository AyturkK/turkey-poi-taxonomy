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
    CustomConceptPayload,
    CustomConceptsStateResponse,
    PhraseAnalyzeRequest,
    PhraseAnalyzeResponse,
    analyze_turkish_phrase,
    clear_custom_concepts,
    discover_corpus_patterns,
    list_custom_concepts,
    register_custom_concept,
    remove_custom_concept,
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


@app.get(
    "/api/analyzer/custom-concepts",
    response_model=CustomConceptsStateResponse,
    tags=["phrase-analyzer"],
)
def read_custom_concepts() -> CustomConceptsStateResponse:
    """Return currently active expert-approved concepts loaded in the live ontology."""

    return list_custom_concepts()


@app.post(
    "/api/analyzer/custom-concepts",
    response_model=CustomConceptsStateResponse,
    tags=["phrase-analyzer"],
)
def add_custom_concept(
    payload: CustomConceptPayload,
) -> CustomConceptsStateResponse:
    """Promote an expert-approved concept into the live ontology & classifier."""

    return register_custom_concept(payload)


@app.delete(
    "/api/analyzer/custom-concepts/{concept_id}",
    response_model=CustomConceptsStateResponse,
    tags=["phrase-analyzer"],
)
def delete_custom_concept(concept_id: str) -> CustomConceptsStateResponse:
    """Remove a single expert-approved custom concept from the live ontology."""

    return remove_custom_concept(concept_id)


@app.delete(
    "/api/analyzer/custom-concepts",
    response_model=CustomConceptsStateResponse,
    tags=["phrase-analyzer"],
)
def reset_custom_concepts() -> CustomConceptsStateResponse:
    """Clear all live expert-approved custom concepts and restore base ontology."""

    return clear_custom_concepts()
