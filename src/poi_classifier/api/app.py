"""FastAPI application entry point."""

from typing import Literal

from fastapi import FastAPI, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from poi_classifier.api.calibration import (
    CalibrationInspectionResponse,
    CalibrationRunRequest,
    run_calibration_inspection,
)
from poi_classifier.api.component_workbench import (
    CYKSyntaxLabRequest,
    CYKSyntaxLabResponse,
    ContextRolesLabRequest,
    ContextRolesLabResponse,
    DiscoveryGatesLabRequest,
    DiscoveryGatesLabResponse,
    DiscoveryJobStatusDTO,
    EvidenceDescentLabRequest,
    EvidenceDescentLabResponse,
    MorphologyLabRequest,
    MorphologyLabResponse,
    cancel_discovery_gates_job,
    get_discovery_gates_job,
    inspect_context_roles_module,
    inspect_cyk_syntax_module,
    inspect_discovery_gates_module,
    inspect_evidence_descent_module,
    inspect_morphology_module,
    start_discovery_gates_job,
)
from poi_classifier.api.debug_inspector import (
    CYKDebugRequest,
    CYKDebugResponse,
    EvidenceDebugRequest,
    EvidenceDebugResponse,
    MorphologyDebugRequest,
    MorphologyDebugResponse,
    SemanticsBatchDebugRequest,
    SemanticsBatchDebugResponse,
    SemanticsCorpusSampleResponse,
    SemanticsDebugRequest,
    SemanticsDebugResponse,
    get_semantics_corpus_sample,
    inspect_cyk_debug,
    inspect_evidence_debug,
    inspect_morphology_debug,
    inspect_semantics_batch_debug,
    inspect_semantics_debug,
)
from poi_classifier.api.experiment_lab import (
    DeleteSavedTaxonomyResponse,
    LabCatalogResponse,
    LabRunRequest,
    LabRunResponse,
    RenameSavedTaxonomyRequest,
    SaveLabTaxonomyRequest,
    SavedTaxonomyItemDTO,
    SavedTaxonomyListResponse,
    delete_saved_lab_taxonomy,
    get_lab_catalog,
    list_saved_lab_taxonomies,
    rename_saved_lab_taxonomy,
    run_lab_experiment,
    save_lab_taxonomy,
)
from poi_classifier.api.map_explorer import (
    MapTaxonomyCatalogResponse,
    MapTaxonomyDetailResponse,
    OfflineMapStatusResponse,
    get_map_taxonomy_catalog,
    get_map_taxonomy_detail,
    get_offline_map_status,
    resolve_offline_font_path,
    resolve_offline_pmtiles_path,
    resolve_offline_sprite_path,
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
async def read_health() -> HealthResponse:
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


@app.get(
    "/api/lab/saved-taxonomies",
    response_model=SavedTaxonomyListResponse,
    tags=["experiment-lab"],
)
def read_saved_lab_taxonomies() -> SavedTaxonomyListResponse:
    """List user-saved taxonomies created from Pipeline Lab runs."""

    return list_saved_lab_taxonomies()


@app.post(
    "/api/lab/saved-taxonomies",
    response_model=SavedTaxonomyItemDTO,
    tags=["experiment-lab"],
)
def create_saved_lab_taxonomy(
    payload: SaveLabTaxonomyRequest,
) -> SavedTaxonomyItemDTO:
    """Save a completed Stage-3 Pipeline Lab taxonomy to disk for Map Explorer."""

    return save_lab_taxonomy(payload)


@app.patch(
    "/api/lab/saved-taxonomies/{save_id}",
    response_model=SavedTaxonomyItemDTO,
    tags=["experiment-lab"],
)
def update_saved_lab_taxonomy(
    save_id: str,
    payload: RenameSavedTaxonomyRequest,
) -> SavedTaxonomyItemDTO:
    """Rename an existing saved Pipeline Lab taxonomy."""

    return rename_saved_lab_taxonomy(save_id, payload)


@app.delete(
    "/api/lab/saved-taxonomies/{save_id}",
    response_model=DeleteSavedTaxonomyResponse,
    tags=["experiment-lab"],
)
def remove_saved_lab_taxonomy(save_id: str) -> DeleteSavedTaxonomyResponse:
    """Delete a saved Pipeline Lab taxonomy from disk."""

    return delete_saved_lab_taxonomy(save_id)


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


@app.post(
    "/api/components/morphology",
    response_model=MorphologyLabResponse,
    tags=["component-workbench"],
)
def run_morphology_workbench(payload: MorphologyLabRequest) -> MorphologyLabResponse:
    """Inspect Layers 0 -> 1 -> 2 -> 4 on a single Turkish word with live parameters."""

    return inspect_morphology_module(payload)


@app.post(
    "/api/components/cyk-syntax",
    response_model=CYKSyntaxLabResponse,
    tags=["component-workbench"],
)
def run_cyk_syntax_workbench(payload: CYKSyntaxLabRequest) -> CYKSyntaxLabResponse:
    """Inspect Layer 3A Turkish NP CFG/CYK parse trees and Stage-2 reranking."""

    return inspect_cyk_syntax_module(payload)


@app.post(
    "/api/components/context-roles",
    response_model=ContextRolesLabResponse,
    tags=["component-workbench"],
)
def run_context_roles_workbench(
    payload: ContextRolesLabRequest,
) -> ContextRolesLabResponse:
    """Inspect Layer-3 contextual WSD shifts and live Layer-3 ON vs OFF ablation."""

    return inspect_context_roles_module(payload)


@app.post(
    "/api/components/evidence-descent",
    response_model=EvidenceDescentLabResponse,
    tags=["component-workbench"],
)
def run_evidence_descent_workbench(
    payload: EvidenceDescentLabRequest,
) -> EvidenceDescentLabResponse:
    """Inspect multi-source Noisy-OR evidence fusion and step-by-step top-down descent."""

    return inspect_evidence_descent_module(payload)


@app.post(
    "/api/components/discovery-gates",
    response_model=DiscoveryGatesLabResponse,
    tags=["component-workbench"],
)
def run_discovery_gates_workbench(
    payload: DiscoveryGatesLabRequest,
) -> DiscoveryGatesLabResponse:
    """Inspect concept discovery, paradigm unification, and safety-gate rejections."""

    return inspect_discovery_gates_module(payload)


@app.post(
    "/api/components/discovery-gates/jobs",
    response_model=DiscoveryJobStatusDTO,
    tags=["component-workbench"],
)
async def create_discovery_gates_job(
    payload: DiscoveryGatesLabRequest,
) -> DiscoveryJobStatusDTO:
    """Start a cancellable background discovery job with live progress & ETA."""

    return start_discovery_gates_job(payload)


@app.get(
    "/api/components/discovery-gates/jobs/{job_id}",
    response_model=DiscoveryJobStatusDTO,
    tags=["component-workbench"],
)
async def read_discovery_gates_job(
    job_id: str,
    response: Response,
) -> DiscoveryJobStatusDTO:
    """Poll live progress, ETA, and final result of a discovery job."""

    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return get_discovery_gates_job(job_id)


@app.post(
    "/api/components/discovery-gates/jobs/{job_id}/cancel",
    response_model=DiscoveryJobStatusDTO,
    tags=["component-workbench"],
)
async def abort_discovery_gates_job(job_id: str) -> DiscoveryJobStatusDTO:
    """Cooperatively cancel an in-flight discovery job."""

    return cancel_discovery_gates_job(job_id)


@app.post(
    "/api/debug/morphology",
    response_model=MorphologyDebugResponse,
    tags=["developer-debug"],
)
def run_debug_morphology(payload: MorphologyDebugRequest) -> MorphologyDebugResponse:
    """Developer-grade step-by-step morphology trace (Tokenization -> L0 -> L1 DFS -> L2 -> L4)."""

    return inspect_morphology_debug(payload)


@app.post(
    "/api/debug/cyk",
    response_model=CYKDebugResponse,
    tags=["developer-debug"],
)
def run_debug_cyk(payload: CYKDebugRequest) -> CYKDebugResponse:
    """Developer-grade Stage 2 Layer-3A CFG/CYK chart, atomic units & derivations trace."""

    return inspect_cyk_debug(payload)


@app.post(
    "/api/debug/semantics",
    response_model=SemanticsDebugResponse,
    tags=["developer-debug"],
)
def run_debug_semantics(payload: SemanticsDebugRequest) -> SemanticsDebugResponse:
    """Developer-grade Stage 3 Layer-3B compositional semantics tree, N-best distribution & WSD trace."""

    return inspect_semantics_debug(payload)


@app.post(
    "/api/debug/semantics/batch",
    response_model=SemanticsBatchDebugResponse,
    tags=["developer-debug"],
)
def run_debug_semantics_batch(
    payload: SemanticsBatchDebugRequest,
) -> SemanticsBatchDebugResponse:
    """Multi-POI Stage 3 batch trace: unsupervised grammatical subtree mining & semantic specialization."""

    return inspect_semantics_batch_debug(payload)


@app.get(
    "/api/debug/semantics/corpus-sample",
    response_model=SemanticsCorpusSampleResponse,
    tags=["developer-debug"],
)
def read_debug_semantics_corpus_sample(
    limit: int = 15,
    seed: int = 42,
) -> SemanticsCorpusSampleResponse:
    """Return a reproducible sample of real Turkish POI names for Stage 3 batch pattern exploration."""

    return get_semantics_corpus_sample(limit=limit, seed=seed)


@app.post(
    "/api/debug/evidence",
    response_model=EvidenceDebugResponse,
    tags=["developer-debug"],
)
def run_debug_evidence(payload: EvidenceDebugRequest) -> EvidenceDebugResponse:
    """Developer-grade Stage 4 trace: Semantic World handoff, Cue-Grouped Noisy-OR & NMLNP descent."""

    return inspect_evidence_debug(payload)


@app.get(
    "/api/map/taxonomies",
    response_model=MapTaxonomyCatalogResponse,
    tags=["map-explorer"],
)
def read_map_taxonomies() -> MapTaxonomyCatalogResponse:
    """List saved taxonomies available for interactive geospatial map exploration."""

    return get_map_taxonomy_catalog()


@app.get(
    "/api/map/taxonomies/{taxonomy_id:path}",
    response_model=MapTaxonomyDetailResponse,
    tags=["map-explorer"],
)
def read_map_taxonomy_detail(taxonomy_id: str) -> MapTaxonomyDetailResponse:
    """Return full taxonomy tree and geolocated POI assignments for map visualization."""

    return get_map_taxonomy_detail(taxonomy_id)


@app.get(
    "/api/map/offline/status",
    response_model=OfflineMapStatusResponse,
    tags=["map-explorer"],
)
def read_offline_map_status() -> OfflineMapStatusResponse:
    """Check whether the local offline Turkey PMTiles archive and assets are ready."""

    return get_offline_map_status()


@app.api_route(
    "/api/map/offline/turkey.pmtiles",
    methods=["GET", "HEAD"],
    tags=["map-explorer"],
)
def read_offline_pmtiles() -> FileResponse:
    """Serve the local Turkey PMTiles vector archive with HTTP Range support."""

    path = resolve_offline_pmtiles_path()
    return FileResponse(
        path,
        media_type="application/octet-stream",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get(
    "/api/map/offline/fonts/{fontstack}/{range_file}",
    tags=["map-explorer"],
)
def read_offline_font(fontstack: str, range_file: str) -> Response:
    """Serve local PBF font glyphs for offline map labels."""

    path = resolve_offline_font_path(fontstack, range_file)
    if path is None:
        return Response(
            content=b"",
            media_type="application/x-protobuf",
            headers={"Cache-Control": "public, max-age=86400"},
        )
    return FileResponse(
        path,
        media_type="application/x-protobuf",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get(
    "/api/map/offline/sprites/{asset_path:path}",
    tags=["map-explorer"],
)
def read_offline_sprite(asset_path: str) -> FileResponse:
    """Serve local Protomaps v4 map sprites."""

    path = resolve_offline_sprite_path(asset_path)
    media_type = "application/json" if path.suffix == ".json" else "image/png"
    return FileResponse(
        path,
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=86400"},
    )
