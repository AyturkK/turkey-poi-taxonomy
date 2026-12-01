"""Interactive step-by-step pipeline experimentation & reproducibility API service."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from threading import Lock
from time import perf_counter
from typing import Literal
from zipfile import ZipFile

from fastapi import HTTPException
from pydantic import BaseModel, Field

from poi_classifier.ablation import (
    NON_LEAKAGE_EXTERNAL_FIELDS,
    build_ablation_datasets,
)
from poi_classifier.benchmark import DEFAULT_ARCHIVE, DEFAULT_EXCLUDED_TOKENS
from poi_classifier.candidate_extraction import (
    MorphologicalPhraseCandidateExtractor,
    NameNgramCandidateExtractor,
)
from poi_classifier.data.anythingpoi_turkey import AnythingPOITurkeyAdapter
from poi_classifier.data.mock_poi_adapter import MockPOIAdapter
from poi_classifier.domain.cue_graph import (
    CuePatternMiner,
    EmpiricalBayesCueCalibrator,
)
from poi_classifier.domain.turkish_nlp import NOISE_TOKENS
from poi_classifier.evaluation import (
    evaluate_intrinsic_taxonomy_quality,
    summarize_taxonomy_structure,
)
from poi_classifier.hierarchy import (
    HybridRelationProposer,
    KnowledgeGuidedHybridInducer,
    LayeredCompositionalPipeline,
    LexicalHeadSubsumptionProposer,
    RelationGraphTaxonomyInducer,
    SupportSubsumptionProposer,
)
from poi_classifier.models import AttributeObservation, POI, TermCandidate
from poi_classifier.paths import DATA_DIR
from poi_classifier.taxonomy import Taxonomy
from poi_classifier.taxonomy_io import save_taxonomy

DEFAULT_LAB_SAVED_DIR = DATA_DIR / "interim" / "lab-saved"
_TAXONOMY_CACHE_LOCK = Lock()
_LAB_TAXONOMY_CACHE: dict[tuple[str, str], Taxonomy] = {}
_MAX_TAXONOMY_CACHE_ENTRIES = 16

PipelineId = Literal[
    "turkiye-hybrid-engine",
    "layered-compositional-semantics",
    "3-morph-lexical-hybrid",
    "2-morph-subsumption",
    "1-ngram-subsumption",
]
DatasetSource = Literal["anythingpoi", "curated_sample"]

_EXCLUDED_TOKENS = frozenset((*DEFAULT_EXCLUDED_TOKENS, *NOISE_TOKENS))
_SAMPLE_CACHE: dict[tuple[str, tuple[str, ...], int, int], dict[str, list[POI]]] = {}
_MAX_CACHE_ENTRIES = 16

_STOPPING_EXPLANATIONS: dict[str, str] = {
    "reached_most_specific_concept": (
        "Sistem en özgül alt kategoriye kadar yeterli kanıtla ilerledi."
    ),
    "stopped_at_supported_ancestor": (
        "Daha derin alt dallar için kanıt güven eşiğinin altında kaldığı için "
        "güvenli biçimde üst kategoride duruldu (Non-Mandatory Leaf-Node Prediction)."
    ),
    "semantic_fallback_match": (
        "Deterministik kanıt bulunamadı; çift-geçitli anlamsal benzerlik eşleşmesi kullanıldı."
    ),
    "unassigned": (
        "Mevcut ad ve gözlemler hiçbir kategori için minimum güven eşiğini geçmedi; "
        "yanlış atama yapmamak için sistem bilinçli olarak çekindi (abstain)."
    ),
}


# ---------------------------------------------------------------------------
# DTOs
# ---------------------------------------------------------------------------


class StageInfoDTO(BaseModel):
    """Human-readable metadata for one stage of a pipeline."""

    stage: int
    key: str
    title: str
    description: str


class PipelineCatalogItemDTO(BaseModel):
    """Describes one runnable taxonomy pipeline and its inspectable stages."""

    id: PipelineId
    name: str
    paradigm: Literal["staged", "hybrid"]
    summary: str
    stages: list[StageInfoDTO]


class DatasetPresetDTO(BaseModel):
    """Quick reproducible dataset preset for one-click experimentation."""

    id: str
    label: str
    description: str
    partitions: list[str]
    per_partition: int
    seed: int
    use_external_observations: bool


class LabCatalogResponse(BaseModel):
    """Available datasets, partitions, presets, and runnable pipelines."""

    archive_available: bool
    archive_name: str
    partitions: list[str]
    external_fields: list[str]
    presets: list[DatasetPresetDTO]
    pipelines: list[PipelineCatalogItemDTO]


class CustomLabPOIDTO(BaseModel):
    """Optional user-authored POI injected into a lab experiment."""

    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=200)
    menu: str = ""
    reviews: str = ""
    website: str = ""
    brand: str = ""
    operator: str = ""
    wikipedia: str = ""


class LabRunRequest(BaseModel):
    """Full reproducible configuration for a step-by-step pipeline run."""

    source: DatasetSource = "anythingpoi"
    partitions: list[str] = Field(default_factory=list)
    per_partition: int = Field(default=10, ge=2, le=100)
    seed: int = Field(default=9999, ge=0, le=999_999)
    use_external_observations: bool = False
    custom_pois: list[CustomLabPOIDTO] = Field(default_factory=list)

    pipeline_id: PipelineId = "3-morph-lexical-hybrid"
    stop_after_stage: int = Field(default=3, ge=1, le=3)
    min_support: int = Field(default=3, ge=2, le=25)
    min_subsumption: float = Field(default=0.60, gt=0.0, le=1.0)
    calibrate_cues: bool = True
    secondary_branch_ratio: float = Field(default=0.72, gt=0.0, le=1.0)


class StageExecutionDTO(BaseModel):
    """Execution status, timing, and explanation of one pipeline stage."""

    stage: int
    key: str
    title: str
    status: Literal["completed", "skipped_by_user"]
    elapsed_ms: float
    headline: str
    explanation: str


class DatasetSummaryDTO(BaseModel):
    """Summary of the exact leak-free input subset fed into the pipeline."""

    source: str
    total_pois: int
    custom_poi_count: int
    selected_partitions: list[str]
    per_partition: int
    seed: int
    use_external_observations: bool
    enriched_poi_count: int
    field_fill_counts: dict[str, int]
    sample_poi_names: list[str]
    leakage_guard_note: str


class CandidateItemDTO(BaseModel):
    """One extracted term candidate inspected at Stage 1 of staged pipelines."""

    id: str
    label: str
    support: int
    evidence_fields: list[str]
    sample_pois: list[str]
    explanation: str


class SignalTraceItemDTO(BaseModel):
    """One traceable evidence signal extracted at Stage 1 of the hybrid engine."""

    field: str
    source: str | None
    matched_text: str
    concept_id: str
    weight: float
    reason: str


class MorphoTokenDTO(BaseModel):
    """Per-token Turkish morpho-syntactic trace from the 4-layer NLP analyzer."""

    raw_token: str
    decomposition: str
    phrase_role: str
    multiplier: float
    is_typo_corrected: bool = False
    explanation: str = ""


class POISignalInspectionDTO(BaseModel):
    """Stage 1 raw evidence extracted for a single POI in the hybrid engine."""

    poi_id: str
    poi_name: str
    external_observations: list[str]
    signals: list[SignalTraceItemDTO]
    morphosyntax_tokens: list[MorphoTokenDTO] = Field(default_factory=list)


class RelationProposalDTO(BaseModel):
    """One parent -> child relation proposed at Stage 2 of staged pipelines."""

    parent_id: str
    parent_label: str
    child_id: str
    child_label: str
    relation_type: str
    score: float
    parent_support: int
    child_support: int
    overlap_count: int
    explanation: str


class CalibratedCueItemDTO(BaseModel):
    """One Empirical Bayes cue calibration entry at Stage 2 of the hybrid engine."""

    cue_id: str
    label: str
    support: int
    top_posteriors: list[dict[str, object]]


class DiscoveredCuePatternDTO(BaseModel):
    """One automatically mined Turkish pattern candidate at Stage 2."""

    pattern_id: str
    label: str
    pattern_type: str
    support: int
    suggested_concepts: list[dict[str, object]]
    example_pois: list[str]


class TaxonomyTreeNodeDTO(BaseModel):
    """Recursive taxonomy tree node for interactive Stage 3 inspection."""

    id: str
    label: str
    direct_count: int
    subtree_count: int
    sample_pois: list[str]
    children: list["TaxonomyTreeNodeDTO"] = Field(default_factory=list)


class QualityMetricsDTO(BaseModel):
    """Structure + reference-free information-theoretic taxonomy quality metrics."""

    covered_pois: int
    total_pois: int
    coverage_rate: float
    node_count: int
    root_count: int
    leaf_count: int
    edge_count: int
    max_depth: int
    mean_branching_factor: float
    intra_branch_coherence: float
    sibling_divergence: float
    structural_balance: float
    overall_quality_score: float


class POIBranchDecisionDTO(BaseModel):
    """One assigned category branch with its own confidence and evidence trace."""

    category_id: str
    category_path: list[str]
    confidence: float | None = None
    stopping_reason: str = ""
    decision_explanation: str = ""
    is_primary: bool = False
    evidence: list[SignalTraceItemDTO] = Field(default_factory=list)


class POIDecisionInspectionDTO(BaseModel):
    """Full explainable assignment trace for one POI at Stage 3."""

    poi_id: str
    poi_name: str
    status: Literal["assigned", "unassigned"]
    category_id: str | None
    category_path: list[str]
    all_paths: list[list[str]]
    confidence: float | None
    stopping_reason: str
    decision_explanation: str
    external_observations: list[str]
    evidence: list[SignalTraceItemDTO]
    branch_decisions: list[POIBranchDecisionDTO] = Field(default_factory=list)
    morphosyntax_tokens: list[MorphoTokenDTO] = Field(default_factory=list)


class LabRunResponse(BaseModel):
    """Complete reproducible output of a step-by-step pipeline run."""

    run_hash: str
    pipeline: PipelineCatalogItemDTO
    stop_after_stage: int
    total_elapsed_ms: float
    config: dict[str, object]
    dataset_summary: DatasetSummaryDTO
    stages: list[StageExecutionDTO]

    # Stage 1 outputs
    stage1_candidates: list[CandidateItemDTO] = Field(default_factory=list)
    stage1_evidence: list[POISignalInspectionDTO] = Field(default_factory=list)
    stage1_total_candidates: int = 0
    stage1_pois_with_signals: int = 0

    # Stage 2 outputs
    stage2_relations: list[RelationProposalDTO] = Field(default_factory=list)
    stage2_calibrated_cues: list[CalibratedCueItemDTO] = Field(default_factory=list)
    stage2_discovered_patterns: list[DiscoveredCuePatternDTO] = Field(default_factory=list)
    stage2_total_relations: int = 0

    # Stage 3 outputs
    stage3_metrics: QualityMetricsDTO | None = None
    stage3_tree: list[TaxonomyTreeNodeDTO] = Field(default_factory=list)
    stage3_decisions: list[POIDecisionInspectionDTO] = Field(default_factory=list)


class SaveLabTaxonomyRequest(BaseModel):
    """Persist a completed Stage-3 lab experiment taxonomy for Map Explorer."""

    title: str = Field(min_length=1, max_length=120)
    run_hash: str | None = None
    request: LabRunRequest


class RenameSavedTaxonomyRequest(BaseModel):
    """Rename a previously saved lab taxonomy."""

    title: str = Field(min_length=1, max_length=120)


class SavedTaxonomyItemDTO(BaseModel):
    """Metadata for one user-saved lab taxonomy available in Map Explorer."""

    save_id: str
    taxonomy_id: str
    title: str
    pipeline_id: str
    pipeline_name: str
    saved_at: str
    run_hash: str
    node_count: int
    edge_count: int
    assignment_count: int
    unique_poi_count: int
    source: str
    seed: int | None = None
    per_partition: int | None = None
    total_pois: int | None = None
    partitions: list[str] = Field(default_factory=list)
    use_external_observations: bool = False


class SavedTaxonomyListResponse(BaseModel):
    """List of saved lab taxonomies."""

    items: list[SavedTaxonomyItemDTO] = Field(default_factory=list)


class DeleteSavedTaxonomyResponse(BaseModel):
    """Confirmation payload after deleting a saved lab taxonomy."""

    deleted_save_id: str
    items: list[SavedTaxonomyItemDTO] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Catalog & Sampling
# ---------------------------------------------------------------------------


PIPELINE_CATALOG: tuple[PipelineCatalogItemDTO, ...] = (
    PipelineCatalogItemDTO(
        id="turkiye-hybrid-engine",
        name="Türkiye Hibrit Kanıt Motoru",
        paradigm="hybrid",
        summary=(
            "Türkiye omurga ontolojisi, Türkçe morfoloji/deyim çözümlemesi, "
            "çoklu-kaynak gözlem füzyonu ve Empirical Bayes kalibrasyonunu "
            "güven-geçitli ağaç yürüyüşüyle birleştirir."
        ),
        stages=[
            StageInfoDTO(
                stage=1,
                key="evidence_extraction",
                title="Adım 1 · Kanıt & Sinyal Çıkarımı",
                description=(
                    "Her POI'nin adından (morfoloji, -ci/-cı ekleri, deyimler, adres koruması) "
                    "ve açıksa sızıntısız dış gözlemlerden izlenebilir sinyaller çıkarır."
                ),
            ),
            StageInfoDTO(
                stage=2,
                key="cue_calibration",
                title="Adım 2 · Empirical Bayes Kalibrasyonu & Kalıp Keşfi",
                description=(
                    "Bağımsız çapalardan deyim öncüllerini P_hat(c | cue) olarak veriye göre "
                    "günceller ve korpusta sık geçen yeni <X> ... kalıplarını keşfeder."
                ),
            ),
            StageInfoDTO(
                stage=3,
                key="hierarchy_induction",
                title="Adım 3 · Güven-Geçitli Taksonomi & Karar İzleri",
                description=(
                    "Noisy-OR kanıt birleştirme ile üstten-alta güven geçidi uygular, "
                    "budanmış kategori ağacını kurar ve her POI'nin karar gerekçesini üretir."
                ),
            ),
        ],
    ),
    PipelineCatalogItemDTO(
        id="layered-compositional-semantics",
        name="Saf Katmanlı Bileşimsel Anlambilim (L0-2 → CYK → 3B)",
        paradigm="hybrid",
        summary=(
            "Sorumluluk sınırlarına sıkı biçimde sadık yeni deneysel hat: "
            "Katman 0–2 çoklu morfoloji kafesi → Katman 3A saf Türkçe CYK sözdizimi → "
            "Katman 3B ortak morfolojik × sözdizimsel olasılıksal anlambilim ve iki aşamalı örüntü çıkarımı."
        ),
        stages=[
            StageInfoDTO(
                stage=1,
                key="layered_morph_cyk_3b",
                title="Adım 1 · Çoklu Morfoloji + CYK + Katman-3B Dağılımı",
                description=(
                    "Hiçbir geçerli morfolojik veya sözdizimsel dalı erken silmeden tüm "
                    "(CYK ağacı × kök-ek okuması) kombinasyonlarını olasılık ağırlığıyla çıkarır."
                ),
            ),
            StageInfoDTO(
                stage=2,
                key="two_stage_pattern_induction",
                title="Adım 2 · İki Aşamalı Dilbilgisel → Anlamsal Örüntü Keşfi",
                description=(
                    "Tüm alt-ağaçlardan saf dilbilgisel örüntüleri çıkarır, anlamsal katmanda "
                    "sektörlere ayrıştırır ve işaretli kalıplardan yeni kavram adayları önerir."
                ),
            ),
            StageInfoDTO(
                stage=3,
                key="compositional_taxonomy",
                title="Adım 3 · Bileşimsel Olasılıksal Taksonomi & Karar İzleri",
                description=(
                    "Tüm rakip dallardan biriken kavram olasılıklarıyla üstten-alta güvenli iniş "
                    "uygular, yalnız-konum ifadelerinde çekinir ve açıklanabilir karar ağacı kurar."
                ),
            ),
        ],
    ),
    PipelineCatalogItemDTO(
        id="3-morph-lexical-hybrid",
        name="Morfoloji + Sağ-Başlı Dilsel Hibrit (Staged)",
        paradigm="staged",
        summary=(
            "Türkçe çekim eklerini normalize ederek aday öbekler çıkarır; "
            "ardından hem kapsama (subsumption) hem Türkçe sağ-başlı tamlama "
            "kuralıyla ebeveyn-çocuk ilişkileri önerir."
        ),
        stages=[
            StageInfoDTO(
                stage=1,
                key="candidate_extraction",
                title="Adım 1 · Morfolojik Aday Çıkarımı",
                description=(
                    "POI adlarındaki Türkçe iyelik/ek varyantlarını (örn. Camii/Camisi) "
                    "birleştirerek en az min_support POI'de geçen aday terimleri bulur."
                ),
            ),
            StageInfoDTO(
                stage=2,
                key="relation_proposal",
                title="Adım 2 · Hibrit İlişki Önerisi (Kapsama + Sağ-Baş)",
                description=(
                    "Adaylar arasında kapsama oranı (P(ebeveyn | çocuk)) ve Türkçe sağ-başlı "
                    "tamlama kuralıyla (örn. Anadolu Lisesi -> Lisesi) yönlü kenarlar önerir."
                ),
            ),
            StageInfoDTO(
                stage=3,
                key="hierarchy_induction",
                title="Adım 3 · Çizgeden Hiyerarşi & POI Ataması",
                description=(
                    "Önerilen kenarlardaki çevrimleri ve geçişli kısayolları temizleyerek "
                    "ağacı kurar, her POI'yi en özgül düğüme atar ve kalite skorlarını ölçer."
                ),
            ),
        ],
    ),
    PipelineCatalogItemDTO(
        id="2-morph-subsumption",
        name="Morfolojik Öbek + Kapsama (Staged)",
        paradigm="staged",
        summary=(
            "Türkçe morfolojik normalizasyon ile aday öbekleri çıkarır ve yalnızca "
            "istatistiksel birlikte-geçme kapsamasına (subsumption) dayanarak hiyerarşi önerir."
        ),
        stages=[
            StageInfoDTO(
                stage=1,
                key="candidate_extraction",
                title="Adım 1 · Morfolojik Aday Çıkarımı",
                description=(
                    "Türkçe ekleri kök düzeyinde gruplayıp tekrar eden mekan türü adaylarını çıkarır."
                ),
            ),
            StageInfoDTO(
                stage=2,
                key="relation_proposal",
                title="Adım 2 · İstatistiksel Kapsama (Subsumption) Önerisi",
                description=(
                    "Çocuk adayın geçtiği POI'lerin en az min_subsumption oranında ebeveyn "
                    "adayın da geçip geçmediğine bakarak ilişkileri skorlar."
                ),
            ),
            StageInfoDTO(
                stage=3,
                key="hierarchy_induction",
                title="Adım 3 · Çizgeden Hiyerarşi & POI Ataması",
                description=(
                    "Önerilen ilişkileri sadeleştirerek hiyerarşiyi kurar ve içsel kalite metriklerini hesaplar."
                ),
            ),
        ],
    ),
    PipelineCatalogItemDTO(
        id="1-ngram-subsumption",
        name="Ham N-Gram + Kapsama (Staged Baseline)",
        paradigm="staged",
        summary=(
            "Morfolojik normalizasyon olmadan ham 1-3 kelimelik n-gram adayları çıkarır. "
            "Türkçe morfoloji ve hibrit motorun getirdiği farkı görmek için temel (baseline) referanstır."
        ),
        stages=[
            StageInfoDTO(
                stage=1,
                key="candidate_extraction",
                title="Adım 1 · Ham N-Gram Aday Çıkarımı",
                description=(
                    "Durak sözcükleri atıp ham 1-3 kelimelik yüzeysel ifadeleri destek sayısına göre toplar."
                ),
            ),
            StageInfoDTO(
                stage=2,
                key="relation_proposal",
                title="Adım 2 · İstatistiksel Kapsama (Subsumption) Önerisi",
                description=(
                    "Ham n-gram kümelerinin örtüşme oranından ebeveyn-çocuk aday ilişkileri üretir."
                ),
            ),
            StageInfoDTO(
                stage=3,
                key="hierarchy_induction",
                title="Adım 3 · Çizgeden Hiyerarşi & POI Ataması",
                description=(
                    "İlişki çizgesini ağaçlaştırıp POI atamalarını ve yapısal kaliteyi ölçer."
                ),
            ),
        ],
    ),
)

_PIPELINE_BY_ID: dict[PipelineId, PipelineCatalogItemDTO] = {
    item.id: item for item in PIPELINE_CATALOG
}


def list_archive_partitions(archive: Path = DEFAULT_ARCHIVE) -> list[str]:
    """Return sorted Parquet partition stems inside the AnythingPOI archive."""

    if not archive.exists():
        return []
    with ZipFile(archive) as zf:
        stems = [
            PurePosixPath(info.filename).stem
            for info in zf.infolist()
            if PurePosixPath(info.filename).parent == PurePosixPath("data")
            and PurePosixPath(info.filename).suffix.casefold() == ".parquet"
        ]
    return sorted(stems)


def get_lab_catalog(archive: Path = DEFAULT_ARCHIVE) -> LabCatalogResponse:
    """Return available partitions, quick presets, and pipeline definitions."""

    partitions = list_archive_partitions(archive)
    presets = [
        DatasetPresetDTO(
            id="quick-focus",
            label="Hızlı Odak (3 Bölüm · 60 POI)",
            description="Yeme-İçme, Sağlık ve Kültür bölümlerinden hızlı adım-adım keşif.",
            partitions=[
                p
                for p in ("Food_and_Beverage", "Healthcare", "Culture_and_History")
                if p in partitions
            ],
            per_partition=20,
            seed=9999,
            use_external_observations=False,
        ),
        DatasetPresetDTO(
            id="balanced-180",
            label="Dengeli Türkiye (18 Bölüm · 180 POI)",
            description="Tüm 18 bölümden eşit 10'ar kayıtla hızlı genelleme deneyi.",
            partitions=[],
            per_partition=10,
            seed=9999,
            use_external_observations=False,
        ),
        DatasetPresetDTO(
            id="multisource-360",
            label="Çoklu-Kaynak Füzyon (18 Bölüm · 360 POI)",
            description="Ad + sızıntısız dış gözlemlerle (website, brand, operator, wikipedia) füzyon testi.",
            partitions=[],
            per_partition=20,
            seed=2026,
            use_external_observations=True,
        ),
    ]
    return LabCatalogResponse(
        archive_available=bool(partitions),
        archive_name=archive.name,
        partitions=partitions,
        external_fields=list(NON_LEAKAGE_EXTERNAL_FIELDS),
        presets=presets,
        pipelines=list(PIPELINE_CATALOG),
    )


def _load_subset_pois(
    request: LabRunRequest,
    *,
    archive: Path = DEFAULT_ARCHIVE,
) -> tuple[list[POI], DatasetSummaryDTO]:
    custom_pois: list[POI] = []
    for item in request.custom_pois:
        obs: list[AttributeObservation] = []
        for key in ("menu", "reviews", "website", "brand", "operator", "wikipedia"):
            val = getattr(item, key).strip()
            if val:
                obs.append(
                    AttributeObservation(
                        key=key,
                        raw_value=val,
                        source=f"custom.{key}",
                    )
                )
        custom_pois.append(
            POI(
                id=item.id.strip(),
                name=item.name.strip(),
                attribute_observations=tuple(obs),
            )
        )

    available_partitions = list_archive_partitions(archive)
    if request.source == "anythingpoi" and available_partitions:
        selected = (
            [p for p in request.partitions if p in available_partitions]
            if request.partitions
            else available_partitions
        )
        if not selected:
            selected = available_partitions
        cache_key = (
            str(archive.resolve()),
            tuple(sorted(selected)),
            request.per_partition,
            request.seed,
        )
        sampled = _SAMPLE_CACHE.get(cache_key)
        if sampled is None:
            adapter = AnythingPOITurkeyAdapter(archive)
            sampled = adapter.sample_per_partition(
                request.per_partition,
                seed=request.seed,
                partitions=selected,
                columns=NON_LEAKAGE_EXTERNAL_FIELDS,
            )
            if len(_SAMPLE_CACHE) >= _MAX_CACHE_ENTRIES:
                _SAMPLE_CACHE.pop(next(iter(_SAMPLE_CACHE)))
            _SAMPLE_CACHE[cache_key] = sampled

        name_only_pois, multi_pois, enriched_ids, fill_counts = (
            build_ablation_datasets(sampled)
        )
        base_pois = multi_pois if request.use_external_observations else name_only_pois
        all_pois = [*base_pois, *custom_pois]
        enriched_count = (
            len(enriched_ids)
            + sum(1 for p in custom_pois if p.attribute_observations)
            if request.use_external_observations
            else sum(1 for p in custom_pois if p.attribute_observations)
        )
        effective_fill = fill_counts if request.use_external_observations else {}
        summary = DatasetSummaryDTO(
            source="anythingpoi",
            total_pois=len(all_pois),
            custom_poi_count=len(custom_pois),
            selected_partitions=selected,
            per_partition=request.per_partition,
            seed=request.seed,
            use_external_observations=request.use_external_observations,
            enriched_poi_count=enriched_count,
            field_fill_counts=effective_fill,
            sample_poi_names=[p.name for p in all_pois[:10] if p.name],
            leakage_guard_note=(
                "Sızıntısızlık garantili: tier1, tier2, osm_category ve overture_category "
                "sütunları pipeline girdisinden tamamen çıkarıldı."
            ),
        )
        return all_pois, summary

    # Fallback curated mock sample (for CI/test environments without ZIP archive)
    base_mock = list(MockPOIAdapter().load())
    if not request.use_external_observations:
        base_mock = [POI(id=p.id, name=p.name) for p in base_mock]
    all_pois = [*base_mock, *custom_pois]
    summary = DatasetSummaryDTO(
        source="curated_sample",
        total_pois=len(all_pois),
        custom_poi_count=len(custom_pois),
        selected_partitions=["curated_sample"],
        per_partition=len(base_mock),
        seed=request.seed,
        use_external_observations=request.use_external_observations,
        enriched_poi_count=sum(1 for p in all_pois if p.attribute_observations),
        field_fill_counts={},
        sample_poi_names=[p.name for p in all_pois[:10] if p.name],
        leakage_guard_note=(
            "Küratörlü örnek veri seti kullanıldı; harici kategori etiketleri verilmedi."
        ),
    )
    return all_pois, summary


# ---------------------------------------------------------------------------
# Tree & Metric Serialization Helpers
# ---------------------------------------------------------------------------


def _serialize_tree(
    taxonomy: Taxonomy,
    poi_name_by_id: dict[str, str],
) -> list[TaxonomyTreeNodeDTO]:
    nodes_by_id = {n.id: n for n in taxonomy.nodes}
    children_by_parent: dict[str, list[str]] = defaultdict(list)
    parent_by_child: dict[str, str] = {}
    for edge in taxonomy.edges:
        children_by_parent[edge.parent_id].append(edge.child_id)
        parent_by_child[edge.child_id] = edge.parent_id

    direct_pois: dict[str, set[str]] = defaultdict(set)
    for assign in taxonomy.assignments:
        direct_pois[assign.category_id].add(assign.poi_id)

    subtree_pois: dict[str, set[str]] = {}

    def _collect_subtree(nid: str) -> set[str]:
        if nid in subtree_pois:
            return subtree_pois[nid]
        acc = set(direct_pois.get(nid, set()))
        for cid in children_by_parent.get(nid, ()):
            acc |= _collect_subtree(cid)
        subtree_pois[nid] = acc
        return acc

    for nid in nodes_by_id:
        _collect_subtree(nid)

    def _build_node(nid: str) -> TaxonomyTreeNodeDTO:
        node = nodes_by_id[nid]
        direct_ids = sorted(direct_pois.get(nid, set()))
        sub_ids = sorted(subtree_pois.get(nid, set()))
        sample_ids = direct_ids if direct_ids else sub_ids
        samples = [
            poi_name_by_id[pid]
            for pid in sample_ids[:6]
            if pid in poi_name_by_id
        ]
        child_dtos = sorted(
            (_build_node(cid) for cid in children_by_parent.get(nid, ())),
            key=lambda c: (-c.subtree_count, c.label.casefold()),
        )
        return TaxonomyTreeNodeDTO(
            id=node.id,
            label=node.label,
            direct_count=len(direct_ids),
            subtree_count=len(sub_ids),
            sample_pois=samples,
            children=child_dtos,
        )

    roots = [nid for nid in nodes_by_id if nid not in parent_by_child]
    return sorted(
        (_build_node(rid) for rid in roots),
        key=lambda r: (-r.subtree_count, r.label.casefold()),
    )


def _compute_quality_metrics(
    taxonomy: Taxonomy,
    pois: Sequence[POI],
) -> QualityMetricsDTO:
    struct = summarize_taxonomy_structure(taxonomy, poi_ids=[p.id for p in pois])
    qual = evaluate_intrinsic_taxonomy_quality(taxonomy, pois)
    return QualityMetricsDTO(
        covered_pois=struct.covered_poi_count,
        total_pois=len(pois),
        coverage_rate=round(struct.poi_coverage, 4),
        node_count=struct.node_count,
        root_count=struct.root_count,
        leaf_count=struct.leaf_count,
        edge_count=struct.edge_count,
        max_depth=struct.max_depth,
        mean_branching_factor=round(struct.mean_branching_factor, 2),
        intra_branch_coherence=round(qual.intra_branch_coherence, 3),
        sibling_divergence=round(qual.sibling_divergence, 3),
        structural_balance=round(qual.structural_balance, 3),
        overall_quality_score=round(qual.overall_quality_score, 3),
    )


def _build_paths_by_node(taxonomy: Taxonomy) -> dict[str, list[str]]:
    labels = {n.id: n.label for n in taxonomy.nodes}
    parent_by_child = {e.child_id: e.parent_id for e in taxonomy.edges}
    paths: dict[str, list[str]] = {}
    for nid in labels:
        chain: list[str] = []
        cur: str | None = nid
        seen: set[str] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            chain.append(labels[cur])
            cur = parent_by_child.get(cur)
        chain.reverse()
        paths[nid] = chain
    return paths


# ---------------------------------------------------------------------------
# Staged & Hybrid Execution
# ---------------------------------------------------------------------------


def _run_staged_pipeline(
    request: LabRunRequest,
    pois: Sequence[POI],
    pipeline_meta: PipelineCatalogItemDTO,
) -> tuple[
    list[StageExecutionDTO],
    list[CandidateItemDTO],
    int,
    list[RelationProposalDTO],
    int,
    QualityMetricsDTO | None,
    list[TaxonomyTreeNodeDTO],
    list[POIDecisionInspectionDTO],
]:
    poi_name_by_id = {p.id: (p.name or "(isimsiz)") for p in pois}

    # --- Stage 1: Candidate Extraction ---
    t1 = perf_counter()
    if request.pipeline_id == "1-ngram-subsumption":
        extractor = NameNgramCandidateExtractor(
            max_ngram_size=3,
            min_support=request.min_support,
            excluded_tokens=tuple(sorted(_EXCLUDED_TOKENS)),
        )
        extract_reason = "Ham 1-3 kelimelik n-gram sıklığı"
    else:
        extractor = MorphologicalPhraseCandidateExtractor(
            max_ngram_size=3,
            min_support=request.min_support,
            excluded_tokens=tuple(sorted(_EXCLUDED_TOKENS)),
        )
        extract_reason = "Türkçe morfolojik kök/ek normalizasyonu ve alt-öbek sadeleştirmesi"

    candidates: list[TermCandidate] = list(extractor.extract(pois))
    candidates_sorted = sorted(
        candidates,
        key=lambda c: (-len(c.poi_ids), c.label.casefold()),
    )
    t1_ms = round((perf_counter() - t1) * 1000.0, 1)

    candidate_dtos = [
        CandidateItemDTO(
            id=c.id,
            label=c.label,
            support=len(c.poi_ids),
            evidence_fields=list(c.evidence_fields),
            sample_pois=[
                poi_name_by_id[pid]
                for pid in c.poi_ids[:5]
                if pid in poi_name_by_id
            ],
            explanation=(
                f"{len(c.poi_ids)} farklı POI adında geçti (eşik ≥ {request.min_support}; "
                f"{extract_reason})."
            ),
        )
        for c in candidates_sorted[:120]
    ]

    stages: list[StageExecutionDTO] = [
        StageExecutionDTO(
            stage=1,
            key=pipeline_meta.stages[0].key,
            title=pipeline_meta.stages[0].title,
            status="completed",
            elapsed_ms=t1_ms,
            headline=f"{len(candidates)} aday kavram çıkarıldı (min_support={request.min_support})",
            explanation=pipeline_meta.stages[0].description,
        )
    ]

    if request.stop_after_stage < 2:
        for meta_stage in pipeline_meta.stages[1:]:
            stages.append(
                StageExecutionDTO(
                    stage=meta_stage.stage,
                    key=meta_stage.key,
                    title=meta_stage.title,
                    status="skipped_by_user",
                    elapsed_ms=0.0,
                    headline="Kullanıcı Adım 1 sonunda durdurdu",
                    explanation="Bu adımı görmek için yukarıdan Adım 2 veya Adım 3'ü seçip yeniden çalıştırın.",
                )
            )
        return stages, candidate_dtos, len(candidates), [], 0, None, [], [], None

    # --- Stage 2: Relation Proposal ---
    t2 = perf_counter()
    if request.pipeline_id == "3-morph-lexical-hybrid":
        proposer = HybridRelationProposer(
            (
                SupportSubsumptionProposer(
                    min_support=request.min_support,
                    min_parent_given_child=request.min_subsumption,
                ),
                LexicalHeadSubsumptionProposer(min_support=request.min_support),
            )
        )
    else:
        proposer = SupportSubsumptionProposer(
            min_support=request.min_support,
            min_parent_given_child=request.min_subsumption,
        )

    relations = list(proposer.propose(candidates))
    cand_by_id = {c.id: c for c in candidates}
    relations_sorted = sorted(
        relations,
        key=lambda r: (-(r.score or 0.0), r.source_concept_id, r.target_concept_id),
    )
    t2_ms = round((perf_counter() - t2) * 1000.0, 1)

    relation_dtos: list[RelationProposalDTO] = []
    for rel in relations_sorted[:150]:
        parent = cand_by_id.get(rel.source_concept_id)
        child = cand_by_id.get(rel.target_concept_id)
        if parent is None or child is None:
            continue
        overlap = len(set(parent.poi_ids) & set(child.poi_ids))
        child_sup = len(child.poi_ids)
        ratio_pct = (overlap / child_sup * 100.0) if child_sup else 0.0
        explanation = (
            f"'{child.label}' geçen {child_sup} POI'nin {overlap} tanesi (%{ratio_pct:.0f}) "
            f"aynı zamanda '{parent.label}' içeriyor (skor={(rel.score or 0.0):.2f}, yöntem={rel.relation_type})."
        )
        relation_dtos.append(
            RelationProposalDTO(
                parent_id=parent.id,
                parent_label=parent.label,
                child_id=child.id,
                child_label=child.label,
                relation_type=rel.relation_type,
                score=round(float(rel.score or 0.0), 3),
                parent_support=len(parent.poi_ids),
                child_support=child_sup,
                overlap_count=overlap,
                explanation=explanation,
            )
        )

    stages.append(
        StageExecutionDTO(
            stage=2,
            key=pipeline_meta.stages[1].key,
            title=pipeline_meta.stages[1].title,
            status="completed",
            elapsed_ms=t2_ms,
            headline=f"{len(relations)} yönlü ebeveyn → çocuk ilişkisi önerildi",
            explanation=pipeline_meta.stages[1].description,
        )
    )

    if request.stop_after_stage < 3:
        meta_s3 = pipeline_meta.stages[2]
        stages.append(
            StageExecutionDTO(
                stage=3,
                key=meta_s3.key,
                title=meta_s3.title,
                status="skipped_by_user",
                elapsed_ms=0.0,
                headline="Kullanıcı Adım 2 sonunda durdurdu",
                explanation="Taksonomi ağacı ve kalite metrikleri için Adım 3'ü seçip çalıştırın.",
            )
        )
        return (
            stages,
            candidate_dtos,
            len(candidates),
            relation_dtos,
            len(relations),
            None,
            [],
            [],
            None,
        )

    # --- Stage 3: Hierarchy Induction ---
    t3 = perf_counter()
    inducer = RelationGraphTaxonomyInducer(proposer=proposer)
    taxonomy = inducer.induce(candidates)
    t3_ms = round((perf_counter() - t3) * 1000.0, 1)

    metrics = _compute_quality_metrics(taxonomy, pois)
    tree = _serialize_tree(taxonomy, poi_name_by_id)
    paths_by_node = _build_paths_by_node(taxonomy)

    assign_by_poi: dict[str, list[str]] = defaultdict(list)
    for assign in taxonomy.assignments:
        assign_by_poi[assign.poi_id].append(assign.category_id)

    decisions: list[POIDecisionInspectionDTO] = []
    for poi in pois:
        cids = assign_by_poi.get(poi.id, [])
        obs_labels = [
            f"{o.key}={str(o.raw_value)[:55]}" for o in poi.attribute_observations
        ]
        if cids:
            branch_pairs = sorted(
                ((cid, paths_by_node.get(cid, [cid])) for cid in cids),
                key=lambda item: (-len(item[1]), " > ".join(item[1])),
            )
            all_paths = [path for _, path in branch_pairs]
            primary_cid, primary_path = branch_pairs[0]
            branch_dtos = [
                POIBranchDecisionDTO(
                    category_id=cid,
                    category_path=path,
                    confidence=None,
                    stopping_reason="most_specific_candidate",
                    decision_explanation=(
                        f"POI adında eşleşen aday terimler arasından '{' > '.join(path)}' "
                        f"düğümü seçildi."
                    ),
                    is_primary=(idx == 0),
                    evidence=[
                        SignalTraceItemDTO(
                            field="name",
                            source="candidate_match",
                            matched_text=path[-1],
                            concept_id=cid,
                            weight=1.0,
                            reason=f"Aday terim '{path[-1]}' POI adında eşleşti.",
                        )
                    ],
                )
                for idx, (cid, path) in enumerate(branch_pairs)
            ]
            decisions.append(
                POIDecisionInspectionDTO(
                    poi_id=poi.id,
                    poi_name=poi.name or "(isimsiz)",
                    status="assigned",
                    category_id=primary_cid,
                    category_path=primary_path,
                    all_paths=all_paths,
                    confidence=None,
                    stopping_reason="most_specific_candidate",
                    decision_explanation=(
                        f"POI adında eşleşen aday terimler arasından hiyerarşideki en özgül "
                        f"düğüm ('{' > '.join(primary_path)}') seçildi."
                    ),
                    external_observations=obs_labels,
                    evidence=branch_dtos[0].evidence,
                    branch_decisions=branch_dtos,
                )
            )
        else:
            decisions.append(
                POIDecisionInspectionDTO(
                    poi_id=poi.id,
                    poi_name=poi.name or "(isimsiz)",
                    status="unassigned",
                    category_id=None,
                    category_path=[],
                    all_paths=[],
                    confidence=None,
                    stopping_reason="no_supported_candidate",
                    decision_explanation=(
                        f"Bu POI adındaki hiçbir terim en az {request.min_support} kez tekrar eden "
                        f"bir aday kümesine girmediği için kapsam dışı kaldı."
                    ),
                    external_observations=obs_labels,
                    evidence=[],
                )
            )

    stages.append(
        StageExecutionDTO(
            stage=3,
            key=pipeline_meta.stages[2].key,
            title=pipeline_meta.stages[2].title,
            status="completed",
            elapsed_ms=t3_ms,
            headline=(
                f"{metrics.node_count} düğüm, {metrics.covered_pois}/{metrics.total_pois} POI "
                f"(%{metrics.coverage_rate * 100:.1f} kapsam)"
            ),
            explanation=pipeline_meta.stages[2].description,
        )
    )

    return (
        stages,
        candidate_dtos,
        len(candidates),
        relation_dtos,
        len(relations),
        metrics,
        tree,
        decisions,
        taxonomy,
    )


def _serialize_morphosyntax_tokens(
    inducer: KnowledgeGuidedHybridInducer,
    name: str | None,
) -> list[MorphoTokenDTO]:
    if not name or inducer.morphosyntax is None:
        return []
    analysis = inducer.morphosyntax.analyze_phrase(name)
    out: list[MorphoTokenDTO] = []
    if analysis.constituents:
        for const in analysis.constituents:
            out.append(
                MorphoTokenDTO(
                    raw_token=const.raw_text,
                    decomposition=const.decomposition,
                    phrase_role=const.constituent_role,
                    multiplier=const.role_weight_multiplier,
                    is_typo_corrected=const.is_typo_corrected,
                    explanation=const.explanation,
                )
            )
        return out

    for tok in analysis.tokens:
        sel = tok.selected_hypothesis
        decomp = sel.segmentation.format_chain() if sel is not None else tok.raw_token
        is_typo = bool(sel is not None and sel.segmentation.is_typo_corrected)
        out.append(
            MorphoTokenDTO(
                raw_token=tok.raw_token,
                decomposition=decomp,
                phrase_role=tok.phrase_role,
                multiplier=tok.role_weight_multiplier,
                is_typo_corrected=is_typo,
                explanation=tok.role_explanation,
            )
        )
    return out


def _run_hybrid_pipeline(
    request: LabRunRequest,
    pois: Sequence[POI],
    pipeline_meta: PipelineCatalogItemDTO,
) -> tuple[
    list[StageExecutionDTO],
    list[POISignalInspectionDTO],
    int,
    list[CalibratedCueItemDTO],
    list[DiscoveredCuePatternDTO],
    QualityMetricsDTO | None,
    list[TaxonomyTreeNodeDTO],
    list[POIDecisionInspectionDTO],
]:
    poi_name_by_id = {p.id: (p.name or "(isimsiz)") for p in pois}

    inducer = KnowledgeGuidedHybridInducer(
        min_dynamic_support=request.min_support,
        secondary_branch_ratio=request.secondary_branch_ratio,
        calibrate_cues=request.calibrate_cues,
    )

    # --- Stage 1: Raw Evidence Extraction ---
    t1 = perf_counter()
    raw_signals_by_poi: dict[str, list[SignalTraceItemDTO]] = {}
    stage1_evidence: list[POISignalInspectionDTO] = []
    pois_with_signals = 0

    for poi in pois:
        sigs = inducer.extract_poi_evidence(poi)
        if sigs:
            pois_with_signals += 1
        dto_sigs = [
            SignalTraceItemDTO(
                field=s.field,
                source=s.source,
                matched_text=s.matched_text,
                concept_id=s.concept_id,
                weight=round(s.weight, 3),
                reason=s.reason,
            )
            for s in sigs
        ]
        raw_signals_by_poi[poi.id] = dto_sigs
        if len(stage1_evidence) < 120:
            stage1_evidence.append(
                POISignalInspectionDTO(
                    poi_id=poi.id,
                    poi_name=poi.name or "(isimsiz)",
                    external_observations=[
                        f"{o.key}={str(o.raw_value)[:55]}"
                        for o in poi.attribute_observations
                    ],
                    signals=dto_sigs,
                    morphosyntax_tokens=_serialize_morphosyntax_tokens(inducer, poi.name),
                )
            )
    t1_ms = round((perf_counter() - t1) * 1000.0, 1)

    stages: list[StageExecutionDTO] = [
        StageExecutionDTO(
            stage=1,
            key=pipeline_meta.stages[0].key,
            title=pipeline_meta.stages[0].title,
            status="completed",
            elapsed_ms=t1_ms,
            headline=f"{pois_with_signals}/{len(pois)} POI'de ham kanıt sinyali bulundu",
            explanation=pipeline_meta.stages[0].description,
        )
    ]

    if request.stop_after_stage < 2:
        for meta_stage in pipeline_meta.stages[1:]:
            stages.append(
                StageExecutionDTO(
                    stage=meta_stage.stage,
                    key=meta_stage.key,
                    title=meta_stage.title,
                    status="skipped_by_user",
                    elapsed_ms=0.0,
                    headline="Kullanıcı Adım 1 sonunda durdurdu",
                    explanation="Empirical Bayes kalibrasyonu ve kalıp keşfi için Adım 2'yi seçip çalıştırın.",
                )
            )
        return stages, stage1_evidence, pois_with_signals, [], [], None, [], [], None

    # --- Stage 2: Empirical Bayes Calibration & Pattern Mining ---
    t2 = perf_counter()
    anchor_assignments: dict[str, list[str]] = {}
    for poi in pois:
        anchor_sigs = [
            s for s in inducer.extract_poi_evidence(poi) if s.cue_group is None
        ]
        if anchor_sigs:
            anchor_decs = inducer._classify_from_signals(poi, anchor_sigs)
            if anchor_decs:
                anchor_assignments[poi.id] = [d.category_id for d in anchor_decs]

    cal_rules = EmpiricalBayesCueCalibrator(
        specs=tuple(inducer.specs_by_id.values())
    ).calibrate(pois, anchor_assignments)

    calibrated_dtos = [
        CalibratedCueItemDTO(
            cue_id=r.cue_id,
            label=r.label,
            support=r.support,
            top_posteriors=[
                {
                    "concept_id": cid,
                    "prior": round(r.prior_distribution.get(cid, 0.0), 3),
                    "posterior": round(post, 3),
                    "count": r.empirical_counts.get(cid, 0),
                }
                for cid, post in list(r.posterior_distribution.items())[:3]
            ],
        )
        for r in cal_rules
    ]

    mined = CuePatternMiner(
        specs=tuple(inducer.specs_by_id.values()),
    ).mine_from_pois(pois, min_support=request.min_support)
    discovered_dtos = [
        DiscoveredCuePatternDTO(
            pattern_id=p.cue_id,
            label=p.surface_pattern,
            pattern_type=p.pattern_type,
            support=p.support,
            suggested_concepts=[
                {"concept_id": cid, "score": round(score, 3)}
                for cid, score in list(p.suggested_concepts.items())[:3]
            ],
            example_pois=list(p.example_pois[:4]),
        )
        for p in mined[:25]
    ]
    t2_ms = round((perf_counter() - t2) * 1000.0, 1)

    active_cal = sum(1 for r in cal_rules if r.support > 0)
    stages.append(
        StageExecutionDTO(
            stage=2,
            key=pipeline_meta.stages[1].key,
            title=pipeline_meta.stages[1].title,
            status="completed",
            elapsed_ms=t2_ms,
            headline=(
                f"{active_cal}/{len(cal_rules)} deyim veriden güncellendi · "
                f"{len(mined)} tekrarlayan kalıp keşfedildi"
            ),
            explanation=pipeline_meta.stages[1].description,
        )
    )

    if request.stop_after_stage < 3:
        meta_s3 = pipeline_meta.stages[2]
        stages.append(
            StageExecutionDTO(
                stage=3,
                key=meta_s3.key,
                title=meta_s3.title,
                status="skipped_by_user",
                elapsed_ms=0.0,
                headline="Kullanıcı Adım 2 sonunda durdurdu",
                explanation="Nihai taksonomi ağacı ve POI karar müfettişi için Adım 3'ü seçip çalıştırın.",
            )
        )
        return (
            stages,
            stage1_evidence,
            pois_with_signals,
            calibrated_dtos,
            discovered_dtos,
            None,
            [],
            [],
            None,
        )

    # --- Stage 3: Confidence-Gated Taxonomy Induction ---
    t3 = perf_counter()
    taxonomy = inducer.induce_from_pois(pois)
    metrics = _compute_quality_metrics(taxonomy, pois)
    tree = _serialize_tree(taxonomy, poi_name_by_id)
    t3_ms = round((perf_counter() - t3) * 1000.0, 1)

    decisions: list[POIDecisionInspectionDTO] = []
    for poi in pois:
        decs = inducer.classify_poi(poi)
        obs_labels = [
            f"{o.key}={str(o.raw_value)[:55]}" for o in poi.attribute_observations
        ]
        morpho_tokens = _serialize_morphosyntax_tokens(inducer, poi.name)
        if decs:
            top = decs[0]
            reason_text = _STOPPING_EXPLANATIONS.get(
                top.stopping_reason,
                "Güven eşiği kurallarına göre en uygun kategori seçildi.",
            )
            branch_dtos = [
                POIBranchDecisionDTO(
                    category_id=d.category_id,
                    category_path=list(d.category_path),
                    confidence=round(d.confidence, 3),
                    stopping_reason=d.stopping_reason,
                    decision_explanation=_STOPPING_EXPLANATIONS.get(
                        d.stopping_reason,
                        "Güven eşiği kurallarına göre en uygun kategori seçildi.",
                    ),
                    is_primary=(idx == 0),
                    evidence=[
                        SignalTraceItemDTO(
                            field=ev.field,
                            source=ev.source,
                            matched_text=ev.matched_text,
                            concept_id=ev.concept_id,
                            weight=round(ev.weight, 3),
                            reason=ev.reason,
                        )
                        for ev in d.evidence
                    ],
                )
                for idx, d in enumerate(decs)
            ]
            decisions.append(
                POIDecisionInspectionDTO(
                    poi_id=poi.id,
                    poi_name=poi.name or "(isimsiz)",
                    status="assigned",
                    category_id=top.category_id,
                    category_path=list(top.category_path),
                    all_paths=[list(d.category_path) for d in decs],
                    confidence=round(top.confidence, 3),
                    stopping_reason=top.stopping_reason,
                    decision_explanation=reason_text,
                    external_observations=obs_labels,
                    evidence=branch_dtos[0].evidence,
                    branch_decisions=branch_dtos,
                    morphosyntax_tokens=morpho_tokens,
                )
            )
        else:
            decisions.append(
                POIDecisionInspectionDTO(
                    poi_id=poi.id,
                    poi_name=poi.name or "(isimsiz)",
                    status="unassigned",
                    category_id=None,
                    category_path=[],
                    all_paths=[],
                    confidence=None,
                    stopping_reason="unassigned",
                    decision_explanation=_STOPPING_EXPLANATIONS["unassigned"],
                    external_observations=obs_labels,
                    evidence=raw_signals_by_poi.get(poi.id, []),
                    branch_decisions=[],
                    morphosyntax_tokens=morpho_tokens,
                )
            )

    stages.append(
        StageExecutionDTO(
            stage=3,
            key=pipeline_meta.stages[2].key,
            title=pipeline_meta.stages[2].title,
            status="completed",
            elapsed_ms=t3_ms,
            headline=(
                f"{metrics.node_count} düğüm, {metrics.covered_pois}/{metrics.total_pois} POI "
                f"(%{metrics.coverage_rate * 100:.1f} kapsam · Kalite {metrics.overall_quality_score:.3f})"
            ),
            explanation=pipeline_meta.stages[2].description,
        )
    )

    return (
        stages,
        stage1_evidence,
        pois_with_signals,
        calibrated_dtos,
        discovered_dtos,
        metrics,
        tree,
        decisions,
        taxonomy,
    )


def _run_layered_compositional_pipeline(
    request: LabRunRequest,
    pois: Sequence[POI],
    pipeline_meta: PipelineCatalogItemDTO,
) -> tuple[
    list[StageExecutionDTO],
    list[POISignalInspectionDTO],
    int,
    list[CalibratedCueItemDTO],
    list[DiscoveredCuePatternDTO],
    QualityMetricsDTO | None,
    list[TaxonomyTreeNodeDTO],
    list[POIDecisionInspectionDTO],
]:
    """Execute the standalone Layered Compositional Semantics pipeline step-by-step."""

    from poi_classifier.api.debug_inspector import _get_inducer

    poi_name_by_id = {p.id: p.name or "(isimsiz)" for p in pois}
    shared_inducer = _get_inducer()
    pipeline = LayeredCompositionalPipeline(
        min_pattern_support=max(2, request.min_support),
        secondary_branch_ratio=request.secondary_branch_ratio,
        use_external_observations=request.use_external_observations,
        resolver=shared_inducer.morphosyntax,
    )
    stages: list[StageExecutionDTO] = []

    # --- Stage 1: L0-2 Multi-Morphology + L3A CYK + L3B N-Best Distribution ---
    t1 = perf_counter()
    taxonomy = pipeline.induce_from_pois(pois)
    t1_ms = round((perf_counter() - t1) * 1000.0, 1)

    stage1_evidence: list[POISignalInspectionDTO] = []
    raw_signals_by_poi: dict[str, list[SignalTraceItemDTO]] = {}
    pois_with_signals = 0
    total_branches = 0

    for poi in pois:
        an = pipeline.last_analyses.get(poi.id)
        if an is None:
            continue
        total_branches += len(an.candidates)
        sig_dtos: list[SignalTraceItemDTO] = []
        for dec in an.decisions:
            for ev in dec.evidence:
                sig_dtos.append(
                    SignalTraceItemDTO(
                        field=ev.field,
                        source=ev.source,
                        matched_text=ev.matched_text,
                        concept_id=ev.concept_id,
                        weight=round(ev.weight, 3),
                        reason=ev.reason,
                    )
                )
        if not sig_dtos and an.candidates:
            top_c = an.candidates[0]
            for cid, prob in an.concept_posteriors[:3]:
                sig_dtos.append(
                    SignalTraceItemDTO(
                        field="name",
                        source="layered_compositional_3b",
                        matched_text=top_c.interpretation.winning_tree_brackets,
                        concept_id=cid,
                        weight=round(prob, 3),
                        reason=f"Katman-3B olasılık kütlesi ({prob * 100:.1f}%)",
                    )
                )

        if sig_dtos:
            pois_with_signals += 1
        raw_signals_by_poi[poi.id] = sig_dtos

        morpho_tokens: list[MorphoTokenDTO] = []
        if an.candidates:
            for la in an.candidates[0].leaf_morph_assignments:
                morpho_tokens.append(
                    MorphoTokenDTO(
                        raw_token=la.raw_token,
                        decomposition=la.annotated_chain,
                        phrase_role=(
                            f"ALT_MORPH ({la.effective_head_role})"
                            if la.is_alternative_reading
                            else la.effective_head_role
                        ),
                        multiplier=round(la.word_prob, 3),
                        is_typo_corrected=False,
                        explanation=(
                            f"Katman-3B kazanan dalı okuması"
                            + (f" → {la.concept_id}" if la.concept_id else "")
                        ),
                    )
                )

        obs_labels = [
            f"{o.key}={str(o.raw_value)[:55]}" for o in poi.attribute_observations
        ]
        if len(stage1_evidence) < 120:
            stage1_evidence.append(
                POISignalInspectionDTO(
                    poi_id=poi.id,
                    poi_name=poi.name or "(isimsiz)",
                    external_observations=obs_labels,
                    signals=sig_dtos[:8],
                    morphosyntax_tokens=morpho_tokens,
                )
            )

    stages.append(
        StageExecutionDTO(
            stage=1,
            key=pipeline_meta.stages[0].key,
            title=pipeline_meta.stages[0].title,
            status="completed",
            elapsed_ms=t1_ms,
            headline=(
                f"{pois_with_signals}/{len(pois)} POI bileşimsel kavram üretti · "
                f"{total_branches} rakip (CYK × morfoloji) dal değerlendirildi"
            ),
            explanation=pipeline_meta.stages[0].description,
        )
    )

    if request.stop_after_stage < 2:
        for meta in pipeline_meta.stages[1:]:
            stages.append(
                StageExecutionDTO(
                    stage=meta.stage,
                    key=meta.key,
                    title=meta.title,
                    status="skipped_by_user",
                    elapsed_ms=0.0,
                    headline="Kullanıcı Adım 1 sonunda durdurdu",
                    explanation="İki aşamalı örüntü keşfi için Adım 2'yi seçip çalıştırın.",
                )
            )
        return stages, stage1_evidence, pois_with_signals, [], [], None, [], [], None

    # --- Stage 2: Two-Stage Grammatical -> Semantic Pattern Induction ---
    t2 = perf_counter()
    ind_res = pipeline.last_pattern_induction
    calibrated_dtos: list[CalibratedCueItemDTO] = []
    discovered_dtos: list[DiscoveredCuePatternDTO] = []

    if ind_res is not None:
        # Expose recurring structurally-marked grammatical patterns & their domain specializations
        for pat in ind_res.grammatical_patterns[:18]:
            if pat.poi_support < 2:
                continue
            calibrated_dtos.append(
                CalibratedCueItemDTO(
                    cue_id=pat.pattern_id,
                    label=f"{pat.canonical_pattern} → {pat.induced_semantic_frame_tr}",
                    support=pat.poi_support,
                    top_posteriors=[
                        {
                            "concept_id": (
                                sg.concept_ids[0] if sg.concept_ids else sg.domain_root
                            ),
                            "prior": round(
                                sg.poi_count / max(pat.poi_support, 1), 3
                            ),
                            "posterior": round(
                                sg.weighted_support / max(pat.weighted_support, 1e-4), 3
                            ),
                            "count": sg.poi_count,
                        }
                        for sg in pat.specializations[:3]
                    ],
                )
            )
        # Expose structural-analogy proposals & recurring multi-branch concepts
        for idx_p, prop in enumerate(ind_res.inductive_proposals[:15]):
            discovered_dtos.append(
                DiscoveredCuePatternDTO(
                    pattern_id=f"analogy-{idx_p + 1}",
                    label=f"{prop.candidate_term}  [{prop.shared_grammatical_pattern}]",
                    pattern_type="structural_analogy",
                    support=1,
                    suggested_concepts=[
                        {
                            "concept_id": prop.inferred_role_tr,
                            "score": round(prop.confidence, 3),
                        }
                    ],
                    example_pois=[prop.source_poi],
                )
            )
        for idx_c, wc in enumerate(ind_res.weighted_concept_emergence[:15]):
            if wc.raw_poi_count < 2:
                continue
            discovered_dtos.append(
                DiscoveredCuePatternDTO(
                    pattern_id=f"concept-{idx_c + 1}",
                    label=wc.concept_text,
                    pattern_type=wc.status,
                    support=wc.raw_poi_count,
                    suggested_concepts=[
                        {
                            "concept_id": wc.status_label_tr,
                            "score": round(wc.weighted_support, 3),
                        }
                    ],
                    example_pois=list(wc.example_pois[:4]),
                )
            )

    t2_ms = round((perf_counter() - t2) * 1000.0, 1)
    rec_cnt = ind_res.recurring_pattern_count if ind_res else 0
    prop_cnt = len(ind_res.inductive_proposals) if ind_res else 0
    stages.append(
        StageExecutionDTO(
            stage=2,
            key=pipeline_meta.stages[1].key,
            title=pipeline_meta.stages[1].title,
            status="completed",
            elapsed_ms=t2_ms,
            headline=(
                f"{rec_cnt} yinelenen dilbilgisel→anlamsal kalıp · "
                f"{prop_cnt} yapısal analoji önerisi"
            ),
            explanation=pipeline_meta.stages[1].description,
        )
    )

    if request.stop_after_stage < 3:
        meta_s3 = pipeline_meta.stages[2]
        stages.append(
            StageExecutionDTO(
                stage=3,
                key=meta_s3.key,
                title=meta_s3.title,
                status="skipped_by_user",
                elapsed_ms=0.0,
                headline="Kullanıcı Adım 2 sonunda durdurdu",
                explanation="Bileşimsel taksonomi ağacı için Adım 3'ü seçip çalıştırın.",
            )
        )
        return (
            stages,
            stage1_evidence,
            pois_with_signals,
            calibrated_dtos,
            discovered_dtos,
            None,
            [],
            [],
            None,
        )

    # --- Stage 3: Compositional Taxonomy & Explainable POI Decisions ---
    t3 = perf_counter()
    metrics = _compute_quality_metrics(taxonomy, pois)
    tree = _serialize_tree(taxonomy, poi_name_by_id)

    decisions: list[POIDecisionInspectionDTO] = []
    for poi in pois:
        an = pipeline.last_analyses.get(poi.id)
        decs = list(an.decisions) if an is not None else []
        obs_labels = [
            f"{o.key}={str(o.raw_value)[:55]}" for o in poi.attribute_observations
        ]
        morpho_tokens: list[MorphoTokenDTO] = []
        if an is not None and an.candidates:
            for la in an.candidates[0].leaf_morph_assignments:
                morpho_tokens.append(
                    MorphoTokenDTO(
                        raw_token=la.raw_token,
                        decomposition=la.annotated_chain,
                        phrase_role=la.effective_head_role,
                        multiplier=round(la.word_prob, 3),
                        is_typo_corrected=False,
                        explanation=la.concept_id or "",
                    )
                )

        if decs:
            top = decs[0]
            reason_text = _STOPPING_EXPLANATIONS.get(
                top.stopping_reason,
                "Katman-3B bileşimsel olasılık kütlesine göre kategori seçildi.",
            )
            branch_dtos = [
                POIBranchDecisionDTO(
                    category_id=d.category_id,
                    category_path=list(d.category_path),
                    confidence=round(d.confidence, 3),
                    stopping_reason=d.stopping_reason,
                    decision_explanation=_STOPPING_EXPLANATIONS.get(
                        d.stopping_reason,
                        "Katman-3B bileşimsel olasılık kütlesine göre kategori seçildi.",
                    ),
                    is_primary=(idx == 0),
                    evidence=[
                        SignalTraceItemDTO(
                            field=ev.field,
                            source=ev.source,
                            matched_text=ev.matched_text,
                            concept_id=ev.concept_id,
                            weight=round(ev.weight, 3),
                            reason=ev.reason,
                        )
                        for ev in d.evidence
                    ],
                )
                for idx, d in enumerate(decs)
            ]
            decisions.append(
                POIDecisionInspectionDTO(
                    poi_id=poi.id,
                    poi_name=poi.name or "(isimsiz)",
                    status="assigned",
                    category_id=top.category_id,
                    category_path=list(top.category_path),
                    all_paths=[list(d.category_path) for d in decs],
                    confidence=round(top.confidence, 3),
                    stopping_reason=top.stopping_reason,
                    decision_explanation=reason_text,
                    external_observations=obs_labels,
                    evidence=branch_dtos[0].evidence,
                    branch_decisions=branch_dtos,
                    morphosyntax_tokens=morpho_tokens,
                )
            )
        else:
            abstain_note = (
                "Yalnızca konum referansı (LOCATION_ONLY_REF) tespit edildi; güvenli çekinme."
                if (an is not None and an.location_only_mass >= 0.60)
                else _STOPPING_EXPLANATIONS["unassigned"]
            )
            decisions.append(
                POIDecisionInspectionDTO(
                    poi_id=poi.id,
                    poi_name=poi.name or "(isimsiz)",
                    status="unassigned",
                    category_id=None,
                    category_path=[],
                    all_paths=[],
                    confidence=None,
                    stopping_reason=(
                        "location_only_abstention"
                        if (an is not None and an.location_only_mass >= 0.60)
                        else "unassigned"
                    ),
                    decision_explanation=abstain_note,
                    external_observations=obs_labels,
                    evidence=raw_signals_by_poi.get(poi.id, []),
                    branch_decisions=[],
                    morphosyntax_tokens=morpho_tokens,
                )
            )

    t3_ms = round((perf_counter() - t3) * 1000.0, 1)
    stages.append(
        StageExecutionDTO(
            stage=3,
            key=pipeline_meta.stages[2].key,
            title=pipeline_meta.stages[2].title,
            status="completed",
            elapsed_ms=t3_ms,
            headline=(
                f"{metrics.node_count} düğüm, {metrics.covered_pois}/{metrics.total_pois} POI "
                f"(%{metrics.coverage_rate * 100:.1f} kapsam · Kalite {metrics.overall_quality_score:.3f})"
            ),
            explanation=pipeline_meta.stages[2].description,
        )
    )

    return (
        stages,
        stage1_evidence,
        pois_with_signals,
        calibrated_dtos,
        discovered_dtos,
        metrics,
        tree,
        decisions,
        taxonomy,
    )


def _compute_run_hash(request: LabRunRequest, selected_partitions: Sequence[str]) -> tuple[str, dict[str, object]]:
    config_payload = request.model_dump()
    config_payload["effective_partitions"] = list(selected_partitions)
    run_hash = sha256(
        json.dumps(config_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]
    return run_hash, config_payload


def _cache_lab_taxonomy(run_hash: str, archive: Path, taxonomy: Taxonomy) -> None:
    key = (run_hash, str(archive.resolve()))
    with _TAXONOMY_CACHE_LOCK:
        if key in _LAB_TAXONOMY_CACHE:
            _LAB_TAXONOMY_CACHE.pop(key)
        elif len(_LAB_TAXONOMY_CACHE) >= _MAX_TAXONOMY_CACHE_ENTRIES:
            _LAB_TAXONOMY_CACHE.pop(next(iter(_LAB_TAXONOMY_CACHE)))
        _LAB_TAXONOMY_CACHE[key] = taxonomy


def _get_cached_lab_taxonomy(run_hash: str, archive: Path) -> Taxonomy | None:
    key = (run_hash, str(archive.resolve()))
    with _TAXONOMY_CACHE_LOCK:
        return _LAB_TAXONOMY_CACHE.get(key)


def _run_lab_experiment_internal(
    request: LabRunRequest,
    *,
    archive: Path = DEFAULT_ARCHIVE,
) -> tuple[LabRunResponse, Taxonomy | None]:
    t0 = perf_counter()
    pipeline_meta = _PIPELINE_BY_ID[request.pipeline_id]
    pois, dataset_summary = _load_subset_pois(request, archive=archive)
    run_hash, config_payload = _compute_run_hash(
        request, dataset_summary.selected_partitions
    )

    if request.pipeline_id == "layered-compositional-semantics":
        (
            stages,
            s1_ev,
            s1_sig_pois,
            s2_cal,
            s2_disc,
            s3_metrics,
            s3_tree,
            s3_decs,
            taxonomy,
        ) = _run_layered_compositional_pipeline(request, pois, pipeline_meta)
        response = LabRunResponse(
            run_hash=run_hash,
            pipeline=pipeline_meta,
            stop_after_stage=request.stop_after_stage,
            total_elapsed_ms=round((perf_counter() - t0) * 1000.0, 1),
            config=config_payload,
            dataset_summary=dataset_summary,
            stages=stages,
            stage1_evidence=s1_ev,
            stage1_pois_with_signals=s1_sig_pois,
            stage2_calibrated_cues=s2_cal,
            stage2_discovered_patterns=s2_disc,
            stage3_metrics=s3_metrics,
            stage3_tree=s3_tree,
            stage3_decisions=s3_decs,
        )
        return response, taxonomy

    if pipeline_meta.paradigm == "hybrid":
        (
            stages,
            s1_ev,
            s1_sig_pois,
            s2_cal,
            s2_disc,
            s3_metrics,
            s3_tree,
            s3_decs,
            taxonomy,
        ) = _run_hybrid_pipeline(request, pois, pipeline_meta)
        response = LabRunResponse(
            run_hash=run_hash,
            pipeline=pipeline_meta,
            stop_after_stage=request.stop_after_stage,
            total_elapsed_ms=round((perf_counter() - t0) * 1000.0, 1),
            config=config_payload,
            dataset_summary=dataset_summary,
            stages=stages,
            stage1_evidence=s1_ev,
            stage1_pois_with_signals=s1_sig_pois,
            stage2_calibrated_cues=s2_cal,
            stage2_discovered_patterns=s2_disc,
            stage3_metrics=s3_metrics,
            stage3_tree=s3_tree,
            stage3_decisions=s3_decs,
        )
        return response, taxonomy

    (
        stages,
        s1_cands,
        s1_total_cands,
        s2_rels,
        s2_total_rels,
        s3_metrics,
        s3_tree,
        s3_decs,
        taxonomy,
    ) = _run_staged_pipeline(request, pois, pipeline_meta)
    response = LabRunResponse(
        run_hash=run_hash,
        pipeline=pipeline_meta,
        stop_after_stage=request.stop_after_stage,
        total_elapsed_ms=round((perf_counter() - t0) * 1000.0, 1),
        config=config_payload,
        dataset_summary=dataset_summary,
        stages=stages,
        stage1_candidates=s1_cands,
        stage1_total_candidates=s1_total_cands,
        stage2_relations=s2_rels,
        stage2_total_relations=s2_total_rels,
        stage3_metrics=s3_metrics,
        stage3_tree=s3_tree,
        stage3_decisions=s3_decs,
    )
    return response, taxonomy


def run_lab_experiment(
    request: LabRunRequest,
    *,
    archive: Path = DEFAULT_ARCHIVE,
) -> LabRunResponse:
    """Execute one reproducible step-by-step pipeline experiment."""

    response, taxonomy = _run_lab_experiment_internal(request, archive=archive)
    if taxonomy is not None:
        _cache_lab_taxonomy(response.run_hash, archive, taxonomy)
    return response


# ---------------------------------------------------------------------------
# Saved Lab Taxonomies (Persist & Manage for Map Explorer)
# ---------------------------------------------------------------------------


def _slugify_title(title: str) -> str:
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    ascii_text = title.translate(tr_map).casefold()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
    return slug[:36] or "taksonomi"


def _resolve_saved_run_dir(saved_root: Path, save_id: str) -> Path:
    cleaned = save_id.strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or "/" in cleaned
        or "\\" in cleaned
    ):
        raise HTTPException(status_code=400, detail="Geçersiz kayıt kimliği.")
    root_resolved = saved_root.resolve()
    candidate = (root_resolved / cleaned).resolve()
    if candidate.parent != root_resolved:
        raise HTTPException(status_code=400, detail="Geçersiz kayıt yolu.")
    if not candidate.is_dir() or not (candidate / "manifest.json").is_file():
        raise HTTPException(status_code=404, detail="Kayıtlı taksonomi bulunamadı.")
    return candidate


def _read_saved_taxonomy_item(run_dir: Path) -> SavedTaxonomyItemDTO | None:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict):
        return None
    saved_meta = manifest.get("saved_taxonomy")
    if not isinstance(saved_meta, dict):
        return None

    tax_files = sorted((run_dir / "taxonomies").glob("*.json"))
    if not tax_files:
        return None
    tax_path = tax_files[0]
    try:
        tax_payload = json.loads(tax_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(tax_payload, dict):
        return None

    nodes = tax_payload.get("nodes") or []
    edges = tax_payload.get("edges") or []
    assignments = tax_payload.get("assignments") or []
    unique_pois = {
        a["poi_id"]
        for a in assignments
        if isinstance(a, dict) and isinstance(a.get("poi_id"), str)
    }

    sampling = manifest.get("sampling") if isinstance(manifest.get("sampling"), dict) else {}
    pipeline_id = str(saved_meta.get("pipeline_id") or tax_path.stem)
    save_id = str(saved_meta.get("save_id") or run_dir.name)
    raw_partitions = sampling.get("partitions")
    partitions = (
        [str(p) for p in raw_partitions if isinstance(p, str)]
        if isinstance(raw_partitions, list)
        else []
    )

    return SavedTaxonomyItemDTO(
        save_id=save_id,
        taxonomy_id=f"lab-saved/{run_dir.name}/{tax_path.stem}",
        title=str(saved_meta.get("title") or save_id),
        pipeline_id=pipeline_id,
        pipeline_name=str(saved_meta.get("pipeline_name") or pipeline_id),
        saved_at=str(saved_meta.get("saved_at") or ""),
        run_hash=str(saved_meta.get("run_hash") or ""),
        node_count=len(nodes),
        edge_count=len(edges),
        assignment_count=len(assignments),
        unique_poi_count=len(unique_pois),
        source=str(saved_meta.get("source") or "anythingpoi"),
        seed=sampling.get("seed") if isinstance(sampling.get("seed"), int) else None,
        per_partition=(
            sampling.get("per_partition")
            if isinstance(sampling.get("per_partition"), int)
            else None
        ),
        total_pois=(
            sampling.get("total_pois")
            if isinstance(sampling.get("total_pois"), int)
            else None
        ),
        partitions=partitions,
        use_external_observations=bool(sampling.get("use_external_observations", False)),
    )


def list_saved_lab_taxonomies(
    *,
    saved_root: Path | None = None,
) -> SavedTaxonomyListResponse:
    """List all user-saved lab taxonomies sorted newest first."""

    root = DEFAULT_LAB_SAVED_DIR if saved_root is None else saved_root
    if not root.exists():
        return SavedTaxonomyListResponse(items=[])
    items: list[SavedTaxonomyItemDTO] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        dto = _read_saved_taxonomy_item(entry)
        if dto is not None:
            items.append(dto)
    items.sort(key=lambda item: (item.saved_at, item.save_id), reverse=True)
    return SavedTaxonomyListResponse(items=items)


def save_lab_taxonomy(
    payload: SaveLabTaxonomyRequest,
    *,
    archive: Path = DEFAULT_ARCHIVE,
    saved_root: Path | None = None,
) -> SavedTaxonomyItemDTO:
    """Persist a Stage-3 lab taxonomy run under data/interim/lab-saved/."""

    root = DEFAULT_LAB_SAVED_DIR if saved_root is None else saved_root
    clean_title = " ".join(payload.title.split())
    if not clean_title:
        raise HTTPException(status_code=400, detail="Kayıt adı boş olamaz.")

    request = payload.request
    if request.stop_after_stage < 3:
        raise HTTPException(
            status_code=400,
            detail="Harita için yalnızca Adım 3 tamamlanmış deneyler kaydedilebilir.",
        )

    pipeline_meta = _PIPELINE_BY_ID[request.pipeline_id]
    _, dataset_summary = _load_subset_pois(request, archive=archive)
    computed_hash, config_payload = _compute_run_hash(
        request, dataset_summary.selected_partitions
    )
    run_hash = payload.run_hash or computed_hash

    taxonomy = _get_cached_lab_taxonomy(run_hash, archive)
    if taxonomy is None:
        response, taxonomy = _run_lab_experiment_internal(request, archive=archive)
        run_hash = response.run_hash
        dataset_summary = response.dataset_summary
        config_payload = response.config
        if taxonomy is not None:
            _cache_lab_taxonomy(run_hash, archive, taxonomy)

    if taxonomy is None:
        raise HTTPException(
            status_code=400,
            detail="Deney çıktısı oluşturulamadı; lütfen Adım 3'ü tamamlayın.",
        )

    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%d-%H%M%S")
    base_id = f"{stamp}-{_slugify_title(clean_title)}-{run_hash[:6]}"
    save_id = base_id
    counter = 2
    while (root / save_id).exists():
        save_id = f"{base_id}-{counter}"
        counter += 1

    run_dir = root / save_id
    tax_path = run_dir / "taxonomies" / f"{request.pipeline_id}.json"
    save_taxonomy(taxonomy, tax_path)

    manifest = {
        "experiment_id": "lab-saved-taxonomy",
        "saved_taxonomy": {
            "save_id": save_id,
            "title": clean_title,
            "saved_at": now.isoformat(),
            "run_hash": run_hash,
            "pipeline_id": request.pipeline_id,
            "pipeline_name": pipeline_meta.name,
            "source": dataset_summary.source,
            "config": config_payload,
        },
        "sampling": {
            "seed": dataset_summary.seed,
            "per_partition": dataset_summary.per_partition,
            "total_pois": dataset_summary.total_pois,
            "partitions": dataset_summary.selected_partitions,
            "use_external_observations": dataset_summary.use_external_observations,
        },
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    dto = _read_saved_taxonomy_item(run_dir)
    if dto is None:
        raise HTTPException(status_code=500, detail="Kaydedilen taksonomi okunamadı.")
    return dto


def rename_saved_lab_taxonomy(
    save_id: str,
    payload: RenameSavedTaxonomyRequest,
    *,
    saved_root: Path | None = None,
) -> SavedTaxonomyItemDTO:
    """Rename one user-saved lab taxonomy."""

    root = DEFAULT_LAB_SAVED_DIR if saved_root is None else saved_root
    clean_title = " ".join(payload.title.split())
    if not clean_title:
        raise HTTPException(status_code=400, detail="Yeni kayıt adı boş olamaz.")

    run_dir = _resolve_saved_run_dir(root, save_id)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    saved_meta = manifest.get("saved_taxonomy")
    if not isinstance(saved_meta, dict):
        raise HTTPException(status_code=404, detail="Kayıtlı taksonomi bulunamadı.")

    saved_meta["title"] = clean_title
    tmp_path = manifest_path.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(manifest_path)

    dto = _read_saved_taxonomy_item(run_dir)
    if dto is None:
        raise HTTPException(status_code=500, detail="Güncellenen kayıt okunamadı.")
    return dto


def delete_saved_lab_taxonomy(
    save_id: str,
    *,
    saved_root: Path | None = None,
) -> DeleteSavedTaxonomyResponse:
    """Delete one user-saved lab taxonomy from disk."""

    root = DEFAULT_LAB_SAVED_DIR if saved_root is None else saved_root
    run_dir = _resolve_saved_run_dir(root, save_id)
    shutil.rmtree(run_dir)
    remaining = list_saved_lab_taxonomies(saved_root=root).items
    return DeleteSavedTaxonomyResponse(deleted_save_id=save_id, items=remaining)
