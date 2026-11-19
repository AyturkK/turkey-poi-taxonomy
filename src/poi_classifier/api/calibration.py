"""Calibration, expert ontology, and automatic discovery inspection service."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

from pydantic import BaseModel, Field

from poi_classifier.candidate_extraction import (
    MorphologicalPhraseCandidateExtractor,
    NameNgramCandidateExtractor,
)
from poi_classifier.data.mock_poi_adapter import MockPOIAdapter
from poi_classifier.domain.turkish_nlp import NOISE_TOKENS
from poi_classifier.domain.turkiye_ontology import (
    TURKIYE_ONTOLOGY_SPECS,
    OntologyConceptSpec,
)
from poi_classifier.hierarchy import (
    KnowledgeGuidedHybridInducer,
    LexicalHeadSubsumptionProposer,
    SupportSubsumptionProposer,
)
from poi_classifier.models import POI


class OntologyConceptDTO(BaseModel):
    """Expert-authored concept node in the Türkiye backbone ontology."""

    id: str
    label: str
    parent_id: str | None
    depth: int
    keywords: list[str]
    attribute_keywords: list[str]
    agentive_stems: list[str]
    min_descent_confidence: float
    default_min_descent_confidence: float


class CalibrationParamsDTO(BaseModel):
    """Interactive calibration parameters for hybrid taxonomy induction."""

    min_dynamic_support: int | None = Field(default=3, ge=2, le=20)
    secondary_branch_ratio: float = Field(default=0.72, gt=0.0, le=1.0)
    prune_empty_branches: bool = True
    allow_unverified_cuisine: bool = False
    ngram_min_support: int = Field(default=2, ge=1, le=20)
    concept_confidence_overrides: dict[str, float] = Field(default_factory=dict)


class CustomPOIInputDTO(BaseModel):
    """Optional user-supplied POI record for live calibration testing."""

    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=200)
    attributes: dict[str, str] = Field(default_factory=dict)


class CalibrationRunRequest(BaseModel):
    """Request payload for running calibration & discovery inspection."""

    params: CalibrationParamsDTO = Field(default_factory=CalibrationParamsDTO)
    custom_pois: list[CustomPOIInputDTO] = Field(default_factory=list)


class EvidenceSignalDTO(BaseModel):
    """Traceable signal linking a POI field to an ontology concept."""

    field: str
    source: str | None
    matched_text: str
    concept_id: str
    weight: float
    reason: str


class POIDecisionDTO(BaseModel):
    """Calibrated hierarchical assignment for a single POI."""

    poi_id: str
    poi_name: str | None
    category_id: str
    category_path: list[str]
    confidence: float
    stopping_reason: str
    is_dynamic_discovery: bool
    attributes: dict[str, str]
    evidence: list[EvidenceSignalDTO]


class DynamicDiscoveryDTO(BaseModel):
    """Concept automatically promoted by the hybrid inducer from corpus patterns."""

    id: str
    label: str
    parent_id: str
    parent_label: str
    support_count: int
    supporting_pois: list[str]


class AutoTermCandidateDTO(BaseModel):
    """Unsupervised term candidate extracted without expert ontology."""

    id: str
    label: str
    support_count: int
    method: Literal["ngram", "morphological"]
    sample_poi_names: list[str]


class AutoRelationHypothesisDTO(BaseModel):
    """Unsupervised parent-child hypothesis inferred from corpus statistics."""

    parent_label: str
    child_label: str
    relation_type: str
    score: float
    proposer: Literal["support_subsumption", "lexical_head"]


class TaxonomyNodeSummaryDTO(BaseModel):
    """Materialized taxonomy node with origin and assigned POI count."""

    id: str
    label: str
    parent_id: str | None
    origin: Literal["expert", "dynamic"]
    assigned_poi_count: int


class SamplePOIDTO(BaseModel):
    """Compact representation of a POI in the inspection corpus."""

    id: str
    name: str | None
    attributes: dict[str, str]
    origin: Literal["csv_sample", "calibration_probe", "custom"]


class CalibrationSummaryDTO(BaseModel):
    """High-level metrics comparing expert inputs, discoveries, and calibration."""

    expert_concept_count: int
    expert_root_count: int
    noise_token_count: int
    active_node_count: int
    dynamic_discovery_count: int
    auto_candidate_count: int
    auto_relation_count: int
    corpus_poi_count: int
    classified_poi_count: int
    unclassified_poi_count: int
    early_stopped_count: int
    leaf_descended_count: int


class CalibrationInspectionResponse(BaseModel):
    """Full payload for the Expert Inputs, Automatic Discoveries & Calibration page."""

    params: CalibrationParamsDTO
    summary: CalibrationSummaryDTO
    expert_concepts: list[OntologyConceptDTO]
    dynamic_discoveries: list[DynamicDiscoveryDTO]
    auto_candidates: list[AutoTermCandidateDTO]
    auto_relations: list[AutoRelationHypothesisDTO]
    active_taxonomy_nodes: list[TaxonomyNodeSummaryDTO]
    decisions: list[POIDecisionDTO]
    corpus_pois: list[SamplePOIDTO]


def _build_calibration_probe_pois() -> list[tuple[POI, Literal["csv_sample", "calibration_probe"]]]:
    """Combine repository CSV sample POIs with multi-attribute calibration probes."""

    entries: list[tuple[POI, Literal["csv_sample", "calibration_probe"]]] = [
        (poi, "csv_sample") for poi in MockPOIAdapter().load()
    ]

    probes = [
        POI(
            id="CAL_01",
            name="Hasan'ın Yeri",
            attributes={},
        ),
        POI(
            id="CAL_02",
            name="Hamsici Osman'ın Yeri",
            attributes={
                "menu": "Hamsi tava, hamsili pilav, mısır ekmeği, mevsim salata",
                "description": "Karadeniz usulü taze günlük balık çeşitleri",
            },
        ),
        POI(
            id="CAL_03",
            name="Karadeniz Balık Sofrası",
            attributes={
                "menu": "Levrek ızgara, çupra, kalamar tava, karides güveç",
                "cuisine": "seafood",
            },
        ),
        POI(
            id="CAL_04",
            name="Anadolu Mantıcı Lokantası",
            attributes={"description": "El açması Kayseri mantısı ve ev yemekleri"},
        ),
        POI(
            id="CAL_05",
            name="Sarıyer Mantıcı Restoranı",
            attributes={"menu": "Tepsi mantısı, çıtır mantı, mercimek çorbası"},
        ),
        POI(
            id="CAL_06",
            name="Ev Mantıcı Sofrası",
            attributes={"description": "Günlük taze ev mantısı"},
        ),
        POI(
            id="CAL_07",
            name="Meşhur Kumpirci Lokantası",
            attributes={"menu": "Kaşarlı kumpir, waffle, soğuk içecek"},
        ),
        POI(
            id="CAL_08",
            name="Ortaköy Kumpirci Restoran",
            attributes={"menu": "Özel kumpir, salata bar"},
        ),
        POI(
            id="CAL_09",
            name="Sahil Kumpirci Sofrası",
            attributes={"cuisine": "fast_food"},
        ),
        POI(
            id="CAL_10",
            name="Köşe Kahvecisi",
            attributes={
                "menu": "Filtre kahve, espresso, soğuk demleme, cheesecake",
                "cuisine": "cafe",
            },
        ),
        POI(
            id="CAL_11",
            name="Şifa Eczanesi",
            attributes={"services": "Reçeteli ilaç, dermokozmetik"},
        ),
        POI(
            id="CAL_12",
            name="Marmara Özel Sağlık Polikliniği",
            attributes={"services": "Dahiliye, çocuk sağlığı, kan tahlili"},
        ),
        POI(
            id="CAL_13",
            name="Boğaziçi Butik Otel",
            attributes={"amenities": "Kahvaltı dahil, deniz manzaralı oda"},
        ),
        POI(
            id="CAL_14",
            name="Merkez Unverified Mekan",
            attributes={"cuisine": "turkish_restaurant"},
        ),
    ]
    entries.extend((poi, "calibration_probe") for poi in probes)
    return entries


def _compute_concept_depths(specs: tuple[OntologyConceptSpec, ...]) -> dict[str, int]:
    """Compute 1-based tree depth for each ontology concept."""

    parent_map = {spec.id: spec.parent_id for spec in specs}
    depths: dict[str, int] = {}

    def _depth(cid: str) -> int:
        if cid in depths:
            return depths[cid]
        pid = parent_map.get(cid)
        if pid is None:
            depths[cid] = 1
        else:
            depths[cid] = _depth(pid) + 1
        return depths[cid]

    for spec in specs:
        _depth(spec.id)
    return depths


def _apply_confidence_overrides(
    specs: tuple[OntologyConceptSpec, ...],
    overrides: dict[str, float],
) -> tuple[OntologyConceptSpec, ...]:
    """Return ontology specs with clamped per-concept confidence overrides applied."""

    if not overrides:
        return specs
    updated: list[OntologyConceptSpec] = []
    for spec in specs:
        if spec.id in overrides:
            val = max(0.05, min(0.99, float(overrides[spec.id])))
            updated.append(replace(spec, min_descent_confidence=val))
        else:
            updated.append(spec)
    return tuple(updated)


def run_calibration_inspection(
    request: CalibrationRunRequest | None = None,
) -> CalibrationInspectionResponse:
    """Execute the hybrid inducer and unsupervised extractors for UI inspection."""

    req = request or CalibrationRunRequest()
    params = req.params

    base_entries = _build_calibration_probe_pois()
    custom_entries: list[tuple[POI, Literal["custom"]]] = [
        (
            POI(id=item.id, name=item.name, attributes=dict(item.attributes)),
            "custom",
        )
        for item in req.custom_pois
    ]
    all_entries = [*base_entries, *custom_entries]
    pois = [poi for poi, _ in all_entries]
    pois_by_id = {poi.id: poi for poi in pois}

    effective_specs = _apply_confidence_overrides(
        TURKIYE_ONTOLOGY_SPECS,
        params.concept_confidence_overrides,
    )
    depths = _compute_concept_depths(effective_specs)
    default_thresholds = {
        spec.id: spec.min_descent_confidence for spec in TURKIYE_ONTOLOGY_SPECS
    }

    inducer = KnowledgeGuidedHybridInducer(
        specs=effective_specs,
        prune_empty_branches=params.prune_empty_branches,
        min_dynamic_support=params.min_dynamic_support,
        allow_unverified_cuisine=params.allow_unverified_cuisine,
        secondary_branch_ratio=params.secondary_branch_ratio,
    )

    base_decisions = [
        decision for poi in pois for decision in inducer.classify_poi(poi)
    ]
    dynamic_nodes, dynamic_edges, reassigned = inducer._induce_dynamic_subtypes(
        base_decisions,
        pois_by_id,
    )
    taxonomy = inducer.induce_from_pois(pois)

    # Map dynamic discoveries with support details
    dynamic_support_pois: dict[str, list[str]] = {}
    for dec in reassigned:
        if dec.category_id in dynamic_edges:
            dynamic_support_pois.setdefault(dec.category_id, []).append(
                dec.poi_name or dec.poi_id
            )

    dynamic_discoveries = [
        DynamicDiscoveryDTO(
            id=node.id,
            label=node.label,
            parent_id=dynamic_edges[node.id],
            parent_label=inducer.specs_by_id[dynamic_edges[node.id]].label,
            support_count=len(dynamic_support_pois.get(node.id, [])),
            supporting_pois=dynamic_support_pois.get(node.id, []),
        )
        for node in dynamic_nodes
    ]

    # Unsupervised automatic discovery extractors
    ngram_extractor = NameNgramCandidateExtractor(min_support=params.ngram_min_support)
    morph_extractor = MorphologicalPhraseCandidateExtractor(
        min_support=params.ngram_min_support
    )
    ngram_candidates = ngram_extractor.extract(pois)
    morph_candidates = morph_extractor.extract(pois)

    auto_candidates: list[AutoTermCandidateDTO] = []
    for cand in ngram_candidates[:20]:
        auto_candidates.append(
            AutoTermCandidateDTO(
                id=cand.id,
                label=cand.label,
                support_count=len(cand.poi_ids),
                method="ngram",
                sample_poi_names=[
                    pois_by_id[pid].name or pid for pid in cand.poi_ids[:4] if pid in pois_by_id
                ],
            )
        )
    for cand in morph_candidates[:20]:
        auto_candidates.append(
            AutoTermCandidateDTO(
                id=cand.id,
                label=cand.label,
                support_count=len(cand.poi_ids),
                method="morphological",
                sample_poi_names=[
                    pois_by_id[pid].name or pid for pid in cand.poi_ids[:4] if pid in pois_by_id
                ],
            )
        )

    # Unsupervised relation hypotheses from morphological candidates
    auto_relations: list[AutoRelationHypothesisDTO] = []
    if len(morph_candidates) >= 2:
        candidate_labels = {c.id: c.label for c in morph_candidates}
        support_proposer = SupportSubsumptionProposer(min_support=params.ngram_min_support)
        lexical_proposer = LexicalHeadSubsumptionProposer(
            min_support=params.ngram_min_support
        )
        for rel in support_proposer.propose(morph_candidates)[:15]:
            auto_relations.append(
                AutoRelationHypothesisDTO(
                    parent_label=candidate_labels.get(rel.parent_candidate_id, rel.parent_candidate_id),
                    child_label=candidate_labels.get(rel.child_candidate_id, rel.child_candidate_id),
                    relation_type="subsumption",
                    score=round(float(rel.parent_given_child), 3),
                    proposer="support_subsumption",
                )
            )
        for rel in lexical_proposer.propose(morph_candidates)[:15]:
            auto_relations.append(
                AutoRelationHypothesisDTO(
                    parent_label=candidate_labels.get(rel.parent_candidate_id, rel.parent_candidate_id),
                    child_label=candidate_labels.get(rel.child_candidate_id, rel.child_candidate_id),
                    relation_type="lexical_head_is_a",
                    score=round(float(rel.parent_given_child), 3),
                    proposer="lexical_head",
                )
            )

    # Active taxonomy summary
    parent_by_node = {edge.child_id: edge.parent_id for edge in taxonomy.edges}
    assignment_counts: dict[str, int] = {}
    for assignment in taxonomy.assignments:
        assignment_counts[assignment.category_id] = (
            assignment_counts.get(assignment.category_id, 0) + 1
        )
    dynamic_id_set = {node.id for node in dynamic_nodes}
    active_taxonomy_nodes = [
        TaxonomyNodeSummaryDTO(
            id=node.id,
            label=node.label,
            parent_id=parent_by_node.get(node.id),
            origin="dynamic" if node.id in dynamic_id_set else "expert",
            assigned_poi_count=assignment_counts.get(node.id, 0),
        )
        for node in taxonomy.nodes
    ]

    # Decisions DTOs
    decisions_dto: list[POIDecisionDTO] = []
    early_stopped_count = 0
    leaf_descended_count = 0
    classified_poi_ids: set[str] = set()

    for dec in reassigned:
        classified_poi_ids.add(dec.poi_id)
        if dec.stopping_reason == "stopped_at_supported_ancestor":
            early_stopped_count += 1
        else:
            leaf_descended_count += 1

        poi_obj = pois_by_id.get(dec.poi_id)
        attrs = (
            {k: str(v) for k, v in poi_obj.attributes.items()}
            if poi_obj is not None
            else {}
        )
        decisions_dto.append(
            POIDecisionDTO(
                poi_id=dec.poi_id,
                poi_name=dec.poi_name,
                category_id=dec.category_id,
                category_path=list(dec.category_path),
                confidence=round(dec.confidence, 3),
                stopping_reason=dec.stopping_reason,
                is_dynamic_discovery=dec.category_id in dynamic_id_set,
                attributes=attrs,
                evidence=[
                    EvidenceSignalDTO(
                        field=ev.field,
                        source=ev.source,
                        matched_text=ev.matched_text,
                        concept_id=ev.concept_id,
                        weight=round(ev.weight, 3),
                        reason=ev.reason,
                    )
                    for ev in dec.evidence
                ],
            )
        )

    expert_concepts_dto = [
        OntologyConceptDTO(
            id=spec.id,
            label=spec.label,
            parent_id=spec.parent_id,
            depth=depths[spec.id],
            keywords=list(spec.keywords),
            attribute_keywords=list(spec.attribute_keywords),
            agentive_stems=list(spec.agentive_stems),
            min_descent_confidence=round(spec.min_descent_confidence, 2),
            default_min_descent_confidence=round(default_thresholds[spec.id], 2),
        )
        for spec in effective_specs
    ]

    corpus_pois_dto = [
        SamplePOIDTO(
            id=poi.id,
            name=poi.name,
            attributes={k: str(v) for k, v in poi.attributes.items()},
            origin=origin,
        )
        for poi, origin in all_entries
    ]

    summary = CalibrationSummaryDTO(
        expert_concept_count=len(effective_specs),
        expert_root_count=sum(1 for s in effective_specs if s.parent_id is None),
        noise_token_count=len(NOISE_TOKENS),
        active_node_count=len(active_taxonomy_nodes),
        dynamic_discovery_count=len(dynamic_discoveries),
        auto_candidate_count=len(auto_candidates),
        auto_relation_count=len(auto_relations),
        corpus_poi_count=len(pois),
        classified_poi_count=len(classified_poi_ids),
        unclassified_poi_count=len(pois) - len(classified_poi_ids),
        early_stopped_count=early_stopped_count,
        leaf_descended_count=leaf_descended_count,
    )

    return CalibrationInspectionResponse(
        params=params,
        summary=summary,
        expert_concepts=expert_concepts_dto,
        dynamic_discoveries=dynamic_discoveries,
        auto_candidates=auto_candidates,
        auto_relations=auto_relations,
        active_taxonomy_nodes=active_taxonomy_nodes,
        decisions=decisions_dto,
        corpus_pois=corpus_pois_dto,
    )
