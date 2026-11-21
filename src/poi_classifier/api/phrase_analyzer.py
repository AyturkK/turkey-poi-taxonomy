"""Live interactive Turkish phrase morpho-syntactic & semantic analyzer API service."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, Field

from poi_classifier.api.experiment_lab import (
    SignalTraceItemDTO,
    list_archive_partitions,
)
from poi_classifier.benchmark import DEFAULT_ARCHIVE
from poi_classifier.data.anythingpoi_turkey import AnythingPOITurkeyAdapter
from poi_classifier.data.mock_poi_adapter import MockPOIAdapter
from poi_classifier.domain.concept_discovery import (
    ConceptFrameType,
    PatternDiscoveryRole,
    SeedConceptDefinition,
    TaxonomyAction,
    TurkishConceptDiscoveryEngine,
)
from poi_classifier.domain.custom_ontology_store import CustomOntologyStore
from poi_classifier.domain.turkiye_ontology import TURKIYE_ONTOLOGY_SPECS
from poi_classifier.domain.turkish_morphosyntax import (
    CompoundNPAndContextResolver,
    DEFAULT_TURKISH_MORPHOSYNTAX,
    PHRASE_ROLE_LABELS_TR,
    PhraseAnalysisResult,
    PhraseConstituent,
)
from poi_classifier.hierarchy.evidence_classifier import (
    EvidenceSignal,
    KnowledgeGuidedHybridInducer,
    POIClassificationDecision,
)
from poi_classifier.models import AttributeObservation, POI

_SINGLETON_INDUCER: KnowledgeGuidedHybridInducer | None = None
_SINGLETON_INDUCER_NO_MORPHOSYNTAX: KnowledgeGuidedHybridInducer | None = None

ROLE_LABELS_TR: dict[str, str] = PHRASE_ROLE_LABELS_TR

_ALTERNATIVE_STATUS_LABELS: dict[str, str] = {
    "primary": "Birincil Anlam",
    "secondary_branch": "Çoklu Kategori Dalı",
    "soft_alternative": "Alternatif Yorum",
    "suppressed_candidate": "Bastırılan / Elenen Aday",
}


class PhraseAnalyzeRequest(BaseModel):
    """Input payload for live Turkish POI/phrase semantic inspection."""

    text: str = Field(default="", max_length=240)
    menu: str = Field(default="", max_length=400)
    reviews: str = Field(default="", max_length=400)
    website: str = Field(default="", max_length=200)


class WordHypothesisDTO(BaseModel):
    """One Layer-2 scored morphological & sense hypothesis for a single token."""

    chain: str
    annotated_chain: str
    lemma: str
    pos: str
    head_role: str
    morphotactic_prob: float
    economy_prior: float
    combined_word_prob: float
    sense_label: str | None = None
    concept_id: str | None = None
    is_typo_corrected: bool = False


class TokenLayerInspectionDTO(BaseModel):
    """Full Layer 1 -> 2 -> 3 -> 4 inspection trace for a single word."""

    token_index: int
    raw_token: str
    normalized_token: str
    layer1_segmentations: list[str] = Field(default_factory=list)
    layer2_hypotheses: list[WordHypothesisDTO] = Field(default_factory=list)
    layer3_role: str
    layer3_role_label: str
    layer3_multiplier: float
    layer3_explanation: str = ""
    layer4_typo_corrected: bool = False


class ConstituentTraceDTO(BaseModel):
    """One grouped Layer-3 syntactic constituent (e.g. Proper Entity, Compound Head)."""

    start_token_index: int
    end_token_index: int
    raw_text: str
    decomposition: str
    constituent_role: str
    role_label: str
    multiplier: float
    is_typo_corrected: bool = False
    explanation: str = ""


class AlternativeInterpretationDTO(BaseModel):
    """One ranked semantic interpretation (primary, multi-label, soft, or suppressed)."""

    rank: int
    category_id: str
    category_path: list[str]
    confidence: float
    status: Literal[
        "primary",
        "secondary_branch",
        "soft_alternative",
        "suppressed_candidate",
    ]
    status_label: str
    summary: str
    rationale: str
    evidence: list[SignalTraceItemDTO] = Field(default_factory=list)


class PhraseInterpretationDTO(BaseModel):
    """Whole-phrase compositional semantic synthesis ('what does the phrase mean as a whole?')."""

    status: Literal["empty", "resolved", "ambiguous", "abstain"]
    entity_names: list[str] = Field(default_factory=list)
    location_qualifiers: list[str] = Field(default_factory=list)
    concept_heads: list[str] = Field(default_factory=list)
    suppressed_parts: list[str] = Field(default_factory=list)
    structure_formula: str = ""
    holistic_meaning: str = ""
    primary_category_path: list[str] = Field(default_factory=list)
    primary_confidence: float | None = None
    stopping_reason: str = ""


class ParseBranchDTO(BaseModel):
    """One Stage-1 grammatical bracketing / sense branch with extracted patterns."""

    branch_id: str
    rank: int
    branch_kind: str
    structural_label: str
    bracketed_formula: str
    constituents: list[ConstituentTraceDTO] = Field(default_factory=list)
    candidate_patterns: list[str] = Field(default_factory=list)
    primary_pattern: str
    category_id: str | None = None
    category_path: list[str] = Field(default_factory=list)
    structural_prior: float
    contextual_score: float
    is_primary_branch: bool = False
    explanation: str = ""
    semantic_readings: list[str] = Field(default_factory=list)
    tamlayan_text: str = ""
    tamlanan_text: str = ""
    tree_brackets: str = ""
    grammar_rule: str = ""


class PhraseAnalyzeResponse(BaseModel):
    """Complete real-time analysis output for the interactive Turkish Phrase Analyzer."""

    raw_text: str
    elapsed_ms: float
    interpretation: PhraseInterpretationDTO
    constituents: list[ConstituentTraceDTO] = Field(default_factory=list)
    parse_branches: list[ParseBranchDTO] = Field(default_factory=list)
    alternatives: list[AlternativeInterpretationDTO] = Field(default_factory=list)
    token_layers: list[TokenLayerInspectionDTO] = Field(default_factory=list)
    signals: list[SignalTraceItemDTO] = Field(default_factory=list)


_CUSTOM_ONTOLOGY_STORE = CustomOntologyStore()


def _rebuild_live_engines() -> None:
    """Rebuild live hybrid inducer & discovery engine whenever expert-approved concepts change."""
    global _SINGLETON_INDUCER, _SINGLETON_INDUCER_NO_MORPHOSYNTAX, _SINGLETON_DISCOVERY_ENGINE
    _SINGLETON_INDUCER_NO_MORPHOSYNTAX = None
    custom_list = _CUSTOM_ONTOLOGY_STORE.definitions()
    if not custom_list:
        _SINGLETON_INDUCER = KnowledgeGuidedHybridInducer(
            min_dynamic_support=None,
            calibrate_cues=False,
        )
        _SINGLETON_DISCOVERY_ENGINE = TurkishConceptDiscoveryEngine()
        return

    merged_specs = _CUSTOM_ONTOLOGY_STORE.merged_specs(TURKIYE_ONTOLOGY_SPECS)
    inducer = KnowledgeGuidedHybridInducer(
        specs=merged_specs,
        min_dynamic_support=None,
        calibrate_cues=False,
    )
    _SINGLETON_INDUCER = inducer
    _SINGLETON_DISCOVERY_ENGINE = TurkishConceptDiscoveryEngine(
        specs=TURKIYE_ONTOLOGY_SPECS,
        custom_concepts=custom_list,
        resolver=inducer.morphosyntax,
    )


def _get_inducer() -> KnowledgeGuidedHybridInducer:
    global _SINGLETON_INDUCER
    if _SINGLETON_INDUCER is None:
        _rebuild_live_engines()
    assert _SINGLETON_INDUCER is not None
    return _SINGLETON_INDUCER


def _get_inducer_without_morphosyntax() -> KnowledgeGuidedHybridInducer:
    """Return a cached ablation inducer with Layer-3 morphosyntax disabled, sharing live specs."""
    global _SINGLETON_INDUCER_NO_MORPHOSYNTAX
    if _SINGLETON_INDUCER_NO_MORPHOSYNTAX is None:
        live = _get_inducer()
        _SINGLETON_INDUCER_NO_MORPHOSYNTAX = KnowledgeGuidedHybridInducer(
            specs=tuple(live.specs_by_id.values()),
            min_dynamic_support=None,
            calibrate_cues=False,
            use_morphosyntax_resolver=False,
        )
    return _SINGLETON_INDUCER_NO_MORPHOSYNTAX


def _concept_path(
    inducer: KnowledgeGuidedHybridInducer,
    concept_id: str,
) -> list[str]:
    spec = inducer.specs_by_id.get(concept_id)
    if spec is None:
        return [concept_id]
    chain: list[str] = []
    cur = spec
    while cur is not None:
        chain.append(cur.label)
        cur = (
            inducer.specs_by_id.get(cur.parent_id)
            if cur.parent_id is not None
            else None
        )
    chain.reverse()
    return chain


def _to_signal_dto(sig: EvidenceSignal) -> SignalTraceItemDTO:
    return SignalTraceItemDTO(
        field=sig.field,
        source=sig.source,
        matched_text=sig.matched_text,
        concept_id=sig.concept_id,
        weight=round(sig.weight, 3),
        reason=sig.reason,
    )


def _build_interpretation(
    text: str,
    analysis: PhraseAnalysisResult,
    decisions: list[POIClassificationDecision],
    alternatives: list[AlternativeInterpretationDTO],
) -> PhraseInterpretationDTO:
    if not text.strip():
        return PhraseInterpretationDTO(
            status="empty",
            holistic_meaning="Çözümleme için bir Türkçe mekân adı veya ifade yazmaya başlayın.",
        )

    entities: list[str] = []
    locations: list[str] = []
    heads: list[str] = []
    suppressed: list[str] = []
    formula_parts: list[str] = []

    primary_head_const = None
    for const in analysis.constituents:
        lbl = ROLE_LABELS_TR.get(const.constituent_role, const.constituent_role)
        formula_parts.append(f"[{const.decomposition} ({lbl})]")
        if const.constituent_role in {
            "PROPER_ENTITY",
            "PROPER_ACRONYM",
            "TITLED_PERSON",
        }:
            entities.append(const.raw_text)
        elif const.constituent_role == "LOCATION_QUALIFIER":
            locations.append(const.raw_text)
        elif const.constituent_role == "SUPPRESSED_POSSESSOR_MODIFIER":
            suppressed.append(const.raw_text)
        elif const.constituent_role in {
            "CONCEPT_HEAD",
            "COMPOUND_CONCEPT_HEAD",
            "TRANSPARENT_CONTAINER_HEAD",
            "GOVERNING_DOMAIN_MODIFIER",
            "ADDRESS_HEAD",
        }:
            heads.append(const.raw_text)
            if const.constituent_role in {
                "COMPOUND_CONCEPT_HEAD",
                "CONCEPT_HEAD",
                "ADDRESS_HEAD",
            }:
                primary_head_const = const

    structure_formula = " + ".join(formula_parts)

    if not decisions:
        if entities and not heads:
            meaning = (
                f"'{', '.join(entities)}' şu aşamada yalnızca özel ad / kişi adı olarak "
                "görünüyor; mekân türünü belirten bir kavram başı henüz yok (sistem çekinir)."
            )
        elif locations and not heads:
            meaning = (
                f"'{', '.join(locations)}' yalnızca coğrafi yer belirteci olarak algılandı; "
                "bir mekân türü eşleşmediği için sistem çekinir."
            )
        else:
            meaning = (
                "İfadede bilinen bir mekân başı, tamlama veya alan kanıtı henüz oluşmadı; "
                "yanlış atama yapmamak için sistem güvenli çekinme (abstain) durumundadır."
            )
        return PhraseInterpretationDTO(
            status="abstain",
            entity_names=entities,
            location_qualifiers=locations,
            concept_heads=heads,
            suppressed_parts=suppressed,
            structure_formula=structure_formula,
            holistic_meaning=meaning,
            stopping_reason="unassigned",
        )

    top = decisions[0]
    leaf_label = top.category_path[-1]
    soft_alt_count = sum(1 for a in alternatives if a.status == "soft_alternative")
    is_ambiguous = len(decisions) > 1 or (top.confidence < 0.70 and soft_alt_count > 0)

    segments: list[str] = []
    if locations:
        segments.append(f"'{', '.join(locations)}' konumunda yer alan")
    if entities:
        segments.append(f"özel adı '{', '.join(entities)}' olan")

    if primary_head_const is not None and primary_head_const.explanation:
        head_clause = (
            f"'{leaf_label}' kategorisindeki mekân/kurum "
            f"({primary_head_const.decomposition} — {primary_head_const.explanation})"
        )
    elif heads:
        head_clause = f"'{leaf_label}' ({', '.join(heads)}) alanında faaliyet gösteren mekân"
    else:
        head_clause = f"'{leaf_label}' kategorisinde değerlendirilen mekân"

    if segments:
        meaning = f"{', '.join(segments)}, {head_clause}."
    else:
        meaning = f"Doğrudan {head_clause}."

    if suppressed:
        meaning += (
            f" Solundaki '{', '.join(suppressed)}' ifadesi asıl mekân başı önünde "
            "aidiyet/özel ad tamlayanı olarak bastırıldı."
        )
    if len(decisions) > 1:
        other_paths = ", ".join(" › ".join(d.category_path) for d in decisions[1:])
        meaning += f" Çoklu işlev nedeniyle ek dal olarak '{other_paths}' da etkin."
    elif soft_alt_count > 0 and top.confidence < 0.70:
        meaning += " İfade birden fazla yerel yoruma açık olduğu için alternatifler aşağıda sıralandı."

    return PhraseInterpretationDTO(
        status="ambiguous" if is_ambiguous else "resolved",
        entity_names=entities,
        location_qualifiers=locations,
        concept_heads=heads,
        suppressed_parts=suppressed,
        structure_formula=structure_formula,
        holistic_meaning=meaning[0].upper() + meaning[1:],
        primary_category_path=list(top.category_path),
        primary_confidence=round(top.confidence, 3),
        stopping_reason=top.stopping_reason,
    )


def _build_alternatives(
    inducer: KnowledgeGuidedHybridInducer,
    analysis: PhraseAnalysisResult,
    decisions: list[POIClassificationDecision],
    signals: list[EvidenceSignal],
) -> list[AlternativeInterpretationDTO]:
    items: list[AlternativeInterpretationDTO] = []
    seen_cids: set[str] = set()

    # 1. Active classifier decisions (primary + secondary multi-label branches)
    for idx, dec in enumerate(decisions):
        seen_cids.add(dec.category_id)
        status: Literal[
            "primary",
            "secondary_branch",
            "soft_alternative",
            "suppressed_candidate",
        ] = "primary" if idx == 0 else "secondary_branch"
        leaf = dec.category_path[-1]
        summary = (
            f"Sistem bu ifadeyi öncelikli olarak '{leaf}' kategorisi altında değerlendiriyor."
            if idx == 0
            else f"İfade ikinci bir işlev olarak '{leaf}' dalını da güçlü biçimde destekliyor."
        )
        rationale = (
            "En yüksek bileşik kanıt ve sözdizimsel baş teyidi."
            if idx == 0
            else "İkincil dal eşiği geçildi (çoklu kategori ataması)."
        )
        items.append(
            AlternativeInterpretationDTO(
                rank=len(items) + 1,
                category_id=dec.category_id,
                category_path=list(dec.category_path),
                confidence=round(dec.confidence, 3),
                status=status,
                status_label=_ALTERNATIVE_STATUS_LABELS[status],
                summary=summary,
                rationale=rationale,
                evidence=[_to_signal_dto(s) for s in dec.evidence],
            )
        )

    # 2. Non-winning evidence signals (soft idiom alternatives & suppressed possessors)
    by_cid: dict[str, list[EvidenceSignal]] = defaultdict(list)
    for sig in signals:
        if sig.concept_id in seen_cids:
            continue
        # Skip direct ancestors of an already-emitted primary/secondary decision
        if any(
            sig.concept_id in inducer.ancestors_by_id.get(active_cid, ())
            for active_cid in seen_cids
        ):
            continue
        by_cid[sig.concept_id].append(sig)

    extra_candidates: list[tuple[float, str, list[EvidenceSignal]]] = []
    for cid, cid_sigs in by_cid.items():
        max_w = max(s.weight for s in cid_sigs)
        extra_candidates.append((max_w, cid, cid_sigs))
    extra_candidates.sort(key=lambda item: (-item[0], item[1]))

    for max_w, cid, cid_sigs in extra_candidates:
        if cid in seen_cids:
            continue
        seen_cids.add(cid)
        path = _concept_path(inducer, cid)
        is_suppressed = all(
            "discounted" in s.reason.lower() or s.weight <= 0.35 for s in cid_sigs
        )
        status = "suppressed_candidate" if is_suppressed else "soft_alternative"
        top_sig = max(cid_sigs, key=lambda s: s.weight)
        if is_suppressed:
            summary = (
                f"'{top_sig.matched_text}' sözcüğü tek başına '{path[-1]}' çağrıştırsa da "
                "cümle bütünündeki sağ-başlı tamlama nedeniyle elendi."
            )
        else:
            summary = (
                f"Bağlama veya ek gözlemlere bağlı olarak '{path[-1]}' yorumu da mümkün."
            )
        items.append(
            AlternativeInterpretationDTO(
                rank=len(items) + 1,
                category_id=cid,
                category_path=path,
                confidence=round(max_w, 3),
                status=status,
                status_label=_ALTERNATIVE_STATUS_LABELS[status],
                summary=summary,
                rationale=top_sig.reason,
                evidence=[_to_signal_dto(s) for s in cid_sigs],
            )
        )

    # 3. Stage-1 grammatical/semantic parse branch interpretations not yet listed
    for branch in analysis.parse_branches:
        branch_cids = (
            list(branch.candidate_concept_ids)
            if branch.candidate_concept_ids
            else ([branch.target_concept_id] if branch.target_concept_id else [])
        )
        for reading_idx, cid in enumerate(branch_cids):
            if cid not in inducer.specs_by_id:
                continue
            if cid in seen_cids or any(
                cid in inducer.ancestors_by_id.get(active_cid, ())
                for active_cid in seen_cids
            ):
                continue
            seen_cids.add(cid)
            path = _concept_path(inducer, cid)
            reading_note = (
                branch.semantic_readings[reading_idx]
                if reading_idx < len(branch.semantic_readings)
                else branch.explanation
            )
            conf_val = round(max(0.45, branch.contextual_score - 0.14 * reading_idx), 3)
            items.append(
                AlternativeInterpretationDTO(
                    rank=len(items) + 1,
                    category_id=cid,
                    category_path=path,
                    confidence=conf_val,
                    status="soft_alternative",
                    status_label=_ALTERNATIVE_STATUS_LABELS["soft_alternative"],
                    summary=(
                        f"Aşama-1 dal okuması ({branch.structural_label}): "
                        f"{branch.bracketed_formula} üzerinden '{path[-1]}' yorumu."
                    ),
                    rationale=reading_note or branch.explanation,
                    evidence=[],
                )
            )

    # 4. Secondary polysemous word-sense hypotheses from Layer 2 (e.g. Dondurmacı -> industrial)
    for tok in analysis.tokens:
        for hyp in tok.hypotheses[1:4]:
            if (
                hyp.sense is None
                or hyp.sense.concept_id is None
                or hyp.combined_word_prob < 0.12
            ):
                continue
            cid = hyp.sense.concept_id
            if cid in seen_cids or any(
                cid in inducer.ancestors_by_id.get(active_cid, ())
                for active_cid in seen_cids
            ):
                continue
            seen_cids.add(cid)
            path = _concept_path(inducer, cid)
            items.append(
                AlternativeInterpretationDTO(
                    rank=len(items) + 1,
                    category_id=cid,
                    category_path=path,
                    confidence=round(hyp.combined_word_prob, 3),
                    status="soft_alternative",
                    status_label=_ALTERNATIVE_STATUS_LABELS["soft_alternative"],
                    summary=(
                        f"'{tok.raw_token}' kelimesinin ikincil morfolojik/anlam okuması "
                        f"('{hyp.sense.label}') üzerinden '{path[-1]}' olasılığı."
                    ),
                    rationale=(
                        f"Katman 2 hipotezi: {hyp.format_chain(include_functions=True)} "
                        f"(olasılık={hyp.combined_word_prob:.2f})"
                    ),
                    evidence=[],
                )
            )

    return items


def _to_constituent_dto(c: PhraseConstituent) -> ConstituentTraceDTO:
    return ConstituentTraceDTO(
        start_token_index=c.start_token_index,
        end_token_index=c.end_token_index,
        raw_text=c.raw_text,
        decomposition=c.decomposition,
        constituent_role=c.constituent_role,
        role_label=ROLE_LABELS_TR.get(c.constituent_role, c.constituent_role),
        multiplier=c.role_weight_multiplier,
        is_typo_corrected=c.is_typo_corrected,
        explanation=c.explanation,
    )


def _matches_decision_branch(
    inducer: KnowledgeGuidedHybridInducer,
    branch_cid: str | None,
    dec_cid: str,
) -> bool:
    if branch_cid is None:
        return False
    return bool(
        branch_cid == dec_cid
        or dec_cid in inducer.ancestors_by_id.get(branch_cid, ())
        or branch_cid in inducer.ancestors_by_id.get(dec_cid, ())
    )


def _build_parse_branch_dtos(
    inducer: KnowledgeGuidedHybridInducer,
    analysis: PhraseAnalysisResult,
    decisions: list[POIClassificationDecision],
) -> list[ParseBranchDTO]:
    if not analysis.parse_branches:
        return []
    top_dec = decisions[0] if decisions else None
    scored_rows: list[tuple[float, float, int, ParseBranchDTO]] = []
    for orig_idx, b in enumerate(analysis.parse_branches):
        cat_id = b.target_concept_id if b.target_concept_id in inducer.specs_by_id else None
        cat_path = _concept_path(inducer, cat_id) if cat_id is not None else []
        ctx_score = b.contextual_score
        matched_dec = next(
            (d for d in decisions if _matches_decision_branch(inducer, cat_id, d.category_id)),
            None,
        )
        if matched_dec is not None:
            if top_dec is not None and matched_dec is top_dec:
                # Preserve Stage-1 ordering within branches sharing the winning category,
                # while lifting a context-flipped winner above losing categories.
                ctx_score = max(
                    ctx_score,
                    round(
                        min(
                            0.98,
                            matched_dec.confidence + (0.04 if b.is_primary_branch else 0.02),
                        ),
                        3,
                    ),
                )
            else:
                ctx_score = max(ctx_score, round(matched_dec.confidence, 3))
        dto = ParseBranchDTO(
            branch_id=b.branch_id,
            rank=orig_idx + 1,
            branch_kind=b.branch_kind,
            structural_label=b.structural_label,
            bracketed_formula=b.bracketed_formula,
            constituents=[_to_constituent_dto(c) for c in b.constituents],
            candidate_patterns=list(b.candidate_patterns),
            primary_pattern=b.primary_pattern,
            category_id=cat_id,
            category_path=cat_path,
            structural_prior=b.structural_prior,
            contextual_score=ctx_score,
            is_primary_branch=False,
            explanation=b.explanation,
            semantic_readings=list(b.semantic_readings),
            tamlayan_text=b.tamlayan_text,
            tamlanan_text=b.tamlanan_text,
            tree_brackets=b.tree_brackets,
            grammar_rule=b.grammar_rule,
        )
        scored_rows.append((-ctx_score, -b.structural_prior, orig_idx, dto))

    scored_rows.sort(key=lambda item: (item[0], item[1], item[2]))
    return [
        row[3].model_copy(
            update={"rank": idx + 1, "is_primary_branch": (idx == 0)}
        )
        for idx, row in enumerate(scored_rows)
    ]


def analyze_turkish_phrase(
    payload: PhraseAnalyzeRequest,
    *,
    resolver: CompoundNPAndContextResolver | None = None,
) -> PhraseAnalyzeResponse:
    """Run real-time 4-layer morpho-syntactic + compositional classification on one phrase."""

    t0 = perf_counter()
    raw_text = payload.text.strip()
    if not raw_text:
        return PhraseAnalyzeResponse(
            raw_text="",
            elapsed_ms=0.0,
            interpretation=PhraseInterpretationDTO(
                status="empty",
                holistic_meaning="Çözümleme için bir Türkçe mekân adı veya ifade yazmaya başlayın.",
            ),
        )

    inducer = _get_inducer()
    active_resolver = (
        resolver
        if resolver is not None
        else (inducer.morphosyntax or DEFAULT_TURKISH_MORPHOSYNTAX)
    )
    analysis = active_resolver.analyze_phrase(raw_text)

    obs: list[AttributeObservation] = []
    if payload.menu.strip():
        obs.append(
            AttributeObservation(
                key="menu", raw_value=payload.menu.strip(), source="live_input"
            )
        )
    if payload.reviews.strip():
        obs.append(
            AttributeObservation(
                key="reviews", raw_value=payload.reviews.strip(), source="live_input"
            )
        )
    if payload.website.strip():
        obs.append(
            AttributeObservation(
                key="website", raw_value=payload.website.strip(), source="live_input"
            )
        )

    poi = POI(id="live-phrase", name=raw_text, attribute_observations=tuple(obs))
    signals = inducer.extract_poi_evidence(poi)
    decisions = inducer._classify_from_signals(poi, signals)

    constituents = [_to_constituent_dto(c) for c in analysis.constituents]
    parse_branches = _build_parse_branch_dtos(inducer, analysis, decisions)

    token_layers: list[TokenLayerInspectionDTO] = []
    for tok in analysis.tokens:
        l1_segs = [
            s.format_chain()
            for s in active_resolver.wrapper.segmenter.segment_word(tok.raw_token)
        ]
        l2_hyps = [
            WordHypothesisDTO(
                chain=h.segmentation.format_chain(),
                annotated_chain=h.format_chain(include_functions=True),
                lemma=h.root_entry.lemma,
                pos=h.root_entry.pos,
                head_role=h.effective_head_role,
                morphotactic_prob=h.morphotactic_prob,
                economy_prior=h.economy_prior,
                combined_word_prob=h.combined_word_prob,
                sense_label=h.sense.label if h.sense is not None else None,
                concept_id=h.sense.concept_id if h.sense is not None else None,
                is_typo_corrected=h.segmentation.is_typo_corrected,
            )
            for h in tok.hypotheses[:5]
        ]
        sel = tok.selected_hypothesis
        token_layers.append(
            TokenLayerInspectionDTO(
                token_index=tok.token_index,
                raw_token=tok.raw_token,
                normalized_token=tok.normalized_token,
                layer1_segmentations=l1_segs,
                layer2_hypotheses=l2_hyps,
                layer3_role=tok.phrase_role,
                layer3_role_label=ROLE_LABELS_TR.get(tok.phrase_role, tok.phrase_role),
                layer3_multiplier=tok.role_weight_multiplier,
                layer3_explanation=tok.role_explanation,
                layer4_typo_corrected=bool(
                    sel is not None and sel.segmentation.is_typo_corrected
                ),
            )
        )

    alternatives = _build_alternatives(inducer, analysis, decisions, signals)
    interpretation = _build_interpretation(raw_text, analysis, decisions, alternatives)
    elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)

    return PhraseAnalyzeResponse(
        raw_text=raw_text,
        elapsed_ms=elapsed_ms,
        interpretation=interpretation,
        constituents=constituents,
        parse_branches=parse_branches,
        alternatives=alternatives,
        token_layers=token_layers,
        signals=[_to_signal_dto(s) for s in signals],
    )


class CorpusDiscoveryRequest(BaseModel):
    """Input payload for corpus-level CYK distributional pattern & concept discovery."""

    source: Literal["manual", "anythingpoi"] = "manual"
    pois: list[str] = Field(default_factory=list, max_length=1000)
    partitions: list[str] = Field(default_factory=list)
    per_partition: int = Field(default=60, ge=5, le=400)
    max_pois: int = Field(default=360, ge=10, le=1000)
    seed: int = Field(default=42, ge=0, le=999999)
    min_support: int = Field(default=2, ge=2, le=50)
    include_known: bool = True


class DistributionalPatternDTO(BaseModel):
    """One discovered venue concept, domain modifier pattern, or proper-entity candidate."""

    pattern_key: str
    canonical_label: str
    normalized_pattern: str
    role: PatternDiscoveryRole
    role_label_tr: str
    support: int
    left_accessor_variety: int
    right_accessor_variety: int
    left_contexts: list[str] = Field(default_factory=list)
    right_contexts: list[str] = Field(default_factory=list)
    sample_pois: list[str] = Field(default_factory=list)
    is_known_in_ontology: bool
    is_common_dictionary_word: bool
    requires_expert_review: bool
    suggested_concept_id: str | None = None
    suggested_category_label: str | None = None
    possible_category_labels: list[str] = Field(default_factory=list)
    confidence: float
    rationale: str
    expert_review_note: str


class InducedConceptCategoryDTO(BaseModel):
    """One unified basic-level concept & induced taxonomy category proposal."""

    concept_lemma: str
    canonical_concept_label: str
    support: int
    paradigm_richness: int
    observed_frames: list[ConceptFrameType] = Field(default_factory=list)
    observed_frame_labels_tr: list[str] = Field(default_factory=list)
    has_agentive_specialization: bool
    agentive_surfaces: list[str] = Field(default_factory=list)
    focused_venue_heads: list[str] = Field(default_factory=list)
    compound_surfaces: list[str] = Field(default_factory=list)
    coordinated_siblings: list[str] = Field(default_factory=list)
    distinct_instance_count: int
    instance_contexts: list[str] = Field(default_factory=list)
    sample_pois: list[str] = Field(default_factory=list)
    taxonomy_action: TaxonomyAction
    taxonomy_action_label_tr: str
    proposed_concept_id: str
    proposed_category_label: str
    suggested_parent_id: str | None = None
    suggested_parent_label: str | None = None
    alternative_parent_labels: list[str] = Field(default_factory=list)
    existing_concept_id: str | None = None
    existing_category_label: str | None = None
    suggested_keywords: list[str] = Field(default_factory=list)
    suggested_agentive_stems: list[str] = Field(default_factory=list)
    confidence: float
    knowledge_summary: str
    granularity_rationale: str
    parent_induction_evidence: list[str] = Field(default_factory=list)
    expert_review_note: str


class CorpusDiscoveryResponse(BaseModel):
    """Corpus-level distributional discovery & concept induction proposals for expert review."""

    source: Literal["manual", "anythingpoi"] = "manual"
    selected_partitions: list[str] = Field(default_factory=list)
    sample_poi_names: list[str] = Field(default_factory=list)
    poi_count: int
    elapsed_ms: float
    proposals: list[DistributionalPatternDTO] = Field(default_factory=list)
    concept_paradigms: list[InducedConceptCategoryDTO] = Field(default_factory=list)


_SINGLETON_DISCOVERY_ENGINE: TurkishConceptDiscoveryEngine | None = None
_DISCOVERY_SAMPLE_CACHE: dict[
    tuple[str, tuple[str, ...], int, int], list[str]
] = {}
_MAX_DISCOVERY_CACHE = 16


def _get_discovery_engine() -> TurkishConceptDiscoveryEngine:
    global _SINGLETON_DISCOVERY_ENGINE
    if _SINGLETON_DISCOVERY_ENGINE is None:
        _SINGLETON_DISCOVERY_ENGINE = TurkishConceptDiscoveryEngine()
    return _SINGLETON_DISCOVERY_ENGINE


def _load_anythingpoi_discovery_names(
    *,
    partitions: list[str],
    per_partition: int,
    max_pois: int,
    seed: int,
    archive: Path = DEFAULT_ARCHIVE,
) -> tuple[list[str], list[str]]:
    """Sample POI names from AnythingPOI Turkey (cached; MockPOI fallback if archive absent)."""

    available = list_archive_partitions(archive)
    if not available:
        mock_names = [
            p.name.strip()
            for p in MockPOIAdapter().load()
            if p.name and p.name.strip()
        ]
        return mock_names[:max_pois], []

    selected = [p for p in partitions if p in available] if partitions else available
    if not selected:
        selected = available

    eff_per_partition = max(
        per_partition,
        (max_pois + len(selected) - 1) // len(selected),
    )
    cache_key = (str(archive.resolve()), tuple(sorted(selected)), eff_per_partition, seed)
    cached = _DISCOVERY_SAMPLE_CACHE.get(cache_key)
    if cached is None:
        adapter = AnythingPOITurkeyAdapter(archive)
        sampled = adapter.sample_per_partition(
            eff_per_partition,
            seed=seed,
            partitions=selected,
            columns=(),
        )
        # Interleave partitions round-robin so max_pois keeps balanced multi-partition coverage
        buckets = [
            [p.name.strip() for p in sampled.get(part, ()) if p.name and p.name.strip()]
            for part in selected
        ]
        interleaved: list[str] = []
        max_len = max((len(b) for b in buckets), default=0)
        for i in range(max_len):
            for bucket in buckets:
                if i < len(bucket):
                    interleaved.append(bucket[i])
        if len(_DISCOVERY_SAMPLE_CACHE) >= _MAX_DISCOVERY_CACHE:
            _DISCOVERY_SAMPLE_CACHE.pop(next(iter(_DISCOVERY_SAMPLE_CACHE)))
        _DISCOVERY_SAMPLE_CACHE[cache_key] = interleaved
        cached = interleaved

    return cached[:max_pois], selected


def discover_corpus_patterns(
    payload: CorpusDiscoveryRequest,
    *,
    archive: Path = DEFAULT_ARCHIVE,
) -> CorpusDiscoveryResponse:
    """Mine recurring venue concepts, activity modifiers, proper-name candidates & unified concept paradigms."""

    t0 = perf_counter()
    selected_partitions: list[str] = []
    if payload.source == "anythingpoi":
        cleaned, selected_partitions = _load_anythingpoi_discovery_names(
            partitions=payload.partitions,
            per_partition=payload.per_partition,
            max_pois=payload.max_pois,
            seed=payload.seed,
            archive=archive,
        )
    else:
        cleaned = [line.strip() for line in payload.pois if line and line.strip()]

    if len(cleaned) < payload.min_support:
        return CorpusDiscoveryResponse(
            source=payload.source,
            selected_partitions=selected_partitions,
            sample_poi_names=cleaned[:40],
            poi_count=len(cleaned),
            elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
            proposals=[],
            concept_paradigms=[],
        )

    poi_objs = [POI(id=f"c-{idx}", name=txt) for idx, txt in enumerate(cleaned)]
    engine = _get_discovery_engine()
    raw_props = engine.discover_distributional_patterns(
        poi_objs,
        min_support=payload.min_support,
        include_known=payload.include_known,
    )
    raw_paradigms = engine.discover_concept_paradigms(
        poi_objs,
        min_support=payload.min_support,
    )
    dto_props = [
        DistributionalPatternDTO(
            pattern_key=p.pattern_key,
            canonical_label=p.canonical_label,
            normalized_pattern=p.normalized_pattern,
            role=p.role,
            role_label_tr=p.role_label_tr,
            support=p.support,
            left_accessor_variety=p.left_accessor_variety,
            right_accessor_variety=p.right_accessor_variety,
            left_contexts=list(p.left_contexts),
            right_contexts=list(p.right_contexts),
            sample_pois=list(p.sample_pois),
            is_known_in_ontology=p.is_known_in_ontology,
            is_common_dictionary_word=p.is_common_dictionary_word,
            requires_expert_review=p.requires_expert_review,
            suggested_concept_id=p.suggested_concept_id,
            suggested_category_label=p.suggested_category_label,
            possible_category_labels=list(p.possible_category_labels),
            confidence=p.confidence,
            rationale=p.rationale,
            expert_review_note=p.expert_review_note,
        )
        for p in raw_props
    ]
    dto_paradigms = [
        InducedConceptCategoryDTO(
            concept_lemma=cp.concept_lemma,
            canonical_concept_label=cp.canonical_concept_label,
            support=cp.support,
            paradigm_richness=cp.paradigm_richness,
            observed_frames=list(cp.observed_frames),
            observed_frame_labels_tr=list(cp.observed_frame_labels_tr),
            has_agentive_specialization=cp.has_agentive_specialization,
            agentive_surfaces=list(cp.agentive_surfaces),
            focused_venue_heads=list(cp.focused_venue_heads),
            compound_surfaces=list(cp.compound_surfaces),
            coordinated_siblings=list(cp.coordinated_siblings),
            distinct_instance_count=cp.distinct_instance_count,
            instance_contexts=list(cp.instance_contexts),
            sample_pois=list(cp.sample_pois),
            taxonomy_action=cp.taxonomy_action,
            taxonomy_action_label_tr=cp.taxonomy_action_label_tr,
            proposed_concept_id=cp.proposed_concept_id,
            proposed_category_label=cp.proposed_category_label,
            suggested_parent_id=cp.suggested_parent_id,
            suggested_parent_label=cp.suggested_parent_label,
            alternative_parent_labels=list(cp.alternative_parent_labels),
            existing_concept_id=cp.existing_concept_id,
            existing_category_label=cp.existing_category_label,
            suggested_keywords=list(cp.suggested_keywords),
            suggested_agentive_stems=list(cp.suggested_agentive_stems),
            confidence=cp.confidence,
            knowledge_summary=cp.knowledge_summary,
            granularity_rationale=cp.granularity_rationale,
            parent_induction_evidence=list(cp.parent_induction_evidence),
            expert_review_note=cp.expert_review_note,
        )
        for cp in raw_paradigms
    ]
    return CorpusDiscoveryResponse(
        source=payload.source,
        selected_partitions=selected_partitions,
        sample_poi_names=cleaned[:40],
        poi_count=len(cleaned),
        elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
        proposals=dto_props,
        concept_paradigms=dto_paradigms,
    )


class CustomConceptPayload(BaseModel):
    """Expert-approved concept/category payload promoted into the live Türkiye ontology."""

    concept_id: str = Field(min_length=2, max_length=120)
    label: str = Field(min_length=2, max_length=80)
    parent_id: str | None = Field(default=None, max_length=120)
    keywords: list[str] = Field(default_factory=list, max_length=30)
    agentive_stems: list[str] = Field(default_factory=list, max_length=15)
    sample_poi: str = Field(default="", max_length=160)


class ParentOptionDTO(BaseModel):
    """Selectable ontology parent category option for expert promotion."""

    id: str
    label: str
    path: str


class CustomConceptItemDTO(BaseModel):
    """One active expert-approved custom concept currently loaded in the live engine."""

    concept_id: str
    label: str
    parent_id: str | None = None
    parent_label: str | None = None
    keywords: list[str] = Field(default_factory=list)
    agentive_stems: list[str] = Field(default_factory=list)
    sample_poi: str = ""


class CustomConceptsStateResponse(BaseModel):
    """Current state of the live expert-promoted concept registry."""

    count: int
    concepts: list[CustomConceptItemDTO] = Field(default_factory=list)
    available_parents: list[ParentOptionDTO] = Field(default_factory=list)


def _available_parent_options() -> list[ParentOptionDTO]:
    by_id = {s.id: s for s in TURKIYE_ONTOLOGY_SPECS}
    options: list[ParentOptionDTO] = []
    for spec in TURKIYE_ONTOLOGY_SPECS:
        # Offer level-1, level-2, and level-3 non-brand categories as parent choices
        if spec.id.count(".") >= 3:
            continue
        chain: list[str] = []
        cur = spec
        while cur is not None:
            chain.append(cur.label)
            cur = by_id.get(cur.parent_id) if cur.parent_id else None
        chain.reverse()
        options.append(
            ParentOptionDTO(id=spec.id, label=spec.label, path=" > ".join(chain))
        )
    return options


def list_custom_concepts() -> CustomConceptsStateResponse:
    """Return all currently active expert-approved custom concepts."""
    inducer = _get_inducer()
    items: list[CustomConceptItemDTO] = []
    for stored in _CUSTOM_ONTOLOGY_STORE.list_items():
        seed = stored.definition
        p_label = (
            inducer.specs_by_id[seed.parent_id].label
            if seed.parent_id and seed.parent_id in inducer.specs_by_id
            else None
        )
        items.append(
            CustomConceptItemDTO(
                concept_id=seed.concept_id,
                label=seed.label,
                parent_id=seed.parent_id,
                parent_label=p_label,
                keywords=list(seed.keywords),
                agentive_stems=list(seed.agentive_stems),
                sample_poi=stored.sample_poi,
            )
        )
    return CustomConceptsStateResponse(
        count=len(items),
        concepts=items,
        available_parents=_available_parent_options(),
    )


def register_custom_concept(
    payload: CustomConceptPayload,
) -> CustomConceptsStateResponse:
    """Promote an expert-approved concept into the live persistent ontology & rebuild classifier."""
    base_ids = {s.id for s in TURKIYE_ONTOLOGY_SPECS} | _CUSTOM_ONTOLOGY_STORE.known_ids()
    cid = payload.concept_id.strip()
    label = payload.label.strip()
    parent_id = (payload.parent_id or "").strip() or None
    if parent_id is not None and parent_id not in base_ids:
        parent_id = None
    # Avoid self-parenting or attaching under an unknown parent
    if parent_id == cid:
        parent_id = None

    kws = tuple(dict.fromkeys(k.strip() for k in payload.keywords if k and k.strip()))
    stems = tuple(
        dict.fromkeys(s.strip() for s in payload.agentive_stems if s and s.strip())
    )
    if not kws and not stems:
        kws = (label.lower(),)

    _CUSTOM_ONTOLOGY_STORE.upsert(
        SeedConceptDefinition(
            concept_id=cid,
            label=label,
            parent_id=parent_id,
            keywords=kws,
            agentive_stems=stems,
        ),
        sample_poi=payload.sample_poi.strip(),
    )
    _rebuild_live_engines()
    return list_custom_concepts()


def remove_custom_concept(concept_id: str) -> CustomConceptsStateResponse:
    """Remove one custom concept from the live registry and rebuild live engines."""
    _CUSTOM_ONTOLOGY_STORE.remove(concept_id)
    _rebuild_live_engines()
    return list_custom_concepts()


def clear_custom_concepts() -> CustomConceptsStateResponse:
    """Reset all live expert-approved custom concepts back to the base Türkiye ontology."""
    _CUSTOM_ONTOLOGY_STORE.clear()
    _rebuild_live_engines()
    return list_custom_concepts()
