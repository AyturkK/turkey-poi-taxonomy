"""Live interactive Turkish phrase morpho-syntactic & semantic analyzer API service."""

from __future__ import annotations

from collections import defaultdict
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, Field

from poi_classifier.api.experiment_lab import SignalTraceItemDTO
from poi_classifier.domain.turkish_morphosyntax import (
    CompoundNPAndContextResolver,
    DEFAULT_TURKISH_MORPHOSYNTAX,
    PhraseAnalysisResult,
)
from poi_classifier.hierarchy.evidence_classifier import (
    EvidenceSignal,
    KnowledgeGuidedHybridInducer,
    POIClassificationDecision,
)
from poi_classifier.models import AttributeObservation, POI

_SINGLETON_INDUCER: KnowledgeGuidedHybridInducer | None = None

ROLE_LABELS_TR: dict[str, str] = {
    "CONCEPT_HEAD": "Kavram Başı (Mekân)",
    "COMPOUND_CONCEPT_HEAD": "Bileşik Kavram Başı",
    "COMPOUND_CONCEPT_MODIFIER": "Tür / Kavram Tamlayanı",
    "PRIMARY_CONCRETE_HEAD": "Somut Mekân Başı",
    "TRANSPARENT_CONTAINER_HEAD": "Saydam / Taşıyıcı Baş",
    "GOVERNING_DOMAIN_MODIFIER": "Alan Tamlayanı",
    "SUPPRESSED_POSSESSOR_MODIFIER": "Bastırılan Tamlayan",
    "PROPER_ACRONYM": "Özel Ad (Kısaltma)",
    "TITLED_PERSON": "Ünvanlı Kişi / Özel Ad",
    "PROPER_ENTITY": "Özel Ad / Marka",
    "PROPER_MODIFIER": "Özel Ad",
    "HONORIFIC_TITLE": "Ünvan",
    "LOCATION_QUALIFIER": "Yer Belirteci",
    "ADDRESS_HEAD": "Adres / Konum Başı",
    "PEELED_LEGAL_SHELL": "Soyulan Hukuki Kabuk",
    "UNRESOLVED": "Sözlük Dışı / Belirsiz",
}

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


class PhraseAnalyzeResponse(BaseModel):
    """Complete real-time analysis output for the interactive Turkish Phrase Analyzer."""

    raw_text: str
    elapsed_ms: float
    interpretation: PhraseInterpretationDTO
    constituents: list[ConstituentTraceDTO] = Field(default_factory=list)
    alternatives: list[AlternativeInterpretationDTO] = Field(default_factory=list)
    token_layers: list[TokenLayerInspectionDTO] = Field(default_factory=list)
    signals: list[SignalTraceItemDTO] = Field(default_factory=list)


def _get_inducer() -> KnowledgeGuidedHybridInducer:
    global _SINGLETON_INDUCER
    if _SINGLETON_INDUCER is None:
        _SINGLETON_INDUCER = KnowledgeGuidedHybridInducer(
            min_dynamic_support=None,
            calibrate_cues=False,
        )
    return _SINGLETON_INDUCER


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

    # 3. Secondary polysemous word-sense hypotheses from Layer 2 (e.g. Dondurmacı -> industrial)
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


def analyze_turkish_phrase(
    payload: PhraseAnalyzeRequest,
    *,
    resolver: CompoundNPAndContextResolver = DEFAULT_TURKISH_MORPHOSYNTAX,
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
    analysis = resolver.analyze_phrase(raw_text)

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

    constituents = [
        ConstituentTraceDTO(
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
        for c in analysis.constituents
    ]

    token_layers: list[TokenLayerInspectionDTO] = []
    for tok in analysis.tokens:
        l1_segs = [
            s.format_chain()
            for s in resolver.wrapper.segmenter.segment_word(tok.raw_token)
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
        alternatives=alternatives,
        token_layers=token_layers,
        signals=[_to_signal_dto(s) for s in signals],
    )
