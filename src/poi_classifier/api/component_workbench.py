"""Modular component-level inspection & ablation workbench API.

Exposes 5 standalone diagnostic endpoints, each running ONLY the real domain
engines (zero duplicated/mock logic) so users can inspect, tweak parameters,
and ablate every layer independently:
  1. ``POST /api/components/morphology``       (Layers 0 -> 1 -> 2 -> 4)
  2. ``POST /api/components/cyk-syntax``       (Layer 3A CFG/CYK -> 3B Ranking)
  3. ``POST /api/components/context-roles``    (Layer 3 WSD & Right-Headed Ablation)
  4. ``POST /api/components/evidence-descent`` (Noisy-OR Fusion & Top-Down Descent Trace)
  5. ``POST /api/components/discovery-gates``  (Concept Induction & Safety Gate Diagnostics)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
import threading
from time import perf_counter
from typing import Literal
from uuid import uuid4

from fastapi import HTTPException
from pydantic import BaseModel, Field

from poi_classifier.api.experiment_lab import SignalTraceItemDTO
from poi_classifier.api.phrase_analyzer import (
    ConstituentTraceDTO,
    DistributionalPatternDTO,
    InducedConceptCategoryDTO,
    ROLE_LABELS_TR,
    _concept_path,
    _get_discovery_engine,
    _get_inducer,
    _get_inducer_without_morphosyntax,
    _load_anythingpoi_discovery_names,
    _to_signal_dto,
)
from poi_classifier.benchmark import DEFAULT_ARCHIVE
from poi_classifier.concept_extraction.phrase import TOKEN_PATTERN
from poi_classifier.domain.concept_induction import (
    CLOSED_CLASS_FUNCTION_WORDS,
    _NON_CONCEPT_GENERIC_MODIFIERS,
    is_latin_turkish_text,
)
from poi_classifier.domain.construction_schema import (
    TurkishConstructionSchemaEngine,
)
from poi_classifier.domain.turkish_morphosyntax import (
    _DERIVATIONAL_FUNCTIONS,
    _NP_CHART_PARSER,
    MorphotacticAndSenseScorer,
    ScoredWordHypothesis,
    TypoAndLoanwordWrapper,
    _ascii_fold,
    _is_toponym_token,
)
from poi_classifier.domain.turkish_np_grammar import (
    GRAMMAR_RULE_LABELS_TR,
    SyntaxTreeNode,
    _RELAXED_BINARY_RULES_MULTI,
    _STRICT_BINARY_RULES_MULTI,
)
from poi_classifier.hierarchy.evidence_classifier import (
    EvidenceSignal,
    KnowledgeGuidedHybridInducer,
    POIClassificationDecision,
    _aggregate_noisy_or,
    _collect_branch_evidence,
    _has_name_signal_in_subtree,
)
from poi_classifier.models import AttributeObservation, POI
from poi_classifier.text import normalize_label

# ---------------------------------------------------------------------------
# Shared Labels & Helpers
# ---------------------------------------------------------------------------

HEAD_ROLE_LABELS_TR: dict[str, str] = {
    "CONCRETE_HEAD": "Somut Mekân Başı",
    "POLYMORPHIC_COMMERCIAL": "Çok-Biçimli Ticari Baş",
    "CONTAINER_HEAD": "Taşıyıcı / Saydam Baş",
    "SPATIAL_REL_HEAD": "Konum İlişki Başı",
    "LEGAL_SHELL": "Hukuki Kabuk",
    "ADDRESS_HEAD": "Adres Başı",
    "DOMAIN_MODIFIER": "Alan / Tür Tamlayanı",
    "PROPER_OR_AMBIGUOUS": "Özel Ad / Çok Anlamlı",
}

SUFFIX_FUNCTION_LABELS_TR: dict[str, str] = {
    "CAUSATIVE": "Ettirgenlik",
    "NEGATION": "Olumsuzluk",
    "VERBAL_NOUN": "İsim-Fiil",
    "INFINITIVE": "Mastar",
    "NECESSITATIVE": "Gereklilik Kipi",
    "AGENTIVE": "Uzmanlık / Meslek (-CI)",
    "NESS_ABSTRACTION": "Soyutluk / Alan (-lIk)",
    "WITH_ATTR": "Sıfat Yapım (-lI)",
    "WITHOUT_ATTR": "Yoksunluk (-sIz)",
    "PLURAL": "Çoğul (-lAr)",
    "POSSESSIVE_1SG": "1. Tekil İyelik (-(I)m)",
    "POSSESSIVE_2SG": "2. Tekil İyelik (-(I)n)",
    "POSSESSIVE_3SG": "3. Tekil İyelik (Tamlanan -(s)I)",
    "POSSESSIVE_1PL": "1. Çoğul İyelik (-(I)mIz)",
    "POSSESSIVE_2PL": "2. Çoğul İyelik (-(I)nIz)",
    "ACCUSATIVE": "Belirtme Durumu",
    "LOCATIVE": "Bulunma Durumu (-DA)",
    "ABLATIVE": "Ayrılma Durumu (-DAn)",
    "DATIVE": "Yönelme Durumu (-(y)A)",
    "GENITIVE": "İlgi / Tamlayan Eki (-(n)In)",
    "INSTRUMENTAL": "Vasıta / Birliktelik (-(y)lA)",
    "RELATIONAL_KI": "İlgi Zamiri / Sıfatı (-ki)",
}

STOPPING_REASON_LABELS_TR: dict[str, str] = {
    "reached_most_specific_concept": "En Özgül Yaprak Kavrama Ulaşıldı",
    "stopped_at_supported_ancestor": "Alt Dallar Eşik Altında — Desteklenen Üst Kategoride Güvenle Duruldu",
    "semantic_fallback_match": "Anlamsal Geri Dönüş (Semantic Fallback) Eşleşmesi",
    "unassigned": "Yeterli Kanıt Yok — Güvenli Çekinme (Abstain)",
}


def _build_poi(
    *,
    name: str,
    menu: str = "",
    reviews: str = "",
    website: str = "",
    brand: str = "",
    operator: str = "",
    poi_id: str = "workbench-poi",
) -> POI:
    obs: list[AttributeObservation] = []
    if menu.strip():
        obs.append(
            AttributeObservation(
                key="menu",
                raw_value=menu.strip(),
                source="workbench_menu",
                source_reliability=0.90,
            )
        )
    if reviews.strip():
        obs.append(
            AttributeObservation(
                key="reviews",
                raw_value=reviews.strip(),
                source="workbench_reviews",
                source_reliability=0.78,
            )
        )
    if website.strip():
        obs.append(
            AttributeObservation(
                key="website",
                raw_value=website.strip(),
                source="workbench_website",
                source_reliability=0.82,
            )
        )
    if brand.strip():
        obs.append(
            AttributeObservation(
                key="brand",
                raw_value=brand.strip(),
                source="workbench_brand",
                source_reliability=0.88,
            )
        )
    if operator.strip():
        obs.append(
            AttributeObservation(
                key="operator",
                raw_value=operator.strip(),
                source="workbench_operator",
                source_reliability=0.80,
            )
        )
    return POI(id=poi_id, name=name.strip(), attribute_observations=tuple(obs))


# ---------------------------------------------------------------------------
# MODULE 1: Morphology, Morphotactics & Typo Recovery Lab (Layers 0 -> 1 -> 2 -> 4)
# ---------------------------------------------------------------------------


class MorphologyLabRequest(BaseModel):
    """Input payload for isolated Layer 0->1->2->4 single-word inspection."""

    word: str = Field(default="dondurmacı", max_length=120)
    economy_lambda: float = Field(default=0.35, ge=0.0, le=1.5)
    enable_typo_recovery: bool = True
    typo_penalty: float = Field(default=0.80, ge=0.3, le=1.0)


class Layer0RootHitDTO(BaseModel):
    matched_prefix: str
    root_surface: str
    lemma: str
    pos: str
    head_role: str
    head_role_label_tr: str
    used_bound_allomorph: bool
    bound_allomorphs: list[str] = Field(default_factory=list)
    inverse_harmony: bool = False
    senses: list[str] = Field(default_factory=list)


class SurfaceSuffixDTO(BaseModel):
    surface: str
    canonical: str
    harmony_type: str
    buffer_consonant: str | None = None
    subject_to_consonant_assimilation: bool = False


class Layer1SegmentationDTO(BaseModel):
    chain: str
    matched_root_surface: str
    lemma: str
    candidate_pos_list: list[str] = Field(default_factory=list)
    suffixes: list[SurfaceSuffixDTO] = Field(default_factory=list)


class AppliedSuffixDTO(BaseModel):
    surface: str
    canonical: str
    function: str
    function_label_tr: str
    resulting_pos: str
    is_derivational: bool


class Layer2ScoredHypothesisDTO(BaseModel):
    rank: int
    chain: str
    annotated_chain: str
    lemma: str
    root_pos: str
    effective_pos: str
    effective_head_role: str
    effective_head_role_label_tr: str
    applied_suffixes: list[AppliedSuffixDTO] = Field(default_factory=list)
    n_derivational_suffixes: int
    morphotactic_prob: float
    economy_prior: float
    sense_prior: float
    head_role_prior: float
    combined_word_prob: float
    has_possessive_3sg: bool
    has_agentive: bool
    sense_id: str | None = None
    sense_label: str | None = None
    concept_id: str | None = None
    is_typo_corrected: bool = False
    formula_explanation: str = ""


class MorphologyLabResponse(BaseModel):
    raw_word: str
    normalized_word: str
    economy_lambda: float
    enable_typo_recovery: bool
    typo_penalty: float
    elapsed_ms: float
    layer0_root_hits: list[Layer0RootHitDTO] = Field(default_factory=list)
    layer1_segmentations: list[Layer1SegmentationDTO] = Field(default_factory=list)
    layer2_direct_hypotheses: list[Layer2ScoredHypothesisDTO] = Field(default_factory=list)
    direct_valid_mass: float
    layer4_triggered: bool
    layer4_trigger_reason: str
    layer4_distance1_candidates: list[str] = Field(default_factory=list)
    final_hypotheses: list[Layer2ScoredHypothesisDTO] = Field(default_factory=list)


def _serialize_scored_hyp(
    hyp: ScoredWordHypothesis,
    *,
    rank: int,
    economy_lambda: float,
) -> Layer2ScoredHypothesisDTO:
    applied_dtos = [
        AppliedSuffixDTO(
            surface=a.surface,
            canonical=a.canonical,
            function=a.function,
            function_label_tr=SUFFIX_FUNCTION_LABELS_TR.get(a.function, a.function),
            resulting_pos=a.resulting_pos,
            is_derivational=(a.function in _DERIVATIONAL_FUNCTIONS),
        )
        for a in hyp.applied_suffixes
    ]
    n_deriv = sum(1 for a in applied_dtos if a.is_derivational)
    sense_prior = 1.0
    if hyp.sense is not None:
        sense_prior = hyp.sense.prior
        if hyp.sense.required_pos != hyp.root_entry.pos:
            sense_prior = round(sense_prior * 0.05, 4)
    head_role_prior = (
        1.45
        if (
            len(hyp.root_entry.surface) >= 4
            and hyp.root_entry.head_role
            in {"CONCRETE_HEAD", "CONTAINER_HEAD", "ADDRESS_HEAD", "LEGAL_SHELL"}
        )
        else 1.0
    )
    formula = (
        f"P_morfotaktik({hyp.morphotactic_prob:.3f}) × "
        f"Ekonomi(e^(-{economy_lambda:.2f}×{n_deriv})={hyp.economy_prior:.3f}) × "
        f"AnlamÖnseli({sense_prior:.2f}) × BaşÖnseli({head_role_prior:.2f})"
    )
    if hyp.segmentation.is_typo_corrected:
        formula += " × YazımOnarımCezası"
    return Layer2ScoredHypothesisDTO(
        rank=rank,
        chain=hyp.format_chain(include_functions=False),
        annotated_chain=hyp.format_chain(include_functions=True),
        lemma=hyp.root_entry.lemma,
        root_pos=hyp.root_entry.pos,
        effective_pos=hyp.effective_pos,
        effective_head_role=hyp.effective_head_role,
        effective_head_role_label_tr=HEAD_ROLE_LABELS_TR.get(
            hyp.effective_head_role, hyp.effective_head_role
        ),
        applied_suffixes=applied_dtos,
        n_derivational_suffixes=n_deriv,
        morphotactic_prob=hyp.morphotactic_prob,
        economy_prior=hyp.economy_prior,
        sense_prior=round(sense_prior, 4),
        head_role_prior=head_role_prior,
        combined_word_prob=hyp.combined_word_prob,
        has_possessive_3sg=hyp.has_possessive_3sg,
        has_agentive=hyp.has_agentive,
        sense_id=hyp.sense.sense_id if hyp.sense else None,
        sense_label=hyp.sense.label if hyp.sense else None,
        concept_id=hyp.sense.concept_id if hyp.sense else None,
        is_typo_corrected=hyp.segmentation.is_typo_corrected,
        formula_explanation=formula,
    )


def inspect_morphology_module(
    payload: MorphologyLabRequest,
) -> MorphologyLabResponse:
    """Run Layers 0 -> 1 -> 2 -> 4 on a single word with configurable economy & typo params."""

    t0 = perf_counter()
    inducer = _get_inducer()
    resolver = inducer.morphosyntax
    assert resolver is not None
    lexicon = resolver.lexicon
    segmenter = resolver.wrapper.segmenter

    tokens = TOKEN_PATTERN.findall(payload.word.strip())
    raw_word = tokens[0] if tokens else payload.word.strip()
    norm = normalize_label(raw_word)

    if not norm:
        return MorphologyLabResponse(
            raw_word=raw_word,
            normalized_word="",
            economy_lambda=payload.economy_lambda,
            enable_typo_recovery=payload.enable_typo_recovery,
            typo_penalty=payload.typo_penalty,
            elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
            direct_valid_mass=0.0,
            layer4_triggered=False,
            layer4_trigger_reason="İnceleme için bir Türkçe sözcük girin.",
        )

    # Layer 0: Prefix-Trie exact + bound allomorph hits
    prefix_hits = lexicon.match_prefixes(norm)
    layer0_dtos = [
        Layer0RootHitDTO(
            matched_prefix=matched_prefix,
            root_surface=entry.surface,
            lemma=entry.lemma,
            pos=entry.pos,
            head_role=entry.head_role,
            head_role_label_tr=HEAD_ROLE_LABELS_TR.get(entry.head_role, entry.head_role),
            used_bound_allomorph=used_bound,
            bound_allomorphs=list(entry.bound_allomorphs),
            inverse_harmony=entry.inverse_harmony,
            senses=[
                f"{s.label} ({s.prior:.2f})"
                + (f" → {s.concept_id}" if s.concept_id else "")
                for s in entry.senses
            ],
        )
        for entry, matched_prefix, used_bound in prefix_hits
    ]

    # Layer 1: Surface-only phonological segmentation
    segs = segmenter.segment_word(raw_word)
    layer1_dtos = [
        Layer1SegmentationDTO(
            chain=seg.format_chain(),
            matched_root_surface=seg.matched_root_surface,
            lemma=seg.root_entry.lemma,
            candidate_pos_list=sorted({e.pos for e in seg.root_entries}),
            suffixes=[
                SurfaceSuffixDTO(
                    surface=s.surface,
                    canonical=s.canonical,
                    harmony_type=s.harmony_type,
                    buffer_consonant=s.buffer_consonant,
                    subject_to_consonant_assimilation=s.subject_to_consonant_assimilation,
                )
                for s in seg.suffixes
            ],
        )
        for seg in segs
    ]

    # Layer 2: Morphotactic + Lexicalization Economy scoring with live lambda
    scorer = MorphotacticAndSenseScorer(economy_lambda=payload.economy_lambda)
    direct_hyps = scorer.score_segmentations(segs)
    direct_valid_mass = round(
        sum(h.combined_word_prob for h in direct_hyps if h.morphotactic_prob >= 0.40),
        4,
    )

    # Layer 4: Trie-guided Damerau-Levenshtein=1 & Loanword recovery
    wrapper = TypoAndLoanwordWrapper(
        lexicon=lexicon,
        segmenter=segmenter,
        scorer=scorer,
        typo_penalty=payload.typo_penalty,
    )
    needs_fallback = not direct_hyps or direct_valid_mass < 0.50
    dist1_candidates = wrapper._find_distance1_modifications(norm) if needs_fallback else []

    if not needs_fallback:
        layer4_triggered = False
        trigger_reason = (
            f"Hızlı yol (Fast-path): Katman 1→2 doğrudan geçerli çözüm buldu "
            f"(geçerli olasılık kütlesi = {direct_valid_mass:.2f} ≥ 0.50); "
            f"Katman 4 yazım onarımı tetiklenmedi."
        )
        final_hyps = direct_hyps
    elif not payload.enable_typo_recovery:
        layer4_triggered = False
        trigger_reason = (
            f"Doğrudan geçerli çözüm kütlesi düşük ({direct_valid_mass:.2f} < 0.50), "
            f"ancak Katman 4 yazım onarımı KAPALI olduğu için kelime kurtarılmadı "
            f"(açılsaydı denenecek adaylar: {', '.join(dist1_candidates) or 'yok'})."
        )
        final_hyps = direct_hyps
    else:
        final_hyps = wrapper.process_word_with_fallback(raw_word)
        recovered_any = any(h.segmentation.is_typo_corrected for h in final_hyps)
        layer4_triggered = recovered_any
        if recovered_any:
            trigger_reason = (
                f"Katman 4 tetiklendi (doğrudan kütle = {direct_valid_mass:.2f} < 0.50). "
                f"Denenen mesafe-1 / yabancı sözcük adayları: {', '.join(dist1_candidates)}. "
                f"En iyi onarım ×{payload.typo_penalty:.2f} ceza katsayısıyla seçildi."
            )
        else:
            trigger_reason = (
                f"Katman 4 arandı (doğrudan kütle = {direct_valid_mass:.2f} < 0.50), "
                f"ancak güvenli mesafe-1 kök eşleşmesi bulunamadı (özel ad / sözlük dışı)."
            )

    return MorphologyLabResponse(
        raw_word=raw_word,
        normalized_word=norm,
        economy_lambda=payload.economy_lambda,
        enable_typo_recovery=payload.enable_typo_recovery,
        typo_penalty=payload.typo_penalty,
        elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
        layer0_root_hits=layer0_dtos,
        layer1_segmentations=layer1_dtos,
        layer2_direct_hypotheses=[
            _serialize_scored_hyp(h, rank=i + 1, economy_lambda=payload.economy_lambda)
            for i, h in enumerate(direct_hyps[:14])
        ],
        direct_valid_mass=direct_valid_mass,
        layer4_triggered=layer4_triggered,
        layer4_trigger_reason=trigger_reason,
        layer4_distance1_candidates=dist1_candidates,
        final_hypotheses=[
            _serialize_scored_hyp(h, rank=i + 1, economy_lambda=payload.economy_lambda)
            for i, h in enumerate(final_hyps[:14])
        ],
    )


# ---------------------------------------------------------------------------
# MODULE 2: Turkish NP CFG / CYK Syntax Tree Lab (Layer 3A -> 3B)
# ---------------------------------------------------------------------------


class CYKSyntaxLabRequest(BaseModel):
    """Input payload for isolated Layer 3A CFG/CYK syntax tree inspection."""

    phrase: str = Field(default="Akköy Park Çay Bahçesi", max_length=240)
    grammar_mode: Literal["auto", "strict", "relaxed"] = "auto"


class AtomicUnitDTO(BaseModel):
    unit_index: int
    start_token: int
    end_token: int
    raw_text: str
    categories: list[str]
    is_adjective_only: bool
    is_atomic_entity: bool
    is_numeral: bool


class SyntaxTreeNodeDTO(BaseModel):
    category: str
    rule: str
    rule_label_tr: str
    raw_text: str
    structural_prior: float
    is_colloquial_fallback: bool = False
    left: SyntaxTreeNodeDTO | None = None
    right: SyntaxTreeNodeDTO | None = None


SyntaxTreeNodeDTO.model_rebuild()


class CYKTreeEntryDTO(BaseModel):
    stage1_rank: int
    stage2_rank: int | None = None
    brackets: str
    root_category: str
    root_rule: str
    root_rule_label_tr: str
    structural_prior: float
    contextual_score: float | None = None
    is_primary_after_stage2: bool = False
    is_colloquial_fallback: bool = False
    tamlayan_text: str = ""
    tamlanan_text: str = ""
    candidate_patterns: list[str] = Field(default_factory=list)
    semantic_readings: list[str] = Field(default_factory=list)
    stage2_explanation: str = ""
    tree: SyntaxTreeNodeDTO


class CYKSyntaxLabResponse(BaseModel):
    phrase: str
    grammar_mode: Literal["auto", "strict", "relaxed"]
    elapsed_ms: float
    clause_span_text: str = ""
    peeled_tail_tokens: list[str] = Field(default_factory=list)
    atomic_units: list[AtomicUnitDTO] = Field(default_factory=list)
    strict_tree_count: int = 0
    relaxed_tree_count: int = 0
    used_relaxed_fallback: bool = False
    active_grammar_laws: list[str] = Field(default_factory=list)
    trees: list[CYKTreeEntryDTO] = Field(default_factory=list)


def _serialize_syntax_tree(node: SyntaxTreeNode) -> SyntaxTreeNodeDTO:
    return SyntaxTreeNodeDTO(
        category=node.category,
        rule=node.rule,
        rule_label_tr=GRAMMAR_RULE_LABELS_TR.get(node.rule, node.rule),
        raw_text=node.raw_text,
        structural_prior=round(node.structural_prior, 4),
        is_colloquial_fallback=node.is_colloquial_fallback,
        left=_serialize_syntax_tree(node.left) if node.left is not None else None,
        right=_serialize_syntax_tree(node.right) if node.right is not None else None,
    )


def inspect_cyk_syntax_module(
    payload: CYKSyntaxLabRequest,
) -> CYKSyntaxLabResponse:
    """Expose Layer 3A atomic leaf categories, recursive CYK parse trees, and Stage-2 reranking."""

    t0 = perf_counter()
    inducer = _get_inducer()
    resolver = inducer.morphosyntax
    assert resolver is not None

    text = payload.phrase.strip()
    if not text:
        return CYKSyntaxLabResponse(
            phrase="",
            grammar_mode=payload.grammar_mode,
            elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
        )

    analysis = resolver.analyze_phrase(text)
    raw_tokens = [t.raw_token for t in analysis.tokens]
    if not raw_tokens:
        return CYKSyntaxLabResponse(
            phrase=text,
            grammar_mode=payload.grammar_mode,
            elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
        )

    raw_hyps_per_token = [
        resolver.wrapper.process_word_with_fallback(tok) for tok in raw_tokens
    ]
    hyps_per_token = [list(t.hypotheses) for t in analysis.tokens]

    # Pick the primary clause span exactly as _generate_parse_branches does
    clauses = analysis.clause_boundaries or ((0, len(raw_tokens)),)
    c_start, c_end = clauses[-1]
    eff_idx = c_end - 1
    while (
        eff_idx >= c_start
        and analysis.tokens[eff_idx].phrase_role == "PEELED_LEGAL_SHELL"
    ):
        eff_idx -= 1
    if eff_idx < c_start:
        eff_idx = c_end - 1

    peeled_tail = [
        analysis.tokens[k].raw_token
        for k in range(eff_idx + 1, c_end)
        if analysis.tokens[k].phrase_role == "PEELED_LEGAL_SHELL"
    ]

    units = _NP_CHART_PARSER.build_atomic_units(
        raw_text=text,
        raw_tokens=raw_tokens,
        raw_hyps_per_token=raw_hyps_per_token,
        hyps_per_token=hyps_per_token,
        primary_constituents=analysis.constituents,
        c_start=c_start,
        eff_idx=eff_idx,
    )

    strict_roots = _NP_CHART_PARSER._run_cyk(
        units,
        binary_rules=_STRICT_BINARY_RULES_MULTI,
        max_trees_per_cell=20,
        is_fallback=False,
    )
    relaxed_roots = _NP_CHART_PARSER._run_cyk(
        units,
        binary_rules=_RELAXED_BINARY_RULES_MULTI,
        max_trees_per_cell=20,
        is_fallback=True,
    )

    used_relaxed = False
    if payload.grammar_mode == "strict":
        chosen_roots = strict_roots[:12]
    elif payload.grammar_mode == "relaxed":
        chosen_roots = relaxed_roots[:12]
        used_relaxed = True
    else:
        if strict_roots:
            chosen_roots = strict_roots[:12]
        else:
            chosen_roots = relaxed_roots[:12]
            used_relaxed = bool(relaxed_roots)

    # Map Stage-2 branches by exact bracket signature for Stage-1 vs Stage-2 comparison
    stage2_by_brackets = {
        b.tree_brackets: (idx + 1, b)
        for idx, b in enumerate(analysis.parse_branches)
    }

    # Explain which formal Turkish CFG laws were active on this phrase
    laws: list[str] = []
    if any("N_SPATIAL_REL" in u.categories or "ADJP_REL" in u.categories for u in units):
        laws.append(
            "Konum / Referans Eklentisi Yasası (PP_SPATIAL / ADJP_REL): 'karşısında', 'yanındaki', "
            "'arkası', 'caddedeki' gibi yer-yön ilişkileri solundaki yer öbeğini WHERE eklentisi "
            "olarak kapatır; asıl mekân öbeğinin türünü kirletmez."
        )
    if any("CONJ" in u.categories for u in units):
        laws.append(
            "Türkçe Eşgüdüm Yasası (ve / veya / ile): Bağlaçlar metinden silinmez; CYK içinde "
            "ortak başlı tamlayan eşgüdümü ([Döner ve İskender] Salonu) veya çoklu mekân eşgüdümü "
            "([Kafe] ve [Oyun Salonu]) olarak yapısal biçimde ayrıştırılır."
        )
    if any("POSTP_INST" in u.categories or "PP_INST" in u.categories for u in units):
        laws.append(
            "Araç / Birliktelik Eklentisi Yasası (ile / -(y)lA): 'Lazer ile', 'Odun ateşiyle' gibi "
            "öbekler araç/yöntem niteleyicisi olarak asıl mekân öbeğine bağlanır."
        )
    if any("N_POSS3" in u.categories for u in units):
        laws.append(
            "Zorunlu Sol Tamlayan Yasası (N_POSS3): 3. tekil iyelik eki (-(s)I) taşıyan başlar "
            "tek başına serbest NP olamaz; solundaki bir tamlayanla birleşmek zorundadır."
        )
    if any("NP_GEN" in u.categories for u in units):
        laws.append(
            "Zorunlu Sağ Tamlanan Yasası (NP_GEN): İlgi eki (-(n)In) taşıyan tamlayan yalnızca "
            "iyelikli bir tamlananla (N_POSS3 / NP_POSS) birleşebilir."
        )
    if any(u.is_numeral for u in units) and any(u.is_adjective_only for u in units):
        laws.append(
            "Sayı + Sıfat Ölçü Öbeği Kuralı: '5 boyutlu', '3 yıldızlı' gibi ölçü öbekleri "
            "sağdaki ad başının önünde tek niteleyici öbek olarak bağlanır."
        )
    elif any(u.is_adjective_only for u in units):
        laws.append(
            "Sıfat Baş Yasağı: Yalnızca sıfat sınıfındaki sözcükler yalın isim tamlamasının "
            "en sağdaki nominal başı olarak seçilemez."
        )
    if units and "N_POSS3" in units[0].categories and "NP_BARE" in units[0].categories:
        laws.append(
            "Cümle Başı Konumsal Kuralı: En soldaki sözcüğün solunda tamlayan olamayacağı için "
            "özel ad eşyazımlıları (ör. 'Hakkı') NP_BARE olarak da lisanslanır."
        )
    if not strict_roots and relaxed_roots:
        laws.append(
            "İyelik Düşmeli / Yabancı Baş Geri Dönüşü (Relaxed CFG): Katı Türkçe dilbilgisi "
            "0 ağaç ürettiği için (ör. 'Belediyesi Cafe'), gevşetilmiş sağ-baş kuralı devreye girdi."
        )
    if not laws:
        laws.append(
            "Yalın / Takısız Sağ-Başlı Tamlama Yasası: Türkçe ad öbeklerinde sağdaki bileşen "
            "ana kavram başıdır; soldaki bileşenler tamlayan/özel ad rolünü alır."
        )

    tree_entries: list[CYKTreeEntryDTO] = []
    for s1_idx, node in enumerate(chosen_roots):
        br = node.format_brackets()
        s2_match = stage2_by_brackets.get(br)
        s2_rank = s2_match[0] if s2_match else None
        s2_branch = s2_match[1] if s2_match else None
        tree_entries.append(
            CYKTreeEntryDTO(
                stage1_rank=s1_idx + 1,
                stage2_rank=s2_rank,
                brackets=br,
                root_category=node.category,
                root_rule=node.rule,
                root_rule_label_tr=GRAMMAR_RULE_LABELS_TR.get(node.rule, node.rule),
                structural_prior=round(node.structural_prior, 4),
                contextual_score=s2_branch.contextual_score if s2_branch else None,
                is_primary_after_stage2=bool(s2_branch and s2_branch.is_primary_branch),
                is_colloquial_fallback=node.is_colloquial_fallback,
                tamlayan_text=(
                    s2_branch.tamlayan_text
                    if s2_branch
                    else (node.left.raw_text if node.left else "")
                ),
                tamlanan_text=(
                    s2_branch.tamlanan_text
                    if s2_branch
                    else (node.right.raw_text if node.right else node.raw_text)
                ),
                candidate_patterns=list(s2_branch.candidate_patterns) if s2_branch else [],
                semantic_readings=list(s2_branch.semantic_readings) if s2_branch else [],
                stage2_explanation=s2_branch.explanation if s2_branch else "",
                tree=_serialize_syntax_tree(node),
            )
        )

    return CYKSyntaxLabResponse(
        phrase=text,
        grammar_mode=payload.grammar_mode,
        elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
        clause_span_text=" ".join(raw_tokens[c_start : eff_idx + 1]),
        peeled_tail_tokens=peeled_tail,
        atomic_units=[
            AtomicUnitDTO(
                unit_index=idx,
                start_token=u.start_token,
                end_token=u.end_token,
                raw_text=u.raw_text,
                categories=list(u.categories),
                is_adjective_only=u.is_adjective_only,
                is_atomic_entity=u.is_atomic_entity,
                is_numeral=u.is_numeral,
            )
            for idx, u in enumerate(units)
        ],
        strict_tree_count=len(strict_roots),
        relaxed_tree_count=len(relaxed_roots),
        used_relaxed_fallback=used_relaxed,
        active_grammar_laws=laws,
        trees=tree_entries,
    )


# ---------------------------------------------------------------------------
# MODULE 3: Contextual WSD & Right-Headed Role Dominance Ablation Lab (Layer 3)
# ---------------------------------------------------------------------------


class ContextRolesLabRequest(BaseModel):
    """Input payload for Layer-3 WSD Before/After and ON/OFF ablation inspection."""

    phrase: str = Field(default="İş Bankası Müzesi", max_length=240)


class SenseProbabilityShiftDTO(BaseModel):
    sense_id: str
    sense_label: str
    concept_id: str | None = None
    chain: str
    before_prob: float
    after_prob: float
    delta: float
    matched_context_triggers: list[str] = Field(default_factory=list)


class TokenWSDComparisonDTO(BaseModel):
    token_index: int
    raw_token: str
    phrase_role: str
    phrase_role_label_tr: str
    role_weight_multiplier: float
    role_explanation: str
    selected_chain: str
    top_sense_before: str | None = None
    top_sense_after: str | None = None
    sense_changed: bool = False
    is_polysemous: bool = False
    sense_shifts: list[SenseProbabilityShiftDTO] = Field(default_factory=list)


class AblationDecisionDTO(BaseModel):
    category_id: str
    category_path: list[str]
    confidence: float
    stopping_reason: str
    stopping_reason_tr: str


class AblationOutcomeDTO(BaseModel):
    decisions: list[AblationDecisionDTO] = Field(default_factory=list)
    signals: list[SignalTraceItemDTO] = Field(default_factory=list)


class SpatialAdjunctDTO(BaseModel):
    raw_text: str
    landmark_text: str
    relation_surface: str
    landmark_concept_id: str | None = None


class SubjectEntityDTO(BaseModel):
    raw_text: str
    head_lemma: str | None = None
    head_behavior: str
    composed_concept_ids: list[str] = Field(default_factory=list)
    suppressed_default_concept_id: str | None = None
    composition_operator: str
    explanation: str = ""


class ContextRolesLabResponse(BaseModel):
    phrase: str
    elapsed_ms: float
    effective_head_token: str | None = None
    constituents: list[ConstituentTraceDTO] = Field(default_factory=list)
    token_comparisons: list[TokenWSDComparisonDTO] = Field(default_factory=list)
    with_layer3: AblationOutcomeDTO
    without_layer3: AblationOutcomeDTO
    ablation_changed_decision: bool
    ablation_summary: str
    is_location_only_reference: bool = False
    spatial_adjuncts: list[SpatialAdjunctDTO] = Field(default_factory=list)
    subject_entities: list[SubjectEntityDTO] = Field(default_factory=list)
    composition_trace: list[str] = Field(default_factory=list)


def _serialize_ablation_outcome(
    inducer: KnowledgeGuidedHybridInducer,
    poi: POI,
) -> AblationOutcomeDTO:
    signals = inducer.extract_poi_evidence(poi)
    decisions = inducer._classify_from_signals(poi, signals)
    return AblationOutcomeDTO(
        decisions=[
            AblationDecisionDTO(
                category_id=d.category_id,
                category_path=list(d.category_path),
                confidence=round(d.confidence, 3),
                stopping_reason=d.stopping_reason,
                stopping_reason_tr=STOPPING_REASON_LABELS_TR.get(
                    d.stopping_reason, d.stopping_reason
                ),
            )
            for d in decisions
        ],
        signals=[_to_signal_dto(s) for s in signals],
    )


def inspect_context_roles_module(
    payload: ContextRolesLabRequest,
) -> ContextRolesLabResponse:
    """Compare Pre-Context vs Post-Context WSD and Layer-3 ON vs OFF classification."""

    t0 = perf_counter()
    inducer_on = _get_inducer()
    inducer_off = _get_inducer_without_morphosyntax()
    resolver = inducer_on.morphosyntax
    assert resolver is not None

    text = payload.phrase.strip()
    if not text:
        empty = AblationOutcomeDTO()
        return ContextRolesLabResponse(
            phrase="",
            elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
            with_layer3=empty,
            without_layer3=empty,
            ablation_changed_decision=False,
            ablation_summary="Analiz etmek için bir Türkçe mekân adı girin.",
        )

    analysis = resolver.analyze_phrase(text)
    raw_tokens = [t.raw_token for t in analysis.tokens]
    norm_tokens = [t.normalized_token for t in analysis.tokens]
    raw_hyps_per_token = [
        resolver.wrapper.process_word_with_fallback(tok) for tok in raw_tokens
    ]

    # Collect all context stems across the phrase so we can show exact trigger matches
    all_context_stems: set[str] = set()
    for idx, hyps in enumerate(raw_hyps_per_token):
        all_context_stems.add(norm_tokens[idx])
        all_context_stems.add(_ascii_fold(norm_tokens[idx]))
        if hyps:
            all_context_stems.add(hyps[0].root_entry.lemma)
            all_context_stems.add(_ascii_fold(hyps[0].root_entry.lemma))

    token_comparisons: list[TokenWSDComparisonDTO] = []
    for idx, tok in enumerate(analysis.tokens):
        raw_hyps = raw_hyps_per_token[idx]
        after_hyps = list(tok.hypotheses)
        other_stems = all_context_stems - {norm_tokens[idx], _ascii_fold(norm_tokens[idx])}

        # Aggregate before & after probabilities by (sense_id, chain)
        before_map: dict[tuple[str, str], tuple[ScoredWordHypothesis, float]] = {}
        for h in raw_hyps:
            sid = h.sense.sense_id if h.sense else f"NO_SENSE:{h.root_entry.lemma}"
            key = (sid, h.format_chain(include_functions=False))
            if key not in before_map or h.combined_word_prob > before_map[key][1]:
                before_map[key] = (h, h.combined_word_prob)

        after_map: dict[tuple[str, str], tuple[ScoredWordHypothesis, float]] = {}
        for h in after_hyps:
            sid = h.sense.sense_id if h.sense else f"NO_SENSE:{h.root_entry.lemma}"
            key = (sid, h.format_chain(include_functions=False))
            if key not in after_map or h.combined_word_prob > after_map[key][1]:
                after_map[key] = (h, h.combined_word_prob)

        all_keys = list(dict.fromkeys([*after_map.keys(), *before_map.keys()]))
        shifts: list[SenseProbabilityShiftDTO] = []
        distinct_senses: set[str] = set()
        for key in all_keys:
            h_ref = (after_map.get(key) or before_map.get(key))[0]  # type: ignore[index]
            b_prob = before_map[key][1] if key in before_map else 0.0
            a_prob = after_map[key][1] if key in after_map else 0.0
            triggers: list[str] = []
            if h_ref.sense is not None:
                distinct_senses.add(h_ref.sense.sense_id)
                for kw in h_ref.sense.context_boost_keywords:
                    nkw = normalize_label(kw)
                    if nkw in other_stems or _ascii_fold(nkw) in other_stems:
                        triggers.append(kw)
                if (
                    analysis.effective_head_index is not None
                    and idx < analysis.effective_head_index
                    and h_ref.sense.sense_id.startswith("PROPER")
                ):
                    triggers.append("Somut baş öncesi özel ad konumu (×2.2)")
            shifts.append(
                SenseProbabilityShiftDTO(
                    sense_id=h_ref.sense.sense_id if h_ref.sense else "LEXICAL",
                    sense_label=h_ref.sense.label if h_ref.sense else h_ref.root_entry.lemma,
                    concept_id=h_ref.sense.concept_id if h_ref.sense else None,
                    chain=key[1],
                    before_prob=round(b_prob, 4),
                    after_prob=round(a_prob, 4),
                    delta=round(a_prob - b_prob, 4),
                    matched_context_triggers=triggers,
                )
            )
        shifts.sort(key=lambda s: (-s.after_prob, -s.before_prob))

        top_before = raw_hyps[0].sense.label if (raw_hyps and raw_hyps[0].sense) else None
        top_after = (
            tok.selected_hypothesis.sense.label
            if (tok.selected_hypothesis and tok.selected_hypothesis.sense)
            else None
        )
        token_comparisons.append(
            TokenWSDComparisonDTO(
                token_index=idx,
                raw_token=tok.raw_token,
                phrase_role=tok.phrase_role,
                phrase_role_label_tr=ROLE_LABELS_TR.get(tok.phrase_role, tok.phrase_role),
                role_weight_multiplier=round(tok.role_weight_multiplier, 3),
                role_explanation=tok.role_explanation,
                selected_chain=(
                    tok.selected_hypothesis.format_chain(include_functions=True)
                    if tok.selected_hypothesis
                    else tok.raw_token
                ),
                top_sense_before=top_before,
                top_sense_after=top_after,
                sense_changed=(
                    top_before is not None
                    and top_after is not None
                    and top_before != top_after
                ),
                is_polysemous=(len(distinct_senses) > 1),
                sense_shifts=shifts[:6],
            )
        )

    poi = _build_poi(name=text, poi_id="ablation-poi")
    with_l3 = _serialize_ablation_outcome(inducer_on, poi)
    without_l3 = _serialize_ablation_outcome(inducer_off, poi)

    ids_on = [d.category_id for d in with_l3.decisions]
    ids_off = [d.category_id for d in without_l3.decisions]
    changed = ids_on != ids_off

    if changed:
        on_txt = (
            " + ".join(" › ".join(d.category_path) for d in with_l3.decisions)
            or "Çekinme (Abstain)"
        )
        off_txt = (
            " + ".join(" › ".join(d.category_path) for d in without_l3.decisions)
            or "Çekinme (Abstain)"
        )
        summary = (
            f"Katman 3 AÇIK iken karar '{on_txt}' olurken, Katman 3 KAPALI iken "
            f"'{off_txt}' üretildi. Sağ-başlı tamlama ve bağlamsal anlam çözümlemesi "
            f"hatalı/ikincil adayları düzeltti."
        )
    else:
        summary = (
            "Bu ifadede nihai kategori aynı kaldı; ancak aşağıda Katman 3'ün sinyal "
            "ağırlıklarını, tamlayan çarpanlarını ve anlam olasılıklarını nasıl kalibre ettiğini görebilirsiniz."
        )

    eff_head_tok = (
        analysis.tokens[analysis.effective_head_index].raw_token
        if analysis.effective_head_index is not None
        and 0 <= analysis.effective_head_index < len(analysis.tokens)
        else None
    )

    spatial_dtos: list[SpatialAdjunctDTO] = []
    subject_dtos: list[SubjectEntityDTO] = []
    comp_trace: list[str] = []
    for interp in analysis.semantic_interpretations:
        for adj in interp.spatial_adjuncts:
            spatial_dtos.append(
                SpatialAdjunctDTO(
                    raw_text=adj.raw_text,
                    landmark_text=adj.landmark_text,
                    relation_surface=adj.relation_surface,
                    landmark_concept_id=adj.landmark_concept_id,
                )
            )
        for subj in interp.subject_entities:
            subject_dtos.append(
                SubjectEntityDTO(
                    raw_text=subj.raw_text,
                    head_lemma=subj.head_lemma,
                    head_behavior=subj.head_behavior,
                    composed_concept_ids=list(subj.composed_concept_ids),
                    suppressed_default_concept_id=subj.suppressed_default_concept_id,
                    composition_operator=subj.composition_operator,
                    explanation=subj.explanation,
                )
            )
        comp_trace.extend(interp.composition_trace)

    if analysis.is_location_only_reference and not with_l3.decisions:
        summary = (
            "Salt konum referansı (PP_SPATIAL — ör. '... Karşısı / Yanı') tespit edildi: "
            "Katman 3 AÇIK referans yer adını mekân türü sanmayıp güvenli çekinme (abstain) uyguladı."
        )

    return ContextRolesLabResponse(
        phrase=text,
        elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
        effective_head_token=eff_head_tok,
        constituents=[
            ConstituentTraceDTO(
                start_token_index=c.start_token_index,
                end_token_index=c.end_token_index,
                raw_text=c.raw_text,
                decomposition=c.decomposition,
                constituent_role=c.constituent_role,
                role_label=ROLE_LABELS_TR.get(c.constituent_role, c.constituent_role),
                multiplier=round(c.role_weight_multiplier, 3),
                is_typo_corrected=c.is_typo_corrected,
                explanation=c.explanation,
            )
            for c in analysis.constituents
        ],
        token_comparisons=token_comparisons,
        with_layer3=with_l3,
        without_layer3=without_l3,
        ablation_changed_decision=changed,
        ablation_summary=summary,
        is_location_only_reference=analysis.is_location_only_reference,
        spatial_adjuncts=spatial_dtos,
        subject_entities=subject_dtos,
        composition_trace=comp_trace,
    )


# ---------------------------------------------------------------------------
# MODULE 4: Multi-Source Evidence Fusion (Noisy-OR) & Top-Down Descent Lab
# ---------------------------------------------------------------------------


class EvidenceDescentLabRequest(BaseModel):
    """Input payload for multi-source Noisy-OR fusion & top-down descent tracing."""

    name: str = Field(default="Hasan'ın Yeri", max_length=240)
    menu: str = Field(default="", max_length=500)
    reviews: str = Field(default="", max_length=500)
    website: str = Field(default="", max_length=240)
    brand: str = Field(default="", max_length=120)
    operator: str = Field(default="", max_length=160)
    enable_name: bool = True
    enable_menu: bool = True
    enable_reviews: bool = True
    enable_website: bool = True
    enable_brand: bool = True
    enable_operator: bool = True
    use_morphosyntax_resolver: bool = True
    threshold_offset: float = Field(default=0.0, ge=-0.20, le=0.20)


class SignalAuditDTO(BaseModel):
    field: str
    source: str | None = None
    matched_text: str
    concept_id: str
    concept_path: list[str]
    weight: float
    cue_group: str | None = None
    is_auxiliary: bool = False
    was_gated_out: bool = False
    reason: str


class ChildGateCheckDTO(BaseModel):
    concept_id: str
    label: str
    subtree_prob: float
    base_threshold: float
    effective_threshold: float
    passed_threshold: bool
    selected: bool
    note: str


class DescentStepDTO(BaseModel):
    depth: int
    concept_id: str
    label: str
    category_path: list[str]
    subtree_prob: float
    direct_signal_count: int
    outcome: Literal[
        "descended",
        "reached_most_specific_concept",
        "stopped_at_supported_ancestor",
    ]
    outcome_label_tr: str
    children_evaluated: list[ChildGateCheckDTO] = Field(default_factory=list)


class DescentDecisionDTO(BaseModel):
    category_id: str
    category_path: list[str]
    confidence: float
    stopping_reason: str
    stopping_reason_tr: str
    evidence: list[SignalTraceItemDTO] = Field(default_factory=list)


class EvidenceDescentLabResponse(BaseModel):
    name: str
    elapsed_ms: float
    use_morphosyntax_resolver: bool
    threshold_offset: float
    active_sources: list[str] = Field(default_factory=list)
    raw_signal_count: int
    effective_signal_count: int
    gated_auxiliary_count: int
    signals: list[SignalAuditDTO] = Field(default_factory=list)
    root_evaluations: list[ChildGateCheckDTO] = Field(default_factory=list)
    descent_steps: list[DescentStepDTO] = Field(default_factory=list)
    decisions: list[DescentDecisionDTO] = Field(default_factory=list)
    abstained: bool
    abstain_explanation: str = ""


def _effective_threshold(base: float, offset: float) -> float:
    return round(min(0.98, max(0.15, base + offset)), 3)


def inspect_evidence_descent_module(
    payload: EvidenceDescentLabRequest,
) -> EvidenceDescentLabResponse:
    """Trace exact Noisy-OR subtree fusion, auxiliary gating, and step-by-step top-down descent."""

    t0 = perf_counter()
    inducer = (
        _get_inducer()
        if payload.use_morphosyntax_resolver
        else _get_inducer_without_morphosyntax()
    )

    active_sources: list[str] = []
    if payload.enable_name and payload.name.strip():
        active_sources.append("name")
    if payload.enable_menu and payload.menu.strip():
        active_sources.append("menu")
    if payload.enable_reviews and payload.reviews.strip():
        active_sources.append("reviews")
    if payload.enable_website and payload.website.strip():
        active_sources.append("website")
    if payload.enable_brand and payload.brand.strip():
        active_sources.append("brand")
    if payload.enable_operator and payload.operator.strip():
        active_sources.append("operator")

    poi = _build_poi(
        name=payload.name if payload.enable_name else "",
        menu=payload.menu if payload.enable_menu else "",
        reviews=payload.reviews if payload.enable_reviews else "",
        website=payload.website if payload.enable_website else "",
        brand=payload.brand if payload.enable_brand else "",
        operator=payload.operator if payload.enable_operator else "",
        poi_id="descent-poi",
    )

    raw_signals = inducer.extract_poi_evidence(poi)
    offset = payload.threshold_offset

    def _is_aux(sig: EvidenceSignal) -> bool:
        return sig.field == "operator" or sig.cue_group == "aux:governance"

    primary_root_signals: dict[str, list[EvidenceSignal]] = defaultdict(list)
    for sig in raw_signals:
        if not _is_aux(sig):
            root_id = inducer.root_by_id.get(sig.concept_id)
            if root_id is not None:
                primary_root_signals[root_id].append(sig)

    primary_supported_roots = {
        root_id
        for root_id, root_sigs in primary_root_signals.items()
        if _aggregate_noisy_or(root_sigs)
        >= _effective_threshold(
            inducer.specs_by_id[root_id].min_descent_confidence, offset
        )
    }

    effective_signals: list[EvidenceSignal] = []
    signal_audits: list[SignalAuditDTO] = []
    gated_aux_count = 0
    for sig in raw_signals:
        aux = _is_aux(sig)
        gated_out = bool(
            primary_supported_roots
            and aux
            and inducer.root_by_id.get(sig.concept_id) not in primary_supported_roots
        )
        if gated_out:
            gated_aux_count += 1
        else:
            effective_signals.append(sig)
        signal_audits.append(
            SignalAuditDTO(
                field=sig.field,
                source=sig.source,
                matched_text=sig.matched_text,
                concept_id=sig.concept_id,
                concept_path=_concept_path(inducer, sig.concept_id),
                weight=round(sig.weight, 3),
                cue_group=sig.cue_group,
                is_auxiliary=aux,
                was_gated_out=gated_out,
                reason=sig.reason,
            )
        )

    direct_signals: dict[str, list[EvidenceSignal]] = defaultdict(list)
    for sig in effective_signals:
        direct_signals[sig.concept_id].append(sig)

    subtree_probs: dict[str, float] = {}

    def _collect_subtree(cid: str) -> list[EvidenceSignal]:
        collected = list(direct_signals.get(cid, ()))
        for child_id in inducer.children_by_id.get(cid, ()):
            collected.extend(_collect_subtree(child_id))
        return collected

    def _compute_prob(cid: str) -> float:
        if cid in subtree_probs:
            return subtree_probs[cid]
        for child_id in inducer.children_by_id.get(cid, ()):
            _compute_prob(child_id)
        prob = _aggregate_noisy_or(_collect_subtree(cid))
        subtree_probs[cid] = prob
        return prob

    for root_id in inducer.roots:
        _compute_prob(root_id)

    # Evaluate all roots with non-zero evidence
    eligible_roots = [
        root_id
        for root_id in inducer.roots
        if subtree_probs.get(root_id, 0.0)
        >= _effective_threshold(
            inducer.specs_by_id[root_id].min_descent_confidence, offset
        )
    ]
    top_root_score = (
        max(subtree_probs[r] for r in eligible_roots) if eligible_roots else 0.0
    )
    selected_roots = [
        root_id
        for root_id in eligible_roots
        if subtree_probs[root_id] >= top_root_score * inducer.secondary_branch_ratio
        or (
            _has_name_signal_in_subtree(
                root_id, direct_signals, inducer.children_by_id
            )
            and subtree_probs[root_id] >= 0.70
        )
    ]

    root_evaluations: list[ChildGateCheckDTO] = []
    for root_id in sorted(
        inducer.roots,
        key=lambda r: (-subtree_probs.get(r, 0.0), r),
    ):
        prob = subtree_probs.get(root_id, 0.0)
        if prob <= 0.0:
            continue
        spec = inducer.specs_by_id[root_id]
        eff_thr = _effective_threshold(spec.min_descent_confidence, offset)
        passed = prob >= eff_thr
        selected = root_id in selected_roots
        if selected:
            note = "Kök eşiği geçildi ve iniş için seçildi."
        elif passed:
            note = (
                f"Kök eşiği geçildi ancak en güçlü köke göre ikincil oran "
                f"(×{inducer.secondary_branch_ratio:.2f}) altında kaldı."
            )
        else:
            note = f"Noisy-OR skoru ({prob:.3f}) < kök eşiği ({eff_thr:.3f})."
        root_evaluations.append(
            ChildGateCheckDTO(
                concept_id=root_id,
                label=spec.label,
                subtree_prob=round(prob, 3),
                base_threshold=spec.min_descent_confidence,
                effective_threshold=eff_thr,
                passed_threshold=passed,
                selected=selected,
                note=note,
            )
        )

    descent_steps: list[DescentStepDTO] = []
    decisions: list[POIClassificationDecision] = []

    def _trace_traverse(cid: str, path: tuple[str, ...], depth: int) -> None:
        children = inducer.children_by_id.get(cid, [])
        eligible_children = [
            child_id
            for child_id in children
            if subtree_probs.get(child_id, 0.0)
            >= _effective_threshold(
                inducer.specs_by_id[child_id].min_descent_confidence, offset
            )
        ]

        top_child_score = (
            max(subtree_probs[c] for c in eligible_children)
            if eligible_children
            else 0.0
        )
        chosen_children = [
            child_id
            for child_id in eligible_children
            if subtree_probs[child_id]
            >= top_child_score * inducer.secondary_branch_ratio
        ]

        # Build child evaluation rows (include all children with score > 0, plus top 2 zero-score if none)
        nonzero_children = [c for c in children if subtree_probs.get(c, 0.0) > 0.0]
        shown_children = sorted(
            nonzero_children,
            key=lambda c: (-subtree_probs.get(c, 0.0), c),
        )
        if not shown_children and children:
            shown_children = list(children[:4])

        child_dtos: list[ChildGateCheckDTO] = []
        for child_id in shown_children:
            cspec = inducer.specs_by_id[child_id]
            cprob = subtree_probs.get(child_id, 0.0)
            ceff = _effective_threshold(cspec.min_descent_confidence, offset)
            cpass = cprob >= ceff
            csel = child_id in chosen_children
            if csel:
                cnote = f"Geçti ({cprob:.3f} ≥ {ceff:.3f}) — bu dala inildi."
            elif cpass:
                cnote = (
                    f"Eşiği geçti ancak baskın kardeş ({top_child_score:.3f}) karşısında "
                    f"ikincil oran (×{inducer.secondary_branch_ratio:.2f}) altında kaldı."
                )
            elif cprob > 0.0:
                cnote = f"Eşik altında kaldı ({cprob:.3f} < {ceff:.3f}) — inilmedi."
            else:
                cnote = "Bu alt dal için kanıt yok (0.000)."
            child_dtos.append(
                ChildGateCheckDTO(
                    concept_id=child_id,
                    label=cspec.label,
                    subtree_prob=round(cprob, 3),
                    base_threshold=cspec.min_descent_confidence,
                    effective_threshold=ceff,
                    passed_threshold=cpass,
                    selected=csel,
                    note=cnote,
                )
            )

        if not chosen_children:
            outcome: Literal[
                "descended",
                "reached_most_specific_concept",
                "stopped_at_supported_ancestor",
            ] = (
                "reached_most_specific_concept"
                if not children
                else "stopped_at_supported_ancestor"
            )
            descent_steps.append(
                DescentStepDTO(
                    depth=depth,
                    concept_id=cid,
                    label=inducer.specs_by_id[cid].label,
                    category_path=list(path),
                    subtree_prob=round(subtree_probs.get(cid, 0.0), 3),
                    direct_signal_count=len(direct_signals.get(cid, ())),
                    outcome=outcome,
                    outcome_label_tr=STOPPING_REASON_LABELS_TR[outcome],
                    children_evaluated=child_dtos,
                )
            )
            branch_ev = tuple(
                _collect_branch_evidence(
                    cid,
                    direct_signals,
                    inducer.children_by_id,
                    inducer.ancestors_by_id,
                )
            )
            decisions.append(
                POIClassificationDecision(
                    poi_id=poi.id,
                    poi_name=poi.name,
                    category_id=cid,
                    category_path=path,
                    confidence=subtree_probs[cid],
                    stopping_reason=outcome,
                    evidence=branch_ev,
                )
            )
            return

        descent_steps.append(
            DescentStepDTO(
                depth=depth,
                concept_id=cid,
                label=inducer.specs_by_id[cid].label,
                category_path=list(path),
                subtree_prob=round(subtree_probs.get(cid, 0.0), 3),
                direct_signal_count=len(direct_signals.get(cid, ())),
                outcome="descended",
                outcome_label_tr=f"{len(chosen_children)} alt dala inildi",
                children_evaluated=child_dtos,
            )
        )
        for child_id in chosen_children:
            _trace_traverse(
                child_id,
                (*path, inducer.specs_by_id[child_id].label),
                depth + 1,
            )

    for root_id in selected_roots:
        _trace_traverse(root_id, (inducer.specs_by_id[root_id].label,), 1)

    decisions.sort(key=lambda d: (-d.confidence, d.category_id))
    abstained = len(decisions) == 0
    if abstained:
        if not raw_signals:
            abstain_expl = (
                "Etkinleştirilen kaynaklardan hiçbir ontoloji sinyali üretilmedi; "
                "sistem tahminde bulunmak yerine güvenli çekinme (abstain) uyguladı."
            )
        else:
            abstain_expl = (
                "Bazı zayıf sinyaller bulundu ancak hiçbir ana kök kategori "
                "Noisy-OR eşik değerini geçemediği için sistem güvenli çekinme (abstain) uyguladı."
            )
    else:
        abstain_expl = ""

    return EvidenceDescentLabResponse(
        name=payload.name,
        elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
        use_morphosyntax_resolver=payload.use_morphosyntax_resolver,
        threshold_offset=payload.threshold_offset,
        active_sources=active_sources,
        raw_signal_count=len(raw_signals),
        effective_signal_count=len(effective_signals),
        gated_auxiliary_count=gated_aux_count,
        signals=signal_audits,
        root_evaluations=root_evaluations,
        descent_steps=descent_steps,
        decisions=[
            DescentDecisionDTO(
                category_id=d.category_id,
                category_path=list(d.category_path),
                confidence=round(d.confidence, 3),
                stopping_reason=d.stopping_reason,
                stopping_reason_tr=STOPPING_REASON_LABELS_TR.get(
                    d.stopping_reason, d.stopping_reason
                ),
                evidence=[_to_signal_dto(s) for s in d.evidence],
            )
            for d in decisions
        ],
        abstained=abstained,
        abstain_explanation=abstain_expl,
    )


# ---------------------------------------------------------------------------
# MODULE 5: Concept Discovery, Paradigm Unification & Safety Gate Diagnostics
# ---------------------------------------------------------------------------


class DiscoveryGatesLabRequest(BaseModel):
    """Input payload for concept discovery & safety-gate rejection diagnostics."""

    source: Literal["manual", "anythingpoi"] = "manual"
    pois: list[str] = Field(default_factory=list)
    partitions: list[str] = Field(default_factory=list)
    per_partition: int = Field(default=8, ge=1)
    max_pois: int = Field(default=120, ge=2)
    seed: int = Field(default=42, ge=0, le=999999)
    min_support: int = Field(default=2, ge=2, le=20)
    include_known: bool = False


class GateDiagnosticItemDTO(BaseModel):
    candidate: str
    gate_name: str
    gate_name_tr: str
    outcome: Literal["blocked", "warned", "passed"]
    observed_count: int
    explanation: str
    sample_pois: list[str] = Field(default_factory=list)


class ConstructionSchemaDTO(BaseModel):
    schema_id: str
    grammatical_template: str
    grammatical_label_tr: str
    semantic_template: str
    semantic_meaning_tr: str
    support: int
    sample_pois: list[str] = Field(default_factory=list)
    extracted_concept_slots: list[str] = Field(default_factory=list)
    extracted_entity_slots: list[str] = Field(default_factory=list)
    extracted_head_slots: list[str] = Field(default_factory=list)
    inferred_domain_label: str


class MultiLevelSimilarityPairDTO(BaseModel):
    poi_a: str
    poi_b: str
    surface_similarity: float
    grammatical_similarity: float
    semantic_schema_similarity: float
    shared_grammatical_pattern: str
    shared_semantic_schema: str
    explanation_tr: str


class DiscoveryGatesLabResponse(BaseModel):
    source: Literal["manual", "anythingpoi"]
    selected_partitions: list[str] = Field(default_factory=list)
    poi_count: int
    sample_poi_names: list[str] = Field(default_factory=list)
    elapsed_ms: float
    accepted_paradigms: list[InducedConceptCategoryDTO] = Field(default_factory=list)
    accepted_patterns: list[DistributionalPatternDTO] = Field(default_factory=list)
    construction_schemas: list[ConstructionSchemaDTO] = Field(default_factory=list)
    similarity_convergences: list[MultiLevelSimilarityPairDTO] = Field(
        default_factory=list
    )
    gate_diagnostics: list[GateDiagnosticItemDTO] = Field(default_factory=list)
    gate_summary_counts: dict[str, int] = Field(default_factory=dict)


class DiscoveryJobStatusDTO(BaseModel):
    """Live progress, ETA, and cancellation state for an async discovery job."""

    job_id: str
    status: Literal["queued", "running", "completed", "cancelled", "failed"]
    stage: str
    stage_label_tr: str
    processed_pois: int = 0
    total_pois: int = 0
    progress_pct: float = 0.0
    elapsed_ms: float = 0.0
    estimated_remaining_ms: float | None = None
    cancel_requested: bool = False
    result: DiscoveryGatesLabResponse | None = None
    error: str | None = None


class _DiscoveryJobCancelled(Exception):
    """Internal sentinel raised when a running discovery job is cooperatively cancelled."""


@dataclass
class _DiscoveryJobRecord:
    job_id: str
    started_at: float
    status: Literal["queued", "running", "completed", "cancelled", "failed"] = "queued"
    stage: str = "loading"
    stage_label_tr: str = "Sıraya alındı..."
    processed_pois: int = 0
    total_pois: int = 0
    progress_pct: float = 0.0
    elapsed_ms: float = 0.0
    estimated_remaining_ms: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    result: DiscoveryGatesLabResponse | None = None
    error: str | None = None


_DISCOVERY_JOBS_LOCK = threading.Lock()
_DISCOVERY_JOBS: dict[str, _DiscoveryJobRecord] = {}
_MAX_DISCOVERY_JOBS = 32


def _job_to_dto(rec: _DiscoveryJobRecord) -> DiscoveryJobStatusDTO:
    live_elapsed = (
        round((perf_counter() - rec.started_at) * 1000.0, 1)
        if rec.status in {"queued", "running"}
        else rec.elapsed_ms
    )
    return DiscoveryJobStatusDTO(
        job_id=rec.job_id,
        status=rec.status,
        stage=rec.stage,
        stage_label_tr=rec.stage_label_tr,
        processed_pois=rec.processed_pois,
        total_pois=rec.total_pois,
        progress_pct=rec.progress_pct,
        elapsed_ms=live_elapsed,
        estimated_remaining_ms=(
            rec.estimated_remaining_ms if rec.status in {"queued", "running"} else 0.0
        ),
        cancel_requested=rec.cancel_event.is_set(),
        result=rec.result,
        error=rec.error,
    )


def inspect_discovery_gates_module(
    payload: DiscoveryGatesLabRequest,
    *,
    archive: Path = DEFAULT_ARCHIVE,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[str, str, int, int, float, float | None], None] | None = None,
) -> DiscoveryGatesLabResponse:
    """Run real concept induction & distributional discovery + trace every fired safety gate."""

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise _DiscoveryJobCancelled()

    def _report(
        stage: str,
        label: str,
        processed: int,
        total: int,
        pct: float,
        eta_ms: float | None,
    ) -> None:
        if progress_cb is not None:
            progress_cb(stage, label, processed, total, round(pct, 1), eta_ms)

    t0 = perf_counter()
    _check_cancel()
    selected_partitions: list[str] = []
    if payload.source == "anythingpoi":
        _report(
            "loading",
            f"AnythingPOI Turkey arşivinden {payload.max_pois} POI örneklemi yükleniyor...",
            0,
            payload.max_pois,
            3.0,
            None,
        )
        cleaned, selected_partitions = _load_anythingpoi_discovery_names(
            partitions=payload.partitions,
            per_partition=payload.per_partition,
            max_pois=payload.max_pois,
            seed=payload.seed,
            archive=archive,
        )
    else:
        cleaned = [line.strip() for line in payload.pois if line and line.strip()]

    _check_cancel()
    total_count = len(cleaned)
    if total_count < payload.min_support:
        _report("done", "Tamamlandı", total_count, total_count, 100.0, 0.0)
        return DiscoveryGatesLabResponse(
            source=payload.source,
            selected_partitions=selected_partitions,
            poi_count=total_count,
            sample_poi_names=cleaned,
            elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
        )

    poi_objs = [POI(id=f"dg-{idx}", name=txt) for idx, txt in enumerate(cleaned)]
    engine = _get_discovery_engine()
    ind_engine = engine.induction_engine
    resolver = engine.resolver

    # Pre-analyze every POI once with cooperative cancellation + live throughput ETA.
    # Because resolver.analyze_phrase caches immutable results, all downstream stages
    # (distributional patterns, paradigms, gate diagnostics, construction schemas)
    # run in milliseconds from cache!
    t_parse_start = perf_counter()
    smoothed_ms_per_poi: float | None = None
    _report(
        "analyzing",
        f"Türkçe morfo-sözdizim çözümlemesi başlatıldı (0 / {total_count} POI)...",
        0,
        total_count,
        5.0,
        None,
    )
    for idx, raw_name in enumerate(cleaned):
        _check_cancel()
        resolver.analyze_phrase(raw_name)
        done = idx + 1
        if done == 1 or done == total_count or done % 5 == 0:
            parse_elapsed_ms = (perf_counter() - t_parse_start) * 1000.0
            inst_rate = parse_elapsed_ms / done
            smoothed_ms_per_poi = (
                inst_rate
                if smoothed_ms_per_poi is None
                else (0.7 * smoothed_ms_per_poi + 0.3 * inst_rate)
            )
            remaining = total_count - done
            tail_ms = max(35.0, total_count * 0.20)
            eta_ms = (
                round(remaining * smoothed_ms_per_poi + tail_ms, 0)
                if (done >= 3 or total_count <= 10)
                else None
            )
            pct = 5.0 + 80.0 * (done / total_count)
            _report(
                "analyzing",
                f"Türkçe morfo-sözdizim çözümlemesi ({done} / {total_count} POI)",
                done,
                total_count,
                pct,
                eta_ms,
            )

    _check_cancel()
    _report(
        "discovering",
        "CYK dağılımsal örüntüler ve kavram paradigmaları birleştiriliyor...",
        total_count,
        total_count,
        88.0,
        max(30.0, round(total_count * 0.15, 0)),
    )
    raw_props = engine.discover_distributional_patterns(
        poi_objs,
        min_support=payload.min_support,
        include_known=payload.include_known,
    )
    _check_cancel()
    raw_paradigms = engine.discover_concept_paradigms(
        poi_objs,
        min_support=payload.min_support,
    )
    _check_cancel()
    _report(
        "schemas",
        "Güvenlik kapıları ve 3-düzeyli anlamsal şemalar hesaplanıyor...",
        total_count,
        total_count,
        94.0,
        max(15.0, round(total_count * 0.08, 0)),
    )

    diagnostics: list[GateDiagnosticItemDTO] = []
    gate_counts: Counter[str] = Counter()

    # 1. Surface-level Clitic / Non-Latin / Pre-Head Surname -CI / Generic Modifier checks
    clitic_hits: dict[str, list[str]] = defaultdict(list)
    non_latin_hits: dict[str, list[str]] = defaultdict(list)
    surname_ci_hits: dict[str, list[str]] = defaultdict(list)
    generic_mod_hits: dict[str, list[str]] = defaultdict(list)
    right_frag_accessors: dict[str, set[str]] = defaultdict(set)
    right_frag_samples: dict[str, list[str]] = defaultdict(list)
    right_frag_counts: Counter[str] = Counter()

    for poi in poi_objs:
        raw_name = poi.name.strip()
        if not is_latin_turkish_text(raw_name):
            non_latin_hits[raw_name].append(raw_name)
            continue

        analysis = resolver.analyze_phrase(raw_name)
        tokens = analysis.tokens
        if not tokens:
            continue

        # Check closed-class / apostrophe clitics
        for tok in tokens:
            if tok.normalized_token in CLOSED_CLASS_FUNCTION_WORDS and tok.normalized_token in {
                "nın",
                "nin",
                "nun",
                "nün",
                "ın",
                "in",
                "un",
                "ün",
                "the",
                "of",
            }:
                if len(clitic_hits[tok.raw_token]) < 4:
                    clitic_hits[tok.raw_token].append(raw_name)

        # Check Pre-Concrete-Head Surname -CI Guard (e.g. "Akıncı Market", "Demirci Eczanesi")
        clauses = analysis.clause_boundaries or ((0, len(tokens)),)
        for cs, ce in clauses:
            eff_end = ce - 1
            while eff_end >= cs and tokens[eff_end].phrase_role == "PEELED_LEGAL_SHELL":
                eff_end -= 1
            if eff_end < cs:
                continue
            head_pos = eff_end
            is_vhead, head_lemma = ind_engine._is_venue_head_token(tokens[head_pos])
            if is_vhead and head_lemma:
                # Resolve head's ontology root domain so same-sector occupational modifiers
                # (e.g. "Muhasebeci" + "Müşavirlik" -> both services) and registered compounds
                # (e.g. "Sürücü Kursu" -> education.courses.driving) are NEVER mislabeled as surnames!
                head_root_dom: str | None = None
                head_sel_w = tokens[head_pos].selected_hypothesis
                if (
                    head_sel_w is not None
                    and head_sel_w.sense is not None
                    and head_sel_w.sense.concept_id is not None
                ):
                    head_root_dom = head_sel_w.sense.concept_id.split(".")[0]
                elif head_lemma in ind_engine._head_parent_counts:
                    top_hp = ind_engine._head_parent_counts[head_lemma].most_common(1)[0][0]
                    head_root_dom = top_hp.split(".")[0]

                for pos in range(cs, head_pos):
                    ag_hyp = ind_engine._extract_agentive_hypothesis(tokens[pos])
                    if ag_hyp is not None:
                        tok_norm = tokens[pos].normalized_token
                        ag_lemma = ag_hyp.root_entry.lemma
                        # Exemption 1: registered ontology compound ("sürücü kursu")
                        if (
                            resolver.lexicon.get_compound_sense(tok_norm, head_lemma) is not None
                            or resolver.lexicon.get_compound_sense(ag_lemma, head_lemma) is not None
                        ):
                            continue
                        # Exemption 2: same-sector occupational modifier ("muhasebeci" + "müşavirlik")
                        ag_root_dom: str | None = None
                        if ag_hyp.sense is not None and ag_hyp.sense.concept_id is not None:
                            ag_root_dom = ag_hyp.sense.concept_id.split(".")[0]
                        else:
                            ag_spec, _ = ind_engine._find_direct_existing_spec(ag_lemma)
                            if ag_spec is not None:
                                ag_root_dom = ag_spec.id.split(".")[0]
                        if (
                            ag_root_dom is not None
                            and head_root_dom is not None
                            and ag_root_dom == head_root_dom
                            and not _is_toponym_token(tok_norm, tokens[pos].selected_hypothesis)
                        ):
                            continue
                        key = f"{tokens[pos].raw_token} → {tokens[head_pos].raw_token}"
                        if len(surname_ci_hits[key]) < 4:
                            surname_ci_hits[key].append(raw_name)
                if head_pos > cs:
                    mod_tok = tokens[head_pos - 1]
                    if mod_tok.normalized_token in _NON_CONCEPT_GENERIC_MODIFIERS:
                        if len(generic_mod_hits[mod_tok.raw_token]) < 4:
                            generic_mod_hits[mod_tok.raw_token].append(raw_name)

        # Check Accessor Variety fragments (right-anchored n-grams with fixed left word)
        for branch in analysis.parse_branches[:2]:
            for c in branch.constituents:
                if c.constituent_role == "COMPOUND_CONCEPT_HEAD":
                    span_toks = tokens[c.start_token_index : c.end_token_index]
                    if len(span_toks) >= 2:
                        # Inspect the bare tail fragment (e.g. "Ocağı" inside "Çay Ocağı")
                        tail_tok = span_toks[-1]
                        tail_norm = normalize_label(tail_tok.raw_token)
                        left_word = normalize_label(span_toks[-2].raw_token)
                        right_frag_accessors[tail_norm].add(left_word)
                        right_frag_counts[tail_norm] += 1
                        if raw_name not in right_frag_samples[tail_norm] and len(
                            right_frag_samples[tail_norm]
                        ) < 4:
                            right_frag_samples[tail_norm].append(raw_name)

    for key, samples in surname_ci_hits.items():
        gate_counts["pre_head_surname_guard"] += 1
        diagnostics.append(
            GateDiagnosticItemDTO(
                candidate=key,
                gate_name="pre_head_surname_guard",
                gate_name_tr="Baş-Öncesi Soyadı / Marka -CI Freni",
                outcome="blocked",
                observed_count=len(samples),
                explanation=(
                    f"'{key.split(' → ')[0]}' sözcüğü '-cı/-ci' eki taşısa da somut mekân başının "
                    f"('{key.split(' → ')[1]}') solunda yer aldığı için uzmanlık/meslek kategorisi "
                    f"değil, soyadı/marka tamlayanı olarak engellendi."
                ),
                sample_pois=samples,
            )
        )

    accepted_pat_norms = {p.normalized_pattern for p in raw_props}
    for tail_norm, count in right_frag_counts.items():
        if count >= payload.min_support and len(right_frag_accessors[tail_norm]) == 1 and tail_norm not in accepted_pat_norms:
            fixed_left = next(iter(right_frag_accessors[tail_norm]))
            expanded_norm = f"{fixed_left} {tail_norm}"
            expansion_note = (
                f" Ancak CYK dilbilgisi motorunun '[Özel Ad] + [{fixed_left.capitalize()} {tail_norm.capitalize()}]' "
                f"belirtisiz isim tamlaması ayrışımında '{fixed_left} {tail_norm}' bütün olarak "
                f"farklı sol tamlayanlarla doğrulandığı için kavram sınırı sola genişletilerek kabul edildi."
                if expanded_norm in accepted_pat_norms
                else ""
            )
            gate_counts["accessor_variety_gate"] += 1
            diagnostics.append(
                GateDiagnosticItemDTO(
                    candidate=tail_norm,
                    gate_name="accessor_variety_gate",
                    gate_name_tr="Bağlam Çeşitliliği Kapısı (Accessor Variety < 2)",
                    outcome="blocked",
                    observed_count=count,
                    explanation=(
                        f"'{tail_norm}' parçası {count} kez geçse de solunda her seferinde yalnızca "
                        f"'{fixed_left}' görüldü (çeşitlilik = 1 < 2). Yarım tamlama parçası olduğu için "
                        f"tek başına kavram olarak önerilmedi.{expansion_note}"
                    ),
                    sample_pois=right_frag_samples[tail_norm],
                )
            )

    # Warned items: Common-Word Guard on discovered proposals (e.g. "Soğuk")
    for prop in raw_props:
        if prop.role == "proper_entity_candidate" and prop.is_common_dictionary_word:
            gate_counts["common_word_guard"] += 1
            diagnostics.append(
                GateDiagnosticItemDTO(
                    candidate=prop.canonical_label,
                    gate_name="common_word_guard",
                    gate_name_tr="Sözlük Kelimesi Freni (Common-Word Guard)",
                    outcome="warned",
                    observed_count=prop.support,
                    explanation=(
                        f"'{prop.canonical_label}' {prop.right_accessor_variety} farklı sağ bağlamda "
                        f"tekrarladı ancak yaygın Türkçe sözlük sözcüğü olduğu için güveni "
                        f"{prop.confidence:.2f} ile sınırlandı ve uzman onayına işaretlendi."
                    ),
                    sample_pois=list(prop.sample_pois[:4]),
                )
            )

    for tok_txt, samples in generic_mod_hits.items():
        gate_counts["generic_modifier_guard"] += 1
        diagnostics.append(
            GateDiagnosticItemDTO(
                candidate=tok_txt,
                gate_name="generic_modifier_guard",
                gate_name_tr="Genel Niteleyici Sıfat Filtresi",
                outcome="blocked",
                observed_count=len(samples),
                explanation=(
                    f"'{tok_txt}' bir sektör/uzmanlık kavramı değil, genel değerlendirici/konumsal "
                    f"niteleyici olduğu için alt kategori adayı olarak elendi."
                ),
                sample_pois=samples,
            )
        )

    for tok_txt, samples in clitic_hits.items():
        gate_counts["clitic_function_filter"] += 1
        diagnostics.append(
            GateDiagnosticItemDTO(
                candidate=tok_txt,
                gate_name="clitic_function_filter",
                gate_name_tr="Kapalı Sınıf / Kesmeli Ek Filtresi",
                outcome="blocked",
                observed_count=len(samples),
                explanation=(
                    f"'{tok_txt}' kesme işaretinden ayrılmış ilgi/bağlaç parçası olduğu için "
                    f"kavram ve marka madenciliğinden elendi."
                ),
                sample_pois=samples,
            )
        )

    if non_latin_hits:
        gate_counts["non_latin_script_filter"] += len(non_latin_hits)
        sample_nl = list(non_latin_hits.keys())[:4]
        diagnostics.append(
            GateDiagnosticItemDTO(
                candidate=sample_nl[0],
                gate_name="non_latin_script_filter",
                gate_name_tr="Latin Dışı Alfabe Filtresi",
                outcome="blocked",
                observed_count=len(non_latin_hits),
                explanation=(
                    f"{len(non_latin_hits)} kayıt Türkçe/Latin alfabesi dışında karakter içerdiği "
                    f"için gürültü koruması kapsamında elendi."
                ),
                sample_pois=sample_nl,
            )
        )

    # Run 3-Level Grammatical -> Semantic Construction Schema & Convergence Engine
    schema_engine = TurkishConstructionSchemaEngine(resolver)
    raw_schemas, raw_pairs, entity_diags = schema_engine.discover_schemas_and_convergence(
        poi_objs,
        min_support=payload.min_support,
    )

    for ed in entity_diags[:6]:
        gate_counts["entity_slot_guard"] += 1
        diagnostics.append(
            GateDiagnosticItemDTO(
                candidate=ed.entity_label,
                gate_name="entity_slot_guard",
                gate_name_tr=ed.slot_role_tr,
                outcome="warned",
                observed_count=ed.support,
                explanation=ed.explanation_tr,
                sample_pois=list(ed.sample_pois[:4]),
            )
        )

    # Also summarize passed paradigm concepts as 'passed' diagnostics for positive visibility
    passed_concept_norms: set[str] = set()
    for cp in raw_paradigms[:8]:
        passed_concept_norms.add(normalize_label(cp.canonical_concept_label))
        passed_concept_norms.add(normalize_label(cp.proposed_category_label))
        gate_counts["paradigm_passed"] += 1
        diagnostics.append(
            GateDiagnosticItemDTO(
                candidate=f"{cp.canonical_concept_label} → {cp.proposed_category_label}",
                gate_name="paradigm_passed",
                gate_name_tr="Paradigma & Çeşitlilik Kapısından Geçti",
                outcome="passed",
                observed_count=cp.support,
                explanation=(
                    f"{cp.paradigm_richness} farklı dilbilgisel çerçevede ve {cp.distinct_instance_count} "
                    f"ayrı işletme bağlamında doğrulandı ({cp.taxonomy_action_label_tr})."
                ),
                sample_pois=list(cp.sample_pois[:4]),
            )
        )

    for prop in raw_props[:6]:
        if prop.role == "venue_concept" and prop.normalized_pattern not in passed_concept_norms:
            gate_counts["cyk_pattern_passed"] += 1
            diagnostics.append(
                GateDiagnosticItemDTO(
                    candidate=prop.canonical_label,
                    gate_name="cyk_pattern_passed",
                    gate_name_tr="CYK Tamlama & Sol Çeşitlilik Kapısından Geçti",
                    outcome="passed",
                    observed_count=prop.support,
                    explanation=prop.rationale,
                    sample_pois=list(prop.sample_pois[:4]),
                )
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

    dto_schemas = [
        ConstructionSchemaDTO(
            schema_id=s.schema_id,
            grammatical_template=s.grammatical_template,
            grammatical_label_tr=s.grammatical_label_tr,
            semantic_template=s.semantic_template,
            semantic_meaning_tr=s.semantic_meaning_tr,
            support=s.support,
            sample_pois=list(s.sample_pois),
            extracted_concept_slots=list(s.extracted_concept_slots),
            extracted_entity_slots=list(s.extracted_entity_slots),
            extracted_head_slots=list(s.extracted_head_slots),
            inferred_domain_label=s.inferred_domain_label,
        )
        for s in raw_schemas
    ]
    dto_pairs = [
        MultiLevelSimilarityPairDTO(
            poi_a=p.poi_a,
            poi_b=p.poi_b,
            surface_similarity=p.surface_similarity,
            grammatical_similarity=p.grammatical_similarity,
            semantic_schema_similarity=p.semantic_schema_similarity,
            shared_grammatical_pattern=p.shared_grammatical_pattern,
            shared_semantic_schema=p.shared_semantic_schema,
            explanation_tr=p.explanation_tr,
        )
        for p in raw_pairs
    ]

    _check_cancel()
    response = DiscoveryGatesLabResponse(
        source=payload.source,
        selected_partitions=selected_partitions,
        poi_count=len(cleaned),
        sample_poi_names=cleaned,
        elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
        accepted_paradigms=dto_paradigms,
        accepted_patterns=dto_props,
        construction_schemas=dto_schemas,
        similarity_convergences=dto_pairs,
        gate_diagnostics=diagnostics,
        gate_summary_counts=dict(gate_counts),
    )
    _report("done", "Keşif tamamlandı", len(cleaned), len(cleaned), 100.0, 0.0)
    return response


def start_discovery_gates_job(
    payload: DiscoveryGatesLabRequest,
    *,
    archive: Path = DEFAULT_ARCHIVE,
) -> DiscoveryJobStatusDTO:
    """Spawn a background discovery job with live progress, ETA, and cooperative cancellation."""

    job_id = uuid4().hex[:12]
    rec = _DiscoveryJobRecord(
        job_id=job_id,
        started_at=perf_counter(),
        status="running",
        stage="loading",
        stage_label_tr="Keşif işi başlatılıyor...",
        total_pois=(
            payload.max_pois
            if payload.source == "anythingpoi"
            else sum(1 for x in payload.pois if x and x.strip())
        ),
        progress_pct=1.0,
    )

    with _DISCOVERY_JOBS_LOCK:
        if len(_DISCOVERY_JOBS) >= _MAX_DISCOVERY_JOBS:
            oldest_key = next(iter(_DISCOVERY_JOBS))
            _DISCOVERY_JOBS.pop(oldest_key, None)
        _DISCOVERY_JOBS[job_id] = rec

    def _on_progress(
        stage: str,
        label: str,
        processed: int,
        total: int,
        pct: float,
        eta_ms: float | None,
    ) -> None:
        with _DISCOVERY_JOBS_LOCK:
            if rec.status in {"cancelled", "failed", "completed"}:
                return
            rec.stage = stage
            rec.stage_label_tr = label
            rec.processed_pois = processed
            rec.total_pois = total
            rec.progress_pct = pct
            rec.estimated_remaining_ms = eta_ms
            rec.elapsed_ms = round((perf_counter() - rec.started_at) * 1000.0, 1)

    def _worker() -> None:
        try:
            res = inspect_discovery_gates_module(
                payload,
                archive=archive,
                cancel_event=rec.cancel_event,
                progress_cb=_on_progress,
            )
            with _DISCOVERY_JOBS_LOCK:
                if rec.cancel_event.is_set():
                    rec.status = "cancelled"
                    rec.stage = "cancelled"
                    rec.stage_label_tr = (
                        f"İptal edildi ({rec.processed_pois} / {rec.total_pois} POI işlenmişti)."
                    )
                    rec.estimated_remaining_ms = 0.0
                else:
                    rec.status = "completed"
                    rec.stage = "done"
                    rec.stage_label_tr = "Keşif tamamlandı."
                    rec.processed_pois = res.poi_count
                    rec.total_pois = res.poi_count
                    rec.progress_pct = 100.0
                    rec.estimated_remaining_ms = 0.0
                    rec.result = res
                rec.elapsed_ms = round((perf_counter() - rec.started_at) * 1000.0, 1)
        except _DiscoveryJobCancelled:
            with _DISCOVERY_JOBS_LOCK:
                rec.status = "cancelled"
                rec.stage = "cancelled"
                rec.stage_label_tr = (
                    f"Kullanıcı tarafından iptal edildi "
                    f"({rec.processed_pois} / {rec.total_pois} POI işlenmişti)."
                )
                rec.estimated_remaining_ms = 0.0
                rec.elapsed_ms = round((perf_counter() - rec.started_at) * 1000.0, 1)
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            with _DISCOVERY_JOBS_LOCK:
                rec.status = "failed"
                rec.stage = "failed"
                rec.stage_label_tr = "Keşif sırasında hata oluştu."
                rec.error = str(exc)
                rec.estimated_remaining_ms = 0.0
                rec.elapsed_ms = round((perf_counter() - rec.started_at) * 1000.0, 1)

    thread = threading.Thread(
        target=_worker,
        name=f"discovery-job-{job_id}",
        daemon=True,
    )
    thread.start()
    with _DISCOVERY_JOBS_LOCK:
        return _job_to_dto(rec)


def get_discovery_gates_job(job_id: str) -> DiscoveryJobStatusDTO:
    """Return current progress, ETA, and result (if finished) for ``job_id``."""

    with _DISCOVERY_JOBS_LOCK:
        rec = _DISCOVERY_JOBS.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Keşif işi bulunamadı: {job_id}")
        return _job_to_dto(rec)


def cancel_discovery_gates_job(job_id: str) -> DiscoveryJobStatusDTO:
    """Signal cooperative cancellation for ``job_id``."""

    with _DISCOVERY_JOBS_LOCK:
        rec = _DISCOVERY_JOBS.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Keşif işi bulunamadı: {job_id}")
        rec.cancel_event.set()
        if rec.status in {"queued", "running"}:
            rec.stage_label_tr = "İptal ediliyor..."
        return _job_to_dto(rec)
