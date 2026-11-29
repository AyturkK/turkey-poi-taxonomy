"""Standalone Layered Compositional Semantics Pipeline (L0-2 -> L3A CYK -> L3B Worlds -> Step 04 NMLNP).

An independent, strictly unidirectional Turkish POI classification & taxonomy
induction pipeline integrating linguistic composition with academic probabilistic
classification and induction methods:

  1. Layer 0-2 (+ Layer 4): Pure Turkish phonology, root-first DFS, and
     morphotactic lattice producing ALL surviving morphological hypotheses
     per token (never truncating to top-1 before semantics).
  2. Layer 3A (Pure Turkish CYK CFG): Enumerates all grammatically licensed
     constituency trees with Viterbi deduplication and zero ontology/POI hacks.
  3. Layer 3B (Joint Morphological x Syntactic Compositional Semantics & Worlds):
     Evaluates all (CYK tree x surviving morphological reading) combinations
     bottom-up and infers explicit Probabilistic Semantic Worlds, separating
     epistemic parse/container uncertainty from multi-venue conjunction.
  4. Step 04 (Cue-Grouped Noisy-OR Fusion & Non-Mandatory Leaf-Node Prediction):
     Combines marginalized name-channel world beliefs with independent external
     attribute observations (menu, reviews, website, brand, operator) via
     Pearl (1988) cue-grouped Noisy-OR, primary-vs-auxiliary governance gating,
     and Silla & Freitas (2011) depth-calibrated top-down descent with safe
     selective abstention.
  5. Step 05 (Empirical Bayes Calibration & Two-Stage Pattern Induction):
     Calibrates recurring semantic world schemas/constructions via Dirichlet
     Empirical Bayes shrinkage and mines cross-construction taxonomy proposals.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from time import perf_counter

from poi_classifier.domain.cue_graph import CalibratedCueRule
from poi_classifier.domain.pattern_induction import (
    BatchPOIInput,
    BatchPatternInductionResult,
    extract_subtree_patterns_from_candidate,
    induce_batch_grammatical_and_semantic_patterns,
)
from poi_classifier.domain.semantic_world_reasoner import (
    EMPIRICAL_CONSTRUCTION_PRIORS,
    MarginalizedSemanticInference,
    ProbabilisticSemanticWorldReasoner,
)
from poi_classifier.domain.turkish_compositional_semantics import (
    EvaluatedSemanticCandidate,
)
from poi_classifier.domain.turkish_morphosyntax import (
    CompoundNPAndContextResolver,
    _is_toponym_token,
    build_default_morphosyntax_resolver,
    is_unconditional_honorific_title,
)
from poi_classifier.domain.turkish_np_grammar import (
    TurkishNPChartParser,
    _RELAXED_BINARY_RULES_MULTI,
    _STRICT_BINARY_RULES_MULTI,
)
from poi_classifier.domain.turkiye_ontology import (
    TURKIYE_ONTOLOGY_SPECS,
    OntologyConceptSpec,
)
from poi_classifier.hierarchy.evidence_classifier import (
    EvidenceSignal,
    KnowledgeGuidedHybridInducer,
    POIClassificationDecision,
)
from poi_classifier.models import POI
from poi_classifier.taxonomy import (
    POICategoryAssignment,
    Taxonomy,
    TaxonomyEdge,
    TaxonomyNode,
)
from poi_classifier.text import normalize_label

_NP_CHART_PARSER = TurkishNPChartParser()

OUTCOME_LABELS_TR: dict[str, str] = {
    "descended": "Eşik Geçildi — Alt Düğüm Seçildi",
    "reached_most_specific_concept": "En Özgül Yaprak Kavrama Ulaşıldı",
    "stopped_at_supported_ancestor": (
        "Alt Dallar Eşik Altında — Desteklenen Üst Kategoride Güvenle Duruldu (NMLNP)"
    ),
    "stopped_at_ambiguous_siblings": (
        "Kardeş Dallar Belirsiz Bölündü — Üst Kategoride Güvenle Duruldu (NMLNP)"
    ),
}


@dataclass(frozen=True)
class ClauseWorldSummaryTrace:
    """Per-clause semantic world marginalization summary handed off from Step 03 to Step 04."""

    clause_index: int
    clause_text: str
    start_token: int
    end_token: int
    used_relaxed_grammar: bool
    consensus_kind: str
    surviving_worlds_count: int
    named_venue_probability: float
    dominant_proper_name: str | None
    is_location_only: bool
    top_world_brackets: str
    top_world_gloss_tr: str
    subtype_chain: tuple[str, ...]
    clause_subtree_probs: Mapping[str, float]


@dataclass(frozen=True)
class ChannelSignalTrace:
    """One traceable evidence signal entering Step 04 (name world marginalization or external attr)."""

    channel: str
    source: str
    matched_text: str
    raw_concept_id: str
    resolved_concept_id: str | None
    concept_path: tuple[str, ...]
    weight: float
    cue_group: str | None
    is_auxiliary: bool
    was_gated_out: bool
    reason: str


@dataclass(frozen=True)
class CueGroupFusionItem:
    """Collapsed max-weight cue group entering external Noisy-OR at a taxonomy node."""

    cue_group_key: str
    channel: str
    max_weight: float
    signal_count: int
    representative_text: str


@dataclass(frozen=True)
class NodeNoisyOrTrace:
    """Exact node-level probability decomposition: P_name(T(c)), P_ext(T(c)), and Noisy-OR posterior."""

    concept_id: str
    label: str
    depth: int
    category_path: tuple[str, ...]
    p_name_direct: float
    p_name_subtree: float
    p_ext_direct: float
    p_ext_subtree: float
    combined_subtree_prob: float
    base_threshold: float
    effective_threshold: float
    passed_threshold: bool
    ext_cue_groups: tuple[CueGroupFusionItem, ...]
    formula_str: str


@dataclass(frozen=True)
class SiblingCheckTrace:
    """Evaluation record for one root or child node during top-down NMLNP traversal."""

    concept_id: str
    label: str
    p_name_subtree: float
    p_ext_subtree: float
    combined_subtree_prob: float
    base_threshold: float
    effective_threshold: float
    passed_threshold: bool
    selected: bool
    is_conjunctive_peer: bool
    note_tr: str


@dataclass(frozen=True)
class DescentStepTrace:
    """One depth step in Silla & Freitas (2011) confidence-gated top-down traversal."""

    depth: int
    concept_id: str
    label: str
    category_path: tuple[str, ...]
    p_name_subtree: float
    p_ext_subtree: float
    combined_subtree_prob: float
    outcome: str
    outcome_label_tr: str
    margin_vs_runner_up: float | None
    children_evaluated: tuple[SiblingCheckTrace, ...]


@dataclass(frozen=True)
class EvidenceDescentTrace:
    """Complete Step-04 audit trace produced directly by ``LayeredCompositionalPipeline``."""

    active_channels: tuple[str, ...]
    threshold_offset: float
    secondary_branch_ratio: float
    sibling_ambiguity_ratio: float
    location_only_mass: float
    unseen_specialty_mass: float
    unseen_specialty_terms: tuple[str, ...]
    discovered_subtypes: tuple[str, ...]
    clauses: tuple[ClauseWorldSummaryTrace, ...]
    signals: tuple[ChannelSignalTrace, ...]
    gated_auxiliary_count: int
    node_fusions: tuple[NodeNoisyOrTrace, ...]
    root_checks: tuple[SiblingCheckTrace, ...]
    descent_steps: tuple[DescentStepTrace, ...]
    abstained: bool
    abstain_reason_code: str
    abstain_explanation_tr: str
    implicit_head_mass: float = 0.0


@dataclass(frozen=True)
class LayeredPOIAnalysis:
    """Complete per-POI trace produced by the standalone layered compositional pipeline."""

    poi: POI
    raw_tokens: tuple[str, ...]
    clause_start: int
    clause_end: int
    used_relaxed_grammar: bool
    candidates: tuple[EvaluatedSemanticCandidate, ...]
    concept_posteriors: tuple[tuple[str, float], ...]
    location_only_mass: float
    decisions: tuple[POIClassificationDecision, ...]
    extracted_patterns: tuple[str, ...]
    world_inference: MarginalizedSemanticInference | None = None
    descent_trace: EvidenceDescentTrace | None = None


@dataclass(frozen=True)
class _ParsedClauseBundle:
    clause_index: int
    c_start: int
    c_end: int
    used_relaxed: bool
    candidates: list[EvaluatedSemanticCandidate]
    world_inf: MarginalizedSemanticInference


class LayeredCompositionalPipeline:
    """Strictly layered Turkish compositional + multi-evidence NMLNP classification pipeline."""

    def __init__(
        self,
        specs: Sequence[OntologyConceptSpec] = TURKIYE_ONTOLOGY_SPECS,
        *,
        min_confidence: float = 0.45,
        secondary_branch_ratio: float = 0.70,
        sibling_ambiguity_ratio: float = 0.85,
        threshold_offset: float = 0.0,
        prior_strength: float = 8.0,
        max_candidate_trees: int = 12,
        softmax_temperature: float = 0.25,
        min_pattern_support: int = 2,
        prune_empty_branches: bool = True,
        use_external_observations: bool = False,
        resolver: CompoundNPAndContextResolver | None = None,
    ) -> None:
        self.specs = tuple(specs)
        self.specs_by_id: dict[str, OntologyConceptSpec] = {s.id: s for s in self.specs}
        self.children_by_id: dict[str, list[str]] = defaultdict(list)
        self.roots: list[str] = []
        for s in self.specs:
            if s.parent_id is None:
                self.roots.append(s.id)
            else:
                self.children_by_id[s.parent_id].append(s.id)

        self.depth_by_id: dict[str, int] = {}
        self.ancestors_by_id: dict[str, tuple[str, ...]] = {}
        self.descendants_by_id: dict[str, tuple[str, ...]] = {}
        self.root_by_id: dict[str, str] = {}
        self.path_labels_by_id: dict[str, tuple[str, ...]] = {}
        for s in self.specs:
            anc: list[str] = []
            lbls: list[str] = []
            cur: OntologyConceptSpec | None = s
            while cur is not None:
                anc.append(cur.id)
                lbls.append(cur.label)
                cur = self.specs_by_id.get(cur.parent_id) if cur.parent_id else None
            anc.reverse()
            lbls.reverse()
            self.ancestors_by_id[s.id] = tuple(anc)
            self.path_labels_by_id[s.id] = tuple(lbls)
            self.depth_by_id[s.id] = len(anc) - 1
            self.root_by_id[s.id] = anc[0]

        desc_sets: dict[str, list[str]] = defaultdict(list)
        for cid, anc_chain in self.ancestors_by_id.items():
            for anc_id in anc_chain:
                desc_sets[anc_id].append(cid)
        self.descendants_by_id = {cid: tuple(ds) for cid, ds in desc_sets.items()}

        self.min_confidence = min_confidence
        self.secondary_branch_ratio = secondary_branch_ratio
        self.sibling_ambiguity_ratio = sibling_ambiguity_ratio
        self.threshold_offset = threshold_offset
        self.prior_strength = prior_strength
        self.max_candidate_trees = max_candidate_trees
        self.softmax_temperature = softmax_temperature
        self.min_pattern_support = min_pattern_support
        self.prune_empty_branches = prune_empty_branches
        self.use_external_observations = use_external_observations

        self.resolver: CompoundNPAndContextResolver = (
            resolver
            if resolver is not None
            else build_default_morphosyntax_resolver(self.specs)
        )
        self.world_reasoner = ProbabilisticSemanticWorldReasoner(self.specs)
        # Lazy-capable external observation extractor (strictly zero name-channel leakage)
        self._external_helper: KnowledgeGuidedHybridInducer | None = (
            KnowledgeGuidedHybridInducer(
                specs=self.specs,
                calibrate_cues=False,
                use_morphosyntax_resolver=False,
            )
            if use_external_observations
            else None
        )

        # Populated during ``induce_from_pois`` for inspection & benchmarking
        self.last_analyses: dict[str, LayeredPOIAnalysis] = {}
        self.last_pattern_induction: BatchPatternInductionResult | None = None
        self.last_calibrated_schemas: tuple[CalibratedCueRule, ...] = ()
        self.last_elapsed_ms: float = 0.0

    def _get_or_create_external_helper(self) -> KnowledgeGuidedHybridInducer:
        if self._external_helper is None:
            self._external_helper = KnowledgeGuidedHybridInducer(
                specs=self.specs,
                calibrate_cues=False,
                use_morphosyntax_resolver=False,
            )
        return self._external_helper

    def _resolve_ontology_concept_id(
        self,
        raw_cid: str,
    ) -> tuple[str | None, str | None]:
        """Map a world-reasoner concept ID (including ``specialty:*`` or ``unseen:*``) to ontology."""
        if not raw_cid:
            return None, None
        if raw_cid.startswith("unseen:"):
            return None, raw_cid[len("unseen:") :]
        base_cid, has_colon, dyn_suffix = raw_cid.partition(":")
        if base_cid in self.specs_by_id:
            return base_cid, (dyn_suffix if has_colon else None)
        parts = base_cid.split(".")
        for cut in range(len(parts) - 1, 0, -1):
            prefix = ".".join(parts[:cut])
            if prefix in self.specs_by_id:
                tail = ".".join(parts[cut:])
                tag = f"{tail}:{dyn_suffix}" if dyn_suffix else tail
                return prefix, tag
        return None, (dyn_suffix or base_cid)

    def _effective_node_threshold(
        self,
        concept_id: str,
        offset: float,
    ) -> tuple[float, float]:
        spec = self.specs_by_id[concept_id]
        # Respect per-concept depth-calibrated threshold (0.45 root -> 0.50 mid -> 0.58 leaf -> 0.70 specialist),
        # while honoring any explicit higher floor set via self.min_confidence.
        base = max(self.min_confidence, spec.min_descent_confidence)
        eff = round(min(0.98, max(0.15, base + offset)), 4)
        return round(base, 4), eff

    def _parse_single_clause(
        self,
        *,
        clean_text: str,
        analysis_tokens: Sequence[object],
        raw_tokens: list[str],
        norm_tokens: list[str],
        raw_hyps_per_token: list[Sequence[object]],
        raw_selected_per_token: list[object],
        toponym_indices: set[int],
        clause_index: int,
        c_start: int,
        c_end: int,
    ) -> _ParsedClauseBundle | None:
        eff_idx = c_end - 1
        while (
            eff_idx >= c_start
            and getattr(analysis_tokens[eff_idx], "phrase_role", "") == "PEELED_LEGAL_SHELL"
        ):
            eff_idx -= 1
        if eff_idx < c_start:
            eff_idx = c_end - 1
        if eff_idx < c_start:
            return None

        title_indices, person_indices = self.resolver._identify_honorific_and_person_indices(
            c_start=c_start,
            eff_idx=eff_idx,
            c_end=c_end,
            norm_tokens=norm_tokens,
            selected_per_token=raw_selected_per_token,  # type: ignore[arg-type]
            include_head_as_person=False,
        )
        unconditional_title_indices = {
            idx
            for idx in title_indices
            if is_unconditional_honorific_title(norm_tokens[idx])
        }

        clause_raw_text = " ".join(raw_tokens[c_start : eff_idx + 1])
        units = _NP_CHART_PARSER.build_atomic_units(
            raw_text=clean_text,
            raw_tokens=raw_tokens,
            raw_hyps_per_token=raw_hyps_per_token,  # type: ignore[arg-type]
            c_start=c_start,
            eff_idx=eff_idx,
        )
        eval_pool_limit = max(self.max_candidate_trees, 24)
        strict_trees = _NP_CHART_PARSER._run_cyk(
            units,
            binary_rules=_STRICT_BINARY_RULES_MULTI,
            max_trees_per_cell=20,
            is_fallback=False,
        )
        used_relaxed = False
        if strict_trees:
            chosen_trees = strict_trees[:eval_pool_limit]
        else:
            relaxed_trees = _NP_CHART_PARSER._run_cyk(
                units,
                binary_rules=_RELAXED_BINARY_RULES_MULTI,
                max_trees_per_cell=20,
                is_fallback=True,
            )
            chosen_trees = relaxed_trees[:eval_pool_limit]
            used_relaxed = bool(relaxed_trees)

        evaluated_all = self.resolver.semantics_engine.evaluate_all_trees(
            chosen_trees,
            clause_start=c_start,
            clause_end=c_end,
            raw_tokens=raw_tokens,
            norm_tokens=norm_tokens,
            selected_per_token=raw_selected_per_token,  # type: ignore[arg-type]
            title_indices=title_indices,
            titled_person_indices=person_indices,
            toponym_indices=toponym_indices,
            hyps_per_token=raw_hyps_per_token,  # type: ignore[arg-type]
            softmax_temperature=self.softmax_temperature,
            unconditional_title_indices=unconditional_title_indices,
        )
        evaluated = evaluated_all[: self.max_candidate_trees]
        if len(evaluated_all) > len(evaluated) and evaluated:
            p_sum = sum(c.posterior_prob for c in evaluated) or 1.0
            evaluated = [
                replace(c, posterior_prob=round(c.posterior_prob / p_sum, 4))
                for c in evaluated
            ]

        # Slice clause-local token views for ProbabilisticSemanticWorldReasoner so multi-clause
        # POIs ("Bahoz Cafe & Oyun Salonu") evaluate each clause cleanly in its own 0-based frame
        # when c_start > 0, or full-frame when single-clause!
        if c_start == 0 and c_end == len(raw_tokens):
            world_inf = self.world_reasoner.reason(
                evaluated_all,
                raw_tokens=raw_tokens,
                norm_tokens=norm_tokens,
                raw_hyps_per_token=raw_hyps_per_token,  # type: ignore[arg-type]
                candidate_title_indices=title_indices,
                unconditional_title_indices=unconditional_title_indices,
                candidate_toponym_indices=toponym_indices,
            )
        else:
            # Re-parse isolated clause text when multi-clause so 0-based token indices align cleanly
            sub_an = self.resolver.analyze_phrase(clause_raw_text)
            sub_raw = [t.raw_token for t in sub_an.tokens]
            sub_norm = [t.normalized_token for t in sub_an.tokens]
            sub_hyps = [
                self.resolver.wrapper.process_word_with_fallback(tok) for tok in sub_raw
            ]
            sub_sel = [hyps[0] if hyps else None for hyps in sub_hyps]
            sub_titles, sub_persons = self.resolver._identify_honorific_and_person_indices(
                c_start=0,
                eff_idx=len(sub_raw) - 1,
                c_end=len(sub_raw),
                norm_tokens=sub_norm,
                selected_per_token=sub_sel,
                include_head_as_person=False,
            )
            sub_uncond = {
                idx for idx in sub_titles if is_unconditional_honorific_title(sub_norm[idx])
            }
            sub_tops = {
                idx
                for idx in range(len(sub_raw))
                if _is_toponym_token(sub_norm[idx], sub_sel[idx])
            }
            sub_units = _NP_CHART_PARSER.build_atomic_units(
                raw_text=clause_raw_text,
                raw_tokens=sub_raw,
                raw_hyps_per_token=sub_hyps,
                c_start=0,
                eff_idx=len(sub_raw) - 1,
            )
            sub_strict = _NP_CHART_PARSER._run_cyk(
                sub_units,
                binary_rules=_STRICT_BINARY_RULES_MULTI,
                max_trees_per_cell=20,
                is_fallback=False,
            )
            sub_trees = (
                sub_strict[:eval_pool_limit]
                if sub_strict
                else _NP_CHART_PARSER._run_cyk(
                    sub_units,
                    binary_rules=_RELAXED_BINARY_RULES_MULTI,
                    max_trees_per_cell=20,
                    is_fallback=True,
                )[:eval_pool_limit]
            )
            sub_eval_all = self.resolver.semantics_engine.evaluate_all_trees(
                sub_trees,
                clause_start=0,
                clause_end=len(sub_raw),
                raw_tokens=sub_raw,
                norm_tokens=sub_norm,
                selected_per_token=sub_sel,
                title_indices=sub_titles,
                titled_person_indices=sub_persons,
                toponym_indices=sub_tops,
                hyps_per_token=sub_hyps,
                softmax_temperature=self.softmax_temperature,
                unconditional_title_indices=sub_uncond,
            )
            world_inf = self.world_reasoner.reason(
                sub_eval_all,
                raw_tokens=sub_raw,
                norm_tokens=sub_norm,
                raw_hyps_per_token=sub_hyps,
                candidate_title_indices=sub_titles,
                unconditional_title_indices=sub_uncond,
                candidate_toponym_indices=sub_tops,
            )

        return _ParsedClauseBundle(
            clause_index=clause_index,
            c_start=c_start,
            c_end=c_end,
            used_relaxed=used_relaxed,
            candidates=evaluated,
            world_inf=world_inf,
        )

    def _run_layered_parse_all_clauses(
        self,
        text: str,
    ) -> tuple[list[str], list[Sequence[object]], list[_ParsedClauseBundle]]:
        clean = (text or "").strip()
        if not clean:
            return [], [], []

        analysis = self.resolver.analyze_phrase(clean)
        raw_tokens = [t.raw_token for t in analysis.tokens]
        norm_tokens = [t.normalized_token for t in analysis.tokens]
        if not raw_tokens:
            return [], [], []

        raw_hyps_per_token = [
            self.resolver.wrapper.process_word_with_fallback(tok) for tok in raw_tokens
        ]
        raw_selected_per_token = [
            hyps[0] if hyps else None for hyps in raw_hyps_per_token
        ]
        toponym_indices = {
            idx
            for idx in range(len(raw_tokens))
            if _is_toponym_token(norm_tokens[idx], raw_selected_per_token[idx])
        }

        clauses = analysis.clause_boundaries or ((0, len(raw_tokens)),)
        bundles: list[_ParsedClauseBundle] = []
        for c_idx, (c_start, c_end) in enumerate(clauses):
            if c_end <= c_start:
                continue
            b = self._parse_single_clause(
                clean_text=clean,
                analysis_tokens=analysis.tokens,
                raw_tokens=raw_tokens,
                norm_tokens=norm_tokens,
                raw_hyps_per_token=raw_hyps_per_token,  # type: ignore[arg-type]
                raw_selected_per_token=raw_selected_per_token,
                toponym_indices=toponym_indices,
                clause_index=c_idx,
                c_start=c_start,
                c_end=c_end,
            )
            if b is not None:
                bundles.append(b)
        return raw_tokens, raw_hyps_per_token, bundles  # type: ignore[return-value]

    def _run_layered_parse(
        self,
        text: str,
    ) -> tuple[
        list[str],
        list[Sequence[object]],
        int,
        int,
        bool,
        list[EvaluatedSemanticCandidate],
        MarginalizedSemanticInference | None,
    ]:
        raw_tokens, raw_hyps_per_token, bundles = self._run_layered_parse_all_clauses(text)
        if not bundles:
            return raw_tokens, raw_hyps_per_token, 0, 0, False, [], None
        primary = bundles[-1]
        return (
            raw_tokens,
            raw_hyps_per_token,
            primary.c_start,
            primary.c_end,
            primary.used_relaxed,
            primary.candidates,
            primary.world_inf,
        )

    def analyze_and_classify_poi(
        self,
        poi: POI,
        *,
        enable_name: bool = True,
        threshold_offset: float | None = None,
        force_external_observations: bool = False,
    ) -> tuple[LayeredPOIAnalysis, BatchPOIInput | None]:
        """Run full layered analysis + multi-evidence Noisy-OR & NMLNP descent for one POI."""
        eff_offset = self.threshold_offset if threshold_offset is None else threshold_offset
        name_text = (poi.name or "").strip() if enable_name else ""

        raw_tokens, raw_hyps_per_token, clause_bundles = (
            self._run_layered_parse_all_clauses(name_text)
            if name_text
            else ([], [], [])
        )

        primary_bundle = clause_bundles[-1] if clause_bundles else None
        c_start = primary_bundle.c_start if primary_bundle else 0
        c_end = primary_bundle.c_end if primary_bundle else 0
        used_relaxed = primary_bundle.used_relaxed if primary_bundle else False
        candidates = primary_bundle.candidates if primary_bundle else []
        world_inf = primary_bundle.world_inf if primary_bundle else None

        active_channels: list[str] = []
        if name_text:
            active_channels.append("name")

        # --- Step 04A: Marginalize Name-Channel Semantic Worlds per Clause ---
        # Within a clause, SemanticWorlds W_1..W_K are mutually exclusive interpretations
        # (Law of Total Probability). Within a world W_k:
        #   - If W_k arises from MULTI_VENUE_COORDINATION, coordinated venues hold conjunctively (1.0 each).
        #   - Otherwise W_k's venue_distribution is a categorical distribution over mutually exclusive
        #     venue concepts, so subtree mass P(m in T(c) | W_k) sums additively across v in T(c).
        # Across distinct coordinate clauses ("Bahoz Cafe & Oyun Salonu"), clauses combine via Noisy-OR.
        p_name_direct_comp: dict[str, float] = defaultdict(lambda: 1.0)
        p_name_subtree_comp: dict[str, float] = defaultdict(lambda: 1.0)
        conjunctive_concepts: set[str] = set()
        evidence_by_concept: dict[str, list[EvidenceSignal]] = defaultdict(list)
        channel_traces: list[ChannelSignalTrace] = []
        clause_traces: list[ClauseWorldSummaryTrace] = []
        discovered_subtypes: list[str] = []
        unseen_terms: list[str] = []
        unseen_mass_accum = 0.0
        implicit_head_mass_accum = 0.0
        cooccurring_root_pairs: set[frozenset[str]] = set()
        roots_by_clause: list[set[str]] = []

        non_loc_clauses = 0
        loc_mass_list: list[float] = []

        for bundle in clause_bundles:
            c_wi = bundle.world_inf
            clause_txt = " ".join(raw_tokens[bundle.c_start : bundle.c_end])
            cand_by_rank = {c.rank: c for c in bundle.candidates}

            c_loc_mass = sum(
                c.posterior_prob
                for c in bundle.candidates
                if c.interpretation.is_location_only_reference
            )
            is_loc_only = c_wi.consensus_kind == "location_only" or c_loc_mass >= 0.60
            loc_mass_list.append(1.0 if is_loc_only else c_loc_mass)

            clause_subtypes: list[str] = []
            clause_direct: dict[str, float] = defaultdict(float)
            clause_subtree: dict[str, float] = defaultdict(float)
            clause_roots_seen: set[str] = set()

            if not is_loc_only and c_wi.worlds:
                non_loc_clauses += 1
                w_mass_sum = sum(max(0.0, w.world_posterior) for w in c_wi.worlds) or 1.0
                for w in c_wi.worlds:
                    pw = max(0.0, w.world_posterior) / w_mass_sum
                    if pw <= 0.0:
                        continue
                    if w.branch_kind == "ROLE_IMPLICIT_HEAD_NAME":
                        implicit_head_mass_accum += pw
                    src_cand = cand_by_rank.get(w.source_candidate_rank)
                    is_multi_venue_world = bool(
                        getattr(w, "is_conjunctive_multi_venue", False)
                        or (
                            src_cand is not None
                            and (
                                src_cand.semantic_tree.operator == "MULTI_VENUE_COORDINATION"
                                or len(
                                    {
                                        cid
                                        for subj in src_cand.interpretation.subject_entities
                                        for cid in subj.composed_concept_ids
                                        if cid in self.specs_by_id
                                    }
                                )
                                >= 2
                            )
                        )
                    )

                    # Collect ALT_TÜR / specialty tags from the leading world for transparency
                    if w.world_rank == 1:
                        for pred in w.predicates:
                            if pred.predicate == "ALT_TÜR" and len(pred.args) >= 2:
                                st_val = pred.args[1].strip('"')
                                if st_val and st_val not in clause_subtypes:
                                    clause_subtypes.append(st_val)

                    world_direct: dict[str, float] = defaultdict(float)
                    world_subtree: dict[str, float] = defaultdict(float)
                    world_roots: set[str] = set()

                    for vh in w.venue_distribution:
                        res_cid, dyn_tag = self._resolve_ontology_concept_id(vh.concept_id)
                        if dyn_tag and w.world_rank == 1 and res_cid is not None:
                            spec_note = f"{res_cid} → {dyn_tag}"
                            if spec_note not in clause_subtypes:
                                clause_subtypes.append(spec_note)
                        if res_cid is None:
                            unseen_mass_accum += pw * vh.probability
                            if dyn_tag and dyn_tag not in unseen_terms:
                                unseen_terms.append(dyn_tag)
                            continue

                        v_cond = 1.0 if is_multi_venue_world else vh.probability
                        if is_multi_venue_world:
                            conjunctive_concepts.add(res_cid)
                        r_of_c = self.root_by_id.get(res_cid)
                        if r_of_c is not None:
                            world_roots.add(r_of_c)
                            clause_roots_seen.add(r_of_c)
                        world_direct[res_cid] = min(1.0, world_direct[res_cid] + v_cond)
                        for anc in self.ancestors_by_id.get(res_cid, (res_cid,)):
                            if is_multi_venue_world:
                                world_subtree[anc] = max(world_subtree[anc], v_cond)
                            else:
                                world_subtree[anc] = min(1.0, world_subtree[anc] + v_cond)

                    if is_multi_venue_world and len(world_roots) >= 2:
                        w_roots_list = sorted(world_roots)
                        for i_r in range(len(w_roots_list)):
                            for j_r in range(i_r + 1, len(w_roots_list)):
                                cooccurring_root_pairs.add(
                                    frozenset({w_roots_list[i_r], w_roots_list[j_r]})
                                )

                    for cid, w_prob in world_direct.items():
                        clause_direct[cid] += pw * w_prob
                    for anc_id, w_sub_prob in world_subtree.items():
                        clause_subtree[anc_id] += pw * w_sub_prob

                if clause_roots_seen:
                    roots_by_clause.append(clause_roots_seen)

                # Record traceable name-world signals for every concept supported by this clause
                top_w = c_wi.worlds[0]
                for mv in c_wi.marginalized_venues:
                    res_cid, dyn_tag = self._resolve_ontology_concept_id(mv.concept_id)
                    is_multi_boost = res_cid in conjunctive_concepts if res_cid else False
                    eff_w = (
                        round(min(0.999, clause_direct.get(res_cid, mv.probability)), 4)
                        if res_cid is not None
                        else round(mv.probability, 4)
                    )
                    if eff_w < 0.02 and not is_multi_boost:
                        continue
                    reason_str = (
                        f"Adım 03 Dünya Marjinalleşmesi ({c_wi.surviving_worlds_count} dünya, "
                        f"baskın: {top_w.source_brackets})"
                        + (f" · alt uzmanlık: '{dyn_tag}'" if dyn_tag else "")
                    )
                    if res_cid is not None and len(evidence_by_concept[res_cid]) < 4:
                        evidence_by_concept[res_cid].append(
                            EvidenceSignal(
                                field="name",
                                source="semantic_world_marginalization",
                                matched_text=clause_txt,
                                concept_id=res_cid,
                                weight=eff_w,
                                reason=reason_str,
                                cue_group=f"name:clause:{bundle.clause_index}",
                            )
                        )
                    channel_traces.append(
                        ChannelSignalTrace(
                            channel="name",
                            source="semantic_world_marginalization",
                            matched_text=clause_txt,
                            raw_concept_id=mv.concept_id,
                            resolved_concept_id=res_cid,
                            concept_path=self.path_labels_by_id.get(res_cid, ()) if res_cid else (),
                            weight=eff_w,
                            cue_group=f"name:clause:{bundle.clause_index}",
                            is_auxiliary=False,
                            was_gated_out=False,
                            reason=reason_str,
                        )
                    )

                for cid, d_prob in clause_direct.items():
                    p_name_direct_comp[cid] *= 1.0 - min(0.999, d_prob)
                for anc_id, s_prob in clause_subtree.items():
                    p_name_subtree_comp[anc_id] *= 1.0 - min(0.999, s_prob)

            for st in clause_subtypes:
                if st not in discovered_subtypes:
                    discovered_subtypes.append(st)

            clause_traces.append(
                ClauseWorldSummaryTrace(
                    clause_index=bundle.clause_index,
                    clause_text=clause_txt,
                    start_token=bundle.c_start,
                    end_token=bundle.c_end,
                    used_relaxed_grammar=bundle.used_relaxed,
                    consensus_kind=c_wi.consensus_kind,
                    surviving_worlds_count=c_wi.surviving_worlds_count,
                    named_venue_probability=c_wi.named_venue_probability,
                    dominant_proper_name=c_wi.dominant_proper_name,
                    is_location_only=is_loc_only,
                    top_world_brackets=c_wi.worlds[0].source_brackets if c_wi.worlds else "",
                    top_world_gloss_tr=c_wi.worlds[0].gloss_tr if c_wi.worlds else "",
                    subtype_chain=tuple(clause_subtypes),
                    clause_subtree_probs={
                        k: round(min(1.0, v), 4)
                        for k, v in sorted(clause_subtree.items(), key=lambda kv: -kv[1])
                        if v >= 0.01
                    },
                )
            )

        p_name_direct: dict[str, float] = {
            cid: round(1.0 - comp, 4) for cid, comp in p_name_direct_comp.items()
        }
        p_name_subtree: dict[str, float] = {
            cid: round(1.0 - comp, 4) for cid, comp in p_name_subtree_comp.items()
        }

        if clause_bundles and non_loc_clauses == 0:
            location_only_mass = round(max(loc_mass_list, default=1.0), 4)
        elif primary_bundle is not None:
            location_only_mass = round(
                sum(
                    c.posterior_prob
                    for c in primary_bundle.candidates
                    if c.interpretation.is_location_only_reference
                ),
                4,
            )
        else:
            location_only_mass = 0.0

        # --- Step 04B: External Observations & Auxiliary Governance Gating ---
        use_ext = (self.use_external_observations or force_external_observations) and bool(
            poi.attribute_observations
        )
        raw_ext_sigs: list[EvidenceSignal] = []
        if use_ext:
            helper = self._get_or_create_external_helper()
            ext_poi = POI(
                id=poi.id,
                name="",
                attribute_observations=poi.attribute_observations,
            )
            raw_ext_sigs = [
                sig
                for sig in helper.extract_poi_evidence(ext_poi)
                if sig.concept_id in self.specs_by_id
            ]
            for obs in poi.attribute_observations:
                ch_key = obs.key.strip().lower()
                if ch_key and ch_key not in active_channels:
                    active_channels.append(ch_key)

        def _is_auxiliary_sig(sig: EvidenceSignal) -> bool:
            return sig.field == "operator" or sig.cue_group == "aux:governance"

        def _cue_group_key(sig: EvidenceSignal) -> str:
            if sig.cue_group:
                return sig.cue_group
            return f"tok:{sig.field}:{normalize_label(sig.matched_text)}"

        def _ext_noisy_or(sigs: Sequence[EvidenceSignal]) -> tuple[float, tuple[CueGroupFusionItem, ...]]:
            if not sigs:
                return 0.0, ()
            grouped: dict[str, list[EvidenceSignal]] = defaultdict(list)
            for s in sigs:
                grouped[_cue_group_key(s)].append(s)
            comp = 1.0
            items: list[CueGroupFusionItem] = []
            for g_key, g_sigs in grouped.items():
                best_s = max(g_sigs, key=lambda x: x.weight)
                capped_w = min(0.95, max(0.0, best_s.weight))
                comp *= 1.0 - capped_w
                items.append(
                    CueGroupFusionItem(
                        cue_group_key=g_key,
                        channel=best_s.field,
                        max_weight=round(capped_w, 4),
                        signal_count=len(g_sigs),
                        representative_text=best_s.matched_text,
                    )
                )
            items.sort(key=lambda it: (-it.max_weight, it.cue_group_key))
            return round(1.0 - comp, 4), tuple(items)

        # Determine primary-supported roots BEFORE letting auxiliary operator/.gov.tr signals in
        primary_ext_by_root: dict[str, list[EvidenceSignal]] = defaultdict(list)
        for sig in raw_ext_sigs:
            if not _is_auxiliary_sig(sig):
                r_id = self.root_by_id.get(sig.concept_id)
                if r_id is not None:
                    primary_ext_by_root[r_id].append(sig)

        primary_supported_roots: set[str] = set()
        for r_id in self.roots:
            _, r_eff_th = self._effective_node_threshold(r_id, eff_offset)
            p_n_r = p_name_subtree.get(r_id, 0.0) if location_only_mass < 0.60 else 0.0
            p_e_r, _ = _ext_noisy_or(primary_ext_by_root.get(r_id, ()))
            p_comb_r = 1.0 - (1.0 - min(0.995, p_n_r)) * (1.0 - p_e_r)
            if p_comb_r >= r_eff_th:
                primary_supported_roots.add(r_id)

        effective_ext_by_cid: dict[str, list[EvidenceSignal]] = defaultdict(list)
        gated_aux_count = 0
        for sig in raw_ext_sigs:
            aux = _is_auxiliary_sig(sig)
            r_id = self.root_by_id.get(sig.concept_id)
            gated = bool(
                primary_supported_roots
                and aux
                and r_id not in primary_supported_roots
            )
            if gated:
                gated_aux_count += 1
            else:
                effective_ext_by_cid[sig.concept_id].append(sig)
                if len(evidence_by_concept[sig.concept_id]) < 6:
                    evidence_by_concept[sig.concept_id].append(sig)
            channel_traces.append(
                ChannelSignalTrace(
                    channel=sig.field,
                    source=sig.source or sig.field,
                    matched_text=sig.matched_text,
                    raw_concept_id=sig.concept_id,
                    resolved_concept_id=sig.concept_id,
                    concept_path=self.path_labels_by_id.get(sig.concept_id, ()),
                    weight=round(sig.weight, 4),
                    cue_group=_cue_group_key(sig),
                    is_auxiliary=aux,
                    was_gated_out=gated,
                    reason=sig.reason,
                )
            )

        # --- Step 04C: Node-Level Cue-Grouped Noisy-OR Fusion Across the Ontology ---
        p_ext_direct: dict[str, float] = {}
        p_ext_subtree: dict[str, float] = {}
        ext_groups_by_cid: dict[str, tuple[CueGroupFusionItem, ...]] = {}
        combined_subtree: dict[str, float] = {}
        combined_direct: dict[str, float] = {}

        all_candidate_cids: set[str] = set(p_name_subtree.keys())
        for sig_cid in effective_ext_by_cid:
            for anc in self.ancestors_by_id.get(sig_cid, (sig_cid,)):
                all_candidate_cids.add(anc)

        is_pure_location_abstain = location_only_mass >= 0.60 and not effective_ext_by_cid

        for cid in all_candidate_cids:
            d_sigs = effective_ext_by_cid.get(cid, ())
            pe_d, _ = _ext_noisy_or(d_sigs)
            sub_sigs: list[EvidenceSignal] = []
            for desc_id in self.descendants_by_id.get(cid, (cid,)):
                if desc_id in effective_ext_by_cid:
                    sub_sigs.extend(effective_ext_by_cid[desc_id])
            pe_sub, g_items = _ext_noisy_or(sub_sigs)
            p_ext_direct[cid] = pe_d
            p_ext_subtree[cid] = pe_sub
            ext_groups_by_cid[cid] = g_items

            pn_d = 0.0 if is_pure_location_abstain else p_name_direct.get(cid, 0.0)
            pn_sub = 0.0 if is_pure_location_abstain else p_name_subtree.get(cid, 0.0)
            comb_d = round(1.0 - (1.0 - min(0.995, pn_d)) * (1.0 - pe_d), 4)
            comb_sub = round(1.0 - (1.0 - min(0.995, pn_sub)) * (1.0 - pe_sub), 4)
            if comb_d > 0.0:
                combined_direct[cid] = comb_d
            if comb_sub > 0.0:
                combined_subtree[cid] = comb_sub

        # Build sorted NodeNoisyOrTrace audit rows for every non-zero node
        node_fusion_traces: list[NodeNoisyOrTrace] = []
        for cid in sorted(
            combined_subtree.keys(),
            key=lambda c: (self.depth_by_id.get(c, 0), -combined_subtree[c], c),
        ):
            pn_s = 0.0 if is_pure_location_abstain else p_name_subtree.get(cid, 0.0)
            pe_s = p_ext_subtree.get(cid, 0.0)
            c_s = combined_subtree[cid]
            base_th, eff_th = self._effective_node_threshold(cid, eff_offset)
            if pn_s > 0.0 and pe_s > 0.0:
                formula = (
                    f"1 - (1 - {pn_s:.4f}) × (1 - {pe_s:.4f}) = {c_s:.4f}"
                )
            elif pn_s > 0.0:
                formula = f"P_isim(T) = {pn_s:.4f} (dış kanıt yok)"
            else:
                formula = f"P_dış(T) = {pe_s:.4f} (isim kanıtı yok)"
            node_fusion_traces.append(
                NodeNoisyOrTrace(
                    concept_id=cid,
                    label=self.specs_by_id[cid].label,
                    depth=self.depth_by_id.get(cid, 0),
                    category_path=self.path_labels_by_id[cid],
                    p_name_direct=0.0 if is_pure_location_abstain else p_name_direct.get(cid, 0.0),
                    p_name_subtree=pn_s,
                    p_ext_direct=p_ext_direct.get(cid, 0.0),
                    p_ext_subtree=pe_s,
                    combined_subtree_prob=c_s,
                    base_threshold=base_th,
                    effective_threshold=eff_th,
                    passed_threshold=c_s >= eff_th,
                    ext_cue_groups=ext_groups_by_cid.get(cid, ()),
                    formula_str=formula,
                )
            )

        # --- Step 04D: Top-Down Confidence-Gated NMLNP Descent (Silla & Freitas, 2011) ---
        decisions: list[POIClassificationDecision] = []
        root_checks: list[SiblingCheckTrace] = []
        descent_steps: list[DescentStepTrace] = []
        abstained = False
        abstain_code = ""
        abstain_tr = ""

        if not name_text and not raw_ext_sigs:
            abstained = True
            abstain_code = "empty_input"
            abstain_tr = "İsim veya dış gözlem kanalı etkin değil; sınıflandırma yapılmadı."
        elif is_pure_location_abstain:
            abstained = True
            abstain_code = "location_only_reference"
            abstain_tr = (
                f"İfade bir mekân türü değil, saf konum/adres referansı "
                f"(konum kütlesi: %{location_only_mass * 100:.1f} ≥ %60); güvenli çekinme uygulandı."
            )
        else:
            # Evaluate all roots with non-zero mass
            nonzero_roots = [
                r for r in self.roots if combined_subtree.get(r, 0.0) > 0.0
            ]
            nonzero_roots.sort(key=lambda r: (-combined_subtree.get(r, 0.0), r))
            passing_roots: list[tuple[str, float]] = []
            for r_id in nonzero_roots:
                _, r_eff_th = self._effective_node_threshold(r_id, eff_offset)
                r_prob = combined_subtree[r_id]
                if r_prob >= r_eff_th:
                    passing_roots.append((r_id, r_prob))

            # Distinct coordinate clauses ("Bahoz Cafe & Oyun Salonu") are conjunctive (AND)
            for i_c in range(len(roots_by_clause)):
                for j_c in range(i_c + 1, len(roots_by_clause)):
                    for ra in roots_by_clause[i_c]:
                        for rb in roots_by_clause[j_c]:
                            if ra != rb:
                                cooccurring_root_pairs.add(frozenset({ra, rb}))

            # Root selection: strictly separate Co-Existing Conjunctive (AND) multi-venue roots
            # from Mutually Exclusive Disjoint (XOR) competing semantic worlds!
            selected_root_ids: set[str] = set()
            conjunctive_peer_roots: set[str] = set()
            disjoint_xor_conflict = False
            disjoint_pair_info = ""

            if passing_roots:
                top_r, best_root_mass = passing_roots[0]
                has_xor_tie = False
                if len(passing_roots) >= 2:
                    r2, p2 = passing_roots[1]
                    is_conj_pair = frozenset({top_r, r2}) in cooccurring_root_pairs
                    ext_lead_r = p_ext_subtree.get(top_r, 0.0) - p_ext_subtree.get(r2, 0.0)
                    if (
                        not is_conj_pair
                        and p2 >= best_root_mass * self.sibling_ambiguity_ratio
                        and best_root_mass < 0.75
                        and ext_lead_r < 0.20
                    ):
                        has_xor_tie = True
                        disjoint_xor_conflict = True
                        disjoint_pair_info = (
                            f"'{self.specs_by_id[top_r].label}' (%{best_root_mass * 100:.1f}) vs "
                            f"'{self.specs_by_id[r2].label}' (%{p2 * 100:.1f})"
                        )

                if not has_xor_tie:
                    selected_root_ids.add(top_r)
                    for r_id, r_mass in passing_roots[1:]:
                        if (
                            frozenset({top_r, r_id}) in cooccurring_root_pairs
                            and r_mass >= best_root_mass * self.secondary_branch_ratio
                        ):
                            selected_root_ids.add(r_id)
                            conjunctive_peer_roots.add(r_id)

            for r_id in nonzero_roots:
                r_base_th, r_eff_th = self._effective_node_threshold(r_id, eff_offset)
                r_prob = combined_subtree[r_id]
                passed = r_prob >= r_eff_th
                sel = r_id in selected_root_ids
                is_conj_peer = r_id in conjunctive_peer_roots
                if sel:
                    note = (
                        "Birincil kök dal seçildi"
                        if passing_roots and r_id == passing_roots[0][0]
                        else f"Eşgüdümlü çoklu-mekân (AND) kökü olarak birlikte seçildi (oran ≥ {self.secondary_branch_ratio:.2f})"
                    )
                elif passed and disjoint_xor_conflict:
                    note = (
                        "Birbirini dışlayan (XOR) ayrık dünyalar yakın bölündü — "
                        "ortak üst kategori olmadığı için güvenli çekinme uygulandı"
                    )
                elif passed and passing_roots and frozenset({passing_roots[0][0], r_id}) not in cooccurring_root_pairs:
                    note = (
                        "Birbirini dışlayan (XOR) rakip anlam dünyası — birincil kök gerisinde kaldığı için elendi"
                    )
                elif passed:
                    note = (
                        f"Eşiği geçti ancak birincil köke göre zayıf "
                        f"({r_prob:.3f} < {passing_roots[0][1] * self.secondary_branch_ratio:.3f})"
                    )
                else:
                    note = f"Kök eşiği altında kaldı ({r_prob:.3f} < {r_eff_th:.2f})"
                root_checks.append(
                    SiblingCheckTrace(
                        concept_id=r_id,
                        label=self.specs_by_id[r_id].label,
                        p_name_subtree=p_name_subtree.get(r_id, 0.0),
                        p_ext_subtree=p_ext_subtree.get(r_id, 0.0),
                        combined_subtree_prob=r_prob,
                        base_threshold=r_base_th,
                        effective_threshold=r_eff_th,
                        passed_threshold=passed,
                        selected=sel,
                        is_conjunctive_peer=is_conj_peer,
                        note_tr=note,
                    )
                )

            if not selected_root_ids:
                abstained = True
                if disjoint_xor_conflict:
                    abstain_code = "competing_disjoint_worlds"
                    abstain_tr = (
                        f"Birbirini dışlayan (XOR) anlam dünyaları ortak üst kategorisi olmayan ayrık "
                        f"köklerde yakın olasılıkla yarışıyor ({disjoint_pair_info}); yanlış tekli/çiftli "
                        "atama yerine güvenli çekinme uygulandı."
                    )
                elif implicit_head_mass_accum >= 0.50:
                    abstain_code = "implicit_head_proper_name"
                    abstain_tr = (
                        f"Baskın anlam dünyasında ifade yalnızca özel ad/marka taşıyor "
                        f"(mekân türü belirtilmemiş; kütle %{min(1.0, implicit_head_mass_accum) * 100:.1f}); "
                        "menü/web/yorum gibi dış kanıt olmadan yanlış kategoriye zorlanmadan çekinildi."
                    )
                elif unseen_mass_accum >= 0.45 and unseen_terms:
                    abstain_code = "unseen_concept_only"
                    abstain_tr = (
                        f"İfade ontoloji dışı yeni uzmanlık adayı içeriyor "
                        f"({', '.join(unseen_terms)}; kütle %{min(1.0, unseen_mass_accum) * 100:.1f}); "
                        "mevcut ontolojide yanlış bir dala zorlamak yerine çekinildi."
                    )
                else:
                    abstain_code = "below_root_threshold"
                    top_r_info = (
                        f" (en yüksek kök '{self.specs_by_id[nonzero_roots[0]].label}': "
                        f"{combined_subtree[nonzero_roots[0]]:.3f})"
                        if nonzero_roots
                        else ""
                    )
                    abstain_tr = (
                        f"Hiçbir ana kategori güven eşiğini geçemedi{top_r_info}; "
                        "güvenli çekinme (abstain) uygulandı."
                    )
            else:
                def _has_conjunctive_descendant(node_id: str) -> bool:
                    return any(
                        desc in conjunctive_concepts
                        for desc in self.descendants_by_id.get(node_id, (node_id,))
                    )

                def _descend_node(cur_id: str) -> None:
                    cur_prob = combined_subtree[cur_id]
                    cur_depth = self.depth_by_id.get(cur_id, 0)
                    raw_children = self.children_by_id.get(cur_id, [])
                    nonzero_children = [
                        ch for ch in raw_children if combined_subtree.get(ch, 0.0) > 0.0
                    ]
                    nonzero_children.sort(key=lambda ch: (-combined_subtree.get(ch, 0.0), ch))

                    passing_children: list[tuple[str, float]] = []
                    for ch_id in nonzero_children:
                        _, ch_eff_th = self._effective_node_threshold(ch_id, eff_offset)
                        ch_p = combined_subtree[ch_id]
                        if ch_p >= ch_eff_th:
                            passing_children.append((ch_id, ch_p))

                    if not raw_children:
                        descent_steps.append(
                            DescentStepTrace(
                                depth=cur_depth,
                                concept_id=cur_id,
                                label=self.specs_by_id[cur_id].label,
                                category_path=self.path_labels_by_id[cur_id],
                                p_name_subtree=p_name_subtree.get(cur_id, 0.0),
                                p_ext_subtree=p_ext_subtree.get(cur_id, 0.0),
                                combined_subtree_prob=cur_prob,
                                outcome="reached_most_specific_concept",
                                outcome_label_tr=OUTCOME_LABELS_TR["reached_most_specific_concept"],
                                margin_vs_runner_up=None,
                                children_evaluated=(),
                            )
                        )
                        _emit_decision(cur_id, cur_prob, "reached_most_specific_concept")
                        return

                    if not passing_children:
                        # If cur has children in ontology, check whether any child had sub-threshold
                        # evidence (meaning we stopped conservatively at a supported ancestor) vs
                        # direct head match at cur with zero child signals.
                        stop_code = (
                            "stopped_at_supported_ancestor"
                            if nonzero_children or p_name_direct.get(cur_id, 0.0) < 0.75
                            else "reached_most_specific_concept"
                        )
                        # Note: if cur itself was directly named (e.g. "Okullar" with 1.0 direct mass and 0 children mass),
                        # keep "reached_most_specific_concept"; if children had sub-threshold mass (like "Hasan'ın Yeri"
                        # where lokanta=0.415 < 0.58), use "stopped_at_supported_ancestor"!
                        if not nonzero_children and combined_direct.get(cur_id, 0.0) >= 0.50:
                            stop_code = "reached_most_specific_concept"
                        else:
                            stop_code = "stopped_at_supported_ancestor"

                        ch_traces = tuple(
                            SiblingCheckTrace(
                                concept_id=ch_id,
                                label=self.specs_by_id[ch_id].label,
                                p_name_subtree=p_name_subtree.get(ch_id, 0.0),
                                p_ext_subtree=p_ext_subtree.get(ch_id, 0.0),
                                combined_subtree_prob=combined_subtree[ch_id],
                                base_threshold=self._effective_node_threshold(ch_id, eff_offset)[0],
                                effective_threshold=self._effective_node_threshold(ch_id, eff_offset)[1],
                                passed_threshold=False,
                                selected=False,
                                is_conjunctive_peer=False,
                                note_tr=(
                                    f"Alt dal eşiği altında ({combined_subtree[ch_id]:.3f} < "
                                    f"{self._effective_node_threshold(ch_id, eff_offset)[1]:.2f})"
                                ),
                            )
                            for ch_id in nonzero_children
                        )
                        descent_steps.append(
                            DescentStepTrace(
                                depth=cur_depth,
                                concept_id=cur_id,
                                label=self.specs_by_id[cur_id].label,
                                category_path=self.path_labels_by_id[cur_id],
                                p_name_subtree=p_name_subtree.get(cur_id, 0.0),
                                p_ext_subtree=p_ext_subtree.get(cur_id, 0.0),
                                combined_subtree_prob=cur_prob,
                                outcome=stop_code,
                                outcome_label_tr=OUTCOME_LABELS_TR[stop_code],
                                margin_vs_runner_up=None,
                                children_evaluated=ch_traces,
                            )
                        )
                        _emit_decision(cur_id, cur_prob, stop_code)
                        return

                    top_ch, top_ch_prob = passing_children[0]
                    runner_up_prob = passing_children[1][1] if len(passing_children) >= 2 else 0.0
                    margin = (
                        round(top_ch_prob - runner_up_prob, 4)
                        if len(passing_children) >= 2
                        else round(top_ch_prob, 4)
                    )

                    # Check conjunctive multi-venue peers under the same parent (e.g. "Restoran ve Kafe")
                    conj_children = [
                        ch_id
                        for ch_id, ch_p in passing_children
                        if _has_conjunctive_descendant(ch_id)
                        and ch_p >= top_ch_prob * self.secondary_branch_ratio
                    ]
                    if len(conj_children) >= 2:
                        chosen_set = set(conj_children)
                        ch_traces = tuple(
                            SiblingCheckTrace(
                                concept_id=ch_id,
                                label=self.specs_by_id[ch_id].label,
                                p_name_subtree=p_name_subtree.get(ch_id, 0.0),
                                p_ext_subtree=p_ext_subtree.get(ch_id, 0.0),
                                combined_subtree_prob=combined_subtree[ch_id],
                                base_threshold=self._effective_node_threshold(ch_id, eff_offset)[0],
                                effective_threshold=self._effective_node_threshold(ch_id, eff_offset)[1],
                                passed_threshold=combined_subtree[ch_id]
                                >= self._effective_node_threshold(ch_id, eff_offset)[1],
                                selected=ch_id in chosen_set,
                                is_conjunctive_peer=ch_id in chosen_set,
                                note_tr=(
                                    "Eşgüdümlü çoklu-mekân dalı olarak birlikte seçildi"
                                    if ch_id in chosen_set
                                    else "Elenen kardeş dal"
                                ),
                            )
                            for ch_id in nonzero_children
                        )
                        descent_steps.append(
                            DescentStepTrace(
                                depth=cur_depth,
                                concept_id=cur_id,
                                label=self.specs_by_id[cur_id].label,
                                category_path=self.path_labels_by_id[cur_id],
                                p_name_subtree=p_name_subtree.get(cur_id, 0.0),
                                p_ext_subtree=p_ext_subtree.get(cur_id, 0.0),
                                combined_subtree_prob=cur_prob,
                                outcome="descended",
                                outcome_label_tr=OUTCOME_LABELS_TR["descended"],
                                margin_vs_runner_up=margin,
                                children_evaluated=ch_traces,
                            )
                        )
                        for conj_ch in conj_children:
                            _descend_node(conj_ch)
                        return

                    # Non-Mandatory Leaf-Node Prediction sibling ambiguity guard:
                    # If two mutually exclusive sibling branches pass threshold with nearly tied mass
                    # and neither has decisive >=0.75 support, stop safely at the parent!
                    runner_up_ch = passing_children[1][0] if len(passing_children) >= 2 else ""
                    ext_lead = p_ext_subtree.get(top_ch, 0.0) - p_ext_subtree.get(runner_up_ch, 0.0)
                    is_ambiguous_tie = bool(
                        len(passing_children) >= 2
                        and runner_up_prob >= top_ch_prob * self.sibling_ambiguity_ratio
                        and top_ch_prob < 0.75
                        and ext_lead < 0.20
                    )
                    if is_ambiguous_tie:
                        ch_traces = tuple(
                            SiblingCheckTrace(
                                concept_id=ch_id,
                                label=self.specs_by_id[ch_id].label,
                                p_name_subtree=p_name_subtree.get(ch_id, 0.0),
                                p_ext_subtree=p_ext_subtree.get(ch_id, 0.0),
                                combined_subtree_prob=combined_subtree[ch_id],
                                base_threshold=self._effective_node_threshold(ch_id, eff_offset)[0],
                                effective_threshold=self._effective_node_threshold(ch_id, eff_offset)[1],
                                passed_threshold=combined_subtree[ch_id]
                                >= self._effective_node_threshold(ch_id, eff_offset)[1],
                                selected=False,
                                is_conjunctive_peer=False,
                                note_tr=(
                                    f"Belirsiz kardeş bölünmesi (fark={margin:.3f}); "
                                    "üst düğümde duruldu"
                                ),
                            )
                            for ch_id in nonzero_children
                        )
                        descent_steps.append(
                            DescentStepTrace(
                                depth=cur_depth,
                                concept_id=cur_id,
                                label=self.specs_by_id[cur_id].label,
                                category_path=self.path_labels_by_id[cur_id],
                                p_name_subtree=p_name_subtree.get(cur_id, 0.0),
                                p_ext_subtree=p_ext_subtree.get(cur_id, 0.0),
                                combined_subtree_prob=cur_prob,
                                outcome="stopped_at_ambiguous_siblings",
                                outcome_label_tr=OUTCOME_LABELS_TR["stopped_at_ambiguous_siblings"],
                                margin_vs_runner_up=margin,
                                children_evaluated=ch_traces,
                            )
                        )
                        _emit_decision(cur_id, cur_prob, "stopped_at_supported_ancestor")
                        return

                    ch_traces = tuple(
                        SiblingCheckTrace(
                            concept_id=ch_id,
                            label=self.specs_by_id[ch_id].label,
                            p_name_subtree=p_name_subtree.get(ch_id, 0.0),
                            p_ext_subtree=p_ext_subtree.get(ch_id, 0.0),
                            combined_subtree_prob=combined_subtree[ch_id],
                            base_threshold=self._effective_node_threshold(ch_id, eff_offset)[0],
                            effective_threshold=self._effective_node_threshold(ch_id, eff_offset)[1],
                            passed_threshold=combined_subtree[ch_id]
                            >= self._effective_node_threshold(ch_id, eff_offset)[1],
                            selected=(ch_id == top_ch),
                            is_conjunctive_peer=False,
                            note_tr=(
                                "En güçlü alt dal olarak seçildi"
                                if ch_id == top_ch
                                else (
                                    f"Eşiği geçti ancak lider gerisinde (fark={top_ch_prob - combined_subtree[ch_id]:.3f})"
                                    if combined_subtree[ch_id]
                                    >= self._effective_node_threshold(ch_id, eff_offset)[1]
                                    else f"Eşik altında ({combined_subtree[ch_id]:.3f} < {self._effective_node_threshold(ch_id, eff_offset)[1]:.2f})"
                                )
                            ),
                        )
                        for ch_id in nonzero_children
                    )
                    descent_steps.append(
                        DescentStepTrace(
                            depth=cur_depth,
                            concept_id=cur_id,
                            label=self.specs_by_id[cur_id].label,
                            category_path=self.path_labels_by_id[cur_id],
                            p_name_subtree=p_name_subtree.get(cur_id, 0.0),
                            p_ext_subtree=p_ext_subtree.get(cur_id, 0.0),
                            combined_subtree_prob=cur_prob,
                            outcome="descended",
                            outcome_label_tr=OUTCOME_LABELS_TR["descended"],
                            margin_vs_runner_up=margin,
                            children_evaluated=ch_traces,
                        )
                    )
                    _descend_node(top_ch)

                def _emit_decision(cat_id: str, conf_val: float, stop_reason: str) -> None:
                    ev_list: list[EvidenceSignal] = []
                    for desc_cid in self.descendants_by_id.get(cat_id, (cat_id,)):
                        if desc_cid in evidence_by_concept:
                            ev_list.extend(evidence_by_concept[desc_cid])
                    # Also include ancestor signals if direct/descendant signals were sparse
                    if not ev_list:
                        for anc_cid in self.ancestors_by_id.get(cat_id, ()):
                            if anc_cid in evidence_by_concept:
                                ev_list.extend(evidence_by_concept[anc_cid])
                    ev_list.sort(key=lambda s: -s.weight)
                    decisions.append(
                        POIClassificationDecision(
                            poi_id=poi.id,
                            poi_name=poi.name or "",
                            category_id=cat_id,
                            category_path=self.path_labels_by_id[cat_id],
                            confidence=round(min(0.999, conf_val), 4),
                            evidence=tuple(ev_list[:6]),
                            stopping_reason=stop_reason,
                        )
                    )

                for r_id, _ in passing_roots:
                    if r_id in selected_root_ids:
                        _descend_node(r_id)

        descent_trace = EvidenceDescentTrace(
            active_channels=tuple(active_channels),
            threshold_offset=round(eff_offset, 4),
            secondary_branch_ratio=self.secondary_branch_ratio,
            sibling_ambiguity_ratio=self.sibling_ambiguity_ratio,
            location_only_mass=location_only_mass,
            unseen_specialty_mass=round(min(1.0, unseen_mass_accum), 4),
            unseen_specialty_terms=tuple(unseen_terms),
            discovered_subtypes=tuple(discovered_subtypes),
            clauses=tuple(clause_traces),
            signals=tuple(channel_traces),
            gated_auxiliary_count=gated_aux_count,
            node_fusions=tuple(node_fusion_traces),
            root_checks=tuple(root_checks),
            descent_steps=tuple(descent_steps),
            abstained=abstained,
            abstain_reason_code=abstain_code,
            abstain_explanation_tr=abstain_tr,
            implicit_head_mass=round(min(1.0, implicit_head_mass_accum), 4),
        )

        extracted_pats: list[str] = []
        if candidates:
            winner = candidates[0]
            subs = extract_subtree_patterns_from_candidate(
                winner.semantic_tree,
                raw_tokens=raw_tokens,
                raw_hyps_per_token=raw_hyps_per_token,  # type: ignore[arg-type]
                chosen_hyps_by_token=(
                    dict(winner.chosen_hyps_by_token)
                    if winner.chosen_hyps_by_token
                    else None
                ),
            )
            extracted_pats = list(dict.fromkeys(s.canonical_pattern for s in subs))

        sorted_post = tuple(
            sorted(
                ((cid, round(m, 4)) for cid, m in combined_direct.items()),
                key=lambda kv: (-kv[1], kv[0]),
            )
        )
        poi_analysis = LayeredPOIAnalysis(
            poi=poi,
            raw_tokens=tuple(raw_tokens),
            clause_start=c_start,
            clause_end=c_end,
            used_relaxed_grammar=used_relaxed,
            candidates=tuple(candidates),
            concept_posteriors=sorted_post,
            location_only_mass=location_only_mass,
            decisions=tuple(decisions),
            extracted_patterns=tuple(extracted_pats),
            world_inference=world_inf,
            descent_trace=descent_trace,
        )
        batch_in = (
            BatchPOIInput(
                poi_index=0,
                poi_text=poi.name or "",
                raw_tokens=raw_tokens,
                raw_hyps_per_token=raw_hyps_per_token,  # type: ignore[arg-type]
                candidates=candidates,
                clause_start=c_start,
                world_inference=world_inf,
            )
            if raw_tokens
            else None
        )
        return poi_analysis, batch_in

    def classify_poi(self, poi: POI) -> list[POIClassificationDecision]:
        """Classify a single POI using cached analysis if available."""
        cached = self.last_analyses.get(poi.id)
        if cached is not None:
            return list(cached.decisions)
        analysis, _ = self.analyze_and_classify_poi(poi)
        self.last_analyses[poi.id] = analysis
        return list(analysis.decisions)

    def calibrate_world_schemas_empirical_bayes(
        self,
        analyses: Mapping[str, LayeredPOIAnalysis] | None = None,
    ) -> tuple[CalibratedCueRule, ...]:
        """Calibrate Step-03 construction & semantic-world schemas via Dirichlet Empirical Bayes.

        Computes posterior conditional distributions:
            P_hat(c | schema) = (n(c, schema) + alpha_0 * P_0(c)) / (n(schema) + alpha_0)
        where ``P_0(c)`` comes from ``EMPIRICAL_CONSTRUCTION_PRIORS`` when the cue is a known
        container construction (``GEN_YERI``, ``MOD_ATOLYESI``, ``MOD_SERVISI``, ...) or a uniform
        empirical prior across observed concepts for newly mined ``semantic_schema_signature`` frames.
        """
        source_map = analyses if analyses is not None else self.last_analyses
        if not source_map:
            return ()

        cue_support: Counter[str] = Counter()
        cue_labels: dict[str, str] = {}
        cue_types: dict[str, str] = {}
        cue_priors: dict[str, dict[str, float]] = {}
        cue_concept_counts: dict[str, Counter[str]] = defaultdict(Counter)

        for an in source_map.values():
            wi = an.world_inference
            if wi is None or not wi.worlds or not an.decisions:
                continue
            assigned_cids = [d.category_id for d in an.decisions]
            w0 = wi.worlds[0]

            # Cue channel A: Construction Prior ID (when active on container/polymorphic head)
            if w0.construction_prior_id and w0.construction_prior_id in EMPIRICAL_CONSTRUCTION_PRIORS:
                cp = EMPIRICAL_CONSTRUCTION_PRIORS[w0.construction_prior_id]
                cid_key = f"world:constr:{cp.construction_id}"
                cue_labels[cid_key] = f"{cp.label_tr} ({cp.construction_id})"
                cue_types[cid_key] = "container_construction"
                if cid_key not in cue_priors:
                    cue_priors[cid_key] = {vc: vp for vc, vp in cp.venue_priors}
                cue_support[cid_key] += 1
                for dec_cid in assigned_cids:
                    cue_concept_counts[cid_key][dec_cid] += 1

            # Cue channel B: Compositional Semantic World Schema Signature
            if w0.semantic_schema_signature:
                sig_key = f"world:schema:{w0.semantic_schema_signature}"
                cue_labels[sig_key] = w0.semantic_schema_signature
                cue_types[sig_key] = "world_schema"
                cue_support[sig_key] += 1
                for dec_cid in assigned_cids:
                    cue_concept_counts[sig_key][dec_cid] += 1

        alpha = self.prior_strength
        rules: list[CalibratedCueRule] = []
        for cue_id, n_total in cue_support.items():
            if n_total < self.min_pattern_support and cue_id not in cue_priors:
                continue
            counts = cue_concept_counts[cue_id]
            prior_dist = cue_priors.get(cue_id)
            if prior_dist is None:
                # Weak symmetric smoothing across observed concepts for newly discovered schemas
                k_obs = max(len(counts), 1)
                prior_dist = {cid: round(1.0 / k_obs, 4) for cid in counts}

            all_cids = set(prior_dist.keys()) | set(counts.keys())
            posterior: dict[str, float] = {}
            for cid in all_cids:
                p0 = prior_dist.get(cid, 0.0)
                c_cnt = counts.get(cid, 0)
                posterior[cid] = round((c_cnt + alpha * p0) / (n_total + alpha), 4)

            sorted_post = dict(
                sorted(posterior.items(), key=lambda item: (-item[1], item[0]))
            )
            sorted_counts = dict(
                sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            )
            rules.append(
                CalibratedCueRule(
                    cue_id=cue_id,
                    label=cue_labels[cue_id],
                    pattern_type=cue_types[cue_id],
                    support=n_total,
                    prior_distribution=dict(prior_dist),
                    empirical_counts=sorted_counts,
                    posterior_distribution=sorted_post,
                )
            )

        rules.sort(key=lambda r: (-r.support, r.pattern_type, r.cue_id))
        return tuple(rules)

    def induce_from_pois(self, pois: Sequence[POI]) -> Taxonomy:
        """Run the full layered pipeline over ``pois``, calibrate schemas, and build Taxonomy."""
        t0 = perf_counter()
        self.last_analyses = {}
        batch_inputs: list[BatchPOIInput] = []
        member_ids_by_node: dict[str, list[str]] = defaultdict(list)

        for idx, poi in enumerate(pois):
            analysis, b_in = self.analyze_and_classify_poi(poi)
            self.last_analyses[poi.id] = analysis
            if b_in is not None:
                batch_inputs.append(
                    BatchPOIInput(
                        poi_index=idx,
                        poi_text=b_in.poi_text,
                        raw_tokens=b_in.raw_tokens,
                        raw_hyps_per_token=b_in.raw_hyps_per_token,
                        candidates=b_in.candidates,
                        clause_start=b_in.clause_start,
                        world_inference=b_in.world_inference,
                    )
                )
            for dec in analysis.decisions:
                for anc in self.ancestors_by_id.get(dec.category_id, (dec.category_id,)):
                    if poi.id not in member_ids_by_node[anc]:
                        member_ids_by_node[anc].append(poi.id)

        # Stage 2A: Empirical Bayes calibration over Semantic World constructions & schemas
        self.last_calibrated_schemas = self.calibrate_world_schemas_empirical_bayes(
            self.last_analyses
        )

        # Stage 2B: Unsupervised Two-Stage Grammatical -> Semantic Pattern Induction across the batch
        ont_labels = {cid: s.label for cid, s in self.specs_by_id.items()}
        self.last_pattern_induction = induce_batch_grammatical_and_semantic_patterns(
            batch_inputs,
            ontology_root_by_id=self.root_by_id,
            ontology_label_by_id=ont_labels,
            min_pattern_support=self.min_pattern_support,
        )

        # Stage 3: Build pruned Taxonomy over active ontology concepts
        active_ids: set[str] = set()
        if self.prune_empty_branches:
            for cid, members in member_ids_by_node.items():
                if members:
                    active_ids.add(cid)
        else:
            active_ids = set(self.specs_by_id.keys())

        ordered_active = sorted(active_ids, key=lambda c: (self.depth_by_id.get(c, 0), c))
        nodes = tuple(
            TaxonomyNode(id=cid, label=self.specs_by_id[cid].label)
            for cid in ordered_active
        )
        edges = tuple(
            TaxonomyEdge(parent_id=self.specs_by_id[cid].parent_id, child_id=cid)  # type: ignore[arg-type]
            for cid in ordered_active
            if self.specs_by_id[cid].parent_id in active_ids
        )
        seen_assign: set[tuple[str, str]] = set()
        assignments_list: list[POICategoryAssignment] = []
        for poi in pois:
            an = self.last_analyses.get(poi.id)
            if an is None:
                continue
            for dec in an.decisions:
                if dec.category_id in active_ids:
                    pair = (poi.id, dec.category_id)
                    if pair not in seen_assign:
                        seen_assign.add(pair)
                        assignments_list.append(
                            POICategoryAssignment(poi_id=poi.id, category_id=dec.category_id)
                        )

        self.last_elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
        taxonomy = Taxonomy(
            nodes=nodes,
            edges=edges,
            assignments=tuple(assignments_list),
        )
        taxonomy.validate(poi_ids=[p.id for p in pois])
        return taxonomy
