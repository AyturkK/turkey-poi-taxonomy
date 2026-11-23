"""Standalone Layered Compositional Semantics Pipeline (L0-2 -> L3A CYK -> L3B N-Best).

An independent, strictly unidirectional Turkish POI classification & taxonomy
induction pipeline designed for clean side-by-side comparison against the
legacy ``KnowledgeGuidedHybridInducer``:

  1. Layer 0-2 (+ Layer 4): Pure Turkish phonology, root-first DFS, and
     morphotactic lattice producing ALL surviving morphological hypotheses
     per token (never truncating to top-1 before semantics).
  2. Layer 3A (Pure Turkish CYK CFG): Enumerates all grammatically licensed
     constituency trees with Viterbi deduplication and zero ontology/POI hacks.
  3. Layer 3B (Joint Morphological x Syntactic Compositional Semantics):
     Evaluates all (CYK tree x surviving morphological reading) combinations
     bottom-up, preserving competing branches via softmax posteriors and
     marginalizing concept support across ALL branches.
  4. Unsupervised Two-Stage Pattern Induction: Mines pure grammatical subtree
     patterns across the corpus, specializes them semantically across domains,
     and surfaces structurally-marked distributional concept proposals.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

from poi_classifier.domain.pattern_induction import (
    BatchPOIInput,
    BatchPatternInductionResult,
    extract_subtree_patterns_from_candidate,
    induce_batch_grammatical_and_semantic_patterns,
)
from poi_classifier.domain.semantic_world_reasoner import (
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

_NP_CHART_PARSER = TurkishNPChartParser()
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


class LayeredCompositionalPipeline:
    """Strictly layered Turkish compositional pipeline (independent of legacy cue heuristics)."""

    def __init__(
        self,
        specs: Sequence[OntologyConceptSpec] = TURKIYE_ONTOLOGY_SPECS,
        *,
        min_confidence: float = 0.45,
        secondary_branch_ratio: float = 0.70,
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

        self.min_confidence = min_confidence
        self.secondary_branch_ratio = secondary_branch_ratio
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
        # Optional helper strictly for leak-free external attribute observations (menu/brand/reviews)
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
        self.last_elapsed_ms: float = 0.0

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
        clean = (text or "").strip()
        if not clean:
            return [], [], 0, 0, False, [], None

        analysis = self.resolver.analyze_phrase(clean)
        raw_tokens = [t.raw_token for t in analysis.tokens]
        norm_tokens = [t.normalized_token for t in analysis.tokens]
        if not raw_tokens:
            return [], [], 0, 0, False, [], None

        raw_hyps_per_token = [
            self.resolver.wrapper.process_word_with_fallback(tok) for tok in raw_tokens
        ]
        # Strictly unidirectional handoff (zero upstream WSD leakage into Layer 3B):
        # feed pure Layer 0-2(+4) morphological hypotheses and candidate roles!
        raw_selected_per_token = [
            hyps[0] if hyps else None for hyps in raw_hyps_per_token
        ]

        clauses = analysis.clause_boundaries or ((0, len(raw_tokens)),)
        # Evaluate the primary clause (rightmost non-empty clause, matching Turkish head-final POIs;
        # if multi-clause like "Bahoz Cafe & Oyun Salonu", inspect ALL clauses so multi-venue POIs
        # retain evidence from both sides!)
        c_start, c_end = clauses[-1]
        eff_idx = c_end - 1
        while (
            eff_idx >= c_start
            and analysis.tokens[eff_idx].phrase_role == "PEELED_LEGAL_SHELL"
        ):
            eff_idx -= 1
        if eff_idx < c_start:
            eff_idx = c_end - 1

        title_indices, person_indices = self.resolver._identify_honorific_and_person_indices(
            c_start=c_start,
            eff_idx=eff_idx,
            c_end=c_end,
            norm_tokens=norm_tokens,
            selected_per_token=raw_selected_per_token,
            include_head_as_person=False,
        )
        unconditional_title_indices = {
            idx
            for idx in title_indices
            if is_unconditional_honorific_title(norm_tokens[idx])
        }
        toponym_indices = {
            idx
            for idx in range(len(raw_tokens))
            if _is_toponym_token(norm_tokens[idx], raw_selected_per_token[idx])
        }

        units = _NP_CHART_PARSER.build_atomic_units(
            raw_text=clean,
            raw_tokens=raw_tokens,
            raw_hyps_per_token=raw_hyps_per_token,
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
            selected_per_token=raw_selected_per_token,
            title_indices=title_indices,
            titled_person_indices=person_indices,
            toponym_indices=toponym_indices,
            hyps_per_token=raw_hyps_per_token,
            softmax_temperature=self.softmax_temperature,
            unconditional_title_indices=unconditional_title_indices,
        )
        evaluated = evaluated_all[: self.max_candidate_trees]
        if len(evaluated_all) > len(evaluated) and evaluated:
            from dataclasses import replace as _dc_replace

            p_sum = sum(c.posterior_prob for c in evaluated) or 1.0
            evaluated = [
                _dc_replace(c, posterior_prob=round(c.posterior_prob / p_sum, 4))
                for c in evaluated
            ]

        world_inf = self.world_reasoner.reason(
            evaluated_all,
            raw_tokens=raw_tokens,
            norm_tokens=norm_tokens,
            raw_hyps_per_token=raw_hyps_per_token,
            candidate_title_indices=title_indices,
            unconditional_title_indices=unconditional_title_indices,
            candidate_toponym_indices=toponym_indices,
        )

        return (
            raw_tokens,
            raw_hyps_per_token,  # type: ignore[return-value]
            c_start,
            c_end,
            used_relaxed,
            evaluated,
            world_inf,
        )

    def analyze_and_classify_poi(
        self,
        poi: POI,
    ) -> tuple[LayeredPOIAnalysis, BatchPOIInput | None]:
        """Run full layered analysis + probabilistic compositional classification for one POI."""
        (
            raw_tokens,
            raw_hyps_per_token,
            c_start,
            c_end,
            used_relaxed,
            candidates,
            world_inf,
        ) = self._run_layered_parse(poi.name or "")

        # 1. Marginalize concept probabilities across ALL competing Layer-3B candidate branches!
        #    Also propagate mass up to ontology ancestors for Non-Mandatory Leaf-Node Prediction:
        #      P(node c | POI) = sum_{branch b: b implies c or descendant of c} P(b | POI)
        direct_concept_mass: dict[str, float] = defaultdict(float)
        ancestor_concept_mass: dict[str, float] = defaultdict(float)
        evidence_by_concept: dict[str, list[EvidenceSignal]] = defaultdict(list)
        location_only_mass = 0.0

        for cand in candidates:
            interp = cand.interpretation
            p = cand.posterior_prob
            if interp.is_location_only_reference:
                location_only_mass += p
                continue

            seen_direct: set[str] = set()
            seen_anc: set[str] = set()
            for subj in interp.subject_entities:
                for cid in subj.composed_concept_ids:
                    if cid not in self.specs_by_id or cid in seen_direct:
                        continue
                    seen_direct.add(cid)
                    direct_concept_mass[cid] += p
                    if len(evidence_by_concept[cid]) < 3:
                        evidence_by_concept[cid].append(
                            EvidenceSignal(
                                field="name",
                                source="layered_compositional_3b",
                                matched_text=subj.raw_text,
                                concept_id=cid,
                                weight=round(p, 4),
                                reason=(
                                    f"Dal #{cand.rank} ({p * 100:.1f}%): {interp.winning_tree_brackets} · "
                                    f"{subj.composition_operator}"
                                    + (f" ({subj.explanation})" if subj.explanation else "")
                                ),
                            )
                        )
                    for anc in self.ancestors_by_id.get(cid, (cid,)):
                        if anc not in seen_anc:
                            seen_anc.add(anc)
                            ancestor_concept_mass[anc] += p

        # Optional leak-free external observations (menu/reviews/brand/website/operator/wikipedia)
        if self._external_helper is not None and poi.attribute_observations:
            ext_poi = POI(
                id=poi.id,
                name="",
                attribute_observations=poi.attribute_observations,
            )
            ext_sigs = self._external_helper.extract_poi_evidence(ext_poi)
            # Combine via Noisy-OR into direct & ancestor mass
            ext_by_cid: dict[str, float] = {}
            for sig in ext_sigs:
                if sig.concept_id not in self.specs_by_id:
                    continue
                prev = ext_by_cid.get(sig.concept_id, 0.0)
                ext_by_cid[sig.concept_id] = 1.0 - (1.0 - prev) * (1.0 - min(0.95, sig.weight))
                if len(evidence_by_concept[sig.concept_id]) < 4:
                    evidence_by_concept[sig.concept_id].append(sig)
            for cid, w in ext_by_cid.items():
                direct_concept_mass[cid] = 1.0 - (1.0 - min(0.99, direct_concept_mass[cid])) * (1.0 - w)
                for anc in self.ancestors_by_id.get(cid, (cid,)):
                    ancestor_concept_mass[anc] = 1.0 - (
                        1.0 - min(0.99, ancestor_concept_mass[anc])
                    ) * (1.0 - w)

        # 2. Safe Abstention on pure location references ("Adalet Sarayı Karşısı")
        decisions: list[POIClassificationDecision] = []
        if location_only_mass < 0.60 and ancestor_concept_mass:
            # Top-down confidence-gated descent per supported root branch
            supported_roots = [
                (r, ancestor_concept_mass[r])
                for r in self.roots
                if ancestor_concept_mass.get(r, 0.0) >= self.min_confidence
            ]
            supported_roots.sort(key=lambda kv: (-kv[1], kv[0]))

            if supported_roots:
                best_root_mass = supported_roots[0][1]
                # Keep primary root + strong secondary root only for multi-venue POIs
                selected_roots = [supported_roots[0]]
                for r, m in supported_roots[1:]:
                    if m >= best_root_mass * self.secondary_branch_ratio and m >= self.min_confidence:
                        selected_roots.append((r, m))

                for root_id, _rmass in selected_roots:
                    cur = root_id
                    cur_mass = ancestor_concept_mass[cur]
                    stopping = "reached_most_specific_concept"

                    while True:
                        children = [
                            (ch, ancestor_concept_mass.get(ch, 0.0))
                            for ch in self.children_by_id.get(cur, ())
                            if ancestor_concept_mass.get(ch, 0.0) >= self.min_confidence
                        ]
                        if not children:
                            if self.children_by_id.get(cur):
                                # Check if any child had sub-threshold mass (meaning stopped high safely)
                                any_sub = any(
                                    ancestor_concept_mass.get(ch, 0.0) > 0.0
                                    for ch in self.children_by_id.get(cur, ())
                                )
                                if any_sub:
                                    stopping = "stopped_at_supported_ancestor"
                            break
                        children.sort(key=lambda kv: (-kv[1], kv[0]))
                        top_ch, top_ch_mass = children[0]
                        # Non-Mandatory Leaf-Node Prediction: if two sibling children split
                        # probability closely without a clear winner, stop safely at parent!
                        if (
                            len(children) >= 2
                            and children[1][1] >= top_ch_mass * 0.85
                            and top_ch_mass < 0.70
                        ):
                            stopping = "stopped_at_supported_ancestor"
                            break
                        cur = top_ch
                        cur_mass = top_ch_mass

                    # Gather traceable evidence supporting ``cur`` or its descendants
                    ev_list: list[EvidenceSignal] = []
                    for cid, sigs in evidence_by_concept.items():
                        if cur in self.ancestors_by_id.get(cid, ()):
                            ev_list.extend(sigs)
                    ev_list.sort(key=lambda s: -s.weight)

                    decisions.append(
                        POIClassificationDecision(
                            poi_id=poi.id,
                            poi_name=poi.name or "",
                            category_id=cur,
                            category_path=self.path_labels_by_id[cur],
                            confidence=round(min(0.999, cur_mass), 4),
                            evidence=tuple(ev_list[:6]),
                            stopping_reason=stopping,
                        )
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
                ((cid, round(m, 4)) for cid, m in direct_concept_mass.items()),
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
            location_only_mass=round(location_only_mass, 4),
            decisions=tuple(decisions),
            extracted_patterns=tuple(extracted_pats),
            world_inference=world_inf,
        )
        batch_in = (
            BatchPOIInput(
                poi_index=0,
                poi_text=poi.name or "",
                raw_tokens=raw_tokens,
                raw_hyps_per_token=raw_hyps_per_token,  # type: ignore[arg-type]
                candidates=candidates,
                clause_start=c_start,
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

    def induce_from_pois(self, pois: Sequence[POI]) -> Taxonomy:
        """Run the full 3-stage layered pipeline over ``pois`` and build the resulting Taxonomy."""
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
                    )
                )
            for dec in analysis.decisions:
                for anc in self.ancestors_by_id.get(dec.category_id, (dec.category_id,)):
                    if poi.id not in member_ids_by_node[anc]:
                        member_ids_by_node[anc].append(poi.id)

        # Stage 2: Unsupervised Two-Stage Grammatical -> Semantic Pattern Induction across the batch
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
