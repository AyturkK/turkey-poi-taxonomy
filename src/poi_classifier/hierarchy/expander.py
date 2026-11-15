"""Expand a curated seed taxonomy with candidate terms and POI evidence."""

from collections import defaultdict, deque
from collections.abc import Sequence

from poi_classifier.hierarchy.inducer import (
    assign_most_specific_pois,
    deduplicate_candidates_by_label,
    resolve_forest_edges,
)
from poi_classifier.hierarchy.lexical import (
    HybridRelationProposer,
    LexicalHeadSubsumptionProposer,
    morphological_tokens,
)
from poi_classifier.hierarchy.subsumption import SupportSubsumptionProposer
from poi_classifier.models import TermCandidate
from poi_classifier.taxonomy import (
    HierarchyRelationProposer,
    POICategoryAssignment,
    Taxonomy,
    TaxonomyNode,
)
from poi_classifier.text import normalize_label


class SubsumptionTaxonomyExpander:
    """Expand an existing seed taxonomy downward using extracted term candidates.

    All seed nodes and seed edges are preserved verbatim. Candidate terms that
    match a seed category contribute POI evidence to that seed node rather than
    duplicating it; remaining candidates are attached beneath seed nodes (or
    beneath newly attached descendants) via the configured relation proposer.
    """

    def __init__(
        self,
        *,
        proposer: HierarchyRelationProposer | None = None,
        allow_new_roots: bool = False,
        assign_pois: bool = True,
    ) -> None:
        self.proposer = proposer or HybridRelationProposer(
            (
                LexicalHeadSubsumptionProposer(),
                SupportSubsumptionProposer(),
            )
        )
        self.allow_new_roots = allow_new_roots
        self.assign_pois = assign_pois

    def expand(
        self,
        seed: Taxonomy,
        candidates: Sequence[TermCandidate],
    ) -> Taxonomy:
        seed.validate()
        seed_node_ids = {node.id for node in seed.nodes}
        seed_by_norm: dict[str, str] = {}
        seed_by_morph: dict[tuple[str, ...], str] = {}
        for node in seed.nodes:
            norm = normalize_label(node.label)
            if norm and norm not in seed_by_norm:
                seed_by_norm[norm] = node.id
            morph = morphological_tokens(node.label)
            if morph and morph not in seed_by_morph:
                seed_by_morph[morph] = node.id

        seed_support: dict[str, set[str]] = {node.id: set() for node in seed.nodes}
        for assignment in seed.assignments:
            seed_support[assignment.category_id].add(assignment.poi_id)

        unmatched: list[TermCandidate] = []
        for candidate in deduplicate_candidates_by_label(candidates):
            norm = normalize_label(candidate.label)
            morph = morphological_tokens(candidate.label)
            matched_seed_id = seed_by_norm.get(norm)
            if matched_seed_id is None and morph:
                matched_seed_id = seed_by_morph.get(morph)

            if matched_seed_id is not None:
                seed_support[matched_seed_id].update(candidate.poi_ids)
                continue
            unmatched.append(candidate)

        new_candidates: list[TermCandidate] = []
        used_ids = set(seed_node_ids)
        for candidate in unmatched:
            candidate_id = candidate.id
            while candidate_id in used_ids:
                candidate_id = f"expanded:{candidate_id}"
            used_ids.add(candidate_id)
            new_candidates.append(
                TermCandidate(
                    id=candidate_id,
                    label=candidate.label,
                    poi_ids=candidate.poi_ids,
                    evidence_fields=candidate.evidence_fields,
                )
            )

        seed_candidates = [
            TermCandidate(
                id=node.id,
                label=node.label,
                poi_ids=tuple(sorted(seed_support[node.id])),
                evidence_fields=("seed",),
            )
            for node in seed.nodes
        ]
        all_candidates = [*seed_candidates, *new_candidates]
        candidate_support = {
            candidate.id: set(candidate.poi_ids) for candidate in all_candidates
        }

        proposals = self.proposer.propose(all_candidates) if all_candidates else []
        fixed_edges = [(edge.parent_id, edge.child_id) for edge in seed.edges]
        edges = resolve_forest_edges(
            proposals,
            candidate_support,
            fixed_edges=fixed_edges,
            protected_children=seed_node_ids,
        )

        if self.allow_new_roots:
            kept_node_ids = set(candidate_support)
        else:
            kept_node_ids = _reachable_from_seeds(seed_node_ids, edges)

        kept_edges = [
            edge
            for edge in edges
            if edge.parent_id in kept_node_ids and edge.child_id in kept_node_ids
        ]
        new_nodes_by_id = {
            candidate.id: TaxonomyNode(id=candidate.id, label=candidate.label)
            for candidate in new_candidates
            if candidate.id in kept_node_ids
        }
        ordered_new_nodes = [
            new_nodes_by_id[candidate.id]
            for candidate in new_candidates
            if candidate.id in new_nodes_by_id
        ]
        nodes = (*seed.nodes, *ordered_new_nodes)

        assignments: tuple[POICategoryAssignment, ...] = seed.assignments
        if self.assign_pois:
            kept_support = {
                node_id: candidate_support[node_id] for node_id in kept_node_ids
            }
            assignments = assign_most_specific_pois(kept_support, kept_edges)

        expanded = Taxonomy(
            nodes=nodes,
            edges=tuple(kept_edges),
            assignments=assignments,
        )
        expanded.validate()
        return expanded


def _reachable_from_seeds(
    seed_node_ids: set[str],
    edges: Sequence,
) -> set[str]:
    children_map: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        children_map[edge.parent_id].append(edge.child_id)

    reachable = set(seed_node_ids)
    queue = deque(seed_node_ids)
    while queue:
        current = queue.popleft()
        for child_id in children_map.get(current, ()):
            if child_id not in reachable:
                reachable.add(child_id)
                queue.append(child_id)
    return reachable
