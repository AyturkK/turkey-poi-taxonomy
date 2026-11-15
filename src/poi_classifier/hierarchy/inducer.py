"""Induce a single-parent taxonomy forest from term candidates and relation proposers."""

from collections import defaultdict, deque
from collections.abc import Iterable, Sequence

from poi_classifier.hierarchy.subsumption import SupportSubsumptionProposer
from poi_classifier.models import TermCandidate
from poi_classifier.taxonomy import (
    HierarchyRelationProposer,
    POICategoryAssignment,
    Taxonomy,
    TaxonomyEdge,
    TaxonomyEdgeCandidate,
    TaxonomyNode,
)
from poi_classifier.text import normalize_label


class RelationGraphTaxonomyInducer:
    """Construct a validated category forest from candidate terms.

    Resolves proposed edges into an acyclic graph, removes transitive shortcut
    edges so concepts attach to their most specific ancestor, enforces the
    single-parent forest constraint, and assigns each POI to its most specific
    supporting category nodes.
    """

    def __init__(
        self,
        *,
        proposer: HierarchyRelationProposer | None = None,
        assign_pois: bool = True,
    ) -> None:
        self.proposer = proposer or SupportSubsumptionProposer()
        self.assign_pois = assign_pois

    def induce(self, candidates: Sequence[TermCandidate]) -> Taxonomy:
        dedup_candidates = deduplicate_candidates_by_label(candidates)
        if not dedup_candidates:
            return Taxonomy()

        candidate_support = {
            candidate.id: set(candidate.poi_ids) for candidate in dedup_candidates
        }
        proposals = self.proposer.propose(dedup_candidates)
        edges = resolve_forest_edges(proposals, candidate_support)

        nodes = tuple(
            TaxonomyNode(id=candidate.id, label=candidate.label)
            for candidate in dedup_candidates
        )
        assignments: tuple[POICategoryAssignment, ...] = ()
        if self.assign_pois:
            assignments = assign_most_specific_pois(candidate_support, edges)

        taxonomy = Taxonomy(
            nodes=nodes,
            edges=tuple(edges),
            assignments=assignments,
        )
        taxonomy.validate()
        return taxonomy


def deduplicate_candidates_by_label(
    candidates: Sequence[TermCandidate],
) -> list[TermCandidate]:
    """Merge candidates sharing the same normalized label while keeping stable IDs."""

    grouped: dict[str, list[TermCandidate]] = defaultdict(list)
    for candidate in candidates:
        key = normalize_label(candidate.label)
        if key:
            grouped[key].append(candidate)

    merged: list[TermCandidate] = []
    for group in grouped.values():
        representative = min(
            group,
            key=lambda item: (
                -len(set(item.poi_ids)),
                item.label.casefold(),
                item.label,
                item.id,
            ),
        )
        poi_ids = tuple(
            sorted({poi_id for item in group for poi_id in item.poi_ids})
        )
        evidence_fields = tuple(
            sorted({field for item in group for field in item.evidence_fields})
        )
        merged.append(
            TermCandidate(
                id=representative.id,
                label=representative.label,
                poi_ids=poi_ids,
                evidence_fields=evidence_fields,
            )
        )

    return sorted(
        merged,
        key=lambda item: (-len(item.poi_ids), item.label.casefold(), item.id),
    )


def is_reachable(
    children: dict[str, set[str]],
    start: str,
    target: str,
) -> bool:
    """Return True if ``target`` is reachable from ``start`` along directed edges."""

    if start == target:
        return True
    visited = {start}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for nxt in children.get(current, ()):
            if nxt == target:
                return True
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return False


def resolve_forest_edges(
    proposals: Sequence[TaxonomyEdgeCandidate],
    candidate_support: dict[str, set[str]],
    *,
    fixed_edges: Iterable[tuple[str, str]] = (),
    protected_children: set[str] | frozenset[str] = frozenset(),
) -> list[TaxonomyEdge]:
    """Resolve proposed edges into a transitively reduced single-parent forest."""

    dag_children: dict[str, set[str]] = defaultdict(set)
    fixed_edge_set: set[tuple[str, str]] = set()
    for parent_id, child_id in fixed_edges:
        dag_children[parent_id].add(child_id)
        fixed_edge_set.add((parent_id, child_id))

    ordered = sorted(
        proposals,
        key=lambda edge: (
            -edge.parent_given_child,
            edge.child_given_parent,
            -len(edge.shared_poi_ids),
            edge.parent_candidate_id,
            edge.child_candidate_id,
        ),
    )

    dag_edges: dict[tuple[str, str], TaxonomyEdgeCandidate] = {}
    for edge in ordered:
        parent_id = edge.parent_candidate_id
        child_id = edge.child_candidate_id
        if parent_id == child_id:
            continue
        if parent_id not in candidate_support or child_id not in candidate_support:
            continue
        if child_id in protected_children:
            continue
        pair = (parent_id, child_id)
        if pair in dag_edges or pair in fixed_edge_set:
            continue
        if is_reachable(dag_children, child_id, parent_id):
            continue

        dag_children[parent_id].add(child_id)
        dag_edges[pair] = edge

    # Transitive reduction: drop proposed direct edges when a longer directed
    # path through another child already connects parent_id to child_id.
    for pair in list(dag_edges):
        parent_id, child_id = pair
        has_indirect_path = any(
            neighbor != child_id and is_reachable(dag_children, neighbor, child_id)
            for neighbor in dag_children.get(parent_id, ())
        )
        if has_indirect_path:
            dag_children[parent_id].discard(child_id)
            del dag_edges[pair]

    # Single-parent forest enforcement.
    incoming: dict[str, list[TaxonomyEdgeCandidate]] = defaultdict(list)
    for edge in dag_edges.values():
        incoming[edge.child_candidate_id].append(edge)

    selected_pairs: set[tuple[str, str]] = set(fixed_edge_set)
    fixed_children = {child_id for _, child_id in fixed_edge_set}
    for child_id, edges_for_child in incoming.items():
        if child_id in fixed_children:
            continue
        best = max(
            edges_for_child,
            key=lambda edge: (
                edge.parent_given_child,
                -edge.child_given_parent,
                len(edge.shared_poi_ids),
                -len(candidate_support[edge.parent_candidate_id]),
                edge.parent_candidate_id,
            ),
        )
        selected_pairs.add((best.parent_candidate_id, best.child_candidate_id))

    return [
        TaxonomyEdge(parent_id=parent_id, child_id=child_id)
        for parent_id, child_id in sorted(selected_pairs)
    ]


def assign_most_specific_pois(
    node_poi_sets: dict[str, set[str]],
    edges: Iterable[TaxonomyEdge],
) -> tuple[POICategoryAssignment, ...]:
    """Assign each POI only to its deepest supporting category nodes per branch."""

    children_map: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        children_map[edge.parent_id].append(edge.child_id)

    descendants_cache: dict[str, set[str]] = {}

    def _descendants(node_id: str) -> set[str]:
        if node_id in descendants_cache:
            return descendants_cache[node_id]
        result: set[str] = set()
        for child_id in children_map.get(node_id, ()):
            result.add(child_id)
            result.update(_descendants(child_id))
        descendants_cache[node_id] = result
        return result

    poi_to_nodes: dict[str, set[str]] = defaultdict(set)
    for node_id, poi_ids in node_poi_sets.items():
        for poi_id in poi_ids:
            poi_to_nodes[poi_id].add(node_id)

    assignments: list[POICategoryAssignment] = []
    for poi_id in sorted(poi_to_nodes):
        supporting = poi_to_nodes[poi_id]
        for category_id in sorted(supporting):
            if not (_descendants(category_id) & supporting):
                assignments.append(
                    POICategoryAssignment(poi_id=poi_id, category_id=category_id)
                )

    return tuple(assignments)
