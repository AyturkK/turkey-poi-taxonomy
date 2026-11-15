"""Taxonomy output models, separate from POI records and term candidates."""

from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from poi_classifier.models import POI, TermCandidate


@dataclass(frozen=True)
class TaxonomyNode:
    """A place-type category in the generated taxonomy."""

    id: str
    label: str


@dataclass(frozen=True)
class TaxonomyEdge:
    """A parent-to-child ``is-a`` relation between two categories."""

    parent_id: str
    child_id: str


@dataclass(frozen=True)
class POICategoryAssignment:
    """An assignment of a real POI record to a taxonomy category."""

    poi_id: str
    category_id: str


@dataclass(frozen=True)
class TaxonomyEdgeCandidate:
    """A proposed, unreviewed parent-child relation between term candidates."""

    parent_candidate_id: str
    child_candidate_id: str
    parent_given_child: float
    child_given_parent: float
    shared_poi_ids: tuple[str, ...]


@dataclass(frozen=True)
class Taxonomy:
    """A category forest with separately stored, potentially multiple POI labels.

    The initial representation allows several top-level categories and multiple
    category assignments per POI, while each category has at most one parent.
    This keeps category paths simple; polyhierarchy can be added if evidence
    shows it is needed.
    """

    nodes: tuple[TaxonomyNode, ...] = ()
    edges: tuple[TaxonomyEdge, ...] = ()
    assignments: tuple[POICategoryAssignment, ...] = ()

    def validate(self, poi_ids: Iterable[str] | None = None) -> None:
        """Raise ``ValueError`` when IDs or hierarchy structure are invalid."""

        node_ids = [node.id for node in self.nodes]
        known_nodes = set(node_ids)
        if len(known_nodes) != len(node_ids):
            raise ValueError("Taxonomy node IDs must be unique.")
        if any(not node.id.strip() or not node.label.strip() for node in self.nodes):
            raise ValueError("Taxonomy node IDs and labels must not be empty.")

        children: dict[str, list[str]] = defaultdict(list)
        indegree = dict.fromkeys(known_nodes, 0)
        seen_edges: set[tuple[str, str]] = set()

        for edge in self.edges:
            pair = (edge.parent_id, edge.child_id)
            if pair in seen_edges:
                raise ValueError(f"Duplicate taxonomy edge: {pair}.")
            seen_edges.add(pair)
            if edge.parent_id not in known_nodes or edge.child_id not in known_nodes:
                raise ValueError(f"Taxonomy edge references an unknown node: {pair}.")
            if edge.parent_id == edge.child_id:
                raise ValueError("A taxonomy node cannot be its own parent.")
            if indegree[edge.child_id] != 0:
                raise ValueError(
                    f"Taxonomy node has more than one parent: {edge.child_id}."
                )

            children[edge.parent_id].append(edge.child_id)
            indegree[edge.child_id] += 1

        ready = deque(node_id for node_id, degree in indegree.items() if degree == 0)
        visited = 0
        while ready:
            node_id = ready.popleft()
            visited += 1
            for child_id in children[node_id]:
                indegree[child_id] -= 1
                if indegree[child_id] == 0:
                    ready.append(child_id)

        if visited != len(known_nodes):
            raise ValueError("Taxonomy hierarchy must be acyclic.")

        known_assignments: set[tuple[str, str]] = set()
        valid_poi_ids = set(poi_ids) if poi_ids is not None else None
        for assignment in self.assignments:
            pair = (assignment.poi_id, assignment.category_id)
            if not assignment.poi_id.strip():
                raise ValueError("POI assignment IDs must not be empty.")
            if pair in known_assignments:
                raise ValueError(f"Duplicate POI category assignment: {pair}.")
            known_assignments.add(pair)
            if assignment.category_id not in known_nodes:
                raise ValueError(
                    f"POI assignment references an unknown category: {pair}."
                )
            if valid_poi_ids is not None and assignment.poi_id not in valid_poi_ids:
                raise ValueError(f"POI assignment references an unknown POI: {pair}.")


class TaxonomyInducer(Protocol):
    """Build a taxonomy from candidate terms without a supplied hierarchy."""

    def induce(self, candidates: Sequence[TermCandidate]) -> Taxonomy: ...


class TaxonomyExpander(Protocol):
    """Expand a supplied taxonomy using candidate terms."""

    def expand(
        self,
        seed: Taxonomy,
        candidates: Sequence[TermCandidate],
    ) -> Taxonomy: ...


class HierarchyRelationProposer(Protocol):
    """Propose candidate parent-child relations for later review."""

    def propose(
        self,
        candidates: Sequence[TermCandidate],
    ) -> list[TaxonomyEdgeCandidate]: ...


class DirectTaxonomyInducer(Protocol):
    """Induce a taxonomy directly from POI records without candidate extraction."""

    def induce_from_pois(self, pois: Sequence[POI]) -> Taxonomy: ...
