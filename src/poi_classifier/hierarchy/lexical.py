"""Lexical-head and hybrid hierarchy relation proposers."""

from collections.abc import Sequence

from poi_classifier.candidate_extraction.morphological_phrases import (
    normalize_token,
)
from poi_classifier.concept_extraction.phrase import TOKEN_PATTERN
from poi_classifier.models import TermCandidate
from poi_classifier.taxonomy import HierarchyRelationProposer, TaxonomyEdgeCandidate


def morphological_tokens(label: str) -> tuple[str, ...]:
    """Tokenize a label and strip basic Turkish suffixes per token."""

    tokens = TOKEN_PATTERN.findall(label)
    return tuple(stem for token in tokens if (stem := normalize_token(token)))


class LexicalHeadSubsumptionProposer:
    """Propose ``is-a`` relations when a multi-word term ends with a head term.

    In Turkish and English compound place types (for example,
    ``Balık Restoranı`` -> ``Restoran`` or ``Adana Kebap Salonu`` ->
    ``Kebap Salonu``), the trailing tokens typically name the broader head type.
    Matching uses basic suffix normalization so inflected head compounds link
    to uninflected parent candidates even when their exact n-grams do not overlap.
    """

    def __init__(
        self,
        *,
        min_support: int = 2,
        require_poi_overlap: bool = False,
    ) -> None:
        if min_support < 1:
            raise ValueError("min_support must be positive.")
        self.min_support = min_support
        self.require_poi_overlap = require_poi_overlap

    def propose(
        self,
        candidates: Sequence[TermCandidate],
    ) -> list[TaxonomyEdgeCandidate]:
        eligible: list[tuple[TermCandidate, tuple[str, ...], set[str]]] = []
        for candidate in candidates:
            support_set = set(candidate.poi_ids)
            is_seed = "seed" in candidate.evidence_fields
            if len(support_set) < self.min_support and not is_seed:
                continue
            tokens = morphological_tokens(candidate.label)
            if not tokens:
                continue
            eligible.append((candidate, tokens, support_set))

        proposals: list[TaxonomyEdgeCandidate] = []
        for parent, parent_tokens, parent_support in eligible:
            parent_len = len(parent_tokens)
            for child, child_tokens, child_support in eligible:
                if parent.id == child.id:
                    continue
                if len(child_tokens) <= parent_len:
                    continue
                if child_tokens[-parent_len:] != parent_tokens:
                    continue

                shared = tuple(sorted(parent_support & child_support))
                if self.require_poi_overlap and not shared:
                    continue

                if shared and child_support:
                    parent_given_child = len(shared) / len(child_support)
                    child_given_parent = (
                        len(shared) / len(parent_support) if parent_support else 0.0
                    )
                else:
                    parent_given_child = 1.0
                    child_given_parent = 0.0

                proposals.append(
                    TaxonomyEdgeCandidate(
                        parent_candidate_id=parent.id,
                        child_candidate_id=child.id,
                        parent_given_child=parent_given_child,
                        child_given_parent=child_given_parent,
                        shared_poi_ids=shared,
                    )
                )

        return sorted(
            proposals,
            key=lambda proposal: (
                -proposal.parent_given_child,
                proposal.child_given_parent,
                proposal.parent_candidate_id,
                proposal.child_candidate_id,
            ),
        )


class HybridRelationProposer:
    """Combine multiple relation proposers, keeping the strongest edge per pair."""

    def __init__(self, proposers: Sequence[HierarchyRelationProposer]) -> None:
        if not proposers:
            raise ValueError("HybridRelationProposer requires at least one proposer.")
        self.proposers = tuple(proposers)

    def propose(
        self,
        candidates: Sequence[TermCandidate],
    ) -> list[TaxonomyEdgeCandidate]:
        best_by_pair: dict[tuple[str, str], TaxonomyEdgeCandidate] = {}

        for proposer in self.proposers:
            for proposal in proposer.propose(candidates):
                pair = (proposal.parent_candidate_id, proposal.child_candidate_id)
                existing = best_by_pair.get(pair)
                if existing is None or _edge_rank(proposal) > _edge_rank(existing):
                    best_by_pair[pair] = proposal

        return sorted(
            best_by_pair.values(),
            key=lambda proposal: (
                -proposal.parent_given_child,
                proposal.child_given_parent,
                proposal.parent_candidate_id,
                proposal.child_candidate_id,
            ),
        )


def _edge_rank(edge: TaxonomyEdgeCandidate) -> tuple[float, float, int]:
    return (
        edge.parent_given_child,
        -edge.child_given_parent,
        len(edge.shared_poi_ids),
    )
