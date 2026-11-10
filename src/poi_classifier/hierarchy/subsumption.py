"""POI-support subsumption baseline for proposing taxonomy relations."""

from collections.abc import Sequence

from poi_classifier.models import TermCandidate
from poi_classifier.taxonomy import TaxonomyEdgeCandidate


class SupportSubsumptionProposer:
    """Propose broad-to-specific candidates from asymmetric POI support.

    For candidate terms A and B, estimate P(A|B) and P(B|A) from their
    supporting POI sets. A is proposed as B's parent when B's POIs tend to also
    support A, but A's support is broader. This is a relation proposal only:
    co-support does not establish semantic ``is-a`` and needs review.
    """

    def __init__(
        self,
        *,
        min_support: int = 2,
        min_parent_given_child: float = 0.8,
        min_direction_margin: float = 0.2,
    ) -> None:
        if min_support < 1:
            raise ValueError("min_support must be positive.")
        if not 0 <= min_parent_given_child <= 1:
            raise ValueError("min_parent_given_child must be between 0 and 1.")
        if not 0 <= min_direction_margin <= 1:
            raise ValueError("min_direction_margin must be between 0 and 1.")

        self.min_support = min_support
        self.min_parent_given_child = min_parent_given_child
        self.min_direction_margin = min_direction_margin

    def propose(
        self,
        candidates: Sequence[TermCandidate],
    ) -> list[TaxonomyEdgeCandidate]:
        eligible = [
            candidate
            for candidate in candidates
            if len(set(candidate.poi_ids)) >= self.min_support
        ]
        proposals = []

        for index, first in enumerate(eligible):
            first_support = set(first.poi_ids)
            for second in eligible[index + 1 :]:
                second_support = set(second.poi_ids)
                shared = first_support & second_support
                if not shared:
                    continue

                first_given_second = len(shared) / len(second_support)
                second_given_first = len(shared) / len(first_support)
                if first_given_second - second_given_first >= self.min_direction_margin:
                    parent, child = first, second
                    parent_given_child = first_given_second
                    child_given_parent = second_given_first
                elif second_given_first - first_given_second >= self.min_direction_margin:
                    parent, child = second, first
                    parent_given_child = second_given_first
                    child_given_parent = first_given_second
                else:
                    continue

                if parent_given_child < self.min_parent_given_child:
                    continue

                proposals.append(
                    TaxonomyEdgeCandidate(
                        parent_candidate_id=parent.id,
                        child_candidate_id=child.id,
                        parent_given_child=parent_given_child,
                        child_given_parent=child_given_parent,
                        shared_poi_ids=tuple(sorted(shared)),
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
