"""Shared contracts and helpers for candidate term extraction methods."""

from collections import Counter
from collections.abc import Iterable
from typing import Protocol

from poi_classifier.models import POI, TermCandidate


class CandidateExtractor(Protocol):
    def extract(self, pois: Iterable[POI]) -> list[TermCandidate]: ...


def select_representative_label(variants: Counter[str]) -> str:
    """Pick the most frequent surface variant with deterministic tie-breaking."""

    return min(
        variants,
        key=lambda variant: (-variants[variant], variant.casefold(), variant),
    )


def sort_term_candidates(candidates: Iterable[TermCandidate]) -> list[TermCandidate]:
    """Sort candidates by support descending, then label and ID."""

    return sorted(
        candidates,
        key=lambda candidate: (
            -len(candidate.poi_ids),
            candidate.label.casefold(),
            candidate.id,
        ),
    )
