"""Extract exact normalized POI name candidates."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from hashlib import sha256

from poi_classifier.candidate_extraction.base import (
    select_representative_label,
    sort_term_candidates,
)
from poi_classifier.models import POI, TermCandidate
from poi_classifier.text import normalize_label


class ExactNameCandidateExtractor:
    """Group POIs sharing an identical normalized full name."""

    def __init__(self, *, min_support: int = 2) -> None:
        if min_support < 1:
            raise ValueError("min_support must be positive.")
        self.min_support = min_support

    def extract(self, pois: Iterable[POI]) -> list[TermCandidate]:
        support: dict[str, set[str]] = defaultdict(set)
        variants: dict[str, Counter[str]] = defaultdict(Counter)

        for poi in pois:
            if not poi.name:
                continue

            surface = " ".join(poi.name.split())
            key = normalize_label(surface)
            if not key:
                continue

            support[key].add(poi.id)
            variants[key][surface] += 1

        candidates = []
        for key, poi_ids in support.items():
            if len(poi_ids) < self.min_support:
                continue

            label = select_representative_label(variants[key])
            candidate_hash = sha256(key.encode("utf-8")).hexdigest()[:16]
            candidates.append(
                TermCandidate(
                    id=f"exact-name:{candidate_hash}",
                    label=label,
                    poi_ids=tuple(sorted(poi_ids)),
                    evidence_fields=("name",),
                )
            )

        return sort_term_candidates(candidates)
