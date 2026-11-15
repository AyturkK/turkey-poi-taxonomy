"""Composite candidate extraction and candidate filtering helpers."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from hashlib import sha256
from typing import Protocol

from poi_classifier.candidate_extraction.base import (
    CandidateExtractor,
    sort_term_candidates,
)
from poi_classifier.models import POI, TermCandidate
from poi_classifier.text import normalize_label


class CandidateFilter(Protocol):
    """Filter or prune extracted term candidates before hierarchy construction."""

    def filter(
        self,
        candidates: Sequence[TermCandidate],
        pois: Sequence[POI],
    ) -> list[TermCandidate]: ...


class SupportRangeCandidateFilter:
    """Keep candidates whose POI support falls within configured bounds."""

    def __init__(
        self,
        *,
        min_support: int = 1,
        max_support_ratio: float = 1.0,
    ) -> None:
        if min_support < 1:
            raise ValueError("min_support must be positive.")
        if not 0.0 < max_support_ratio <= 1.0:
            raise ValueError("max_support_ratio must be in (0, 1].")

        self.min_support = min_support
        self.max_support_ratio = max_support_ratio

    def filter(
        self,
        candidates: Sequence[TermCandidate],
        pois: Sequence[POI],
    ) -> list[TermCandidate]:
        poi_count = len(pois)
        kept = []
        for candidate in candidates:
            support = len(set(candidate.poi_ids))
            if support < self.min_support:
                continue
            if poi_count > 0 and (support / poi_count) > self.max_support_ratio:
                continue
            kept.append(candidate)
        return kept


class CompositeCandidateExtractor:
    """Combine multiple candidate extractors and merge matching labels."""

    def __init__(
        self,
        extractors: Sequence[CandidateExtractor],
        *,
        min_support: int = 1,
    ) -> None:
        if not extractors:
            raise ValueError("CompositeCandidateExtractor requires at least one extractor.")
        if min_support < 1:
            raise ValueError("min_support must be positive.")

        self.extractors = tuple(extractors)
        self.min_support = min_support

    def extract(self, pois: Iterable[POI]) -> list[TermCandidate]:
        poi_list = list(pois)
        grouped: dict[str, list[TermCandidate]] = defaultdict(list)

        for extractor in self.extractors:
            for candidate in extractor.extract(poi_list):
                key = normalize_label(candidate.label)
                if key:
                    grouped[key].append(candidate)

        merged = []
        for key, group in grouped.items():
            poi_ids = tuple(
                sorted({poi_id for item in group for poi_id in item.poi_ids})
            )
            if len(poi_ids) < self.min_support:
                continue

            evidence_fields = tuple(
                sorted({field for item in group for field in item.evidence_fields})
            )
            best = min(
                group,
                key=lambda item: (
                    -len(set(item.poi_ids)),
                    item.label.casefold(),
                    item.label,
                    item.id,
                ),
            )
            candidate_hash = sha256(key.encode("utf-8")).hexdigest()[:16]
            merged.append(
                TermCandidate(
                    id=f"composite:{candidate_hash}",
                    label=best.label,
                    poi_ids=poi_ids,
                    evidence_fields=evidence_fields,
                )
            )

        return sort_term_candidates(merged)
