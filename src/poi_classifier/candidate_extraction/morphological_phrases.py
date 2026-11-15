"""Extract morphologically normalized phrase candidates from POI names."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from hashlib import sha256

from poi_classifier.candidate_extraction.base import (
    select_representative_label,
    sort_term_candidates,
)
from poi_classifier.concept_extraction.phrase import (
    TOKEN_PATTERN,
    normalize_token,
)
from poi_classifier.models import POI, TermCandidate
from poi_classifier.text import normalize_label

__all__ = ["MorphologicalPhraseCandidateExtractor", "normalize_token"]


class MorphologicalPhraseCandidateExtractor:
    """Extract repeated POI name n-grams using Turkish suffix normalization.

    Shorter phrases that share the exact same supporting POI set as a longer
    containing phrase are suppressed (sub-phrase suppression), reducing nested
    fragment noise while preserving multi-word place types.
    """

    def __init__(
        self,
        *,
        min_support: int = 2,
        max_ngram_size: int = 3,
        excluded_tokens: Sequence[str] = (),
    ) -> None:
        if min_support < 1:
            raise ValueError("min_support must be positive.")
        if max_ngram_size < 1:
            raise ValueError("max_ngram_size must be positive.")

        self.min_support = min_support
        self.max_ngram_size = max_ngram_size
        self.excluded_tokens = {
            normalize_label(token) for token in excluded_tokens if token.strip()
        }

    def extract(self, pois: Iterable[POI]) -> list[TermCandidate]:
        support: dict[tuple[str, ...], set[str]] = defaultdict(set)
        variants: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)

        for poi in pois:
            if not poi.name:
                continue

            tokens = TOKEN_PATTERN.findall(poi.name)
            raw_normalized = [normalize_label(token) for token in tokens]
            normalized = [normalize_token(token) for token in tokens]
            phrases: dict[tuple[str, ...], set[str]] = defaultdict(set)

            for size in range(1, min(len(tokens), self.max_ngram_size) + 1):
                for start in range(len(tokens) - size + 1):
                    key = tuple(normalized[start : start + size])
                    if not all(key):
                        continue
                    raw_span = raw_normalized[start : start + size]
                    if any(
                        stem in self.excluded_tokens or raw in self.excluded_tokens
                        for stem, raw in zip(key, raw_span)
                    ):
                        continue

                    surface = " ".join(tokens[start : start + size])
                    phrases[key].add(surface)

            for key, surface_forms in phrases.items():
                support[key].add(poi.id)
                for surface in surface_forms:
                    variants[key][surface] += 1

        eligible = {
            key: poi_ids
            for key, poi_ids in support.items()
            if len(poi_ids) >= self.min_support
        }
        suppressed = _find_suppressed_subphrases(eligible)

        candidates = []
        for key, poi_ids in eligible.items():
            if key in suppressed:
                continue

            label = select_representative_label(variants[key])
            candidate_hash = sha256(" ".join(key).encode("utf-8")).hexdigest()[:16]
            candidates.append(
                TermCandidate(
                    id=f"morph-phrase:{candidate_hash}",
                    label=label,
                    poi_ids=tuple(sorted(poi_ids)),
                    evidence_fields=("name",),
                )
            )

        return sort_term_candidates(candidates)


def _find_suppressed_subphrases(
    eligible: dict[tuple[str, ...], set[str]],
) -> set[tuple[str, ...]]:
    suppressed: set[tuple[str, ...]] = set()
    for short_key, short_ids in eligible.items():
        for long_key, long_ids in eligible.items():
            if len(long_key) <= len(short_key) or short_ids != long_ids:
                continue
            if any(
                long_key[i : i + len(short_key)] == short_key
                for i in range(len(long_key) - len(short_key) + 1)
            ):
                suppressed.add(short_key)
                break
    return suppressed
