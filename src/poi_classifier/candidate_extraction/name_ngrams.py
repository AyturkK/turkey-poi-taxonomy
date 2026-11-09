"""Extract repeated contiguous n-grams from POI names as review candidates."""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from hashlib import sha256

from poi_classifier.models import POI, TermCandidate
from poi_classifier.text import normalize_label

TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


class NameNgramCandidateExtractor:
    """Find repeated name phrases without stemming or asserting their type.

    This is an explainable frequency baseline. It can surface brand and place
    names, so its output requires review before any taxonomy use.
    """

    def __init__(
        self,
        *,
        min_support: int = 3,
        max_ngram_size: int = 4,
        excluded_tokens: Sequence[str] = (),
    ) -> None:
        if min_support < 1:
            raise ValueError("min_support must be positive.")
        if max_ngram_size < 1:
            raise ValueError("max_ngram_size must be positive.")

        self.min_support = min_support
        self.max_ngram_size = max_ngram_size
        self.excluded_tokens = {
            normalize_label(token) for token in excluded_tokens
        }

    def extract(self, pois: Iterable[POI]) -> list[TermCandidate]:
        support: dict[str, set[str]] = defaultdict(set)
        variants: dict[str, Counter[str]] = defaultdict(Counter)

        for poi in pois:
            if not poi.name:
                continue

            tokens = TOKEN_PATTERN.findall(poi.name)
            phrases: dict[str, set[str]] = defaultdict(set)
            for size in range(1, min(len(tokens), self.max_ngram_size) + 1):
                for start in range(len(tokens) - size + 1):
                    surface = " ".join(tokens[start : start + size])
                    key = normalize_label(surface)
                    key_tokens = key.split()
                    if not key or any(
                        token in self.excluded_tokens for token in key_tokens
                    ):
                        continue
                    phrases[key].add(surface)

            for key, surface_forms in phrases.items():
                support[key].add(poi.id)
                for surface in surface_forms:
                    variants[key][surface] += 1

        candidates = []
        for key, poi_ids in support.items():
            if len(poi_ids) < self.min_support:
                continue

            label = min(
                variants[key],
                key=lambda variant: (
                    -variants[key][variant],
                    variant.casefold(),
                    variant,
                ),
            )
            candidate_hash = sha256(key.encode("utf-8")).hexdigest()[:16]
            candidates.append(
                TermCandidate(
                    id=f"name-ngram:{candidate_hash}",
                    label=label,
                    poi_ids=tuple(sorted(poi_ids)),
                    evidence_fields=("name",),
                )
            )

        return sorted(
            candidates,
            key=lambda candidate: (
                -len(candidate.poi_ids),
                candidate.label.casefold(),
                candidate.id,
            ),
        )
