import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from hashlib import sha256

from poi_classifier.concept_extraction.name_only import _normalize_name
from poi_classifier.models import POI, Concept

TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)

SUFFIXES = (
    "ları",
    "leri",
    "sı",
    "si",
    "su",
    "sü",
    "ı",
    "i",
    "u",
    "ü",
)


def normalize_token(token: str) -> str:
    token = _normalize_name(token)

    for suffix in SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]

    return token


class PhraseExtractor:
    def __init__(
        self,
        min_support: int = 2,
        max_ngram_size: int = 3,
    ) -> None:
        if min_support < 1:
            raise ValueError("min_support must be positive.")
        if max_ngram_size < 1:
            raise ValueError("max_ngram_size must be positive.")

        self.min_support = min_support
        self.max_ngram_size = max_ngram_size

    def extract(self, pois: Sequence[POI]) -> list[Concept]:
        support: dict[tuple[str, ...], set[str]] = defaultdict(set)
        variants: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)

        for poi in pois:
            if not poi.name:
                continue

            tokens = TOKEN_PATTERN.findall(poi.name)
            normalized = [normalize_token(token) for token in tokens]

            for size in range(1, min(len(tokens), self.max_ngram_size) + 1):
                for start in range(len(tokens) - size + 1):
                    key = tuple(normalized[start : start + size])

                    if not all(key):
                        continue

                    phrase = " ".join(tokens[start : start + size])
                    support[key].add(poi.id)
                    variants[key][phrase] += 1

        candidates = {
            key: poi_ids
            for key, poi_ids in support.items()
            if len(poi_ids) >= self.min_support
        }

        suppressed = set()

        for short_key, short_ids in candidates.items():
            for long_key, long_ids in candidates.items():
                if len(long_key) <= len(short_key):
                    continue

                if short_ids == long_ids and any(
                    long_key[i : i + len(short_key)] == short_key
                    for i in range(len(long_key) - len(short_key) + 1)
                ):
                    suppressed.add(short_key)
                    break

        concepts = []

        for key, poi_ids in candidates.items():
            if key in suppressed:
                continue

            name = min(
                variants[key],
                key=lambda phrase: (
                    -variants[key][phrase],
                    phrase.casefold(),
                    phrase,
                ),
            )
            concept_id = sha256(" ".join(key).encode("utf-8")).hexdigest()[:16]

            concepts.append(
                Concept(
                    id=f"phrase:{concept_id}",
                    name=name,
                    poi_ids=tuple(sorted(poi_ids)),
                )
            )

        return sorted(
            concepts,
            key=lambda concept: (
                -len(concept.poi_ids),
                concept.name.casefold(),
                concept.id,
            ),
        )
