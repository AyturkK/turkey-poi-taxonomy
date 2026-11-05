import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence

from poi_classifier.models import POI, Concept


def _normalize_name(name: str) -> str:
    normalized = unicodedata.normalize("NFKC", name)
    normalized = normalized.translate(
        str.maketrans(
            {
                "I": "ı",
                "İ": "i",
            }
        )
    ).casefold()

    return " ".join(normalized.split())


class NameOnlyExtractor:
    def extract(self, pois: Sequence[POI]) -> list[Concept]:
        groups: dict[str, list[POI]] = defaultdict(list)

        for poi in pois:
            if poi.name is None:
                # print("poi with empty name", str(poi))
                continue

            key = _normalize_name(poi.name)

            if key:
                groups[key].append(poi)

        concepts = []

        print(groups.keys())

        for key, group in sorted(groups.items()):
            variants = Counter(
                " ".join(poi.name.split()) for poi in group if poi.name is not None
            )

            name = min(
                variants,
                key=lambda variant, variants=variants: (
                    -variants[variant],
                    variant.casefold(),
                    variant,
                ),
            )

            concepts.append(
                Concept(
                    id=f"name:{key}",
                    name=name,
                    poi_ids=tuple(poi.id for poi in group),
                )
            )

        return concepts
