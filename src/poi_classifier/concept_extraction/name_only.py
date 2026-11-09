from collections import Counter, defaultdict
from collections.abc import Sequence

from poi_classifier.models import POI, Concept
from poi_classifier.text import normalize_label


def _normalize_name(name: str) -> str:
    return normalize_label(name)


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
