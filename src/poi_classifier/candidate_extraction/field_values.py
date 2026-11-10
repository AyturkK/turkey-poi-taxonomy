"""Extract candidate labels from selected structured POI fields."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from hashlib import sha256

from poi_classifier.models import POI, TermCandidate
from poi_classifier.text import normalize_label

MISSING_VALUES = {"", "nan", "none", "null", "<na>"}


class FieldValueCandidateExtractor:
    """Group repeated structured values without treating them as taxonomy truth.

    Callers must explicitly select fields. Provider category fields such as
    ``tier1`` and ``tier2`` are opt-in to make label leakage explicit.
    """

    def __init__(
        self,
        *,
        attribute_fields: Sequence[str] = (),
        category_fields: Sequence[str] = (),
        min_support: int = 2,
    ) -> None:
        if min_support < 1:
            raise ValueError("min_support must be positive.")
        if not attribute_fields and not category_fields:
            raise ValueError("Select at least one POI field to extract from.")

        self.attribute_fields = tuple(attribute_fields)
        self.category_fields = tuple(category_fields)
        self.min_support = min_support

    def extract(self, pois: Iterable[POI]) -> list[TermCandidate]:
        support: dict[str, set[str]] = defaultdict(set)
        variants: dict[str, Counter[str]] = defaultdict(Counter)
        evidence_fields: dict[str, set[str]] = defaultdict(set)

        for poi in pois:
            values = self._selected_values(poi)
            for field_name, value in values:
                label = value.strip()
                key = normalize_label(label)
                if not key or key in MISSING_VALUES:
                    continue

                support[key].add(poi.id)
                variants[key][label] += 1
                evidence_fields[key].add(field_name)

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
                    id=f"field-value:{candidate_hash}",
                    label=label,
                    poi_ids=tuple(sorted(poi_ids)),
                    evidence_fields=tuple(sorted(evidence_fields[key])),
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

    def _selected_values(self, poi: POI) -> Iterable[tuple[str, str]]:
        for field_name in self.attribute_fields:
            value = poi.attributes.get(field_name)
            if isinstance(value, str):
                yield f"attribute:{field_name}", value

        for field_name in self.category_fields:
            for value in poi.source_categories.get(field_name, ()):
                yield f"source_category:{field_name}", value
