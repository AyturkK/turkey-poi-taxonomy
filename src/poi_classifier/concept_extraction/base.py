from collections.abc import Sequence
from typing import Protocol

from poi_classifier.models import POI, Concept


class ConceptExtractor(Protocol):
    def extract(self, pois: Sequence[POI]) -> list[Concept]: ...
