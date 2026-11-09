"""Shared contract for candidate term extraction methods."""

from collections.abc import Iterable
from typing import Protocol

from poi_classifier.models import POI, TermCandidate


class CandidateExtractor(Protocol):
    def extract(self, pois: Iterable[POI]) -> list[TermCandidate]: ...
