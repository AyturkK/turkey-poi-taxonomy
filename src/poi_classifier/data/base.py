from collections.abc import Iterator
from typing import Protocol

from poi_classifier.models import POI


class DataAdapter(Protocol):
    def iter_pois(self) -> Iterator[POI]: ...
