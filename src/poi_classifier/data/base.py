from typing import Protocol

from poi_classifier.models import POI


class DataAdapter(Protocol):
    def load(self) -> list[POI]: ...
