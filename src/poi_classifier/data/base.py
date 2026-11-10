from collections.abc import Iterable, Iterator
from typing import Protocol

from poi_classifier.models import AttributeObservation, POI


class DataAdapter(Protocol):
    def iter_pois(self) -> Iterator[POI]: ...


class ObservationStore(Protocol):
    def append(
        self,
        poi_id: str,
        observations: Iterable[AttributeObservation],
        *,
        ingestion_run_id: str | None = None,
    ) -> int: ...
