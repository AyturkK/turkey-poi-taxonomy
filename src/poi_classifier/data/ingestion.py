"""Small orchestration helpers for source-record intake."""

from collections.abc import Callable, Mapping
from datetime import datetime

from poi_classifier.data.attribute_mapping import build_attribute_observations
from poi_classifier.data.base import ObservationStore
from poi_classifier.models import AttributeObservation


def ingest_attribute_record(
    store: ObservationStore,
    poi_id: str,
    record: Mapping[str, object],
    *,
    source: str,
    source_record_id: str | None,
    evidence_uri: str | None,
    recorded_at: datetime,
    field_mapping: Mapping[str, str],
    ingestion_run_id: str | None = None,
    normalizers: Mapping[str, Callable[[object], object]] | None = None,
) -> tuple[AttributeObservation, ...]:
    """Map one source record, append its observations, and return them."""

    observations = build_attribute_observations(
        record,
        source=source,
        source_record_id=source_record_id,
        evidence_uri=evidence_uri,
        recorded_at=recorded_at,
        field_mapping=field_mapping,
        normalizers=normalizers,
    )
    store.append(
        poi_id,
        observations,
        ingestion_run_id=ingestion_run_id,
    )
    return observations
