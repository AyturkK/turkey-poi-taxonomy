"""Helpers for mapping source record fields to POI attribute observations."""

from collections.abc import Callable, Mapping
from datetime import datetime

from poi_classifier.models import AttributeObservation


def build_attribute_observations(
    record: Mapping[str, object],
    *,
    source: str,
    source_record_id: str | None,
    evidence_uri: str | None,
    recorded_at: datetime,
    field_mapping: Mapping[str, str],
    normalizers: Mapping[str, Callable[[object], object]] | None = None,
) -> tuple[AttributeObservation, ...]:
    """Map selected source fields into sourced POI attribute observations.

    ``field_mapping`` maps canonical attribute keys to source field names.
    Missing or null source values are omitted; observed values retain their raw
    form even when a normalizer is configured.
    """

    if not source.strip():
        raise ValueError("Source name must not be empty.")
    if recorded_at.tzinfo is None or recorded_at.utcoffset() is None:
        raise ValueError("recorded_at must be timezone-aware.")

    normalizers = normalizers or {}
    observations = []
    for attribute_key, source_field in field_mapping.items():
        if source_field not in record:
            continue

        raw_value = record[source_field]
        if raw_value is None:
            continue

        normalized_value = None
        normalizer = normalizers.get(attribute_key)
        if normalizer is not None:
            try:
                normalized_value = normalizer(raw_value)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Could not normalize source field {source_field!r} "
                    f"for attribute {attribute_key!r}."
                ) from error

        observations.append(
            AttributeObservation(
                key=attribute_key,
                raw_value=raw_value,
                normalized_value=normalized_value,
                source=source,
                source_record_id=source_record_id,
                source_field=source_field,
                evidence_uri=evidence_uri,
                recorded_at=recorded_at,
            )
        )

    return tuple(observations)
