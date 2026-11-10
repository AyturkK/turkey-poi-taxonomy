"""Append-only JSONL storage for sourced POI attribute observations."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import pathvalidate

from poi_classifier.models import AttributeObservation

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class StoredAttributeObservation:
    """An attribute observation together with its POI and intake run."""

    poi_id: str
    observation: AttributeObservation
    ingestion_run_id: str | None = None


class JsonlObservationStore:
    """Store one POI attribute observation per JSON Lines record.

    This lightweight store is intended for local research runs. It appends
    observations and never resolves conflicting values or edits prior history.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not pathvalidate.is_valid_filepath(self.path, platform="auto"):
            raise ValueError(f"Invalid file path: {self.path}")

    def append(
        self,
        poi_id: str,
        observations: Iterable[AttributeObservation],
        *,
        ingestion_run_id: str | None = None,
    ) -> int:
        """Append observations for one POI and return the number written."""

        if not poi_id.strip():
            raise ValueError("POI ID must not be empty.")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            for observation in observations:
                record = {
                    "schema_version": SCHEMA_VERSION,
                    "poi_id": poi_id,
                    "ingestion_run_id": ingestion_run_id,
                    "observation": asdict(observation),
                }
                stream.write(
                    json.dumps(record, ensure_ascii=False, default=_json_default)
                    + "\n"
                )
                written += 1

        return written

    def iter_records(self) -> Iterator[dict[str, object]]:
        """Yield stored records in append order."""

        if not self.path.exists():
            return

        with self.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSONL record at line {line_number} in {self.path}."
                    ) from error
                if not isinstance(record, dict):
                    raise ValueError(
                        f"Expected a JSON object at line {line_number} in {self.path}."
                    )
                yield record

    def iter_observations(
        self,
        *,
        poi_id: str | None = None,
        attribute_key: str | None = None,
    ) -> Iterator[StoredAttributeObservation]:
        """Stream stored assertions, optionally filtered by POI or field."""

        for record in self.iter_records():
            if record.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(
                    "Unsupported observation schema version: "
                    f"{record.get('schema_version')!r}."
                )

            stored_poi_id = record.get("poi_id")
            payload = record.get("observation")
            if not isinstance(stored_poi_id, str) or not isinstance(payload, dict):
                raise ValueError("Observation record is missing required fields.")
            if poi_id is not None and stored_poi_id != poi_id:
                continue

            observation = _observation_from_dict(payload)
            if attribute_key is not None and observation.key != attribute_key:
                continue

            ingestion_run_id = record.get("ingestion_run_id")
            if ingestion_run_id is not None and not isinstance(ingestion_run_id, str):
                raise ValueError("ingestion_run_id must be a string or null.")

            yield StoredAttributeObservation(
                poi_id=stored_poi_id,
                observation=observation,
                ingestion_run_id=ingestion_run_id,
            )


def _observation_from_dict(payload: dict[str, object]) -> AttributeObservation:
    timestamp_fields = ("recorded_at", "valid_from", "valid_to")
    values = dict(payload)
    for field_name in timestamp_fields:
        timestamp = values.get(field_name)
        if timestamp is not None:
            if not isinstance(timestamp, str):
                raise ValueError(f"{field_name} must be an ISO datetime string.")
            try:
                values[field_name] = datetime.fromisoformat(timestamp)
            except ValueError as error:
                message = f"Invalid {field_name} datetime: {timestamp!r}."
                raise ValueError(message) from error
    try:
        return AttributeObservation(**values)
    except TypeError as error:
        raise ValueError("Observation record has an invalid shape.") from error


def _json_default(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Value of type {type(value).__name__} is not JSON serializable.")
