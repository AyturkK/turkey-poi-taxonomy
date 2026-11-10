"""Append-only JSONL storage for sourced POI attribute observations."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pathvalidate

from poi_classifier.models import AttributeObservation

SCHEMA_VERSION = 1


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
                yield record


def _json_default(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Value of type {type(value).__name__} is not JSON serializable.")
