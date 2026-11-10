"""Content-addressed storage for unmodified API and web responses."""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4


@dataclass(frozen=True)
class RawCapture:
    """Metadata describing one captured source response."""

    capture_id: str
    source: str
    source_uri: str
    retrieved_at: datetime
    content_type: str | None
    body_sha256: str
    body_size: int
    body_path: str
    source_record_id: str | None = None
    ingestion_run_id: str | None = None
    connector_version: str | None = None


class RawCaptureStore:
    """Persist response bytes once and append metadata for each retrieval."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.blobs_dir = self.root / "blobs"
        self.manifest_path = self.root / "captures.jsonl"

    def capture(
        self,
        body: bytes,
        *,
        source: str,
        source_uri: str,
        retrieved_at: datetime,
        content_type: str | None = None,
        source_record_id: str | None = None,
        ingestion_run_id: str | None = None,
        connector_version: str | None = None,
    ) -> RawCapture:
        """Store exact response bytes and append a capture manifest record."""

        if not source.strip():
            raise ValueError("Source name must not be empty.")
        if not source_uri.strip():
            raise ValueError("Source URI must not be empty.")
        if retrieved_at.tzinfo is None or retrieved_at.utcoffset() is None:
            raise ValueError("retrieved_at must be timezone-aware.")

        body_sha256 = hashlib.sha256(body).hexdigest()
        relative_body_path = Path("blobs") / body_sha256[:2] / f"{body_sha256}.bin"
        body_path = self.root / relative_body_path
        body_path.parent.mkdir(parents=True, exist_ok=True)
        if body_path.exists():
            if hashlib.sha256(body_path.read_bytes()).hexdigest() != body_sha256:
                raise ValueError(f"Raw capture blob failed checksum: {body_path}")
        else:
            body_path.write_bytes(body)

        capture = RawCapture(
            capture_id=str(uuid4()),
            source=source,
            source_uri=source_uri,
            retrieved_at=retrieved_at,
            content_type=content_type,
            body_sha256=body_sha256,
            body_size=len(body),
            body_path=relative_body_path.as_posix(),
            source_record_id=source_record_id,
            ingestion_run_id=ingestion_run_id,
            connector_version=connector_version,
        )
        self.root.mkdir(parents=True, exist_ok=True)
        with self.manifest_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(
                json.dumps(asdict(capture), ensure_ascii=False, default=_json_default)
                + "\n"
            )
        return capture

    def read_body(self, capture: RawCapture) -> bytes:
        """Read a stored body and verify it against its recorded checksum."""

        body_path = self.root / capture.body_path
        body = body_path.read_bytes()
        actual_sha256 = hashlib.sha256(body).hexdigest()
        if actual_sha256 != capture.body_sha256:
            raise ValueError(f"Raw capture blob failed checksum: {body_path}")
        return body

    def iter_captures(self) -> Iterator[RawCapture]:
        """Stream manifest entries in capture order."""

        if not self.manifest_path.exists():
            return
        with self.manifest_path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                    if not isinstance(payload, dict):
                        raise ValueError("Expected a JSON object.")
                    payload["retrieved_at"] = datetime.fromisoformat(
                        payload["retrieved_at"]
                    )
                    yield RawCapture(**payload)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid raw capture manifest at line {line_number}."
                    ) from error


def _json_default(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Value of type {type(value).__name__} is not JSON serializable.")
