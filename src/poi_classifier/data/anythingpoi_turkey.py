"""Reader for the AnythingPOI Turkey v0.1 archive."""

from collections.abc import Iterator, Sequence
from pathlib import Path, PurePosixPath
from random import Random
from zipfile import BadZipFile, ZipFile, ZipInfo

import pyarrow.parquet as pq

from poi_classifier.models import POI

SOURCE_ID_COLUMNS = ("osm_id", "overture_id")
CATEGORY_COLUMNS = (
    "tier1",
    "tier2",
    "osm_category",
    "overture_category",
    "overture_categories",
)
REQUIRED_COLUMN_NAMES = ("id", "name")
REQUIRED_COLUMNS = set(REQUIRED_COLUMN_NAMES)
MISSING_STRINGS = {"", "nan", "none", "null", "<na>"}
STRUCTURAL_COLUMNS = {
    "id",
    "name",
    "sources",
    "geometry",
    *SOURCE_ID_COLUMNS,
    *CATEGORY_COLUMNS,
}


def _clean_string(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)

    text = value.strip()
    if text.casefold() in MISSING_STRINGS:
        return None

    return text


def _parse_values(value: object) -> tuple[str, ...]:
    text = _clean_string(value)
    if text is None:
        return ()

    return tuple(
        part
        for raw_part in text.split(",")
        if (part := _clean_string(raw_part)) is not None
    )


def _record_to_poi(row: dict[str, object]) -> POI:
    poi_id = _clean_string(row.get("id"))
    if poi_id is None:
        raise ValueError("A POI record has a missing ID.")

    source_ids = {
        column: value
        for column in SOURCE_ID_COLUMNS
        if (value := _clean_string(row.get(column))) is not None
    }
    source_categories = {
        column: values
        for column in CATEGORY_COLUMNS
        if (values := _parse_values(row.get(column)))
    }
    sources = _parse_values(row.get("sources"))
    geometry = row.get("geometry")
    attributes = {
        key: value
        for key, value in row.items()
        if key not in STRUCTURAL_COLUMNS
    }
    return POI(
        id=poi_id,
        name=_clean_string(row.get("name")),
        sources=sources,
        source_ids=source_ids,
        source_categories=source_categories,
        attributes=attributes,
        geometry_wkb=geometry if isinstance(geometry, bytes) else None,
    )


class AnythingPOITurkeyAdapter:
    """Stream POI records from every category Parquet file in the ZIP archive."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _parquet_members(self, archive: ZipFile) -> list[ZipInfo]:
        members = [
            info
            for info in archive.infolist()
            if PurePosixPath(info.filename).parent == PurePosixPath("data")
            and PurePosixPath(info.filename).suffix.casefold() == ".parquet"
        ]
        return sorted(members, key=lambda info: info.filename)

    def _select_members(
        self,
        archive: ZipFile,
        partitions: Sequence[str] | None,
    ) -> list[ZipInfo]:
        members = self._parquet_members(archive)
        if not members:
            raise ValueError("Archive contains no data/*.parquet files.")
        if partitions is None:
            return members

        requested = set(partitions)
        available = {PurePosixPath(member.filename).stem for member in members}
        unknown = requested - available
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown AnythingPOI partitions: {names}")

        return [
            member
            for member in members
            if PurePosixPath(member.filename).stem in requested
        ]

    @staticmethod
    def _iter_member(
        member_file,
        member_name: str,
        batch_size: int,
        columns: Sequence[str] | None,
    ) -> Iterator[POI]:
        parquet = pq.ParquetFile(member_file)
        available_columns = set(parquet.schema_arrow.names)
        required_columns = REQUIRED_COLUMNS
        selected_columns = None
        if columns is not None:
            selected_columns = list(
                dict.fromkeys((*REQUIRED_COLUMN_NAMES, *columns))
            )
            required_columns = set(selected_columns)

        missing_columns = required_columns - available_columns
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(
                f"Missing selected AnythingPOI columns in {member_name}: {missing}"
            )

        for batch in parquet.iter_batches(
            batch_size=batch_size,
            columns=selected_columns,
        ):
            for row in batch.to_pylist():
                yield _record_to_poi(row)

    def iter_pois(
        self,
        *,
        partitions: Sequence[str] | None = None,
        batch_size: int = 4096,
        columns: Sequence[str] | None = None,
    ) -> Iterator[POI]:
        """Yield records without materializing the full archive in memory.

        ``partitions`` contains Parquet file stems, such as ``"Retail"`` or
        ``"Food_and_Beverage"``. Each yielded POI retains source columns in
        ``attributes`` and the WKB point in ``geometry_wkb``. When ``columns``
        is set, it selects additional fields to read; ``id`` and ``name`` are
        always included. Omitting it reads the full schema.
        """

        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if self.path.suffix.casefold() != ".zip":
            raise ValueError(f"Unsupported file format: {self.path.suffix or '(none)'}")

        try:
            with ZipFile(self.path) as archive:
                members = self._select_members(archive, partitions)

                for member in members:
                    with archive.open(member) as member_file:
                        yield from self._iter_member(
                            member_file,
                            member.filename,
                            batch_size,
                            columns,
                        )
        except BadZipFile as error:
            raise ValueError(f"Invalid ZIP archive: {self.path}") from error

    def sample_per_partition(
        self,
        sample_size: int,
        *,
        seed: int = 42,
        partitions: Sequence[str] | None = None,
        batch_size: int = 4096,
        columns: Sequence[str] | None = None,
    ) -> dict[str, list[POI]]:
        """Return a reproducible reservoir sample from each Parquet partition.

        This scans records in batches but keeps at most ``sample_size`` POIs per
        partition in memory. The result is stratified by source partition; it is
        not a sample proportional to the full dataset distribution. ``columns``
        selects additional fields to read; ``id`` and ``name`` are always read.
        """

        if sample_size < 1:
            raise ValueError("sample_size must be positive.")
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")

        samples: dict[str, list[POI]] = {}
        try:
            with ZipFile(self.path) as archive:
                members = self._select_members(archive, partitions)

                for member in members:
                    partition = PurePosixPath(member.filename).stem
                    rng = Random(f"{seed}:{partition}")
                    reservoir: list[POI] = []

                    with archive.open(member) as member_file:
                        records = self._iter_member(
                            member_file,
                            member.filename,
                            batch_size,
                            columns,
                        )
                        for seen, poi in enumerate(records, start=1):
                            if len(reservoir) < sample_size:
                                reservoir.append(poi)
                                continue

                            replacement_index = rng.randrange(seen)
                            if replacement_index < sample_size:
                                reservoir[replacement_index] = poi

                    samples[partition] = sorted(reservoir, key=lambda poi: poi.id)
        except BadZipFile as error:
            raise ValueError(f"Invalid ZIP archive: {self.path}") from error

        return samples

    def load(self) -> list[POI]:
        """Load the entire archive into memory; intended only for small fixtures."""

        return list(self.iter_pois())
