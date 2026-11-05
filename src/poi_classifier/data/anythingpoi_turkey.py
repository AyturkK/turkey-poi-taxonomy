# TODO: AnythingPOITurkeyAdapter currently only return Entertainment.parquet.

import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd

from poi_classifier.models import POI

SOURCE_ID_COLUMNS = ("osm_id", "overture_id")

CATEGORY_COLUMNS = (
    "osm_category",
    "overture_category",
    "overture_categories",
)

ATTRIBUTE_COLUMNS = (
    "website",
    "phone",
    "brand",
    "operator",
    "cuisine",
)

MISSING_STRINGS = {"", "nan", "none", "null", "<na>"}
REQUIRED_COLUMNS = {"id", "name"}


def _clean_value(value: object) -> str | None:
    if not pd.api.types.is_scalar(value):
        raise TypeError(f"Value must be a scalar, got {type(value).__name__}")

    if pd.isna(value):
        return None

    text = str(value).strip()

    if text.lower() in MISSING_STRINGS:
        return None

    return text


def _parse_categories(value: object) -> tuple[str, ...]:
    text = _clean_value(value)

    if text is None:
        return ()

    return tuple(
        category
        for part in text.split(",")
        if (category := _clean_value(part)) is not None
    )


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with (
            zipfile.ZipFile(path, "r") as zf,
            zf.open("data/Entertainment.parquet") as f,
        ):
            # data_dir = zipfile.Path(zf, "data/Entertainment.parquet")
            return pd.read_parquet(BytesIO(f.read()))
    else:
        raise ValueError(f"Unsupported file format: {path.suffix or '(none)'}")


class AnythingPOITurkeyAdapter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> list[POI]:
        df = _read_table(self.path)

        missing_columns = REQUIRED_COLUMNS - set(df.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing required AnythingPOI columns: {missing}")

        available_source_ids = [
            column for column in SOURCE_ID_COLUMNS if column in df.columns
        ]
        available_categories = [
            column for column in CATEGORY_COLUMNS if column in df.columns
        ]
        available_attributes = [
            column for column in ATTRIBUTE_COLUMNS if column in df.columns
        ]

        pois = []

        for row in df.to_dict(orient="records"):
            poi_id = _clean_value(row["id"])

            if poi_id is None:
                raise ValueError("A POI record has a missing ID.")

            source_ids = {
                column: value
                for column in available_source_ids
                if (value := _clean_value(row[column])) is not None
            }

            source_categories = {
                column: categories
                for column in available_categories
                if (categories := _parse_categories(row[column]))
            }

            attributes = {
                column: value
                for column in available_attributes
                if (value := _clean_value(row[column])) is not None
            }

            pois.append(
                POI(
                    id=poi_id,
                    name=_clean_value(row["name"]),
                    source_ids=source_ids,
                    source_categories=source_categories,
                    attributes=attributes,
                )
            )

        return pois
