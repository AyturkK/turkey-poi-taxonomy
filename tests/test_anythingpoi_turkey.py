import zipfile
from io import BytesIO

import pandas as pd
import pytest

from poi_classifier.data.anythingpoi_turkey import (
    AnythingPOITurkeyAdapter,
)
from poi_classifier.models import POI


def _create_archive(path, df):
    buffer = BytesIO()
    df.to_parquet(buffer, index=False)

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data/Entertainment.parquet", buffer.getvalue())


def test_load_converts_records_to_pois(tmp_path):
    path = tmp_path / "sample.zip"
    df = pd.DataFrame(
        [
            {
                "id": "poi-1",
                "name": "Test Cinema",
                "osm_id": "123",
                "overture_categories": "cinema, arts_and_entertainment",
                "website": "https://example.com",
            }
        ]
    )
    _create_archive(path, df)

    pois = AnythingPOITurkeyAdapter(path).load()

    assert pois == [
        POI(
            id="poi-1",
            name="Test Cinema",
            source_ids={"osm_id": "123"},
            source_categories={
                "overture_categories": (
                    "cinema",
                    "arts_and_entertainment",
                )
            },
            attributes={"website": "https://example.com"},
        )
    ]


def test_missing_optional_values_are_omitted(tmp_path):
    path = tmp_path / "sample.zip"
    _create_archive(
        path,
        pd.DataFrame([{"id": "poi-1", "name": None}]),
    )

    pois = AnythingPOITurkeyAdapter(path).load()

    assert pois[0].name is None
    assert pois[0].source_ids == {}
    assert pois[0].source_categories == {}
    assert pois[0].attributes == {}


def test_missing_id_raises_error(tmp_path):
    path = tmp_path / "sample.zip"
    _create_archive(
        path,
        pd.DataFrame([{"id": None, "name": "Test Cinema"}]),
    )

    with pytest.raises(ValueError, match="missing ID"):
        AnythingPOITurkeyAdapter(path).load()


def test_missing_required_columns_raise_error(tmp_path):
    path = tmp_path / "sample.zip"
    _create_archive(path, pd.DataFrame([{"id": "poi-1"}]))

    with pytest.raises(ValueError, match="Missing selected AnythingPOI columns"):
        AnythingPOITurkeyAdapter(path).load()


def test_unsupported_extension_raises_error(tmp_path):
    path = tmp_path / "sample.csv"
    path.touch()

    with pytest.raises(ValueError, match="Unsupported file format"):
        AnythingPOITurkeyAdapter(path).load()


def test_missing_archive_member_raises_error(tmp_path):
    path = tmp_path / "sample.zip"
    with zipfile.ZipFile(path, "w"):
        pass

    with pytest.raises(ValueError, match=r"Archive contains no data/\*\.parquet files"):
        AnythingPOITurkeyAdapter(path).load()
