"""Tests for the geospatial Map Explorer API endpoints and helpers."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from poi_classifier.api.app import app
from poi_classifier.api.map_explorer import (
    DEFAULT_SAMPLE_GEO_CACHE_PATH,
    DEFAULT_SAMPLE_MAP_DIR,
    decode_wkb_point,
    get_map_taxonomy_catalog,
    get_map_taxonomy_detail,
    get_offline_map_status,
    resolve_offline_font_path,
    resolve_offline_sprite_path,
)

client = TestClient(app)


def _encode_wkb_point(lon: float, lat: float, *, little_endian: bool = True) -> bytes:
    if little_endian:
        return struct.pack("<BIdd", 1, 1, lon, lat)
    return struct.pack(">BIdd", 0, 1, lon, lat)


def test_decode_wkb_point_handles_endianness_and_ewkb() -> None:
    le = _encode_wkb_point(28.9784, 41.0082, little_endian=True)
    be = _encode_wkb_point(32.8597, 39.9334, little_endian=False)
    ewkb = struct.pack("<BII", 1, 0x20000001, 4326) + struct.pack("<dd", 27.1428, 38.4237)

    assert decode_wkb_point(le) == (41.0082, 28.9784)
    assert decode_wkb_point(be) == (39.9334, 32.8597)
    assert decode_wkb_point(ewkb) == (38.4237, 27.1428)
    assert decode_wkb_point(b"") is None
    assert decode_wkb_point(None) is None
    assert decode_wkb_point(b"\x01\x02\x00\x00\x00" + b"\x00" * 16) is None


def test_map_explorer_builds_subtree_counts_and_cleans_attributes(
    tmp_path: Path,
) -> None:
    interim_dir = tmp_path / "interim"
    run_dir = interim_dir / "sample-run"
    tax_dir = run_dir / "taxonomies"
    tax_dir.mkdir(parents=True)

    taxonomy_payload = {
        "schema_version": 1,
        "nodes": [
            {"id": "food", "label": "Yeme & İçme"},
            {"id": "food.cafe", "label": "Kafe"},
            {"id": "food.kebab", "label": "Kebapçı"},
        ],
        "edges": [
            {"parent_id": "food", "child_id": "food.cafe"},
            {"parent_id": "food", "child_id": "food.kebab"},
        ],
        "assignments": [
            {"poi_id": "p1", "category_id": "food"},
            {"poi_id": "p2", "category_id": "food.cafe"},
            {"poi_id": "p2", "category_id": "food.kebab"},
            {"poi_id": "p3", "category_id": "food.kebab"},
        ],
    }
    (tax_dir / "6-turkiye-hybrid-engine.json").write_text(
        json.dumps(taxonomy_payload, ensure_ascii=False),
        encoding="utf-8",
    )

    # Create a tiny parquet archive with WKB points and "nan" values
    table = pa.table(
        {
            "id": pa.array(["p1", "p2", "p3"], type=pa.large_string()),
            "name": pa.array(
                ["Anadolu Sofrası", "Boğaz Kahve & Kebap", "Usta Ocakbaşı"],
                type=pa.large_string(),
            ),
            "geometry": pa.array(
                [
                    _encode_wkb_point(29.01, 41.02),
                    _encode_wkb_point(29.05, 41.06),
                    _encode_wkb_point(32.85, 39.92),
                ],
                type=pa.binary(),
            ),
            "website": pa.array(["https://example.com", "nan", None], type=pa.large_string()),
            "addr_street": pa.array(["İstiklal Cad.", "nan", "Atatürk Blv."], type=pa.large_string()),
            "addr_house": pa.array(["12", None, "45"], type=pa.large_string()),
            "sources": pa.array(["osm,overture", "osm", "overture"], type=pa.large_string()),
            "confidence_score": pa.array([0.85, float("nan"), 0.72], type=pa.float64()),
        }
    )
    parquet_path = tmp_path / "Food.parquet"
    pq.write_table(table, parquet_path)

    archive_path = tmp_path / "archive.zip"
    with ZipFile(archive_path, "w") as zf:
        zf.write(parquet_path, arcname="data/Food.parquet")

    cache_path = tmp_path / ".cache.json"

    catalog = get_map_taxonomy_catalog(interim_dir=interim_dir, archive_path=archive_path)
    assert catalog.archive_available is True
    assert catalog.default_taxonomy_id == "sample-run/6-turkiye-hybrid-engine"
    assert len(catalog.taxonomies) == 1

    detail = get_map_taxonomy_detail(
        "sample-run/6-turkiye-hybrid-engine",
        interim_dir=interim_dir,
        archive_path=archive_path,
        cache_path=cache_path,
    )
    assert detail.taxonomy.geolocated_poi_count == 3
    nodes_by_id = {n.id: n for n in detail.nodes}
    assert nodes_by_id["food"].direct_poi_count == 1
    assert nodes_by_id["food"].subtree_poi_count == 3  # p1, p2, p3 deduplicated
    assert nodes_by_id["food.cafe"].subtree_poi_count == 1
    assert nodes_by_id["food.kebab"].subtree_poi_count == 2

    pois_by_id = {p.id: p for p in detail.pois}
    assert pois_by_id["p1"].attributes.address == "İstiklal Cad. No:12"
    assert pois_by_id["p1"].attributes.sources == ["osm", "overture"]
    assert pois_by_id["p2"].attributes.website is None
    assert pois_by_id["p2"].attributes.confidence_score is None
    assert len(pois_by_id["p2"].category_paths) == 2


def test_map_api_endpoints_live_catalog_and_404() -> None:
    resp = client.get("/api/map/taxonomies")
    assert resp.status_code == 200
    data = resp.json()
    assert "taxonomies" in data
    if data["taxonomies"]:
        assert data["default_taxonomy_id"] == data["taxonomies"][0]["id"]

    not_found = client.get("/api/map/taxonomies/does-not-exist/nope")
    assert not_found.status_code == 404


def test_offline_map_status_and_path_safety(tmp_path: Path) -> None:
    empty_status = get_offline_map_status(offline_dir=tmp_path)
    assert empty_status.available is False
    assert empty_status.file_size_mb is None

    (tmp_path / "turkey.pmtiles").write_bytes(b"PMTiles" + b"\x00" * 1024)
    font_file = tmp_path / "fonts" / "Noto Sans Regular" / "0-255.pbf"
    font_file.parent.mkdir(parents=True)
    font_file.write_bytes(b"\x0a\x00")
    sprite_file = tmp_path / "sprites" / "v4" / "white.json"
    sprite_file.parent.mkdir(parents=True)
    sprite_file.write_text("{}", encoding="utf-8")

    ready_status = get_offline_map_status(offline_dir=tmp_path)
    assert ready_status.available is True
    assert ready_status.fonts_available is True
    assert ready_status.sprites_available is True

    assert resolve_offline_font_path("Noto Sans Regular", "0-255.pbf", offline_dir=tmp_path) == font_file
    assert resolve_offline_font_path("Noto Sans Regular", "65280-65535.pbf", offline_dir=tmp_path) is None
    assert resolve_offline_sprite_path("v4/white.json", offline_dir=tmp_path) == sprite_file

    with pytest.raises(Exception):
        resolve_offline_sprite_path("../turkey.pmtiles", offline_dir=tmp_path)

    status_resp = client.get("/api/map/offline/status")
    assert status_resp.status_code == 200
    assert "available" in status_resp.json()


def test_map_explorer_falls_back_to_bundled_sample_without_archive(
    tmp_path: Path,
) -> None:
    empty_interim = tmp_path / "interim"
    empty_interim.mkdir()
    missing_archive = tmp_path / "missing.zip"
    empty_cache = tmp_path / ".cache.json"

    catalog = get_map_taxonomy_catalog(
        interim_dir=empty_interim,
        archive_path=missing_archive,
        sample_dir=DEFAULT_SAMPLE_MAP_DIR,
    )
    assert catalog.archive_available is False
    assert catalog.default_taxonomy_id is not None
    assert len(catalog.taxonomies) >= 1

    detail = get_map_taxonomy_detail(
        catalog.default_taxonomy_id,
        interim_dir=empty_interim,
        archive_path=missing_archive,
        cache_path=empty_cache,
        sample_dir=DEFAULT_SAMPLE_MAP_DIR,
        sample_cache_path=DEFAULT_SAMPLE_GEO_CACHE_PATH,
    )
    assert detail.taxonomy.geolocated_poi_count > 0
    assert len(detail.pois) == detail.taxonomy.geolocated_poi_count
    assert len(detail.root_ids) > 0
