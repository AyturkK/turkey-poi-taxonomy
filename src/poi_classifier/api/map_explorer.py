"""Backend API service for interactive geospatial POI taxonomy visualization."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import struct
from threading import Lock
from typing import Any, Literal
from zipfile import ZipFile

from fastapi import HTTPException
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from poi_classifier.benchmark import DEFAULT_ARCHIVE
from poi_classifier.paths import DATA_DIR
from poi_classifier.taxonomy import Taxonomy
from poi_classifier.taxonomy_io import load_taxonomy

DEFAULT_INTERIM_DIR = DATA_DIR / "interim"
DEFAULT_SAMPLE_MAP_DIR = DATA_DIR / "sample_map"
DEFAULT_GEO_CACHE_PATH = DEFAULT_INTERIM_DIR / ".map_poi_geo_cache.json"
DEFAULT_SAMPLE_GEO_CACHE_PATH = DEFAULT_SAMPLE_MAP_DIR / "poi_geo_cache.json"
DEFAULT_OFFLINE_MAP_DIR = DATA_DIR / "raw" / "offline_map"

_MISSING_STRINGS = frozenset({"", "nan", "none", "null", "<na>"})

_PIPELINE_LABELS: dict[str, str] = {
    "6-turkiye-hybrid-engine": "Türkiye Hibrit Motoru",
    "turkiye-hybrid-engine": "Türkiye Hibrit Motoru",
    "layered-compositional-semantics": "Katmanlı Bileşimsel Anlam",
    "5-direct-clustering": "Doğrudan Kümeleme",
    "4-seeded-expansion": "Tohum Tabanlı Genişletme",
    "3-morph-lexical-hybrid": "Morfolojik + Sözlüksel Hibrit",
    "2-morph-subsumption": "Morfolojik Kapsama",
    "1-ngram-subsumption": "N-Gram Kapsama",
}

_PIPELINE_PRIORITY: dict[str, int] = {
    "6-turkiye-hybrid-engine": 0,
    "turkiye-hybrid-engine": 0,
    "layered-compositional-semantics": 1,
    "3-morph-lexical-hybrid": 1,
    "4-seeded-expansion": 2,
    "2-morph-subsumption": 3,
    "1-ngram-subsumption": 4,
    "5-direct-clustering": 5,
}

_LAB_SAVED_GROUP_ID = "lab-saved"
_LAB_SAVED_GROUP_LABEL = "Kaydedilen Deneyler · Pipeline Stüdyosu"

_PARQUET_COLUMNS = (
    "id",
    "name",
    "geometry",
    "tier1",
    "tier2",
    "sources",
    "osm_id",
    "overture_id",
    "website",
    "phone",
    "opening_hours",
    "addr_street",
    "addr_house",
    "addr_postcode",
    "cuisine",
    "brand",
    "operator",
    "osm_category",
    "overture_category",
    "confidence_score",
    "wikipedia",
    "wikidata",
    "social",
    "wheelchair",
)

_GEO_CACHE_LOCK = Lock()
_GEO_MEMORY_CACHE: dict[str, dict[str, Any]] = {}
_GEO_DISK_LOADED: set[Path] = set()


# ---------------------------------------------------------------------------
# DTOs
# ---------------------------------------------------------------------------


class MapTaxonomyCatalogItemDTO(BaseModel):
    """Metadata for a selectable taxonomy artifact available for map exploration."""

    id: str
    label: str
    pipeline_name: str
    run_id: str
    run_label: str
    node_count: int
    edge_count: int
    assignment_count: int
    unique_poi_count: int
    seed: int | None = None
    per_partition: int | None = None
    total_sample_pois: int | None = None
    relative_path: str
    origin: Literal["benchmark", "lab_saved"] = "benchmark"
    saved_title: str | None = None
    saved_at: str | None = None
    dataset_label: str | None = None


class MapTaxonomyCatalogResponse(BaseModel):
    """List of available taxonomies and default recommendation."""

    archive_available: bool
    default_taxonomy_id: str | None = None
    taxonomies: list[MapTaxonomyCatalogItemDTO] = Field(default_factory=list)


class MapTaxonomyNodeDTO(BaseModel):
    """One category node in the taxonomy hierarchy."""

    id: str
    label: str
    parent_id: str | None = None
    root_id: str
    depth: int
    direct_poi_count: int
    subtree_poi_count: int
    child_ids: list[str] = Field(default_factory=list)


class MapCategoryBreadcrumbDTO(BaseModel):
    """Single step in a POI's taxonomy ancestry path."""

    id: str
    label: str


class MapPOIAttributesDTO(BaseModel):
    """Clean, structured metadata shown in the floating POI detail panel."""

    tier1: str | None = None
    tier2: str | None = None
    sources: list[str] = Field(default_factory=list)
    osm_id: str | None = None
    overture_id: str | None = None
    website: str | None = None
    phone: str | None = None
    opening_hours: str | None = None
    address: str | None = None
    addr_postcode: str | None = None
    cuisine: str | None = None
    brand: str | None = None
    operator: str | None = None
    osm_category: str | None = None
    overture_category: str | None = None
    confidence_score: float | None = None
    wikipedia: str | None = None
    wikidata: str | None = None
    social: str | None = None
    wheelchair: str | None = None


class MapPOIDTO(BaseModel):
    """Geolocated POI assigned to one or more categories in the selected taxonomy."""

    id: str
    name: str
    lat: float
    lon: float
    category_ids: list[str]
    primary_category_id: str
    root_category_id: str
    category_paths: list[list[MapCategoryBreadcrumbDTO]] = Field(default_factory=list)
    attributes: MapPOIAttributesDTO = Field(default_factory=MapPOIAttributesDTO)


class MapTaxonomySummaryDTO(BaseModel):
    """Summary header for the loaded taxonomy."""

    id: str
    label: str
    pipeline_name: str
    run_id: str
    run_label: str
    node_count: int
    edge_count: int
    assignment_count: int
    unique_poi_count: int
    geolocated_poi_count: int


class MapTaxonomyDetailResponse(BaseModel):
    """Complete taxonomy tree and geolocated POI assignments for client-side exploration."""

    taxonomy: MapTaxonomySummaryDTO
    root_ids: list[str] = Field(default_factory=list)
    nodes: list[MapTaxonomyNodeDTO] = Field(default_factory=list)
    pois: list[MapPOIDTO] = Field(default_factory=list)


class OfflineMapStatusResponse(BaseModel):
    """Availability metadata for the local offline Turkey PMTiles map archive."""

    available: bool
    file_size_mb: float | None = None
    fonts_available: bool = False
    sprites_available: bool = False
    pmtiles_url: str = "/api/map/offline/turkey.pmtiles"
    glyphs_url: str = "/api/map/offline/fonts/{fontstack}/{range}.pbf"
    sprites_base_url: str = "/api/map/offline/sprites/v4"
    setup_command: str = "python scripts/download_offline_map.py"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clean_text(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = value if isinstance(value, str) else str(value)
    text = text.strip()
    if text.casefold() in _MISSING_STRINGS:
        return None
    return text


def _clean_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return round(numeric, 4)


def _split_sources(value: object) -> list[str]:
    text = _clean_text(value)
    if not text:
        return []
    parts: list[str] = []
    for raw in text.split(","):
        cleaned = _clean_text(raw)
        if cleaned and cleaned not in parts:
            parts.append(cleaned)
    return parts


def decode_wkb_point(wkb: bytes | None) -> tuple[float, float] | None:
    """Decode an OGC WKB / EWKB Point binary blob into (lat, lon)."""

    if not wkb or len(wkb) < 21:
        return None

    byte_order = wkb[0]
    if byte_order == 1:
        endian = "<"
    elif byte_order == 0:
        endian = ">"
    else:
        return None

    raw_type = struct.unpack(endian + "I", wkb[1:5])[0]
    has_srid = bool(raw_type & 0x20000000)
    geom_type = raw_type & 0xFF
    if geom_type != 1:
        return None

    offset = 9 if has_srid else 5
    if len(wkb) < offset + 16:
        return None

    lon, lat = struct.unpack(endian + "dd", wkb[offset : offset + 16])
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return (round(lat, 6), round(lon, 6))


def _format_address(
    street: str | None,
    house: str | None,
    postcode: str | None,
) -> str | None:
    parts: list[str] = []
    if street and house:
        parts.append(f"{street} No:{house}")
    elif street:
        parts.append(street)
    elif house:
        parts.append(f"No:{house}")
    if postcode:
        parts.append(postcode)
    return ", ".join(parts) if parts else None


def _friendly_run_label(run_dir_name: str, manifest: dict[str, Any] | None) -> str:
    if manifest:
        sampling = manifest.get("sampling")
        if isinstance(sampling, dict):
            seed = sampling.get("seed")
            per_partition = sampling.get("per_partition")
            total_pois = sampling.get("total_pois")
            parts: list[str] = []
            if seed is not None:
                parts.append(f"Seed {seed}")
            if per_partition is not None:
                parts.append(f"{per_partition}/bölüm")
            if total_pois is not None:
                parts.append(f"{total_pois:,} POI".replace(",", "."))
            if parts:
                return " · ".join(parts)
    return run_dir_name.replace("-", " ").replace("_", " ").title()


def _scan_taxonomy_root(
    base_dir: Path,
) -> list[tuple[MapTaxonomyCatalogItemDTO, Path]]:
    if not base_dir.exists():
        return []

    discovered: list[tuple[MapTaxonomyCatalogItemDTO, Path]] = []
    manifest_cache: dict[Path, dict[str, Any] | None] = {}

    for json_path in sorted(base_dir.rglob("taxonomies/*.json")):
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        if not isinstance(payload, dict):
            continue
        nodes = payload.get("nodes")
        edges = payload.get("edges")
        assignments = payload.get("assignments")
        if (
            payload.get("schema_version") != 1
            or not isinstance(nodes, list)
            or not isinstance(edges, list)
            or not isinstance(assignments, list)
        ):
            continue

        run_dir = json_path.parent.parent
        if run_dir not in manifest_cache:
            manifest_path = run_dir / "manifest.json"
            if manifest_path.exists():
                try:
                    manifest_cache[run_dir] = json.loads(
                        manifest_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError):
                    manifest_cache[run_dir] = None
            else:
                manifest_cache[run_dir] = None

        manifest = manifest_cache[run_dir]
        sampling = manifest.get("sampling") if isinstance(manifest, dict) else None
        seed = sampling.get("seed") if isinstance(sampling, dict) else None
        per_partition = (
            sampling.get("per_partition") if isinstance(sampling, dict) else None
        )
        total_sample_pois = (
            sampling.get("total_pois") if isinstance(sampling, dict) else None
        )

        pipeline_name = json_path.stem
        saved_meta = (
            manifest.get("saved_taxonomy")
            if isinstance(manifest, dict) and isinstance(manifest.get("saved_taxonomy"), dict)
            else None
        )
        is_lab_saved = saved_meta is not None
        dataset_label = _friendly_run_label(run_dir.name, manifest)

        if is_lab_saved and saved_meta is not None:
            run_id = _LAB_SAVED_GROUP_ID
            run_label = _LAB_SAVED_GROUP_LABEL
            taxonomy_id = f"lab-saved/{run_dir.name}/{pipeline_name}"
            saved_title = (
                str(saved_meta.get("title"))
                if saved_meta.get("title")
                else run_dir.name
            )
            saved_at = (
                str(saved_meta.get("saved_at"))
                if saved_meta.get("saved_at")
                else None
            )
            origin: Literal["benchmark", "lab_saved"] = "lab_saved"
        else:
            run_id = run_dir.name
            run_label = dataset_label
            taxonomy_id = f"{run_id}/{pipeline_name}"
            saved_title = None
            saved_at = None
            origin = "benchmark"

        unique_pois = {
            item["poi_id"]
            for item in assignments
            if isinstance(item, dict) and isinstance(item.get("poi_id"), str)
        }
        try:
            rel_path = json_path.relative_to(base_dir).as_posix()
        except ValueError:
            rel_path = json_path.name

        item = MapTaxonomyCatalogItemDTO(
            id=taxonomy_id,
            label=_PIPELINE_LABELS.get(
                pipeline_name,
                pipeline_name.replace("-", " ").replace("_", " ").title(),
            ),
            pipeline_name=pipeline_name,
            run_id=run_id,
            run_label=run_label,
            node_count=len(nodes),
            edge_count=len(edges),
            assignment_count=len(assignments),
            unique_poi_count=len(unique_pois),
            seed=seed if isinstance(seed, int) else None,
            per_partition=per_partition if isinstance(per_partition, int) else None,
            total_sample_pois=(
                total_sample_pois if isinstance(total_sample_pois, int) else None
            ),
            relative_path=rel_path,
            origin=origin,
            saved_title=saved_title,
            saved_at=saved_at,
            dataset_label=dataset_label if is_lab_saved else None,
        )
        discovered.append((item, json_path))

    return _sort_catalog_entries(discovered)


def _sort_catalog_entries(
    entries: list[tuple[MapTaxonomyCatalogItemDTO, Path]],
) -> list[tuple[MapTaxonomyCatalogItemDTO, Path]]:
    benchmarks = sorted(
        (e for e in entries if e[0].origin != "lab_saved"),
        key=lambda e: (
            _PIPELINE_PRIORITY.get(e[0].pipeline_name, 50),
            -e[0].unique_poi_count,
            -e[0].edge_count,
            e[0].id,
        ),
    )
    saved = sorted(
        (e for e in entries if e[0].origin == "lab_saved"),
        key=lambda e: (e[0].saved_at or "", e[0].id),
        reverse=True,
    )
    return benchmarks + saved


def _discover_taxonomy_files(
    interim_dir: Path = DEFAULT_INTERIM_DIR,
    *,
    sample_dir: Path | None = None,
) -> list[tuple[MapTaxonomyCatalogItemDTO, Path]]:
    discovered = _scan_taxonomy_root(interim_dir)
    has_non_lab = any(item.origin != "lab_saved" for item, _ in discovered)
    if has_non_lab:
        return discovered

    fallback_dir = (
        DEFAULT_SAMPLE_MAP_DIR
        if sample_dir is None and interim_dir == DEFAULT_INTERIM_DIR
        else sample_dir
    )
    if fallback_dir is not None:
        sample_entries = _scan_taxonomy_root(fallback_dir)
        seen_ids = {item.id for item, _ in discovered}
        for entry in sample_entries:
            if entry[0].id not in seen_ids:
                discovered.append(entry)
        return _sort_catalog_entries(discovered)
    return discovered


def _load_disk_geo_cache(cache_path: Path) -> None:
    if cache_path in _GEO_DISK_LOADED:
        return
    _GEO_DISK_LOADED.add(cache_path)
    if not cache_path.exists():
        return
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for poi_id, rec in raw.items():
                if isinstance(poi_id, str) and isinstance(rec, dict):
                    _GEO_MEMORY_CACHE[poi_id] = rec
    except (OSError, json.JSONDecodeError):
        return


def _save_disk_geo_cache(cache_path: Path) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(_GEO_MEMORY_CACHE, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_path.replace(cache_path)
    except OSError:
        return


def _row_to_geo_record(row: dict[str, Any]) -> dict[str, Any] | None:
    poi_id = _clean_text(row.get("id"))
    if not poi_id:
        return None
    coords = decode_wkb_point(row.get("geometry"))
    if coords is None:
        return None

    lat, lon = coords
    addr_street = _clean_text(row.get("addr_street"))
    addr_house = _clean_text(row.get("addr_house"))
    addr_postcode = _clean_text(row.get("addr_postcode"))

    return {
        "id": poi_id,
        "name": _clean_text(row.get("name")) or poi_id,
        "lat": lat,
        "lon": lon,
        "attributes": {
            "tier1": _clean_text(row.get("tier1")),
            "tier2": _clean_text(row.get("tier2")),
            "sources": _split_sources(row.get("sources")),
            "osm_id": _clean_text(row.get("osm_id")),
            "overture_id": _clean_text(row.get("overture_id")),
            "website": _clean_text(row.get("website")),
            "phone": _clean_text(row.get("phone")),
            "opening_hours": _clean_text(row.get("opening_hours")),
            "address": _format_address(addr_street, addr_house, addr_postcode),
            "addr_postcode": addr_postcode,
            "cuisine": _clean_text(row.get("cuisine")),
            "brand": _clean_text(row.get("brand")),
            "operator": _clean_text(row.get("operator")),
            "osm_category": _clean_text(row.get("osm_category")),
            "overture_category": _clean_text(row.get("overture_category")),
            "confidence_score": _clean_float(row.get("confidence_score")),
            "wikipedia": _clean_text(row.get("wikipedia")),
            "wikidata": _clean_text(row.get("wikidata")),
            "social": _clean_text(row.get("social")),
            "wheelchair": _clean_text(row.get("wheelchair")),
        },
    }


def _resolve_poi_geo_records(
    poi_ids: set[str],
    *,
    archive_path: Path = DEFAULT_ARCHIVE,
    cache_path: Path = DEFAULT_GEO_CACHE_PATH,
    sample_cache_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    if not poi_ids:
        return {}

    bundled_cache = (
        DEFAULT_SAMPLE_GEO_CACHE_PATH
        if sample_cache_path is None and cache_path == DEFAULT_GEO_CACHE_PATH
        else sample_cache_path
    )

    with _GEO_CACHE_LOCK:
        _load_disk_geo_cache(cache_path)
        if bundled_cache is not None:
            _load_disk_geo_cache(bundled_cache)
        missing = sorted(pid for pid in poi_ids if pid not in _GEO_MEMORY_CACHE)

    if missing and archive_path.exists():
        id_array = pa.array(missing, type=pa.large_string())
        resolved_batch: dict[str, dict[str, Any]] = {}

        with ZipFile(archive_path) as archive:
            parquet_members = [
                info
                for info in archive.infolist()
                if info.filename.startswith("data/")
                and info.filename.endswith(".parquet")
            ]
            for member in parquet_members:
                with archive.open(member) as member_file:
                    pf = pq.ParquetFile(member_file)
                    schema_names = set(pf.schema_arrow.names)
                    if "id" not in schema_names or "geometry" not in schema_names:
                        continue
                    id_col = pf.read(columns=["id"])["id"]
                    mask = pc.is_in(id_col, value_set=id_array)
                    if not pc.any(mask).as_py():
                        continue
                    indices = pc.indices_nonzero(mask)
                    selected_cols = [c for c in _PARQUET_COLUMNS if c in schema_names]
                    table = pf.read(columns=selected_cols).take(indices)
                    for row in table.to_pylist():
                        record = _row_to_geo_record(row)
                        if record is not None:
                            resolved_batch[record["id"]] = record
                if len(resolved_batch) >= len(missing):
                    break

        if resolved_batch:
            with _GEO_CACHE_LOCK:
                _GEO_MEMORY_CACHE.update(resolved_batch)
                _save_disk_geo_cache(cache_path)

    with _GEO_CACHE_LOCK:
        return {
            pid: _GEO_MEMORY_CACHE[pid]
            for pid in poi_ids
            if pid in _GEO_MEMORY_CACHE
        }


def _build_taxonomy_map_response(
    catalog_item: MapTaxonomyCatalogItemDTO,
    taxonomy: Taxonomy,
    geo_records: dict[str, dict[str, Any]],
) -> MapTaxonomyDetailResponse:
    node_label_by_id = {node.id: node.label for node in taxonomy.nodes}
    parent_by_id: dict[str, str | None] = {node.id: None for node in taxonomy.nodes}
    children_by_id: dict[str, list[str]] = defaultdict(list)

    for edge in taxonomy.edges:
        parent_by_id[edge.child_id] = edge.parent_id
        children_by_id[edge.parent_id].append(edge.child_id)

    depth_by_id: dict[str, int] = {}
    root_by_id: dict[str, str] = {}
    path_by_id: dict[str, list[MapCategoryBreadcrumbDTO]] = {}

    def _compute_ancestry(node_id: str) -> list[MapCategoryBreadcrumbDTO]:
        if node_id in path_by_id:
            return path_by_id[node_id]
        chain: list[str] = []
        cursor: str | None = node_id
        while cursor is not None:
            chain.append(cursor)
            cursor = parent_by_id.get(cursor)
        chain.reverse()
        crumbs = [
            MapCategoryBreadcrumbDTO(id=cid, label=node_label_by_id[cid])
            for cid in chain
        ]
        path_by_id[node_id] = crumbs
        depth_by_id[node_id] = len(chain) - 1
        root_by_id[node_id] = chain[0]
        return crumbs

    for node in taxonomy.nodes:
        _compute_ancestry(node.id)

    # Map assignments per POI & direct geolocated POIs per category
    categories_per_poi: dict[str, list[str]] = defaultdict(list)
    direct_geo_pois_by_cat: dict[str, set[str]] = defaultdict(set)

    for assignment in taxonomy.assignments:
        categories_per_poi[assignment.poi_id].append(assignment.category_id)
        if assignment.poi_id in geo_records:
            direct_geo_pois_by_cat[assignment.category_id].add(assignment.poi_id)

    # Bottom-up subtree unique POI counts
    subtree_geo_pois_by_cat: dict[str, set[str]] = {}

    def _compute_subtree_pois(node_id: str) -> set[str]:
        if node_id in subtree_geo_pois_by_cat:
            return subtree_geo_pois_by_cat[node_id]
        combined = set(direct_geo_pois_by_cat.get(node_id, ()))
        for child_id in children_by_id.get(node_id, ()):
            combined.update(_compute_subtree_pois(child_id))
        subtree_geo_pois_by_cat[node_id] = combined
        return combined

    for node in taxonomy.nodes:
        _compute_subtree_pois(node.id)

    # Sort children & roots by descending subtree POI count, then alphabetically
    def _node_sort_key(node_id: str) -> tuple[int, str]:
        return (
            -len(subtree_geo_pois_by_cat.get(node_id, ())),
            node_label_by_id[node_id].casefold(),
        )

    root_ids = sorted(
        (node.id for node in taxonomy.nodes if parent_by_id[node.id] is None),
        key=_node_sort_key,
    )

    node_dtos: list[MapTaxonomyNodeDTO] = []
    for node in taxonomy.nodes:
        sorted_children = sorted(children_by_id.get(node.id, ()), key=_node_sort_key)
        node_dtos.append(
            MapTaxonomyNodeDTO(
                id=node.id,
                label=node.label,
                parent_id=parent_by_id[node.id],
                root_id=root_by_id[node.id],
                depth=depth_by_id[node.id],
                direct_poi_count=len(direct_geo_pois_by_cat.get(node.id, ())),
                subtree_poi_count=len(subtree_geo_pois_by_cat.get(node.id, ())),
                child_ids=sorted_children,
            )
        )

    # Build deterministic, spatially balanced POI list (sorted by hashed poi_id)
    poi_dtos: list[MapPOIDTO] = []
    for poi_id in sorted(categories_per_poi.keys()):
        geo = geo_records.get(poi_id)
        if geo is None:
            continue
        cat_ids = sorted(
            dict.fromkeys(categories_per_poi[poi_id]),
            key=lambda cid: (-depth_by_id.get(cid, 0), node_label_by_id[cid].casefold()),
        )
        primary_cat_id = cat_ids[0]
        paths = [_compute_ancestry(cid) for cid in cat_ids]
        attrs = geo.get("attributes") or {}
        poi_dtos.append(
            MapPOIDTO(
                id=poi_id,
                name=geo["name"],
                lat=geo["lat"],
                lon=geo["lon"],
                category_ids=cat_ids,
                primary_category_id=primary_cat_id,
                root_category_id=root_by_id[primary_cat_id],
                category_paths=paths,
                attributes=MapPOIAttributesDTO(**attrs),
            )
        )

    summary = MapTaxonomySummaryDTO(
        id=catalog_item.id,
        label=catalog_item.label,
        pipeline_name=catalog_item.pipeline_name,
        run_id=catalog_item.run_id,
        run_label=catalog_item.run_label,
        node_count=len(taxonomy.nodes),
        edge_count=len(taxonomy.edges),
        assignment_count=len(taxonomy.assignments),
        unique_poi_count=len(categories_per_poi),
        geolocated_poi_count=len(poi_dtos),
    )

    return MapTaxonomyDetailResponse(
        taxonomy=summary,
        root_ids=root_ids,
        nodes=node_dtos,
        pois=poi_dtos,
    )


# ---------------------------------------------------------------------------
# Public API Service Functions
# ---------------------------------------------------------------------------


def get_map_taxonomy_catalog(
    *,
    interim_dir: Path = DEFAULT_INTERIM_DIR,
    archive_path: Path = DEFAULT_ARCHIVE,
    sample_dir: Path | None = None,
) -> MapTaxonomyCatalogResponse:
    """List all saved taxonomies available for interactive map visualization."""

    discovered = _discover_taxonomy_files(interim_dir=interim_dir, sample_dir=sample_dir)
    items = [entry[0] for entry in discovered]
    default_id = items[0].id if items else None
    return MapTaxonomyCatalogResponse(
        archive_available=archive_path.exists(),
        default_taxonomy_id=default_id,
        taxonomies=items,
    )


def get_map_taxonomy_detail(
    taxonomy_id: str,
    *,
    interim_dir: Path = DEFAULT_INTERIM_DIR,
    archive_path: Path = DEFAULT_ARCHIVE,
    cache_path: Path = DEFAULT_GEO_CACHE_PATH,
    sample_dir: Path | None = None,
    sample_cache_path: Path | None = None,
) -> MapTaxonomyDetailResponse:
    """Load one taxonomy and resolve coordinates & metadata for all assigned POIs."""

    discovered = _discover_taxonomy_files(interim_dir=interim_dir, sample_dir=sample_dir)
    match = next((entry for entry in discovered if entry[0].id == taxonomy_id), None)
    if match is None:
        raise HTTPException(
            status_code=404,
            detail=f"Taksonomi bulunamadı: {taxonomy_id}",
        )

    catalog_item, json_path = match
    taxonomy = load_taxonomy(json_path)
    poi_ids = {assignment.poi_id for assignment in taxonomy.assignments}
    geo_records = _resolve_poi_geo_records(
        poi_ids,
        archive_path=archive_path,
        cache_path=cache_path,
        sample_cache_path=sample_cache_path,
    )
    return _build_taxonomy_map_response(catalog_item, taxonomy, geo_records)


def _safe_subpath(root: Path, *parts: str) -> Path:
    root_resolved = root.resolve()
    candidate = root_resolved.joinpath(*parts).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as error:
        raise HTTPException(status_code=400, detail="Geçersiz dosya yolu.") from error
    return candidate


def get_offline_map_status(
    *,
    offline_dir: Path = DEFAULT_OFFLINE_MAP_DIR,
) -> OfflineMapStatusResponse:
    """Report whether the local offline Turkey PMTiles archive and assets are installed."""

    pmtiles_path = offline_dir / "turkey.pmtiles"
    available = pmtiles_path.is_file() and pmtiles_path.stat().st_size > 0
    file_size_mb = (
        round(pmtiles_path.stat().st_size / (1024 * 1024), 1) if available else None
    )
    fonts_available = (offline_dir / "fonts" / "Noto Sans Regular" / "0-255.pbf").is_file()
    sprites_available = (offline_dir / "sprites" / "v4" / "white.json").is_file()

    return OfflineMapStatusResponse(
        available=available,
        file_size_mb=file_size_mb,
        fonts_available=fonts_available,
        sprites_available=sprites_available,
    )


def resolve_offline_pmtiles_path(
    *,
    offline_dir: Path = DEFAULT_OFFLINE_MAP_DIR,
) -> Path:
    """Return the local turkey.pmtiles path or raise 404 if not installed."""

    pmtiles_path = offline_dir / "turkey.pmtiles"
    if not pmtiles_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Lokal Türkiye harita arşivi (turkey.pmtiles) bulunamadı.",
        )
    return pmtiles_path


def resolve_offline_font_path(
    fontstack: str,
    range_file: str,
    *,
    offline_dir: Path = DEFAULT_OFFLINE_MAP_DIR,
) -> Path | None:
    """Return local glyph .pbf file if present, or None for uncached Unicode ranges."""

    if not range_file.endswith(".pbf"):
        raise HTTPException(status_code=400, detail="Geçersiz font dosyası.")
    fonts_root = offline_dir / "fonts"
    candidate = _safe_subpath(fonts_root, fontstack, range_file)
    return candidate if candidate.is_file() else None


def resolve_offline_sprite_path(
    asset_path: str,
    *,
    offline_dir: Path = DEFAULT_OFFLINE_MAP_DIR,
) -> Path:
    """Return local Protomaps sprite file or raise 404."""

    sprites_root = offline_dir / "sprites"
    candidate = _safe_subpath(sprites_root, asset_path)
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Sprite dosyası bulunamadı.")
    return candidate
