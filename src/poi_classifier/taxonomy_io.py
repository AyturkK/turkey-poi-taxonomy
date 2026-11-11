"""JSON input/output for seed and generated POI taxonomies."""

import json
from pathlib import Path
from typing import Any

from poi_classifier.taxonomy import (
    POICategoryAssignment,
    Taxonomy,
    TaxonomyEdge,
    TaxonomyNode,
)

SCHEMA_VERSION = 1


def load_taxonomy(
    path: str | Path,
    *,
    poi_ids: set[str] | None = None,
) -> Taxonomy:
    """Load and validate a taxonomy JSON file."""

    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid taxonomy JSON: {source}") from error

    if not isinstance(payload, dict):
        raise ValueError("Taxonomy document must be a JSON object.")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported taxonomy schema version: "
            f"{payload.get('schema_version')!r}."
        )

    taxonomy = Taxonomy(
        nodes=tuple(
            TaxonomyNode(**_require_string_fields(item, ("id", "label")))
            for item in _require_list(payload, "nodes")
        ),
        edges=tuple(
            TaxonomyEdge(
                **_require_string_fields(item, ("parent_id", "child_id"))
            )
            for item in _require_list(payload, "edges")
        ),
        assignments=tuple(
            POICategoryAssignment(
                **_require_string_fields(item, ("poi_id", "category_id"))
            )
            for item in _require_list(payload, "assignments", optional=True)
        ),
    )
    taxonomy.validate(poi_ids)
    return taxonomy


def save_taxonomy(taxonomy: Taxonomy, path: str | Path) -> None:
    """Validate and save a taxonomy in the versioned JSON format."""

    taxonomy.validate()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "nodes": [
            {"id": node.id, "label": node.label}
            for node in taxonomy.nodes
        ],
        "edges": [
            {"parent_id": edge.parent_id, "child_id": edge.child_id}
            for edge in taxonomy.edges
        ],
        "assignments": [
            {"poi_id": assignment.poi_id, "category_id": assignment.category_id}
            for assignment in taxonomy.assignments
        ],
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _require_list(
    payload: dict[str, Any],
    field_name: str,
    *,
    optional: bool = False,
) -> list[Any]:
    value = payload.get(field_name, [] if optional else None)
    if not isinstance(value, list):
        raise ValueError(f"Taxonomy field {field_name!r} must be a list.")
    if any(not isinstance(item, dict) for item in value):
        raise ValueError(
            f"Every item in taxonomy field {field_name!r} must be an object."
        )
    return value


def _require_string_fields(
    item: dict[str, Any],
    fields: tuple[str, ...],
) -> dict[str, str]:
    values = {field: item.get(field) for field in fields}
    if any(not isinstance(value, str) for value in values.values()):
        raise ValueError(f"Taxonomy object must contain string fields: {fields}.")
    return values
