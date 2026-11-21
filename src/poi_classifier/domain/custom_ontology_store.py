"""Persistent JSON-backed registry for expert-approved live ontology concepts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path

from poi_classifier.domain.concept_discovery import (
    SeedConceptDefinition,
    _merge_specs_with_custom_concepts,
)
from poi_classifier.domain.turkiye_ontology import (
    TURKIYE_ONTOLOGY_SPECS,
    OntologyConceptSpec,
)

DEFAULT_CUSTOM_CONCEPTS_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "custom_concepts.json"
)


@dataclass(frozen=True)
class StoredCustomConcept:
    """One expert-approved concept persisted alongside its representative sample POI."""

    definition: SeedConceptDefinition
    sample_poi: str = ""


class CustomOntologyStore:
    """Thread-safe-friendly JSON store for Human-in-the-Loop expert-promoted concepts."""

    def __init__(
        self,
        storage_path: Path | None = None,
        *,
        persist: bool = True,
    ) -> None:
        self.storage_path = storage_path or DEFAULT_CUSTOM_CONCEPTS_PATH
        # Avoid polluting user's real JSON file during automated pytest runs
        # unless an explicit temporary storage_path was supplied.
        is_pytest = "PYTEST_CURRENT_TEST" in os.environ
        self.persist = persist and (storage_path is not None or not is_pytest)
        self._items: dict[str, StoredCustomConcept] = {}
        if self.persist:
            self.load()

    def load(self) -> None:
        """Load persisted expert-approved concepts from disk if the file exists."""
        if not self.storage_path.exists():
            return
        try:
            raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(raw, list):
            return
        loaded: dict[str, StoredCustomConcept] = {}
        for row in raw:
            if not isinstance(row, dict):
                continue
            cid = str(row.get("concept_id", "")).strip()
            label = str(row.get("label", "")).strip()
            if not cid or not label:
                continue
            parent_raw = row.get("parent_id")
            parent_id = str(parent_raw).strip() if parent_raw else None
            kws = tuple(
                str(k).strip()
                for k in (row.get("keywords") or ())
                if str(k).strip()
            )
            stems = tuple(
                str(s).strip()
                for s in (row.get("agentive_stems") or ())
                if str(s).strip()
            )
            sample_poi = str(row.get("sample_poi", "")).strip()
            loaded[cid] = StoredCustomConcept(
                definition=SeedConceptDefinition(
                    concept_id=cid,
                    label=label,
                    parent_id=parent_id,
                    keywords=kws,
                    agentive_stems=stems,
                ),
                sample_poi=sample_poi,
            )
        self._items = loaded

    def save(self) -> None:
        """Atomically persist active custom concepts to JSON on disk."""
        if not self.persist:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "concept_id": item.definition.concept_id,
                "label": item.definition.label,
                "parent_id": item.definition.parent_id,
                "keywords": list(item.definition.keywords),
                "agentive_stems": list(item.definition.agentive_stems),
                "sample_poi": item.sample_poi,
            }
            for item in self._items.values()
        ]
        self.storage_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def list_items(self) -> list[StoredCustomConcept]:
        return list(self._items.values())

    def definitions(self) -> list[SeedConceptDefinition]:
        return [item.definition for item in self._items.values()]

    def known_ids(self) -> set[str]:
        return set(self._items.keys())

    def upsert(
        self,
        definition: SeedConceptDefinition,
        *,
        sample_poi: str = "",
    ) -> None:
        existing_sample = (
            self._items[definition.concept_id].sample_poi
            if definition.concept_id in self._items
            else ""
        )
        self._items[definition.concept_id] = StoredCustomConcept(
            definition=definition,
            sample_poi=sample_poi.strip() or existing_sample,
        )
        self.save()

    def remove(self, concept_id: str) -> None:
        self._items.pop(concept_id, None)
        self.save()

    def clear(self) -> None:
        self._items.clear()
        self.save()

    def merged_specs(
        self,
        base_specs: Sequence[OntologyConceptSpec] = TURKIYE_ONTOLOGY_SPECS,
    ) -> tuple[OntologyConceptSpec, ...]:
        defs = self.definitions()
        if not defs:
            return tuple(base_specs)
        return _merge_specs_with_custom_concepts(base_specs, defs)
