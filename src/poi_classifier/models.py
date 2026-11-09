from dataclasses import dataclass, field


@dataclass
class POI:
    """Common representation of poi records from different sources"""

    id: str
    name: str | None
    source_ids: dict[str, str] = field(default_factory=dict)
    source_categories: dict[str, tuple[str, ...]] = field(default_factory=dict)
    attributes: dict[str, object] = field(default_factory=dict)
    sources: tuple[str, ...] = ()
    geometry_wkb: bytes | None = None


@dataclass
class Concept:
    """Kategori ağacında yer alabilecek bir kavram."""

    id: str
    name: str
    poi_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class TermCandidate:
    """A candidate term with POI-level evidence from source fields."""

    id: str
    label: str
    poi_ids: tuple[str, ...]
    evidence_fields: tuple[str, ...]


@dataclass
class Relation:
    """İki kavram arasındaki ilişki."""

    source_concept_id: str
    target_concept_id: str
    relation_type: str
    score: float | None = None
