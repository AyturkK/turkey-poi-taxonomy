from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class AttributeObservation:
    """One sourced value assertion for an extensible POI attribute.

    ``recorded_at`` describes when this system stored the observation; use
    timezone-aware timestamps, preferably UTC. ``valid_from`` and ``valid_to``
    describe when it applied in the real world. Unknown times stay ``None``
    rather than being inferred from retrieval time.
    """

    key: str
    raw_value: object
    source: str | None = None
    source_record_id: str | None = None
    source_field: str | None = None
    evidence_uri: str | None = None
    normalized_value: object | None = None
    recorded_at: datetime | None = None
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    source_reliability: float | None = None

    def __post_init__(self) -> None:
        if not self.key.strip():
            raise ValueError("Attribute observation key must not be empty.")
        if (
            self.valid_from is not None
            and self.valid_to is not None
            and self.valid_to < self.valid_from
        ):
            raise ValueError("Attribute valid_to must not precede valid_from.")
        if self.source_reliability is not None and not (
            0.0 < self.source_reliability <= 1.0
        ):
            raise ValueError("Attribute source_reliability must be in (0, 1].")


@dataclass
class POI:
    """Common representation of a point of interest from one or more sources."""

    id: str
    name: str | None
    source_ids: dict[str, str] = field(default_factory=dict)
    source_categories: dict[str, tuple[str, ...]] = field(default_factory=dict)
    attributes: dict[str, object] = field(default_factory=dict)
    attribute_observations: tuple[AttributeObservation, ...] = ()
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
