from dataclasses import dataclass, field


@dataclass
class POI:
    """Farklı kaynaklardan gelen bir mekân kaydının ortak temsili."""

    id: str
    name: str | None
    source_ids: dict[str, str] = field(default_factory=dict)
    source_categories: dict[str, tuple[str, ...]] = field(default_factory=dict)
    attributes: dict[str, str] = field(default_factory=dict)


@dataclass
class Concept:
    """Kategori ağacında yer alabilecek bir kavram."""

    id: str
    name: str
    poi_ids: tuple[str, ...] = ()


@dataclass
class Relation:
    """İki kavram arasındaki ilişki."""

    source_concept_id: str
    target_concept_id: str
    relation_type: str
    score: float | None = None
