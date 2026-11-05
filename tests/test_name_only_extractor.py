from poi_classifier.concept_extraction.name_only import (
    NameOnlyExtractor,
    _normalize_name,
)
from poi_classifier.models import POI


def test_extract_groups_names_ignoring_case_and_whitespace():
    pois = [
        POI(id="1", name="  Sinema "),
        POI(id="2", name="SİNEMA"),
        POI(id="3", name="Müze"),
        POI(id="4", name=None),
        POI(id="5", name="   "),
        POI(id="6", name="Izgara"),
        POI(id="7", name="ızgaRa"),
    ]

    concepts = NameOnlyExtractor().extract(pois)

    assert len(concepts) == 3

    print([concept.name for concept in concepts])

    cinema = next(
        concept for concept in concepts if _normalize_name(concept.name) == _normalize_name("sinema")
    )

    assert cinema.poi_ids == ("1", "2")

    grill = next(
        concept for concept in concepts if _normalize_name(concept.name) == _normalize_name("ızgara")
    )

    assert grill.poi_ids == ("6", "7")


def test_extract_is_deterministic():
    pois = [
        POI(id="1", name="Museum"),
        POI(id="2", name="museum"),
    ]

    extractor = NameOnlyExtractor()

    assert extractor.extract(pois) == extractor.extract(pois)
