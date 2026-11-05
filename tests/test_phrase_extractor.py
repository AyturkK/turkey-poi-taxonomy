from poi_classifier.concept_extraction.name_only import _normalize_name
from poi_classifier.concept_extraction.phrase import PhraseExtractor
from poi_classifier.models import POI


def test_extracts_repeated_category_phrases():
    pois = [
        POI(id="1", name="Osman Restoran"),
        POI(id="2", name="Osmanlı Restoranı"),
        POI(id="3", name="Yılmaz Halı Saha"),
        POI(id="4", name="Hikmet Halı Saha"),
    ]

    concepts = PhraseExtractor().extract(pois)
    names = {concept.name.casefold() for concept in concepts}

    assert _normalize_name("restoran") in names
    assert _normalize_name("halı saha") in names


def test_phrase_tracks_distinct_pois():
    pois = [
        POI(id="1", name="Halı Saha"),
        POI(id="2", name="Halı Saha"),
        POI(id="3", name="Halı Saha"),
    ]

    concepts = PhraseExtractor().extract(pois)

    halı_saha = next(
        concept for concept in concepts if _normalize_name(concept.name) == _normalize_name("halı saha")
    )

    assert len(halı_saha.poi_ids) == 3
