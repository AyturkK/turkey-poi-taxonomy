"""Tests for the live Turkish Phrase Analyzer endpoint (/api/analyzer/parse)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from poi_classifier.api import phrase_analyzer
from poi_classifier.api.app import app

client = TestClient(app)


def test_empty_input_returns_empty_status() -> None:
    resp = client.post("/api/analyzer/parse", json={"text": "   "})
    assert resp.status_code == 200
    data = resp.json()
    assert data["interpretation"]["status"] == "empty"
    assert data["constituents"] == []
    assert data["alternatives"] == []


def test_live_progression_osman_to_osman_hali_to_osman_hali_saha() -> None:
    # Step 1: Just a proper name -> safe abstain
    r1 = client.post("/api/analyzer/parse", json={"text": "Osman"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["interpretation"]["status"] == "abstain"
    assert d1["interpretation"]["primary_category_path"] == []
    assert d1["constituents"][0]["constituent_role"] == "UNRESOLVED"

    # Step 2: Osman Halı -> Carpet/Furniture shop with proper entity "Osman"
    r2 = client.post("/api/analyzer/parse", json={"text": "Osman Halı"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["interpretation"]["status"] == "resolved"
    assert d2["interpretation"]["entity_names"] == ["Osman"]
    assert d2["interpretation"]["primary_category_path"] == [
        "Alışveriş",
        "Mağazalar",
        "Mobilya ve Halı",
    ]
    assert [
        (c["decomposition"], c["constituent_role"]) for c in d2["constituents"]
    ] == [
        ("Osman", "PROPER_ENTITY"),
        ("halı", "CONCEPT_HEAD"),
    ]

    # Step 3: Osman Halı Saha -> Compositional sports turf pitch, NOT carpet shop
    r3 = client.post("/api/analyzer/parse", json={"text": "Osman Halı Saha"})
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["interpretation"]["status"] == "resolved"
    assert d3["interpretation"]["entity_names"] == ["Osman"]
    assert d3["interpretation"]["primary_category_path"] == [
        "Spor ve Açık Alan",
        "Spor Tesisleri",
        "Halı Sahalar",
    ]
    assert [
        (c["decomposition"], c["constituent_role"]) for c in d3["constituents"]
    ] == [
        ("Osman", "PROPER_ENTITY"),
        ("halı + saha", "COMPOUND_CONCEPT_HEAD"),
    ]
    # Carpet / retail should NOT appear as an active or alternative interpretation
    alt_roots = {a["category_path"][0] for a in d3["alternatives"]}
    assert "Alışveriş" not in alt_roots


def test_is_bankasi_muzesi_surfaces_suppressed_bank_candidate() -> None:
    resp = client.post("/api/analyzer/parse", json={"text": "İş Bankası Müzesi"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["interpretation"]["primary_category_path"] == [
        "Kültür",
        "Müzeler ve Tarihi Mekanlar",
        "Müzeler",
    ]
    assert "İş Bankası" in data["interpretation"]["suppressed_parts"]
    suppressed = [
        a for a in data["alternatives"] if a["status"] == "suppressed_candidate"
    ]
    assert any(a["category_path"][-1] == "Bankalar" for a in suppressed)


def test_hasanin_yeri_soft_alternatives_and_menu_disambiguation() -> None:
    r_plain = client.post("/api/analyzer/parse", json={"text": "Hasan'ın Yeri"})
    assert r_plain.status_code == 200
    d_plain = r_plain.json()
    assert d_plain["interpretation"]["primary_category_path"] == [
        "Yeme & İçme",
        "Restoranlar",
    ]
    soft_alts = [
        a for a in d_plain["alternatives"] if a["status"] == "soft_alternative"
    ]
    assert len(soft_alts) >= 1

    # Adding fish/hamsi menu context narrows the meaning to Balık Restoranları
    r_menu = client.post(
        "/api/analyzer/parse",
        json={
            "text": "Hasan'ın Yeri",
            "menu": "Karadeniz tava hamsi, ızgara hamsi",
        },
    )
    assert r_menu.status_code == 200
    d_menu = r_menu.json()
    assert d_menu["interpretation"]["primary_category_path"] == [
        "Yeme & İçme",
        "Restoranlar",
        "Balık Restoranları",
    ]


def test_dondurmaci_layer1_chains_and_layer2_secondary_sense_alternative() -> None:
    resp = client.post("/api/analyzer/parse", json={"text": "Dondurmacı"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["interpretation"]["primary_category_path"] == [
        "Yeme & İçme",
        "Tatlı ve Pastaneler",
    ]
    tok = data["token_layers"][0]
    assert "dondurma + -cı" in tok["layer1_segmentations"]
    assert "don + -dur + -ma + -cı" in tok["layer1_segmentations"]
    assert any(
        a["status"] == "soft_alternative"
        and a["category_id"] == "services.business.industrial"
        for a in data["alternatives"]
    )


def test_soguk_hava_dondurma_tesisi_resolves_tesis_container_head() -> None:
    resp = client.post(
        "/api/analyzer/parse",
        json={"text": "Soğuk Hava Dondurma Tesisi"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["interpretation"]["primary_category_path"] == [
        "Hizmetler",
        "İş, İnşaat ve Sanayi",
        "Sanayi ve Üretim",
    ]
    tesisi_tok = data["token_layers"][-1]
    assert tesisi_tok["raw_token"] == "Tesisi"
    assert tesisi_tok["layer3_role"] == "TRANSPARENT_CONTAINER_HEAD"
    assert tesisi_tok["layer2_hypotheses"][0]["lemma"] == "tesis"


def test_hava_dondurma_tesisi_api_returns_parse_branches_and_alternatives() -> None:
    resp = client.post(
        "/api/analyzer/parse",
        json={"text": "Hava Dondurma Tesisi"},
    )
    assert resp.status_code == 200
    data = resp.json()

    branches = data["parse_branches"]
    assert len(branches) == 2
    by_kind = {b["branch_kind"]: b for b in branches}
    assert set(by_kind.keys()) == {"full_compound", "entity_plus_compound"}

    assert "hava dondurma tesisi" in by_kind["full_compound"]["candidate_patterns"]
    assert by_kind["entity_plus_compound"]["candidate_patterns"] == ["dondurma tesisi"]
    assert len(by_kind["entity_plus_compound"]["semantic_readings"]) == 2

    alt_leaves = {a["category_path"][-1] for a in data["alternatives"]}
    assert {"Sanayi ve Üretim", "Pastaneler"}.issubset(alt_leaves)


def test_caykur_ciftlik_fabrikasi_api_returns_chained_tamlama_splits() -> None:
    resp = client.post(
        "/api/analyzer/parse",
        json={"text": "çaykur çiftlik fabrikası"},
    )
    assert resp.status_code == 200
    data = resp.json()
    splits = {
        (b["tamlayan_text"], b["tamlanan_text"]) for b in data["parse_branches"]
    }
    assert splits == {
        ("çaykur", "çiftlik fabrikası"),
        ("çaykur çiftlik", "fabrikası"),
    }


def test_akkoy_park_cay_bahcesi_api_returns_complete_cyk_trees_with_akkoy_park_top() -> None:
    resp = client.post(
        "/api/analyzer/parse",
        json={"text": "Akköy Park Çay Bahçesi"},
    )
    assert resp.status_code == 200
    data = resp.json()
    branches = data["parse_branches"]
    assert len(branches) == 5
    assert branches[0]["tree_brackets"] == "[[Akköy Park] [Çay Bahçesi]]"
    assert branches[0]["tamlayan_text"] == "Akköy Park"
    assert branches[0]["tamlanan_text"] == "Çay Bahçesi"
    assert [c["raw_text"] for c in branches[0]["constituents"]] == [
        "Akköy Park",
        "Çay Bahçesi",
    ]


def test_corpus_discover_endpoint_returns_concepts_modifiers_and_guarded_entities() -> None:
    resp = client.post(
        "/api/analyzer/discover",
        json={
            "pois": [
                "Soğuk Hava Dondurma Tesisi",
                "Soğuk Hava Dondurma Hizmetleri",
                "Soğuk Ticari Hizmetler",
                "Güzelyalı Çay Ocağı",
                "Esnaf Çay Ocağı",
                "Forum 5 Boyutlu Sinema",
                "Optimum 5 Boyutlu Sinema",
                "Çaykur Çiftlik Fabrikası",
                "Çaykur Çay Fabrikası",
            ],
            "min_support": 2,
            "include_known": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["poi_count"] == 9
    by_key = {p["pattern_key"]: p for p in data["proposals"]}
    assert "venue_concept:çay ocağı" in by_key
    assert "venue_concept:5 boyutlu sinema" in by_key
    assert "domain_modifier_pattern:soğuk hava dondurma" in by_key
    assert "proper_entity_candidate:çaykur" in by_key
    assert "proper_entity_candidate:soğuk" in by_key
    assert by_key["proper_entity_candidate:soğuk"]["is_common_dictionary_word"] is True
    assert by_key["proper_entity_candidate:çaykur"]["is_common_dictionary_word"] is False


def test_corpus_discover_endpoint_returns_induced_concept_paradigms_and_subcategories() -> None:
    resp = client.post(
        "/api/analyzer/discover",
        json={
            "pois": [
                "Antik Yalıkatı Dönercisi",
                "Çarşı Döner Restoran",
                "Gündoğdu Döner ve İskender Salonu",
                "Dönerci Ahmet",
                "Karadeniz Kumpircisi",
                "Sahil Kumpir Evi",
                "Kumpirci Mehmet Usta",
                "İzmir Söğüşçüsü",
                "Kemeraltı Söğüş Salonu",
                "Söğüş ve Kokoreç Evi",
            ],
            "min_support": 2,
            "include_known": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    by_lemma = {c["concept_lemma"]: c for c in data["concept_paradigms"]}
    assert "döner" in by_lemma
    assert "kumpir" in by_lemma
    assert "söğüş" in by_lemma
    assert by_lemma["kumpir"]["taxonomy_action"] == "create_new_subcategory"
    assert by_lemma["kumpir"]["proposed_category_label"] == "Kumpirciler"
    assert by_lemma["kumpir"]["suggested_parent_id"] == "food.restaurants"
    assert by_lemma["söğüş"]["proposed_category_label"] == "Söğüşçüler"
    assert by_lemma["söğüş"]["suggested_parent_id"] == "food.restaurants.kebab"
    assert "Kokoreç" in by_lemma["söğüş"]["coordinated_siblings"]


def test_corpus_discover_endpoint_supports_anythingpoi_turkey_source() -> None:
    resp = client.post(
        "/api/analyzer/discover",
        json={
            "source": "anythingpoi",
            "partitions": ["Food_and_Beverage"],
            "per_partition": 80,
            "max_pois": 80,
            "seed": 42,
            "min_support": 2,
            "include_known": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["source"] == "anythingpoi"
    has_archive = bool(phrase_analyzer.list_archive_partitions(phrase_analyzer.DEFAULT_ARCHIVE))
    min_pois = 20 if has_archive else 10
    assert data["poi_count"] >= min_pois
    assert len(data["sample_poi_names"]) > 0
    assert isinstance(data["proposals"], list)
    assert isinstance(data["concept_paradigms"], list)
    assert (len(data["proposals"]) + len(data["concept_paradigms"])) >= 1


def test_human_in_the_loop_promote_discovered_concept_to_live_classifier() -> None:
    try:
        # 1. Discover novel concept 'Kumpir' -> 'Kumpirciler' under 'food.restaurants'
        disc = client.post(
            "/api/analyzer/discover",
            json={
                "pois": [
                    "Karadeniz Kumpircisi",
                    "Sahil Kumpir Evi",
                    "Kumpirci Mehmet Usta",
                ],
                "min_support": 2,
            },
        )
        assert disc.status_code == 200
        kumpir = next(
            c for c in disc.json()["concept_paradigms"] if c["concept_lemma"] == "kumpir"
        )
        assert kumpir["proposed_concept_id"] == "food.restaurants.kumpirci"

        # 2. Promote into the live ontology
        prom = client.post(
            "/api/analyzer/custom-concepts",
            json={
                "concept_id": kumpir["proposed_concept_id"],
                "label": kumpir["proposed_category_label"],
                "parent_id": kumpir["suggested_parent_id"],
                "keywords": kumpir["suggested_keywords"],
                "agentive_stems": kumpir["suggested_agentive_stems"],
                "sample_poi": kumpir["sample_pois"][0],
            },
        )
        assert prom.status_code == 200
        assert prom.json()["count"] == 1

        # 3. Brand-new unseen POIs now immediately classify into the newly learned category!
        for unseen in ("Boğaziçi Kumpir Evi", "Kumpirci Hasan Usta"):
            parsed = client.post("/api/analyzer/parse", json={"text": unseen})
            assert parsed.status_code == 200
            body = parsed.json()
            assert body["interpretation"]["primary_category_path"] == [
                "Yeme & İçme",
                "Restoranlar",
                "Kumpirciler",
            ]
            assert body["alternatives"][0]["category_id"] == "food.restaurants.kumpirci"
    finally:
        reset = client.delete("/api/analyzer/custom-concepts")
        assert reset.status_code == 200
        assert reset.json()["count"] == 0
