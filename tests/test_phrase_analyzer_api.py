"""Tests for the live Turkish Phrase Analyzer endpoint (/api/analyzer/parse)."""

from __future__ import annotations

from fastapi.testclient import TestClient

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
