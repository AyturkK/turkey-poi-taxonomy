from fastapi.testclient import TestClient

from poi_classifier.api.app import app

client = TestClient(app)


def test_lab_catalog_returns_pipelines_and_presets() -> None:
    resp = client.get("/api/lab/catalog")
    assert resp.status_code == 200
    data = resp.json()
    pipeline_ids = {p["id"] for p in data["pipelines"]}
    assert {
        "turkiye-hybrid-engine",
        "3-morph-lexical-hybrid",
        "2-morph-subsumption",
        "1-ngram-subsumption",
    }.issubset(pipeline_ids)
    assert len(data["presets"]) >= 2


def test_staged_pipeline_stops_at_requested_stage_and_is_reproducible() -> None:
    base_payload = {
        "source": "curated_sample",
        "seed": 9999,
        "pipeline_id": "3-morph-lexical-hybrid",
        "min_support": 2,
        "min_subsumption": 0.60,
    }

    # Stop after Stage 1: candidates present, stages 2 & 3 skipped
    r1 = client.post("/api/lab/run", json={**base_payload, "stop_after_stage": 1})
    assert r1.status_code == 200
    d1 = r1.json()
    assert [s["status"] for s in d1["stages"]] == [
        "completed",
        "skipped_by_user",
        "skipped_by_user",
    ]
    assert d1["stage1_total_candidates"] > 0
    assert d1["stage2_relations"] == []
    assert d1["stage3_metrics"] is None

    # Stop after Stage 2: candidates & relations present, stage 3 skipped
    r2 = client.post("/api/lab/run", json={**base_payload, "stop_after_stage": 2})
    assert r2.status_code == 200
    d2 = r2.json()
    assert [s["status"] for s in d2["stages"]] == [
        "completed",
        "completed",
        "skipped_by_user",
    ]
    assert d2["stage3_metrics"] is None

    # Full run (Stage 3) & deterministic run_hash reproducibility
    r3a = client.post("/api/lab/run", json={**base_payload, "stop_after_stage": 3})
    r3b = client.post("/api/lab/run", json={**base_payload, "stop_after_stage": 3})
    assert r3a.status_code == 200 and r3b.status_code == 200
    d3a, d3b = r3a.json(), r3b.json()
    assert d3a["run_hash"] == d3b["run_hash"]
    assert d3a["stage3_metrics"]["node_count"] > 0
    assert len(d3a["stage3_tree"]) > 0


def test_hybrid_pipeline_step_by_step_and_custom_poi_trace() -> None:
    payload = {
        "source": "curated_sample",
        "seed": 9999,
        "pipeline_id": "turkiye-hybrid-engine",
        "stop_after_stage": 3,
        "min_support": 2,
        "custom_pois": [
            {
                "id": "custom-hamsi",
                "name": "Hasan'ın Yeri",
                "menu": "Karadeniz tava hamsi, ızgara hamsi, hamsi kuşu, hamsili pilav",
            }
        ],
    }
    resp = client.post("/api/lab/run", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert [s["status"] for s in data["stages"]] == [
        "completed",
        "completed",
        "completed",
    ]
    assert data["stage1_pois_with_signals"] > 0
    assert len(data["stage2_calibrated_cues"]) > 0
    custom_decs = [
        d for d in data["stage3_decisions"] if d["poi_id"] == "custom-hamsi"
    ]
    assert len(custom_decs) == 1
    assert custom_decs[0]["category_path"] == [
        "Yeme & İçme",
        "Restoranlar",
        "Balık Restoranları",
        "Hamsici",
    ]
    assert len(custom_decs[0]["evidence"]) >= 2


def test_hybrid_pipeline_returns_per_branch_decisions_for_multilabel_poi() -> None:
    payload = {
        "source": "curated_sample",
        "seed": 9999,
        "pipeline_id": "turkiye-hybrid-engine",
        "stop_after_stage": 3,
        "min_support": 2,
        "custom_pois": [
            {
                "id": "custom-hotel-spa",
                "name": "Crystal Kaymaklı Hotel & Spa",
            }
        ],
    }
    resp = client.post("/api/lab/run", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    hotel_decs = [
        d for d in data["stage3_decisions"] if d["poi_id"] == "custom-hotel-spa"
    ]
    assert len(hotel_decs) == 1
    dec = hotel_decs[0]

    branches = dec["branch_decisions"]
    assert len(branches) >= 2
    assert [b["category_path"] for b in branches] == dec["all_paths"]
    assert sum(1 for b in branches if b["is_primary"]) == 1

    branch_paths = [b["category_path"] for b in branches]
    assert any(p[:2] == ["Konaklama", "Oteller"] for p in branch_paths)
    assert any(p[:2] == ["Hizmetler", "Kişisel Bakım"] for p in branch_paths)
    assert all(len(b["evidence"]) >= 1 for b in branches)


def test_stage3_decisions_not_truncated_beyond_250_pois() -> None:
    bulk_custom_pois = [
        {
            "id": f"bulk-poi-{idx}",
            "name": f"Anadolu Eczanesi {idx}",
        }
        for idx in range(255)
    ]
    bulk_custom_pois.append(
        {
            "id": "tail-tavuk-ciftligi",
            "name": "Işıkay Tavuk Üretim Çiftliği",
        }
    )

    payload = {
        "source": "curated_sample",
        "seed": 9999,
        "pipeline_id": "turkiye-hybrid-engine",
        "stop_after_stage": 3,
        "min_support": 2,
        "custom_pois": bulk_custom_pois,
    }
    resp = client.post("/api/lab/run", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    total_pois = data["dataset_summary"]["total_pois"]
    assert total_pois > 250
    assert len(data["stage3_decisions"]) == total_pois

    tail_decs = [
        d for d in data["stage3_decisions"] if d["poi_id"] == "tail-tavuk-ciftligi"
    ]
    assert len(tail_decs) == 1
    assert tail_decs[0]["all_paths"]
    assert all(len(b["category_path"]) >= 1 for b in tail_decs[0]["branch_decisions"])


def test_lab_api_serializes_grouped_syntactic_constituents() -> None:
    payload = {
        "source": "curated_sample",
        "seed": 9999,
        "pipeline_id": "turkiye-hybrid-engine",
        "stop_after_stage": 3,
        "min_support": 2,
        "custom_pois": [
            {"id": "c-eml", "name": "E.M.L. Koleji"},
            {"id": "c-radisson", "name": "Radisson Blu Hotel Ankara Cankaya"},
            {"id": "c-vakif", "name": "Dr Behcet uz çocuk vakfı"},
        ],
    }
    resp = client.post("/api/lab/run", json=payload)
    assert resp.status_code == 200
    by_id = {d["poi_id"]: d for d in resp.json()["stage3_decisions"]}

    assert [(t["decomposition"], t["phrase_role"]) for t in by_id["c-eml"]["morphosyntax_tokens"]] == [
        ("E.M.L.", "PROPER_ACRONYM"),
        ("kolej + -i", "CONCEPT_HEAD"),
    ]
    assert [(t["decomposition"], t["phrase_role"]) for t in by_id["c-radisson"]["morphosyntax_tokens"]] == [
        ("Radisson Blu", "PROPER_ENTITY"),
        ("hotel", "CONCEPT_HEAD"),
        ("Ankara Cankaya", "LOCATION_QUALIFIER"),
    ]
    assert [(t["decomposition"], t["phrase_role"]) for t in by_id["c-vakif"]["morphosyntax_tokens"]] == [
        ("Dr [Ünvan] · Behcet uz", "TITLED_PERSON"),
        ("çocuk + vakıf + -ı", "COMPOUND_CONCEPT_HEAD"),
    ]
    assert [b["category_path"] for b in by_id["c-vakif"]["branch_decisions"]] == [
        ["Kamu ve Yerel Yönetim", "Kamu Hizmetleri", "Federasyon ve Dernekler"]
    ]
