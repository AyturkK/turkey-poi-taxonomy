from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from poi_classifier.api import experiment_lab, map_explorer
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


def test_lab_saved_taxonomies_crud_and_map_explorer_grouping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interim_dir = tmp_path / "interim"
    saved_root = interim_dir / "lab-saved"
    monkeypatch.setattr(experiment_lab, "DEFAULT_LAB_SAVED_DIR", saved_root)
    monkeypatch.setattr(map_explorer, "DEFAULT_INTERIM_DIR", interim_dir)

    base_request = {
        "source": "curated_sample",
        "seed": 9999,
        "pipeline_id": "3-morph-lexical-hybrid",
        "stop_after_stage": 3,
        "min_support": 2,
        "min_subsumption": 0.60,
    }

    # Partial stage (< 3) must be rejected
    bad_resp = client.post(
        "/api/lab/saved-taxonomies",
        json={
            "title": "Eksik Koşu",
            "request": {**base_request, "stop_after_stage": 2},
        },
    )
    assert bad_resp.status_code == 400

    # Run Stage 3 first, then save via HTTP endpoint
    run_resp = client.post("/api/lab/run", json=base_request)
    assert run_resp.status_code == 200
    run_hash = run_resp.json()["run_hash"]

    save_resp = client.post(
        "/api/lab/saved-taxonomies",
        json={
            "title": "Özel Morfolojik Deney",
            "run_hash": run_hash,
            "request": base_request,
        },
    )
    assert save_resp.status_code == 200
    saved = save_resp.json()
    save_id = saved["save_id"]
    taxonomy_id = saved["taxonomy_id"]
    assert taxonomy_id == f"lab-saved/{save_id}/3-morph-lexical-hybrid"
    assert saved["title"] == "Özel Morfolojik Deney"
    assert saved["node_count"] > 0

    # List saved taxonomies
    list_resp = client.get("/api/lab/saved-taxonomies")
    assert list_resp.status_code == 200
    assert [item["save_id"] for item in list_resp.json()["items"]] == [save_id]

    # Map Explorer catalog separates saved runs under lab-saved group while keeping sample fallback
    cat = map_explorer.get_map_taxonomy_catalog(
        interim_dir=interim_dir,
        sample_dir=map_explorer.DEFAULT_SAMPLE_MAP_DIR,
    )
    saved_entries = [item for item in cat.taxonomies if item.origin == "lab_saved"]
    assert len(saved_entries) == 1
    assert saved_entries[0].id == taxonomy_id
    assert saved_entries[0].run_id == "lab-saved"
    assert saved_entries[0].saved_title == "Özel Morfolojik Deney"
    assert any(item.origin == "benchmark" for item in cat.taxonomies)

    # Rename saved taxonomy
    rename_resp = client.patch(
        f"/api/lab/saved-taxonomies/{save_id}",
        json={"title": "Güncellenmiş Deney"},
    )
    assert rename_resp.status_code == 200
    assert rename_resp.json()["title"] == "Güncellenmiş Deney"

    # Delete saved taxonomy
    del_resp = client.delete(f"/api/lab/saved-taxonomies/{save_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted_save_id"] == save_id
    assert del_resp.json()["items"] == []
