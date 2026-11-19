from fastapi.testclient import TestClient

from poi_classifier.api.app import app


def test_calibration_overview_returns_expert_discovery_and_calibration_data() -> None:
    client = TestClient(app)
    response = client.get("/api/calibration/overview")
    assert response.status_code == 200

    payload = response.json()
    summary = payload["summary"]
    assert summary["expert_concept_count"] > 0
    assert summary["dynamic_discovery_count"] >= 1
    assert summary["auto_candidate_count"] > 0
    assert summary["early_stopped_count"] > 0
    assert summary["leaf_descended_count"] > 0

    dynamic_labels = {item["label"] for item in payload["dynamic_discoveries"]}
    assert "Kumpirci" in dynamic_labels


def test_calibration_run_respects_dynamic_support_and_custom_poi() -> None:
    client = TestClient(app)
    response = client.post(
        "/api/calibration/run",
        json={
            "params": {
                "min_dynamic_support": None,
                "secondary_branch_ratio": 0.72,
                "prune_empty_branches": True,
                "allow_unverified_cuisine": True,
                "ngram_min_support": 2,
                "concept_confidence_overrides": {"food.restaurants.fish": 0.90},
            },
            "custom_pois": [
                {
                    "id": "CUSTOM_1",
                    "name": "Deniz Yıldızı Lokantası",
                    "attributes": {"menu": "Mercimek çorbası, kuru fasulye"},
                }
            ],
        },
    )
    assert response.status_code == 200

    payload = response.json()
    assert payload["summary"]["dynamic_discovery_count"] == 0

    custom_decisions = [
        d for d in payload["decisions"] if d["poi_id"] == "CUSTOM_1"
    ]
    assert len(custom_decisions) >= 1
    assert custom_decisions[0]["poi_name"] == "Deniz Yıldızı Lokantası"
