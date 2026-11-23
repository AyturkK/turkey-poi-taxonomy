"""Tests for the general 4-stage Probabilistic Logical Reasoning & Semantic Worlds engine."""

from __future__ import annotations

from fastapi.testclient import TestClient

from poi_classifier.api.app import app
from poi_classifier.hierarchy.layered_compositional_pipeline import (
    LayeredCompositionalPipeline,
)
from poi_classifier.models import POI

client = TestClient(app)


def test_relation_branching_specializes_vs_named_brand_with_morphosyntactic_shift() -> None:
    """Universal MODIFIER_RELATION branching on polymorphic commercial heads (zero per-word hacks)."""
    r_poss = client.post("/api/debug/semantics", json={"text": "Oyuncak Marketi"})
    assert r_poss.status_code == 200
    wi_poss = r_poss.json()["world_inference"]
    assert wi_poss is not None
    assert wi_poss["consensus_kind"] == "competing_worlds"
    assert wi_poss["surviving_worlds_count"] == 2

    w1, w2 = wi_poss["worlds"][0], wi_poss["worlds"][1]
    assert w1["branch_kind"] == "RELATION_SPECIALIZES"
    assert w1["has_proper_name"] is False
    assert any(p["predicate"] == "SATAR_SUNAR" for p in w1["predicates"])
    assert any(p["predicate"] == "ÖZEL_ADI_VAR" and p["negated"] for p in w1["predicates"])

    assert w2["branch_kind"] == "RELATION_NAMED_BRAND"
    assert w2["has_proper_name"] is True
    assert w2["proper_name_text"] == "Oyuncak"
    assert w2["venue_distribution"][0]["concept_id"] == "retail.grocery.supermarkets"

    # Bare form "Oyuncak Market" (no -i possessive) shifts mass toward NAMED_BRAND while preserving BOTH!
    r_bare = client.post("/api/debug/semantics", json={"text": "Oyuncak Market"})
    assert r_bare.status_code == 200
    wi_bare = r_bare.json()["world_inference"]
    assert wi_bare["named_venue_probability"] > wi_poss["named_venue_probability"]
    assert 0.25 < wi_bare["named_venue_probability"] < 0.70

    # Evaluative / generic brand modifier "Yıldız Market" favors NAMED_BRAND default supermarket
    r_brand = client.post("/api/debug/semantics", json={"text": "Yıldız Market"})
    assert r_brand.status_code == 200
    wi_brand = r_brand.json()["world_inference"]
    assert wi_brand["worlds"][0]["branch_kind"] == "RELATION_NAMED_BRAND"
    assert wi_brand["named_venue_probability"] >= 0.75

    # Outer proper brand + inner specialty modifier ("Marmara Oyuncak Marketi")
    r_outer = client.post("/api/debug/semantics", json={"text": "Marmara Oyuncak Marketi"})
    assert r_outer.status_code == 200
    wi_outer = r_outer.json()["world_inference"]
    top_outer = wi_outer["worlds"][0]
    assert top_outer["branch_kind"] == "RELATION_SPECIALIZES"
    assert top_outer["proper_name_text"] == "Marmara"
    assert top_outer["venue_distribution"][0]["concept_id"] == "retail.stores.specialty:oyuncak"


def test_role_branching_trait_attenuation_and_non_hostile_consensus() -> None:
    """Universal TOKEN_ROLE branching + α(TITLE) > α(PROPER_NAME) trait propagation + marginalization."""
    # 1. Traditional honorific class: "Hacı Hüseyin'in Yeri"
    r_haci = client.post("/api/debug/semantics", json={"text": "Hacı Hüseyin'in Yeri"})
    assert r_haci.status_code == 200
    wi = r_haci.json()["world_inference"]
    assert wi is not None
    assert wi["consensus_kind"] == "reinforcing_consensus"
    assert wi["named_venue_probability"] == 1.0
    assert wi["dominant_proper_name"] == "Hacı Hüseyin"
    assert wi["marginalized_venues"][0]["concept_id"] == "food.restaurants.lokanta"

    # World-level logical contradiction eliminates orphaned Title world while preserving Proper Name world!
    assert any(
        ew["rule_code"] == "ORPHAN_TITLE_IN_WORLD" for ew in wi["eliminated_worlds"]
    )

    w_title = next(w for w in wi["worlds"] if w["branch_kind"] == "ROLE_HONORIFIC_TITLE")
    w_proper = next(
        w
        for w in wi["worlds"]
        if w["branch_kind"] == "ROLE_PROPER_NAME"
        and w["source_brackets"] == "[[Hacı Hüseyin'in] Yeri]"
    )
    assert w_title["world_rank"] == 1
    assert w_proper["world_rank"] == 2
    assert w_title["world_posterior"] > w_proper["world_posterior"]

    # Check exact α(TITLE) > α(PROPER_NAME) trait attenuation law!
    t_title = next(tr for tr in w_title["propagated_traits"] if tr["axis"] == "cultural_register")
    t_proper = next(tr for tr in w_proper["propagated_traits"] if tr["axis"] == "cultural_register")
    assert t_title["transmission_alpha"] > t_proper["transmission_alpha"]
    assert t_title["value"] > t_proper["value"] > 0.0

    # Soft probabilistic suppression (never hard-zeroed!): bar drops sharply under TITLE,
    # drops more gently under PROPER_NAME, and remains strictly > 0 in both worlds!
    bar_title = next(v for v in w_title["venue_distribution"] if v["concept_id"] == "food.nightlife")
    bar_proper = next(v for v in w_proper["venue_distribution"] if v["concept_id"] == "food.nightlife")
    assert 0.0 < bar_title["probability"] < bar_proper["probability"] < bar_title["prior_prob"]

    # Compatible traditional niche rises gently without overtaking dominant lokanta
    rel_title = next(v for v in w_title["venue_distribution"] if v["concept_id"] == "culture.religious")
    rel_proper = next(v for v in w_proper["venue_distribution"] if v["concept_id"] == "culture.religious")
    assert rel_title["probability"] > rel_proper["probability"] > rel_title["prior_prob"]
    assert w_title["venue_distribution"][0]["concept_id"] == "food.restaurants.lokanta"
    assert w_proper["venue_distribution"][0]["concept_id"] == "food.restaurants.lokanta"

    # 2. Generality check on an unrelated honorific class: "Usta Mehmet'in Yeri" (zero custom code!)
    r_usta = client.post("/api/debug/semantics", json={"text": "Usta Mehmet'in Yeri"})
    assert r_usta.status_code == 200
    wi_u = r_usta.json()["world_inference"]
    assert wi_u["consensus_kind"] == "reinforcing_consensus"
    assert wi_u["marginalized_venues"][0]["concept_id"] == "food.restaurants.lokanta"
    assert any(
        ew["rule_code"] == "ORPHAN_TITLE_IN_WORLD" for ew in wi_u["eliminated_worlds"]
    )
    u_title = next(w for w in wi_u["worlds"] if w["branch_kind"] == "ROLE_HONORIFIC_TITLE")
    u_proper = next(w for w in wi_u["worlds"] if w["branch_kind"] == "ROLE_PROPER_NAME")
    craft_t = next(v for v in u_title["venue_distribution"] if v["concept_id"] == "services.crafts_repair")
    craft_p = next(v for v in u_proper["venue_distribution"] if v["concept_id"] == "services.crafts_repair")
    assert craft_t["compatibility_delta"] > craft_p["compatibility_delta"] > 0.0


def test_grounded_worlds_location_abstention_and_pipeline_attachment() -> None:
    """Equivalent trees merge cleanly, location-only abstains, and LayeredPipeline exposes world_inference."""
    r_dr = client.post("/api/debug/semantics", json={"text": "Dr Behçet Uz Çocuk Hastanesi"})
    assert r_dr.status_code == 200
    wi_dr = r_dr.json()["world_inference"]
    assert wi_dr["marginalized_venues"][0]["concept_id"] == "health.hospitals"
    assert wi_dr["marginalized_venues"][0]["probability"] == 1.0
    assert wi_dr["worlds"][0]["world_posterior"] >= 0.70

    r_loc = client.post("/api/debug/semantics", json={"text": "Adalet Sarayı Karşısı"})
    assert r_loc.status_code == 200
    wi_loc = r_loc.json()["world_inference"]
    assert wi_loc["consensus_kind"] == "location_only"
    assert wi_loc["marginalized_venues"] == []

    # 1st/2nd-person possessive non-venue head ("Haşlamacı Hasan" -> hasa+-n / haşa+-n)
    # must stay honest: W#1 is Haşlamacı İşletmesi ('Hasan'), W#2/W#3 never falsely claim proper_name='Haşlamacı'
    r_has = client.post("/api/debug/semantics", json={"text": "Haşlamacı Hasan"})
    assert r_has.status_code == 200
    wi_has = r_has.json()["world_inference"]
    assert wi_has["worlds"][0]["proper_name_text"] == "Hasan"
    for alt_w in wi_has["worlds"][1:]:
        assert alt_w["has_proper_name"] is False
        assert any(p["predicate"] == "İYELİKLİ_AD" for p in alt_w["predicates"])

    pipe = LayeredCompositionalPipeline()
    analysis, _ = pipe.analyze_and_classify_poi(POI(id="p1", name="Hacı Hüseyin'in Yeri"))
    assert analysis.world_inference is not None
    assert analysis.world_inference.consensus_kind == "reinforcing_consensus"
    assert analysis.world_inference.marginalized_venues[0].concept_id == "food.restaurants.lokanta"
