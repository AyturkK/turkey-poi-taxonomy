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


def test_modified_appositive_worlds_and_cross_construction_batch_discovery() -> None:
    """Parça A + B: ADJ-modified appositive worlds & world-driven batch discovery (zero hacks)."""
    # 1. Single-phrase check on "Seyyar Midyeci Hüseyin":
    #    - BOTH [[Seyyar Midyeci] Hüseyin] AND [Seyyar [Midyeci Hüseyin]] survive with distinct schemas,
    #    - "Seyyar" is NİTELİK (NEVER falsely ÖZEL_ADI!), owner/proper name is "Hüseyin",
    #    - "Midyeci" decomposes into SATAR_SUNAR(m, midye) + UZMANLIK(m, midyeci).
    r_sey = client.post("/api/debug/semantics", json={"text": "Seyyar Midyeci Hüseyin"})
    assert r_sey.status_code == 200
    wi_sey = r_sey.json()["world_inference"]
    assert wi_sey is not None
    assert wi_sey["dominant_proper_name"] == "Hüseyin"
    w1, w2 = wi_sey["worlds"][0], wi_sey["worlds"][1]
    assert w1["proper_name_text"] == "Hüseyin"
    assert w2["proper_name_text"] == "Hüseyin"
    assert w1["semantic_schema_signature"] == "[[NİTELİK(ADJ) + MESLEK(-CI)] + ÖZEL_AD]"
    assert w2["semantic_schema_signature"] == "[NİTELİK(ADJ) + [MESLEK(-CI) + ÖZEL_AD]]"
    assert any(p["predicate"] == "NİTELİK" and '"seyyar"' in p["notation"] for p in w1["predicates"])
    assert any(p["predicate"] == "SATAR_SUNAR" and "midye" in p["notation"] for p in w1["predicates"])
    assert any(p["predicate"] == "BİRLEŞİK_KAVRAM" and "seyyar midyeci" in p["notation"] for p in w1["predicates"])

    # 2. Single-phrase check on "Özkanlar Midye Lokantası":
    #    - No bogus SAHİBİ on INDEFINITE_COMPOUND, and SATAR_SUNAR(m, midye) extracted cleanly!
    r_ozk = client.post("/api/debug/semantics", json={"text": "Özkanlar Midye Lokantası"})
    assert r_ozk.status_code == 200
    wi_ozk = r_ozk.json()["world_inference"]
    assert wi_ozk["dominant_proper_name"] == "Özkanlar"
    assert any(
        p["predicate"] == "SATAR_SUNAR" and "midye" in p["notation"]
        for p in wi_ozk["worlds"][0]["predicates"]
    )
    assert not any(p["predicate"] == "SAHİBİ" for p in wi_ozk["worlds"][1]["predicates"])

    # 3. Multi-expression World-Driven Discovery Batch:
    r_batch = client.post(
        "/api/debug/semantics/batch",
        json={
            "texts": [
                "Seyyar Midyeci Hüseyin",
                "Özkanlar Midye Lokantası",
                "Seyyar Kokoreççi Ahmet",
                "Meşhur Midyeci Ali",
                "Seyyar Pilavcı Murat",
                "Haşlamacı Hasan",
            ],
            "min_pattern_support": 2,
        },
    )
    assert r_batch.status_code == 200
    bd = r_batch.json()
    assert bd["total_semantic_worlds_scanned"] >= 10

    # Channel 1: Both competing 3-part schemas recur across all 4 ADJ+Profession+Name POIs!
    schema_by_sig = {s["schema_signature"]: s for s in bd["world_schema_patterns"]}
    assert "[[NİTELİK(ADJ) + MESLEK(-CI)] + ÖZEL_AD]" in schema_by_sig
    assert schema_by_sig["[[NİTELİK(ADJ) + MESLEK(-CI)] + ÖZEL_AD]"]["poi_support"] == 4
    assert "[NİTELİK(ADJ) + [MESLEK(-CI) + ÖZEL_AD]]" in schema_by_sig
    assert schema_by_sig["[NİTELİK(ADJ) + [MESLEK(-CI) + ÖZEL_AD]]"]["poi_support"] == 4

    # Channel 2: Semi-lexicalized recurring motif '"seyyar" + <MESLEK(-CI)>' promoted to recurring_motif,
    #            while singleton '"meşhur" + <MESLEK(-CI)>' stays in observing state!
    motif_by_key = {m["motif_key"]: m for m in bd["anchored_slot_motifs"]}
    assert motif_by_key['"seyyar" + <MESLEK(-CI)>']["status"] == "recurring_motif"
    assert motif_by_key['"seyyar" + <MESLEK(-CI)>']["poi_support"] == 3
    assert motif_by_key['"meşhur" + <MESLEK(-CI)>']["status"] == "observing"

    # Channel 3: Cross-construction concept verification — 'midye' gathers evidence from BOTH
    #            AGENTIVE(-CI) ('Seyyar Midyeci Hüseyin', 'Meşhur Midyeci Ali') AND
    #            INDEFINITE_COMPOUND ('Özkanlar Midye Lokantası')! Unseen 'pilav'/'haşlama' flagged new!
    cc_by_key = {(c["concept_term"], c["concept_kind"]): c for c in bd["cross_construction_concepts"]}
    midye_c = cc_by_key[("midye", "PRODUCT_OR_DOMAIN")]
    assert midye_c["status"] == "cross_construction_verified"
    assert midye_c["distinct_construction_count"] >= 2
    assert set(midye_c["construction_types"]) >= {"AGENTIVE(-CI)", "INDEFINITE_COMPOUND"}
    assert midye_c["poi_support"] == 3
    assert cc_by_key[("pilav", "PRODUCT_OR_DOMAIN")]["known_in_ontology"] is False
    assert cc_by_key[("haşlama", "PRODUCT_OR_DOMAIN")]["known_in_ontology"] is False
    # Bare person names must NEVER pollute predicate-grounded concept candidates!
    assert all(c["concept_term"] not in {"hüseyin", "ahmet", "murat", "hasan"} for c in bd["cross_construction_concepts"])


def test_two_tier_type_concept_vs_chain_brand_and_nested_generic_spans() -> None:
    """Two-tier evidence law: pure nested generic concepts ('açık ceza infaz kurumu', 'köfteci')
    vs toponym-localized institutions ('aydın açık ceza infaz kurumu') & high-recurrence chains ('köfteci yusuf')."""
    # 1. Single-phrase institutional container prior check: "Aydın Açık Ceza İnfaz Kurumu"
    #    must use MOD_KURUMU (education/public), NEVER lokanta, and mark Aydın as TOPONİM!
    r_ceza = client.post("/api/debug/semantics", json={"text": "Aydın Açık Ceza İnfaz Kurumu"})
    assert r_ceza.status_code == 200
    wi_c = r_ceza.json()["world_inference"]
    assert wi_c["marginalized_venues"][0]["concept_id"] != "food.restaurants.lokanta"
    assert any(p["predicate"] == "TOPONİM" for p in wi_c["worlds"][0]["predicates"])
    assert any(
        p["predicate"] == "BİRLEŞİK_KAVRAM" and "açık ceza infaz kurumu" in p["notation"]
        for p in wi_c["worlds"][0]["predicates"]
    )

    # 2. Batch two-tier gate check:
    #    - 'açık ceza infaz kurumu', 'ceza infaz kurumu', 'infaz kurumu' proposed as generic concepts
    #    - 'aydın açık ceza infaz kurumu' NEVER proposed as a generic structural concept
    #    - 'köfteci yusuf' (5 branches >= 5) -> chain_brand_candidate
    #    - 'köfteci mehmet' (2 branches < 5) -> small_multi_branch_observing
    #    - 'köfteci hüseyin' (1 branch < 5) -> singleton_named_suppressed
    #    - 'köfteci' & 'köfte' -> extracted cleanly as generic type/product concepts!
    r_batch = client.post(
        "/api/debug/semantics/batch",
        json={
            "texts": [
                "Aydın Açık Ceza İnfaz Kurumu",
                "İzmir Devlet Hastanesi",
                "Muğla Eğitim Araştırma Hastanesi",
                "Köfteci Yusuf",
                "Köfteci Yusuf",
                "Köfteci Yusuf",
                "Köfteci Yusuf",
                "Köfteci Yusuf",
                "Köfteci Mehmet",
                "Köfteci Mehmet",
                "Köfteci Hüseyin",
            ],
            "min_pattern_support": 2,
            "min_chain_support": 5,
        },
    )
    assert r_batch.status_code == 200
    bd = r_batch.json()

    prop_terms = {p["candidate_term"] for p in bd["inductive_proposals"]}
    assert "aydın açık ceza infaz kurumu" not in prop_terms
    assert "açık ceza infaz kurumu" in prop_terms
    assert "ceza infaz kurumu" in prop_terms
    assert "infaz kurumu" in prop_terms
    assert "köfteci yusuf" not in prop_terms
    assert "köfteci hüseyin" not in prop_terms

    # Generic type concepts extracted cleanly from both low-count and high-count POIs
    cc_terms = {c["concept_term"] for c in bd["cross_construction_concepts"]}
    assert {"köfte", "köfteci", "açık ceza infaz kurumu", "ceza infaz kurumu", "infaz kurumu"} <= cc_terms

    # Weighted emergence must NOT promote singleton/low-count named POIs
    we_terms = {w["concept_text"] for w in bd["weighted_concept_emergence"]}
    assert "aydın açık ceza infaz kurumu" not in we_terms
    assert "köfteci hüseyin" not in we_terms
    assert "köfteci mehmet" not in we_terms

    # Channel 4: Two-Tier Chain / Named Entity Gate
    by_chain = {c["entity_text"]: c for c in bd["chain_brand_candidates"]}
    assert by_chain["köfteci yusuf"]["status"] == "chain_brand_candidate"
    assert by_chain["köfteci yusuf"]["exact_poi_count"] == 5
    assert by_chain["köfteci mehmet"]["status"] == "small_multi_branch_observing"
    assert by_chain["köfteci mehmet"]["exact_poi_count"] == 2
    assert by_chain["köfteci hüseyin"]["status"] == "singleton_named_suppressed"
    assert by_chain["aydın açık ceza infaz kurumu"]["status"] == "localized_instance_suppressed"
    assert by_chain["aydın açık ceza infaz kurumu"]["has_toponym_anchor"] is True
    assert "açık ceza infaz kurumu" in by_chain["aydın açık ceza infaz kurumu"]["decomposed_generic_concepts"]


def test_adversarial_stress_battery_general_fixes() -> None:
    """Adversarial zero-context Turkish POI stress tests guarding all 7 general fixes across layers."""
    # 1. L1-L2 container head prior: "Servisi" = servis+-i (NOT cypress tree servi+-si!)
    r_srv = client.post("/api/debug/semantics", json={"text": "İkinci El Bilgisayar Tamir Servisi"})
    assert r_srv.status_code == 200
    d_srv = r_srv.json()
    assert any(
        la["raw_token"] == "Servisi" and la["lemma"] == "servis"
        for la in d_srv["candidates"][0]["leaf_morph_assignments"]
    )
    assert d_srv["world_inference"]["worlds"][0]["proper_name_text"] != "İkinci"

    # 2. L3A CYK LOC_MODIFICATION: "Taş Fırında Pide Salonu" parses cleanly in strict grammar!
    r_tas = client.post("/api/debug/semantics", json={"text": "Taş Fırında Pide Salonu"})
    assert r_tas.status_code == 200
    d_tas = r_tas.json()
    assert d_tas["active_grammar_used"] == "strict"
    assert len(d_tas["candidates"]) >= 1
    assert "food.restaurants.pide" in d_tas["candidates"][0]["composed_concept_ids"]

    # 3. Productive OOV Turkish -CI agentive + post-nominal person title ("Çiğköfteci Ömer Usta")
    r_cig = client.post("/api/debug/semantics", json={"text": "Çiğköfteci Ömer Usta"})
    assert r_cig.status_code == 200
    wi_cig = r_cig.json()["world_inference"]
    assert wi_cig["worlds"][0]["proper_name_text"] == "Ömer Usta"
    assert any(p["predicate"] == "SATAR_SUNAR" and "çiğköfte" in p["notation"] for p in wi_cig["worlds"][0]["predicates"])
    assert any(p["predicate"] == "UZMANLIK" and "çiğköfteci" in p["notation"] for p in wi_cig["worlds"][0]["predicates"])

    # 4. Metaphorical commercial container specialization ("Peynir Dünyası")
    r_pey = client.post("/api/debug/semantics", json={"text": "Peynir Dünyası"})
    assert r_pey.status_code == 200
    wi_pey = r_pey.json()["world_inference"]
    assert wi_pey["consensus_kind"] == "competing_worlds"
    assert wi_pey["worlds"][0]["branch_kind"] == "RELATION_SPECIALIZES"
    assert wi_pey["worlds"][1]["branch_kind"] == "RELATION_NAMED_BRAND"

    # 5. Multi-venue coordination preserves ALL coordinated venues ("Kuru Temizleme ve Terzi Dükkanı")
    r_kur = client.post("/api/debug/semantics", json={"text": "Kuru Temizleme ve Terzi Dükkanı"})
    assert r_kur.status_code == 200
    w1_kur_cids = {v["concept_id"] for v in r_kur.json()["world_inference"]["worlds"][0]["venue_distribution"]}
    assert {"services.cleaning", "services.crafts_repair"} <= w1_kur_cids

    # 6. Spatial + Coordination must NOT treat coordinated noun as proper name ("Üniversite Karşısı Fotokopi ve Kırtasiye")
    r_fot = client.post("/api/debug/semantics", json={"text": "Üniversite Karşısı Fotokopi ve Kırtasiye"})
    assert r_fot.status_code == 200
    wi_fot = r_fot.json()["world_inference"]
    assert wi_fot["worlds"][0]["has_proper_name"] is False

    # 7. PP_DIR_RANGE ("Çocuktan Yetişkine Spor Salonu") -> KAPSAM_ARALIĞI, NOT ÖZEL_ADI;
    #    Inflected 2SG possessive ("seki+-n" in "Şehit Polis Fethi Sekin Parkı") -> NEVER SATAR_SUNAR(m, seki);
    #    Inflected agentive ("Köftecisi" / "Pidecisi") -> canonical UZMANLIK(m, köfteci / pideci)!
    r_ran = client.post("/api/debug/semantics", json={"text": "Çocuktan Yetişkine Spor Salonu"})
    assert r_ran.status_code == 200
    w1_ran = r_ran.json()["world_inference"]["worlds"][0]
    assert w1_ran["has_proper_name"] is False
    assert any(p["predicate"] == "KAPSAM_ARALIĞI" for p in w1_ran["predicates"])

    r_seh = client.post("/api/debug/semantics", json={"text": "Şehit Polis Fethi Sekin Parkı"})
    assert r_seh.status_code == 200
    assert not any(
        p["predicate"] == "SATAR_SUNAR" and "seki" in p["notation"]
        for p in r_seh.json()["world_inference"]["worlds"][0]["predicates"]
    )

    r_tar = client.post("/api/debug/semantics", json={"text": "Tarihi Sultanahmet Köftecisi"})
    assert r_tar.status_code == 200
    w1_tar = r_tar.json()["world_inference"]["worlds"][0]
    assert any(p["predicate"] == "UZMANLIK" and "köfteci)" in p["notation"] for p in w1_tar["predicates"])

    r_sef = client.post("/api/debug/semantics", json={"text": "Şef Burak'ın Mutfağı"})
    assert r_sef.status_code == 200
    assert r_sef.json()["world_inference"]["marginalized_venues"][0]["concept_id"] == "food.restaurants"


def test_layer3b_deep_semantic_and_world_reasoning_audit() -> None:
    """Layer 3B hardening suite: morphology priors, post-nominal honorifics, coordination, and general owners."""
    # 1. Common-noun genitive domain ("Bebeğin Dünyası"): SATAR_SUNAR(m, bebek), NO SAHİBİ(m, "Bebeğin")
    r_beb = client.post("/api/debug/semantics", json={"text": "Bebeğin Dünyası"})
    assert r_beb.status_code == 200
    wi_beb = r_beb.json()["world_inference"]
    w0_beb = wi_beb["worlds"][0]
    assert any(p["predicate"] == "SATAR_SUNAR" and "bebek" in p["notation"] for p in w0_beb["predicates"])
    assert not any(p["predicate"] == "SAHİBİ" for p in w0_beb["predicates"])
    assert w0_beb["has_proper_name"] is False

    # 2. Irregular y-buffer + -mIş participle ("Taze Sıkılmış Portakal Suyu Büfesi"): NO şüyu!
    r_su = client.post("/api/debug/semantics", json={"text": "Taze Sıkılmış Portakal Suyu Büfesi"})
    assert r_su.status_code == 200
    d_su = r_su.json()
    top_morphs = d_su["candidates"][0]["leaf_morph_assignments"]
    assert any(la["raw_token"] == "Suyu" and "su[NOUN] + -u[POSSESSIVE_3SG]" in la["annotated_chain"] for la in top_morphs)
    assert any(la["raw_token"] == "Sıkılmış" and "PARTICIPLE_MIS" in la["annotated_chain"] for la in top_morphs)
    assert not any(
        p["predicate"] == "SATAR_SUNAR" and "şüyu" in p["notation"]
        for p in d_su["world_inference"]["worlds"][0]["predicates"]
    )

    # 3. Post-nominal honorific cohesion & single APPOSITIVE firing ("Meşhur Adıyaman Çiğ Köftecisi Kemal Usta")
    r_cig = client.post("/api/debug/semantics", json={"text": "Meşhur Adıyaman Çiğ Köftecisi Kemal Usta"})
    assert r_cig.status_code == 200
    wi_cig = r_cig.json()["world_inference"]
    assert wi_cig["dominant_proper_name"] == "Kemal Usta"
    assert any(p["predicate"] == "ÜNVAN" and '"Usta"' in p["notation"] for p in wi_cig["worlds"][0]["predicates"])
    assert any(p["predicate"] == "SAHİBİ" and '"Kemal Usta"' in p["notation"] for p in wi_cig["worlds"][0]["predicates"])

    # 4. Operational status -CI adjective ("Nöbetçi Çilingir Hüseyin'in Yeri")
    r_nob = client.post("/api/debug/semantics", json={"text": "Nöbetçi Çilingir Hüseyin'in Yeri"})
    assert r_nob.status_code == 200
    w0_nob = r_nob.json()["world_inference"]["worlds"][0]
    assert any(p["predicate"] == "NİTELİK" and '"nöbetçi"' in p["notation"] for p in w0_nob["predicates"])
    assert not any(p["predicate"] == "SATAR_SUNAR" and "nöbet" in p["notation"] for p in w0_nob["predicates"])
    assert w0_nob["proper_name_text"] in {"Çilingir Hüseyin", "Hüseyin"}

    # 5. Non-proper qualifiers ("24 Saat Açık Çilingir ve Anahtarcı", "Güneşten Gelen Enerji Sistemleri")
    r_24 = client.post("/api/debug/semantics", json={"text": "24 Saat Açık Çilingir ve Anahtarcı"})
    assert r_24.status_code == 200
    assert r_24.json()["world_inference"]["worlds"][0]["has_proper_name"] is False

    r_gun = client.post("/api/debug/semantics", json={"text": "Güneşten Gelen Enerji Sistemleri"})
    assert r_gun.status_code == 200
    assert r_gun.json()["world_inference"]["worlds"][0]["has_proper_name"] is False

    # 6. Plural evocative epithet ("Kaybolan Yıllar Kıraathanesi") must NOT emit SATAR_SUNAR(m, yıl)
    r_yil = client.post("/api/debug/semantics", json={"text": "Kaybolan Yıllar Kıraathanesi"})
    assert r_yil.status_code == 200
    assert not any(
        p["predicate"] == "SATAR_SUNAR" and "yıl" in p["notation"]
        for p in r_yil.json()["world_inference"]["worlds"][0]["predicates"]
    )

    # 7. Settlement guard on retail markets ("Doğadan Sofranıza Organik Köy Ürünleri Pazarı")
    r_koy = client.post("/api/debug/semantics", json={"text": "Doğadan Sofranıza Organik Köy Ürünleri Pazarı"})
    assert r_koy.status_code == 200
    wi_koy = r_koy.json()["world_inference"]
    assert wi_koy["marginalized_venues"][0]["concept_id"] != "public.settlements.villages"
    assert wi_koy["marginalized_venues"][0]["concept_id"] == "retail.grocery"
    assert not any(
        p["predicate"] == "SATAR_SUNAR" and "sofranıza" in p["notation"]
        for p in wi_koy["worlds"][0]["predicates"]
    )

    # 8. Shared-head coordination emits ALL conjuncts & preserves brand ("Göz ve Kulak", "Elektrik ve Klima")
    r_goz = client.post("/api/debug/semantics", json={"text": "Özel İzmir Göz ve Kulak Hastanesi"})
    assert r_goz.status_code == 200
    w0_goz_preds = [p["notation"] for p in r_goz.json()["world_inference"]["worlds"][0]["predicates"]]
    assert "ALAN(m, göz)" in w0_goz_preds and "ALAN(m, kulak)" in w0_goz_preds

    r_krd = client.post("/api/debug/semantics", json={"text": "Kardeşler Oto Elektrik ve Klima Servisi"})
    assert r_krd.status_code == 200
    wi_krd = r_krd.json()["world_inference"]
    w0_krd_preds = [p["notation"] for p in wi_krd["worlds"][0]["predicates"]]
    assert "SATAR_SUNAR(m, elektrik)" in w0_krd_preds and "SATAR_SUNAR(m, klima)" in w0_krd_preds
    assert wi_krd["dominant_proper_name"] == "Kardeşler"


def test_compositional_frame_and_rich_turkish_relations() -> None:
    """Bottom-up frame composition, Turkish semantic relations (ADINI_ALIR, HEDEF_KİTLE, KÖKEN_USUL, HİZMET_*),
    service/workshop container priors, and balanced supporting_brackets."""
    # 1. Workshop prior & service action/object decomposition: "Demir Doğrama Atölyesi"
    r_dem = client.post("/api/debug/semantics", json={"text": "Demir Doğrama Atölyesi"})
    assert r_dem.status_code == 200
    wi_dem = r_dem.json()["world_inference"]
    assert wi_dem["marginalized_venues"][0]["concept_id"] == "services.crafts_repair"
    assert wi_dem["marginalized_venues"][0]["concept_id"] != "food.restaurants.lokanta"
    w_dem_named = next(
        w for w in wi_dem["worlds"] if w["source_brackets"] == "[Demir [Doğrama Atölyesi]]"
    )
    assert w_dem_named["proper_name_text"] == "Demir"
    assert any(p["notation"] == "HİZMET_EYLEMİ(m, doğrama)" for p in w_dem_named["predicates"])
    w_dem_craft = next(
        w for w in wi_dem["worlds"] if w["source_brackets"] == "[[Demir Doğrama] Atölyesi]"
    )
    assert w_dem_craft["has_proper_name"] is False
    craft_preds = [p["notation"] for p in w_dem_craft["predicates"]]
    assert "HİZMET_EYLEMİ(m, doğrama)" in craft_preds
    assert "HİZMET_NESNESİ(m, demir)" in craft_preds

    # 2. Multi-layer person-title + institution dedication + supporting_brackets:
    #    "şehit polis ilyas karaman harp okulu"
    r_ily = client.post("/api/debug/semantics", json={"text": "şehit polis ilyas karaman harp okulu"})
    assert r_ily.status_code == 200
    wi_ily = r_ily.json()["world_inference"]
    w1_ily = wi_ily["worlds"][0]
    assert len(w1_ily["supporting_brackets"]) >= 2
    w1_ily_preds = [p["notation"] for p in w1_ily["predicates"]]
    assert 'ÜNVAN(p, "şehit polis")' in w1_ily_preds
    assert 'ADINI_ALIR(m, "ilyas karaman")' in w1_ily_preds
    assert any(
        w["source_brackets"] == "[[şehit polis] [[ilyas karaman] [harp okulu]]]"
        and w["proper_name_text"] == "ilyas karaman"
        for w in wi_ily["worlds"]
    )
    assert not any(
        p["notation"] == "ALAN(m, şehit)"
        for w in wi_ily["worlds"]
        for p in w["predicates"]
    )

    # 3. Dedication + demographic audience relation: "Dr Behçet Uz Çocuk Hastanesi"
    r_dr = client.post("/api/debug/semantics", json={"text": "Dr Behçet Uz Çocuk Hastanesi"})
    assert r_dr.status_code == 200
    w1_dr = r_dr.json()["world_inference"]["worlds"][0]
    assert w1_dr["world_posterior"] >= 0.70
    w1_dr_preds = [p["notation"] for p in w1_dr["predicates"]]
    assert 'ADINI_ALIR(m, "Behçet Uz")' in w1_dr_preds
    assert "HEDEF_KİTLE(m, çocuk)" in w1_dr_preds

    # 4. Regional culinary origin vs owner: "Meşhur Adıyaman Çiğ Köftecisi Kemal Usta"
    r_ady = client.post("/api/debug/semantics", json={"text": "Meşhur Adıyaman Çiğ Köftecisi Kemal Usta"})
    assert r_ady.status_code == 200
    w1_ady = r_ady.json()["world_inference"]["worlds"][0]
    w1_ady_preds = [p["notation"] for p in w1_ady["predicates"]]
    assert 'NİTELİK(m, "meşhur")' in w1_ady_preds
    assert 'KÖKEN_USUL(m, "Adıyaman")' in w1_ady_preds
    assert 'SAHİBİ(m, "Kemal Usta")' in w1_ady_preds

    # 5. Zemberek person-name lexicon vs archaic ADJ homograph: "Kamil Lokantası"
    r_kam = client.post("/api/debug/semantics", json={"text": "Kamil Lokantası"})
    assert r_kam.status_code == 200
    wi_kam = r_kam.json()["world_inference"]
    assert wi_kam["worlds"][0]["proper_name_text"] == "Kamil"
    assert any(p["notation"] == 'ÖZEL_ADI(m, "Kamil")' for p in wi_kam["worlds"][0]["predicates"])
    assert not any(
        p["predicate"] == "BİRLEŞİK_KAVRAM" and "kamil lokantası" in p["notation"]
        for w in wi_kam["worlds"]
        for p in w["predicates"]
    )


def test_compound_head_type_chain_acronym_affiliation_and_coverage_penalty() -> None:
    """Compound-head subtype chain, acronym -> BAĞLI_KURUM, and uncovered-token penalty."""
    r = client.post("/api/debug/semantics", json={"text": "MSÜ Hava Harp Okulu"})
    assert r.status_code == 200
    wi = r.json()["world_inference"]
    w1 = wi["worlds"][0]
    p1 = [p["notation"] for p in w1["predicates"]]
    assert w1["source_brackets"] == "[MSÜ [Hava [Harp Okulu]]]"
    assert w1["proper_name_text"] == "MSÜ"
    assert 'BAĞLI_KURUM(m, "MSÜ")' in p1
    assert not any(p.startswith("ADINI_ALIR") for p in p1)
    assert 'ALT_TÜR(m, "hava harp okulu")' in p1
    assert 'ÜST_TÜR(m, "harp okulu")' in p1
    assert "ALAN(m, hava)" in p1
    assert "Hava Harp Okulu" in w1["gloss_tr"]
    # World that drops "Hava" is penalised and must rank below the full-coverage world.
    w2 = next(w for w in wi["worlds"] if w["source_brackets"] == "[[MSÜ Hava] [Harp Okulu]]")
    assert w2["world_posterior"] < w1["world_posterior"]
    assert any(f["factor_code"] == "UNCOVERED_CONTENT_TOKEN_PENALTY" for f in w2["factors"])

    # Person-name dedication still yields ADINI_ALIR (not BAĞLI_KURUM).
    r_dr = client.post("/api/debug/semantics", json={"text": "Dr Behçet Uz Çocuk Hastanesi"})
    p_dr = [p["notation"] for p in r_dr.json()["world_inference"]["worlds"][0]["predicates"]]
    assert 'ADINI_ALIR(m, "Behçet Uz")' in p_dr


def test_step04_world_marginalization_noisy_or_nmlnp_and_debug_endpoint() -> None:
    """Academic Step-04 integration: Semantic World marginalization + Cue-Grouped Noisy-OR
    + Auxiliary Governance Gating + Silla & Freitas (2011) NMLNP + Empirical Bayes calibration."""
    from poi_classifier.models import AttributeObservation

    pipe = LayeredCompositionalPipeline(use_external_observations=True)

    # 1. NMLNP on sparse container name ("Hasan'ın Yeri"): stops safely at Restoranlar
    d_sparse = pipe.classify_poi(POI(id="s1", name="Hasan'ın Yeri"))
    assert len(d_sparse) == 1
    assert d_sparse[0].category_path == ("Yeme & İçme", "Restoranlar")
    assert d_sparse[0].stopping_reason == "stopped_at_supported_ancestor"

    # 2. Multi-source Noisy-OR with hamsi-dominant menu: descends to Hamsici leaf
    d_hamsi = pipe.classify_poi(
        POI(
            id="s2",
            name="Hasan'ın Yeri",
            attribute_observations=(
                AttributeObservation(
                    key="menu",
                    raw_value=(
                        "Karadeniz tava hamsi, ızgara hamsi, hamsi kuşu, "
                        "hamsili pilav, mısır ekmeği"
                    ),
                    source="menu_scrape",
                ),
            ),
        )
    )
    assert len(d_hamsi) == 1
    assert d_hamsi[0].category_path == (
        "Yeme & İçme",
        "Restoranlar",
        "Balık Restoranları",
        "Hamsici",
    )
    assert d_hamsi[0].confidence > d_sparse[0].confidence

    # 3. Single-token cue deduplication: mixed kebab menu with 1 hamsi dish must NOT trigger Hamsici
    d_mixed = pipe.classify_poi(
        POI(
            id="s3",
            name="Hasan'ın Yeri",
            attribute_observations=(
                AttributeObservation(
                    key="menu",
                    raw_value="Adana kebap, urfa kebap, kuzu şiş, pirzola, hamsi tava",
                    source="menu_scrape",
                ),
            ),
        )
    )
    assert len(d_mixed) == 1
    assert "Hamsici" not in d_mixed[0].category_path
    assert d_mixed[0].category_id == "food.restaurants.kebab"

    # 4. Polymorphic commercial world marginalization: "Oyuncak Marketi" -> Mağazalar,
    #    whereas "Yıldız Market" -> Süpermarketler!
    d_toy = pipe.classify_poi(POI(id="s4", name="Oyuncak Marketi"))
    assert d_toy[0].category_id == "retail.stores"
    d_sup = pipe.classify_poi(POI(id="s5", name="Yıldız Market"))
    assert d_sup[0].category_id == "retail.grocery.supermarkets"

    # 5. Workshop container prior MOD_ATOLYESI: "Demir Doğrama Atölyesi" -> services.crafts_repair
    d_dem = pipe.classify_poi(POI(id="s6", name="Demir Doğrama Atölyesi"))
    assert d_dem[0].category_id == "services.crafts_repair"

    # 6. Multi-clause coordination ("Bahoz Cafe & Oyun Salonu"): retains Cafe from clause #1
    d_multi = pipe.classify_poi(POI(id="s7", name="Bahoz Cafe & Oyun Salonu"))
    assert any(dec.category_id == "food.cafe" for dec in d_multi)

    # 7. Safe selective abstention on pure location reference ("Adalet Sarayı Karşısı")
    an_loc, _ = pipe.analyze_and_classify_poi(POI(id="s8", name="Adalet Sarayı Karşısı"))
    assert an_loc.decisions == ()
    assert an_loc.descent_trace is not None
    assert an_loc.descent_trace.abstained is True
    assert an_loc.descent_trace.abstain_reason_code == "location_only_reference"

    # 8. Empirical Bayes world-schema & construction calibration during induce_from_pois
    pois_batch = [
        POI(id="b1", name="Hasan'ın Yeri"),
        POI(id="b2", name="Hacı Hüseyin'in Yeri"),
        POI(id="b3", name="Oyuncak Marketi"),
        POI(id="b4", name="Demir Doğrama Atölyesi"),
    ]
    pipe.induce_from_pois(pois_batch)
    assert len(pipe.last_calibrated_schemas) >= 2
    by_cue = {r.cue_id: r for r in pipe.last_calibrated_schemas}
    assert "world:constr:GEN_YERI" in by_cue
    assert by_cue["world:constr:GEN_YERI"].support == 2

    # 9. Stage-04 Debug API (/api/debug/evidence): auxiliary gating, channel ablation & Noisy-OR trace
    r_ev = client.post(
        "/api/debug/evidence",
        json={
            "text": "Sahil Balık Restoranı",
            "operator": "Kadıköy Belediyesi",
            "enable_name": True,
            "enable_operator": True,
        },
    )
    assert r_ev.status_code == 200
    ev_json = r_ev.json()
    assert ev_json["abstained"] is False
    assert ev_json["gated_auxiliary_count"] >= 1
    assert all(d["category_id"].startswith("food") for d in ev_json["decisions"])
    assert len(ev_json["node_fusions"]) >= 3
    assert len(ev_json["descent_steps"]) >= 2
    assert ev_json["legacy_comparison"] is not None

    # Taxonomic monotonicity axiom check across all traced parent-child edges
    prob_by_cid = {nf["concept_id"]: nf["combined_subtree_prob"] for nf in ev_json["node_fusions"]}
    for cid, c_prob in prob_by_cid.items():
        if "." in cid:
            parent_cid = cid.rsplit(".", 1)[0]
            if parent_cid in prob_by_cid:
                assert prob_by_cid[parent_cid] >= c_prob


def test_implicit_head_proper_names_and_xor_vs_and_world_semantics() -> None:
    """Single-expression implicit-head proper name vs unseen-type branching ('Donalds', 'Mc Donalds'),
    unseen -CI + concrete coordination ('Ahmet Çiçekçi ve Restoran'), and Step-04 XOR vs AND rules."""
    # 1. Single-token OOV ("Donalds"): W#1 standalone proper name, W#2 unseen type candidate
    r_don = client.post("/api/debug/semantics", json={"text": "Donalds"})
    assert r_don.status_code == 200
    wi_don = r_don.json()["world_inference"]
    assert wi_don["consensus_kind"] == "competing_worlds"
    assert wi_don["worlds"][0]["branch_kind"] == "ROLE_IMPLICIT_HEAD_NAME"
    assert wi_don["worlds"][0]["proper_name_text"] == "Donalds"
    assert any(p["notation"] == "¬TÜR_BELİRTİLMİŞ(m)" for p in wi_don["worlds"][0]["predicates"])
    assert wi_don["worlds"][1]["has_proper_name"] is False
    assert any(p["predicate"] == "ADAY_TÜR" for p in wi_don["worlds"][1]["predicates"])

    # Step 04 name-only abstains cleanly with implicit_head_proper_name
    r_don_ev = client.post("/api/debug/evidence", json={"text": "Donalds"})
    assert r_don_ev.status_code == 200
    ev_don = r_don_ev.json()
    assert ev_don["abstained"] is True
    assert ev_don["abstain_reason_code"] == "implicit_head_proper_name"
    assert ev_don["implicit_head_mass"] >= 0.70

    # 2. Multi-token OOV ("Mc Donalds"): 3 worlds (full brand, split proper+type, compound type)
    r_mc = client.post("/api/debug/semantics", json={"text": "Mc Donalds"})
    assert r_mc.status_code == 200
    wi_mc = r_mc.json()["world_inference"]
    assert len(wi_mc["worlds"]) == 3
    assert wi_mc["worlds"][0]["branch_kind"] == "ROLE_IMPLICIT_HEAD_NAME"
    assert wi_mc["worlds"][0]["proper_name_text"] == "Mc Donalds"
    assert wi_mc["worlds"][1]["proper_name_text"] == "Mc"
    assert wi_mc["worlds"][2]["has_proper_name"] is False

    # With external fast-food menu evidence, Step 04 classifies "Mc Donalds" into Fast Food!
    r_mc_menu = client.post(
        "/api/debug/evidence",
        json={
            "text": "Mc Donalds",
            "menu": "cheeseburger, hamburger, tavuk burger, patates kızartması",
        },
    )
    assert r_mc_menu.status_code == 200
    ev_mc = r_mc_menu.json()
    assert ev_mc["abstained"] is False
    assert ev_mc["decisions"][0]["category_id"] == "food.restaurants.fast_food"

    # 3. Conjunctive (AND) coordination with unseen -CI venue ("Ahmet Çiçekçi ve Restoran")
    r_cic = client.post("/api/debug/semantics", json={"text": "Ahmet Çiçekçi ve Restoran"})
    assert r_cic.status_code == 200
    w0_cic = r_cic.json()["world_inference"]["worlds"][0]
    p0_cic = [p["notation"] for p in w0_cic["predicates"]]
    assert w0_cic["proper_name_text"] == "Ahmet"
    assert "TÜR(m, Restoranlar)" in p0_cic
    assert "ADAY_TÜR(m, Çiçekçi İşletmesi)" in p0_cic

    # 4. Conjunctive (AND) multi-root venue ("Ahmet Manav ve Restoran") assigns BOTH roots!
    r_man = client.post("/api/debug/evidence", json={"text": "Ahmet Manav ve Restoran"})
    assert r_man.status_code == 200
    ev_man = r_man.json()
    man_cids = {d["category_id"] for d in ev_man["decisions"]}
    assert {"food.restaurants", "retail.grocery"} <= man_cids
    assert any(rc["is_conjunctive_peer"] for rc in ev_man["root_checks"])

    # 5. Mutually exclusive (XOR) disjoint roots must NEVER be double-assigned!
    #    Name = "Kardeşler Oto Yıkama" (services) + conflicting menu = "adana kebap, urfa kebap, kuzu şiş" (food)
    r_xor = client.post(
        "/api/debug/evidence",
        json={
            "text": "Kardeşler Oto Yıkama",
            "menu": "adana kebap, urfa kebap, kuzu şiş, pirzola",
        },
    )
    assert r_xor.status_code == 200
    ev_xor = r_xor.json()
    # Non-conjunctive competing roots must never yield 2 simultaneous disjoint root assignments
    xor_roots = {d["category_id"].split(".")[0] for d in ev_xor["decisions"]}
    assert len(xor_roots) <= 1


def test_strict_constituent_opacity_and_kemal_spor_tesisleri_worlds() -> None:
    """Strict constituent opacity on [A [B C]] vs [[A B] C] ('Kemal Spor Tesisleri'):
    all 4 human-aligned readings emerge without piercing brackets during Stage 3B.1."""
    for text_variant in ("Kemal Spor Tesisleri", "kemal spor tesisleri"):
        r = client.post("/api/debug/semantics", json={"text": text_variant})
        assert r.status_code == 200
        d = r.json()

        # 1. CYK / L3B strict constituent opacity: [[Kemal Spor] Tesisleri] keeps Tesisleri as CONTAINER_HEAD!
        left_cand = next(c for c in d["candidates"] if c["brackets"].startswith("[["))
        assert left_cand["semantic_tree"]["head_behavior"] == "CONTAINER_HEAD"
        assert left_cand["semantic_tree"]["concept_ids"] == []

        worlds = d["world_inference"]["worlds"]

        # Branch 1: Proper name "Kemal" + specialized "Spor Tesisleri" (and NO bogus SATAR_SUNAR(m, kemal)!)
        w_kemal = next(
            w
            for w in worlds
            if w["has_proper_name"]
            and w["proper_name_text"].lower() == "kemal"
        )
        p_kemal = [p["notation"] for p in w_kemal["predicates"]]
        assert "TÜR(m, Spor Tesisleri)" in p_kemal
        assert "SATAR_SUNAR(m, kemal)" not in p_kemal

        # Branch 2: Proper name "Kemal Spor" + underspecified "tesis" (MOD_TESISLERI: hotels/events/sports alive)
        w_ks_base = next(
            w
            for w in worlds
            if w["has_proper_name"]
            and w["proper_name_text"].lower() == "kemal spor"
            and any(p["predicate"] == "BELİRSİZ_TAŞIYICI" for p in w["predicates"])
        )
        assert w_ks_base["construction_prior_id"] == "MOD_TESISLERI"
        ks_venue_ids = {v["concept_id"] for v in w_ks_base["venue_distribution"]}
        assert {"sports_outdoors.facilities", "lodging.hotels", "services.events"} <= ks_venue_ids

        # Branch 3: Proper name "Kemal Spor" + Stage-3B.2 cue-inferred "Spor Tesisleri"
        w_ks_inf = next(
            w
            for w in worlds
            if w["has_proper_name"]
            and w["proper_name_text"].lower() == "kemal spor"
            and any(p["predicate"] == "ÖZEL_AD_TÜR_ÇIKARIMI" for p in w["predicates"])
        )
        assert any(p["notation"] == "TÜR(m, Spor Tesisleri)" for p in w_ks_inf["predicates"])

        # Branch 4: Unnamed generic concept ("kemal spor" tesisleri)
        assert any(
            not w["has_proper_name"]
            and w["source_brackets"].startswith("[[")
            and any("kemal spor" in p["notation"] for p in w["predicates"])
            for w in worlds
        )
