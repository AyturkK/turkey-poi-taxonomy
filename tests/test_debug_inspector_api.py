"""Tests for Developer Debug Inspector API (/api/debug/*)."""

from __future__ import annotations

import math

from fastapi.testclient import TestClient

from poi_classifier.api.app import app
from poi_classifier.api.phrase_analyzer import _get_inducer
from poi_classifier.domain.turkish_morphosyntax import (
    DEFAULT_SURFACE_SUFFIX_INVENTORY,
    _is_phonologically_compatible,
    _is_plausible_typo_match,
    classify_typo_match_kind,
    diagnose_suffix_phonology,
)

client = TestClient(app)


def test_phonology_and_typo_diagnostics_match_production_predicates() -> None:
    """Debug diagnostic helpers must have 100% pass/fail parity with hot-path helpers."""

    test_stems = ["hastane", "klinik", "kliniğ", "mamul", "park", "şehir", "şehr", "ev", "ora"]
    for stem in test_stems:
        for sfx in DEFAULT_SURFACE_SUFFIX_INVENTORY[:25]:
            for prev_poss in (False, True):
                for bound_kind in ("free", "prevocalic", "pre_loc_abl"):
                    prod = _is_phonologically_compatible(
                        stem,
                        sfx,
                        prev_was_possessive_surface=prev_poss,
                        prev_bound_kind=bound_kind,  # type: ignore[arg-type]
                        allow_standard_harmony=True,
                        allow_inverse_harmony=(stem == "mamul"),
                    )
                    dbg = diagnose_suffix_phonology(
                        stem,
                        sfx,
                        prev_was_possessive_surface=prev_poss,
                        prev_bound_kind=bound_kind,  # type: ignore[arg-type]
                        allow_standard_harmony=True,
                        allow_inverse_harmony=(stem == "mamul"),
                    )
                    assert dbg.passed == prod, (stem, sfx.surface, prev_poss, bound_kind)
                    if prod:
                        assert dbg.rule_code == "ok"
                    else:
                        assert dbg.rule_code != "ok"

    typo_pairs = [
        ("bsnka", "banka", 5, "keyboard_neighbor"),
        ("bnaka", "banka", 5, "adjacent_transposition"),
        ("kanlıca", "kaplıca", 7, None),
        ("hastne", "hastane", 7, "insertion_or_deletion"),
    ]
    for a, b, root_len, expected_kind in typo_pairs:
        prod_ok = _is_plausible_typo_match(a, b, root_len=root_len)
        kind = classify_typo_match_kind(a, b, root_len=root_len)
        assert (kind is not None) == prod_ok
        assert kind == expected_kind


def test_debug_morphology_multiword_phrase_and_exact_math_parity() -> None:
    phrase = "Yatağan devlet hastanesi karşısında medikal market"
    resp = client.post(
        "/api/debug/morphology",
        json={
            "text": phrase,
            "economy_lambda": 0.35,
            "enable_typo_recovery": True,
            "include_rejected_dfs": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["raw_text"] == phrase
    assert len(data["tokens"]) == 6
    assert len(data["clause_spans"]) == 1
    assert data["lexicon_stats"]["total_unique_surfaces"] > 500
    assert data["timings_ms"]["total_ms"] >= 0.0

    # Verify character spans reconstruct raw tokens exactly
    for tok in data["tokens"]:
        assert phrase[tok["char_start"] : tok["char_end"]] == tok["raw_token"]

    # Inspect "hastanesi": should resolve hastane + -si with exact math parity
    hastanesi = data["tokens"][2]
    assert hastanesi["normalized"] == "hastanesi"
    assert hastanesi["status"] == "resolved_direct"
    assert hastanesi["top_lemma"] == "hastane"
    assert hastanesi["layer1"]["accepted_segmentations"]
    assert hastanesi["layer2"]["raw_score_normalizer_sum"] > 0.0

    # Check exact multiplicative score math on top hypothesis
    top_h = hastanesi["layer2"]["hypotheses"][0]
    expected_raw = (
        top_h["morphotactic_prob"]
        * top_h["economy_prior"]
        * top_h["sense_prior"]
        * top_h["func_prior_product"]
        * top_h["head_role_prior"]
    )
    assert math.isclose(top_h["raw_score"], expected_raw, rel_tol=1e-3, abs_tol=1e-5)
    norm_prob = round(
        top_h["raw_score"] / hastanesi["layer2"]["raw_score_normalizer_sum"], 4
    )
    assert math.isclose(top_h["combined_word_prob"], norm_prob, abs_tol=2e-4)

    # Cross-verify parity with production TypoAndLoanwordWrapper
    inducer = _get_inducer()
    assert inducer.morphosyntax is not None
    wrapper = inducer.morphosyntax.wrapper
    for tok in data["tokens"]:
        prod_hyps = wrapper.process_word_with_fallback(tok["raw_token"])
        if prod_hyps:
            assert tok["top_lemma"] == prod_hyps[0].root_entry.lemma
            assert math.isclose(
                tok["top_prob"], prod_hyps[0].combined_word_prob, abs_tol=1e-3
            )


def test_debug_morphology_phonology_rejections_and_bound_lenition() -> None:
    # "kliniği": k->ğ lenition bound allomorph + vowel-initial -i
    resp = client.post(
        "/api/debug/morphology",
        json={"text": "kliniği", "include_rejected_dfs": True},
    )
    assert resp.status_code == 200
    tok = resp.json()["tokens"][0]
    assert tok["top_lemma"] == "klinik"
    assert any(
        h["lemma"] == "klinik" and h["used_bound_allomorph"] and h["bound_kind"] == "prevocalic"
        for h in tok["layer0_hits"]
    )

    # "unlu mamulleri": inverse harmony on "mamul" + plural/possessive
    resp_inv = client.post(
        "/api/debug/morphology",
        json={"text": "unlu mamulleri", "include_rejected_dfs": True},
    )
    assert resp_inv.status_code == 200
    mamulleri = resp_inv.json()["tokens"][1]
    assert mamulleri["top_lemma"] == "mamul"
    assert any(
        h["lemma"] == "mamul" and h["inverse_harmony"] is True
        for h in mamulleri["layer0_hits"]
    )

    # "hastanesi" or "yapmamalı": verify DFS records real phonological rejections
    resp_yap = client.post(
        "/api/debug/morphology",
        json={"text": "yapmamalı", "include_rejected_dfs": True},
    )
    assert resp_yap.status_code == 200
    yap = resp_yap.json()["tokens"][0]
    assert yap["top_lemma"] == "yap"
    assert yap["layer2"]["total_hypotheses_generated"] >= 2
    assert len(yap["layer2"]["hypotheses"][0]["transitions"]) >= 2


def test_debug_morphology_layer4_typo_and_clause_split() -> None:
    resp = client.post(
        "/api/debug/morphology",
        json={
            "text": "Bsnkası & restorant",
            "enable_typo_recovery": True,
            "typo_penalty": 0.80,
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["hard_separators_found"] == ["&"]
    assert len(data["clause_spans"]) == 2
    assert len(data["tokens"]) == 2

    bsnkasi = data["tokens"][0]
    assert bsnkasi["status"] == "resolved_typo"
    assert bsnkasi["layer4"]["triggered"] is True
    assert bsnkasi["layer4"]["decision_code"] == "recovered"
    assert any(c["match_kind"] == "keyboard_neighbor" for c in bsnkasi["layer4"]["candidates"])
    assert bsnkasi["top_lemma"] == "banka"

    restorant = data["tokens"][1]
    assert restorant["status"] == "resolved_typo"
    assert restorant["layer4"]["loanword_hit"] == "restoran"
    assert any(c["match_kind"] == "loanword_map" for c in restorant["layer4"]["candidates"])
    assert restorant["top_lemma"] == "restoran"


def test_debug_morphology_full_turkish_possessive_paradigm() -> None:
    # 1. "kırmızının" must include both kırmızı + -nın (GENITIVE) and kırmızı + -n + -ın (POSSESSIVE_2SG + GENITIVE)
    resp = client.post(
        "/api/debug/morphology",
        json={"text": "kırmızının", "include_rejected_dfs": True},
    )
    assert resp.status_code == 200
    tok = resp.json()["tokens"][0]
    l1_chains = {s["chain"] for s in tok["layer1"]["accepted_segmentations"]}
    assert "kırmızı + -nın" in l1_chains
    assert "kırmızı + -n + -ın" in l1_chains
    assert "kırmız + -ın + -ın" in l1_chains

    l2_annotated = {
        h["annotated_chain"]: h for h in tok["layer2"]["hypotheses"]
    }
    assert "kırmızı[NOUN] + -nın[GENITIVE]" in l2_annotated
    assert "kırmızı[NOUN] + -n[POSSESSIVE_2SG] + -ın[GENITIVE]" in l2_annotated
    assert (
        l2_annotated["kırmızı[NOUN] + -n[POSSESSIVE_2SG] + -ın[GENITIVE]"][
            "morphotactic_prob"
        ]
        >= 0.90
    )
    # Consonant-final root "kır" trying "-mız" must be rejected by requires_vowel_final_stem
    assert "requires_vowel_final_stem" in tok["layer1"]["rejection_counts_by_rule"]

    # 2. 1SG, 1PL, 2PL possessives + lenition + accusative disambiguation
    resp2 = client.post(
        "/api/debug/morphology",
        json={"text": "kırmızımın kırmızımızın kliniğimizde arabamı"},
    )
    assert resp2.status_code == 200
    toks = resp2.json()["tokens"]
    assert any(
        h["annotated_chain"] == "kırmızı[NOUN] + -m[POSSESSIVE_1SG] + -ın[GENITIVE]"
        and h["morphotactic_prob"] >= 0.90
        for h in toks[0]["layer2"]["hypotheses"]
    )
    assert any(
        h["annotated_chain"] == "kırmızı[NOUN] + -mız[POSSESSIVE_1PL] + -ın[GENITIVE]"
        and h["morphotactic_prob"] >= 0.90
        for h in toks[1]["layer2"]["hypotheses"]
    )
    assert (
        toks[2]["layer2"]["hypotheses"][0]["annotated_chain"]
        == "klinik[NOUN] + -imiz[POSSESSIVE_1PL] + -de[LOCATIVE]"
    )
    assert (
        toks[3]["layer2"]["hypotheses"][0]["annotated_chain"]
        == "araba[NOUN] + -m[POSSESSIVE_1SG] + -ı[ACCUSATIVE]"
    )


def test_debug_morphology_spatial_nouns_stay_compositional_in_layer0_to_2() -> None:
    """Layer 0 must NEVER contain pre-inflected spatial roots like 'karşısında'."""

    resp = client.post(
        "/api/debug/morphology",
        json={"text": "karşısında karşısındaki arkasında bitişiğinde"},
    )
    assert resp.status_code == 200
    toks = resp.json()["tokens"]

    # 1. "karşısında": NOT a root in Layer 0; decomposed as karşı + -sı + -nda
    karsisinda = toks[0]
    assert all(
        h["lemma"] not in {"karşısında", "karşısı"} for h in karsisinda["layer0_hits"]
    )
    assert (
        karsisinda["layer2"]["hypotheses"][0]["annotated_chain"]
        == "karşı[NOUN] + -sı[POSSESSIVE_3SG] + -nda[LOCATIVE]"
    )

    # 2. "karşısındaki": karşı + -sı + -nda + -ki
    karsisindaki = toks[1]
    assert (
        karsisindaki["layer2"]["hypotheses"][0]["annotated_chain"]
        == "karşı[NOUN] + -sı[POSSESSIVE_3SG] + -nda[LOCATIVE] + -ki[RELATIONAL_KI]"
    )

    # 3. "arkasında": arka + -sı + -nda
    arkasinda = toks[2]
    assert all(h["lemma"] != "arkasında" for h in arkasinda["layer0_hits"])
    assert (
        arkasinda["layer2"]["hypotheses"][0]["annotated_chain"]
        == "arka[NOUN] + -sı[POSSESSIVE_3SG] + -nda[LOCATIVE]"
    )

    # 4. "bitişiğinde": bitişik (k->ğ lenition) + -i + -nde
    bitisiginde = toks[3]
    assert all(h["lemma"] != "bitişiğinde" for h in bitisiginde["layer0_hits"])
    assert (
        bitisiginde["layer2"]["hypotheses"][0]["annotated_chain"]
        == "bitişik[NOUN] + -i[POSSESSIVE_3SG] + -nde[LOCATIVE]"
    )


def test_debug_cyk_spatial_chart_and_production_parity() -> None:
    phrase = "Yatağan devlet hastanesi karşısında medikal market"
    resp = client.post(
        "/api/debug/cyk",
        json={
            "text": phrase,
            "grammar_mode": "auto",
            "include_rejected_combinations": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    n = len(data["atomic_units"])
    assert n == 6
    assert data["active_grammar_used"] == "strict"
    assert data["used_relaxed_fallback"] is False
    # Exact triangular chart size n*(n+1)/2
    assert data["total_chart_cells"] == n * (n + 1) // 2
    assert data["atomic_units"][3]["categories"] == ["N_SPATIAL_REL"]
    assert any(
        ev["source"] == "spatial_relator_rule" and ev["assigned_category"] == "N_SPATIAL_REL"
        for ev in data["atomic_units"][3]["evidence"]
    )
    assert data["complete_trees"]
    top_tree = data["complete_trees"][0]
    assert top_tree["root_category"] == "POI_PHRASE"
    assert top_tree["root_rule"] == "POI_SPATIAL_LEFT"
    # Verify tier-1 POI_PHRASE selected in root priority trace
    assert data["root_priority_trace"][0]["tier"] == 1
    assert data["root_priority_trace"][0]["selected"] is True

    # Verify parity with /api/components/cyk-syntax
    wb_resp = client.post(
        "/api/components/cyk-syntax",
        json={"phrase": phrase, "grammar_mode": "auto"},
    )
    assert wb_resp.status_code == 200
    wb = wb_resp.json()
    assert data["strict_root_count"] == wb["strict_tree_count"]
    assert {t["brackets"] for t in data["complete_trees"]} == {
        t["brackets"] for t in wb["trees"]
    }


def test_debug_cyk_strict_vs_relaxed_and_special_guards() -> None:
    # 1. "Kadıköy Belediyesi Cafe": strict=0 with available_in_relaxed hints, auto uses relaxed
    resp_strict = client.post(
        "/api/debug/cyk",
        json={"text": "Kadıköy Belediyesi Cafe", "grammar_mode": "strict"},
    )
    assert resp_strict.status_code == 200
    d_strict = resp_strict.json()
    assert d_strict["strict_root_count"] == 0
    assert d_strict["relaxed_root_count"] >= 1
    assert d_strict["complete_trees"] == []
    top_cell = next(c for c in d_strict["chart_cells"] if c["i"] == 0 and c["j"] == 3)
    assert any(
        r["available_in_relaxed"] and r["relaxed_rule"] == "COLLOQUIAL_POST_POSS_HEAD"
        for r in top_cell["rejected_combinations"]
    )

    resp_auto = client.post(
        "/api/debug/cyk",
        json={"text": "Kadıköy Belediyesi Cafe", "grammar_mode": "auto"},
    )
    assert resp_auto.status_code == 200
    d_auto = resp_auto.json()
    assert d_auto["used_relaxed_fallback"] is True
    assert d_auto["active_grammar_used"] == "relaxed"
    assert len(d_auto["complete_trees"]) >= 1

    # 2. Apostrophe genitive fusion ("Hasan'ın Yeri") & numeral+adjective ("5 Boyutlu Sinema")
    resp_gen = client.post("/api/debug/cyk", json={"text": "Hasan'ın Yeri"})
    assert resp_gen.status_code == 200
    d_gen = resp_gen.json()
    assert d_gen["atomic_units"][0]["fusion_kind"] == "apostrophe_genitive_fusion"
    assert d_gen["atomic_units"][0]["categories"] == ["NP_GEN"]
    assert d_gen["complete_trees"][0]["root_rule"] == "DEFINITE_COMPOUND"

    resp_num = client.post("/api/debug/cyk", json={"text": "5 Boyutlu Sinema"})
    assert resp_num.status_code == 200
    d_num = resp_num.json()
    assert d_num["atomic_units"][0]["is_numeral"] is True
    assert d_num["complete_trees"]

    # 3. Coordination ("Döner ve İskender Salonu") generates shared-head & multi-venue rules
    resp_coord = client.post("/api/debug/cyk", json={"text": "Döner ve İskender Salonu"})
    assert resp_coord.status_code == 200
    d_coord = resp_coord.json()
    assert d_coord["atomic_units"][1]["categories"] == ["CONJ"]
    assert d_coord["complete_trees"]
    assert "SHARED_HEAD_INDEFINITE" in d_coord["rule_firing_counts"]


def test_debug_cyk_strict_layer_separation_and_joint_morphosyntactic_disambiguation() -> None:
    # 1. Pure Layer-3A separation: "Dr Behçet Uz Çocuk Hastanesi" must NOT pre-freeze
    #    "Dr Behçet Uz" before CYK; all 5 tokens enter CYK independently, generating
    #    both intact person-span trees AND split trees like [[Dr Behçet] [Uz [Çocuk Hastanesi]]]!
    resp_dr = client.post(
        "/api/debug/cyk",
        json={"text": "Dr Behçet Uz Çocuk Hastanesi", "max_total_trees": 20},
    )
    assert resp_dr.status_code == 200
    d_dr = resp_dr.json()
    assert [u["raw_text"] for u in d_dr["atomic_units"]] == [
        "Dr",
        "Behçet",
        "Uz",
        "Çocuk",
        "Hastanesi",
    ]
    brackets_set = {t["brackets"] for t in d_dr["complete_trees"]}
    assert "[[[Dr Behçet] Uz] [Çocuk Hastanesi]]" in brackets_set
    assert "[[Dr Behçet] [Uz [Çocuk Hastanesi]]]" in brackets_set

    # Layer 3B (semantics) still resolves the intact titled-person + compound interpretation!
    inducer = _get_inducer()
    assert inducer.morphosyntax is not None
    res = inducer.morphosyntax.analyze_phrase("Dr Behçet Uz Çocuk Hastanesi")
    assert res.parse_branches[0].tree_brackets in {
        "[[[Dr Behçet] Uz] [Çocuk Hastanesi]]",
        "[[Dr [Behçet Uz]] [Çocuk Hastanesi]]",
    }

    # 2. Joint morpho-syntactic disambiguation on "kımızı" (POSSESSIVE_3SG vs ACCUSATIVE):
    #    - "Kazakistan kımızı" -> INDEFINITE_COMPOUND selects N_POSS3 (kımız + -ı[POSSESSIVE_3SG])
    #    - "kımızı al"         -> OBJECT_VERB selects NP_ACC (kımız + -ı[ACCUSATIVE])
    resp_poss = client.post("/api/debug/cyk", json={"text": "Kazakistan kımızı"})
    assert resp_poss.status_code == 200
    d_poss = resp_poss.json()
    assert set(d_poss["atomic_units"][1]["categories"]) >= {"N_POSS3", "NP_ACC"}
    assert d_poss["complete_trees"][0]["root_category"] == "NP_POSS"
    assert d_poss["complete_trees"][0]["root_rule"] == "INDEFINITE_COMPOUND"
    assert any(
        "POSSESSIVE_3SG" in ch
        for ch in d_poss["complete_trees"][0]["tree"]["right"]["supporting_chains"]
    )

    resp_acc = client.post("/api/debug/cyk", json={"text": "kımızı al"})
    assert resp_acc.status_code == 200
    d_acc = resp_acc.json()
    assert set(d_acc["atomic_units"][0]["categories"]) >= {"N_POSS3", "NP_ACC"}
    assert d_acc["complete_trees"][0]["root_category"] == "VP"
    assert d_acc["complete_trees"][0]["root_rule"] == "OBJECT_VERB"
    assert any(
        "ACCUSATIVE" in ch
        for ch in d_acc["complete_trees"][0]["tree"]["left"]["supporting_chains"]
    )

    # 3. Directional case-range ("Evden eve nakliyat"): NP_ABL + NP_DAT -> PP_DIR_RANGE -> NP_BARE
    resp_ev = client.post("/api/debug/cyk", json={"text": "Evden eve nakliyat"})
    assert resp_ev.status_code == 200
    d_ev = resp_ev.json()
    assert "NP_ABL" in d_ev["atomic_units"][0]["categories"]
    assert "NP_DAT" in d_ev["atomic_units"][1]["categories"]
    assert d_ev["complete_trees"][0]["root_rule"] == "DIR_RANGE_MOD"
    assert d_ev["complete_trees"][0]["brackets"] == "[[Evden eve] nakliyat]"


def test_debug_semantics_nbest_distribution_and_compositional_operators() -> None:
    # 1. "Dr Behçet Uz Çocuk Hastanesi": preserves ALL candidate interpretations with
    #    normalized posterior distribution (intact titled person ranks above split "Uz Çocuk Hastanesi",
    #    while split candidate stays alive with lower posterior & surfaces "uz çocuk hastanesi" for discovery!)
    resp_dr = client.post(
        "/api/debug/semantics",
        json={"text": "Dr Behçet Uz Çocuk Hastanesi", "max_candidate_trees": 14},
    )
    assert resp_dr.status_code == 200
    d_dr = resp_dr.json()
    assert len(d_dr["candidates"]) >= 2
    assert math.isclose(
        sum(c["posterior_prob"] for c in d_dr["candidates"]), 1.0, abs_tol=0.02
    )
    winner = d_dr["candidates"][0]
    assert winner["is_winner"] is True
    assert winner["entity_cohesion_bonus"] > 0.0
    assert "çocuk hastanesi" in winner["discovery_candidates"]

    split_cands = [
        c
        for c in d_dr["candidates"]
        if c["brackets"] == "[[Dr Behçet] [Uz [Çocuk Hastanesi]]]"
    ]
    assert split_cands
    assert split_cands[0]["entity_cohesion_bonus"] < 0.0
    assert split_cands[0]["posterior_prob"] < winner["posterior_prob"]
    assert "uz çocuk hastanesi" in split_cands[0]["discovery_candidates"]

    # 2. "Yatağan devlet hastanesi karşısında medikal market":
    #    ATTACH_SPATIAL (WHERE) + SPECIALIZE_POLYMORPHIC (WHAT -> health.pharmacy_medical, suppressing supermarkets)
    resp_med = client.post(
        "/api/debug/semantics",
        json={"text": "Yatağan devlet hastanesi karşısında medikal market"},
    )
    assert resp_med.status_code == 200
    d_med = resp_med.json()
    w_med = d_med["candidates"][0]
    assert w_med["spatial_adjuncts"]
    assert w_med["spatial_adjuncts"][0]["relation_lemma"] == "karşı"
    assert "health.pharmacy_medical" in w_med["composed_concept_ids"]
    assert any(
        s["suppressed_default_concept_id"] == "retail.grocery.supermarkets"
        for s in w_med["subject_entities"]
    )

    # 3. "Kemal İn Yeri": both [[Kemal İn] Yeri] and [Kemal [İn Yeri]] evaluated & preserved
    resp_kem = client.post("/api/debug/semantics", json={"text": "Kemal İn Yeri"})
    assert resp_kem.status_code == 200
    d_kem = resp_kem.json()
    kem_brackets = {c["brackets"] for c in d_kem["candidates"]}
    assert "[[Kemal İn] Yeri]" in kem_brackets
    assert "[Kemal [İn Yeri]]" in kem_brackets

    # 4. "Adalet Sarayı Karşısı": flagged as location-only reference (safe abstention)
    resp_loc = client.post("/api/debug/semantics", json={"text": "Adalet Sarayı Karşısı"})
    assert resp_loc.status_code == 200
    d_loc = resp_loc.json()
    assert d_loc["candidates"][0]["is_location_only_reference"] is True

    # 5. Provenance visibility on Layer-4 typo correction ("Bsnkası Müzesi")
    resp_typo = client.post("/api/debug/semantics", json={"text": "Bsnkası Müzesi"})
    assert resp_typo.status_code == 200
    d_typo = resp_typo.json()
    assert d_typo["has_typo_corrected_tokens"] is True
    assert d_typo["token_provenance_and_wsd"][0]["is_typo_corrected"] is True

    # 6. Upstream handoff, itemized decision factors, and grammatical subtree extraction
    #    on "Hurdacı Hüseyin'in Mekanı"
    resp_hurda = client.post(
        "/api/debug/semantics",
        json={"text": "Hurdacı Hüseyin'in Mekanı"},
    )
    assert resp_hurda.status_code == 200
    d_hurda = resp_hurda.json()
    assert d_hurda["upstream_summary"]["token_count"] >= 3
    assert d_hurda["upstream_summary"]["handoff_note_tr"]
    assert d_hurda["token_provenance_and_wsd"][0]["layer2_competing_chains"]
    assert d_hurda["token_provenance_and_wsd"][0]["cyk_assigned_categories"]

    w_hurda = d_hurda["candidates"][0]
    assert w_hurda["brackets"] == "[[Hurdacı Hüseyin'in] Mekanı]"
    assert w_hurda["decision_verdict_tr"]
    assert any(f["kind"] == "APPOSITIVE_PROFESSION_NAME" for f in w_hurda["decision_factors"])
    assert "hurdacı" in w_hurda["discovery_candidates"]
    # Internal subtree [Hurdacı Hüseyin'in] abstracts outer +GEN into canonical [NOUN+AGENTIVE(-CI)] + [NOM_BARE]
    assert any(
        sub["canonical_pattern"] == "[NOUN+AGENTIVE(-CI)] + [NOM_BARE]"
        and sub["is_root"] is False
        and sub["peeled_boundary_case"] == "GEN"
        for sub in w_hurda["grammatical_subtrees"]
    )


def test_debug_semantics_batch_two_stage_grammatical_to_semantic_induction() -> None:
    """Two-stage unsupervised induction: pure grammatical subtree unification + semantic domain divergence."""

    # 1. Core user benchmark: Hamsici Osman, Lastikçi Fatih, Hurdacı Hüseyin'in Mekanı
    resp = client.post(
        "/api/debug/semantics/batch",
        json={
            "texts": [
                "Hamsici Osman",
                "Lastikçi Fatih",
                "Hurdacı Hüseyin'in Mekanı",
            ],
            "min_pattern_support": 2,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_pois"] == 3
    assert data["parsed_pois"] == 3
    assert data["recurring_pattern_count"] >= 1

    # All 3 POIs must automatically unify on the EXACT same pure grammatical pattern
    # ([NOUN+AGENTIVE(-CI)] + [NOM_BARE]) — 2 root matches + 1 nested match inside DEFINITE_COMPOUND!
    ag_pats = [
        p
        for p in data["grammatical_patterns"]
        if p["canonical_pattern"] == "[NOUN+AGENTIVE(-CI)] + [NOM_BARE]"
    ]
    assert ag_pats
    ag = ag_pats[0]
    assert ag["poi_support"] == 3
    assert ag["root_match_count"] == 2
    assert ag["nested_match_count"] == 1

    # Stage B semantic layer must specialize the SAME grammatical pattern into distinct domains:
    # food (hamsici), services (lastikçi), and unseen discovery candidate (hurdacı)!
    dom_roots = {sg["domain_root"] for sg in ag["specializations"]}
    assert {"food", "services", "unseen"} <= dom_roots

    # Structural-analogy induction must propose "hurdacı" as a Meslek/Uzmanlık candidate
    assert any(
        prop["candidate_term"] == "hurdacı"
        and prop["shared_grammatical_pattern"] == "[NOUN+AGENTIVE(-CI)] + [NOM_BARE]"
        for prop in data["inductive_proposals"]
    )

    # 2. Multi-branch weighted concept emergence across titled-person hospital POIs:
    #    recurring "çocuk hastanesi" accumulates stronger weighted support than one-off split "uz çocuk hastanesi"
    resp_hosp = client.post(
        "/api/debug/semantics/batch",
        json={
            "texts": [
                "Dr Behçet Uz Çocuk Hastanesi",
                "Prof. Dr. Ahmet Kaya Çocuk Hastanesi",
            ],
            "max_candidate_trees": 14,
            "min_pattern_support": 2,
        },
    )
    assert resp_hosp.status_code == 200
    d_hosp = resp_hosp.json()
    assert any(
        p["canonical_pattern"] == "[NOM_BARE] + [NOUN+POSS3]" and p["poi_support"] == 2
        for p in d_hosp["grammatical_patterns"]
    )
    by_concept = {
        c["concept_text"]: c for c in d_hosp["weighted_concept_emergence"]
    }
    assert "çocuk hastanesi" in by_concept
    assert "uz çocuk hastanesi" in by_concept
    assert (
        by_concept["çocuk hastanesi"]["weighted_support"]
        > by_concept["uz çocuk hastanesi"]["weighted_support"]
    )
    assert by_concept["uz çocuk hastanesi"]["alt_only_poi_count"] >= 1

    # 3. Corpus sample endpoint returns clean Turkish POI names
    resp_sample = client.get("/api/debug/semantics/corpus-sample?limit=8&seed=7")
    assert resp_sample.status_code == 200
    d_sample = resp_sample.json()
    assert 3 <= len(d_sample["samples"]) <= 8


def test_layer3b_joint_multimorph_evaluation_and_np_dat_and_standalone_pipeline() -> None:
    """Layer 3B must see ALL surviving Layer-2 readings (e.g. midye+-ci vs midyeci),
    CYK must parse NP_DAT nominal compounds, and the standalone layered pipeline must run in Experiment Lab."""

    # 1. "Midyeci Ahmet": Layer 3B receives BOTH midye+-ci (p=0.41, food.restaurants.fish.midyeci)
    #    AND midyeci[NOUN] (p=0.59, unseen) and ranks midye+-ci #1 while preserving midyeci[NOUN] as #2!
    resp_mid = client.post("/api/debug/semantics", json={"text": "Midyeci Ahmet"})
    assert resp_mid.status_code == 200
    d_mid = resp_mid.json()
    assert len(d_mid["candidates"]) == 2
    assert d_mid["candidates"][0]["composed_concept_ids"] == ["food.restaurants.fish.midyeci"]
    assert any(
        la["has_agentive"] and la["is_alternative_reading"]
        for la in d_mid["candidates"][0]["leaf_morph_assignments"]
    )
    assert any(
        sub["canonical_pattern"] == "[NOUN+AGENTIVE(-CI)] + [NOM_BARE]"
        for sub in d_mid["candidates"][0]["grammatical_subtrees"]
    )
    # Runner-up bare reading stays alive transparently
    assert d_mid["candidates"][1]["composed_concept_ids"] == []
    assert d_mid["candidates"][1]["posterior_prob"] > 0.15

    # 2. "Geleceğe Adım Anaokulu": NP_DAT nominal modification parses cleanly in strict CYK
    resp_dat = client.post("/api/debug/semantics", json={"text": "Geleceğe Adım Anaokulu"})
    assert resp_dat.status_code == 200
    d_dat = resp_dat.json()
    assert d_dat["active_grammar_used"] == "strict"
    assert len(d_dat["candidates"]) >= 1
    assert "education.schools.kindergarten" in d_dat["candidates"][0]["composed_concept_ids"]

    # 3. Unmarked [NOM_BARE]+[NOM_BARE] pairs must NEVER emit noisy analogy proposals
    resp_clean = client.post(
        "/api/debug/semantics/batch",
        json={
            "texts": ["Mari Hotel", "Yeni Sena Eczanesi", "Akd Kids Anaokulu", "By Wyndham"],
            "min_pattern_support": 2,
        },
    )
    assert resp_clean.status_code == 200
    d_clean = resp_clean.json()
    assert all(
        prop["shared_grammatical_pattern"] != "[NOM_BARE] + [NOM_BARE]"
        for prop in d_clean["inductive_proposals"]
    )

    # 4. Standalone pipeline registered in Experiment Lab catalog and runnable end-to-end
    cat_resp = client.get("/api/lab/catalog")
    assert cat_resp.status_code == 200
    pipe_ids = [p["id"] for p in cat_resp.json()["pipelines"]]
    assert "layered-compositional-semantics" in pipe_ids

    lab_resp = client.post(
        "/api/lab/run",
        json={
            "source": "curated_sample",
            "pipeline_id": "layered-compositional-semantics",
            "stop_after_stage": 3,
            "min_support": 2,
            "custom_pois": [
                {"id": "c1", "name": "Midyeci Ahmet"},
                {"id": "c2", "name": "Hamsici Osman"},
                {"id": "c3", "name": "Hurdacı Hüseyin'in Mekanı"},
                {"id": "c4", "name": "Adalet Sarayı Karşısı"},
            ],
        },
    )
    assert lab_resp.status_code == 200
    lab_d = lab_resp.json()
    assert lab_d["pipeline"]["id"] == "layered-compositional-semantics"
    assert len(lab_d["stages"]) == 3
    assert all(st["status"] == "completed" for st in lab_d["stages"])
    dec_by_id = {d["poi_id"]: d for d in lab_d["stage3_decisions"]}
    assert dec_by_id["c1"]["category_id"] == "food.restaurants.fish.midyeci"
    assert dec_by_id["c2"]["category_id"] == "food.restaurants.fish.hamsici"
    assert dec_by_id["c4"]["status"] == "unassigned"
    assert dec_by_id["c4"]["stopping_reason"] == "location_only_abstention"


def test_debug_semantics_4stage_coarse_to_fine_cascade() -> None:
    """Layer 3B coarse-to-fine cascade:
    - Stage 1 eliminates logically impossible parses (orphan honorific title, stranded numeral)
      with transparent rationales
    - Stage 2-3 score conceptual/lexical naturalness softly (preserving rare but possible
      readings like 'Dr Behçet Uz Çocuk + Hastanesi' and 'Dr Behçet + Uz Çocuk Hastanesi')
    - Stage 4 produces calibrated posterior distribution & semantic reading groups."""

    resp = client.post(
        "/api/debug/semantics",
        json={"text": "Dr Behçet Uz Çocuk Hastanesi", "max_candidate_trees": 16},
    )
    assert resp.status_code == 200
    d = resp.json()

    # Stage 1 eliminates all 5 orphan-title trees ([Dr [Behçet [Uz [Çocuk Hastanesi]]]], etc.)
    cs = d["cascade_summary"]
    assert cs["total_input_candidates"] == 14
    assert cs["stage1_eliminated_count"] == 5
    assert cs["stage1_surviving_count"] == 9
    assert cs["elimination_counts_by_rule"].get("ORPHAN_HONORIFIC_TITLE") == 5
    elim_brackets = {e["brackets"] for e in d["eliminated_candidates"]}
    assert "[Dr [Behçet [Uz [Çocuk Hastanesi]]]]" in elim_brackets

    # Stage 2-4 surviving ordering & preservation of rare plausible readings:
    by_br = {c["brackets"]: c for c in d["candidates"]}
    assert "[Dr [Behçet [Uz [Çocuk Hastanesi]]]]" not in by_br

    best = by_br["[[Dr [Behçet Uz]] [Çocuk Hastanesi]]"]
    uz_cocuk_hast = by_br["[[Dr Behçet] [Uz [Çocuk Hastanesi]]]"]
    cocuk_surname = by_br["[[[Dr [Behçet Uz]] Çocuk] Hastanesi]"]
    unattested_uz_cocuk = by_br["[[Dr Behçet] [[Uz Çocuk] Hastanesi]]"]

    # 1. Harmonious reading ranks #1 with positive conceptual bonus & >65% combined reading group mass
    assert best["conceptual_plausibility_bonus"] > 0.0
    assert d["semantic_reading_groups"][0]["combined_posterior_prob"] >= 0.65

    # 2. Rare plausible readings are NOT eliminated, stay strictly below #1
    assert best["posterior_prob"] > uz_cocuk_hast["posterior_prob"] > 0.05
    assert best["posterior_prob"] > cocuk_surname["posterior_prob"] > 0.02
    assert cocuk_surname["conceptual_plausibility_bonus"] < 0.0

    # 3. Unattested inner compound "[Uz Çocuk] + Hastanesi" ranks below "[Uz [Çocuk Hastanesi]]"
    assert uz_cocuk_hast["posterior_prob"] > unattested_uz_cocuk["posterior_prob"]
    assert unattested_uz_cocuk["conceptual_plausibility_bonus"] < 0.0
    assert any(
        n["rule_code"] == "UNATTESTED_INNER_MODIFIER_COMPOUND"
        for n in unattested_uz_cocuk["cascade_notes"]
    )

    # 4. Stranded numeral quantifier ("5 Boyutlu Sinema") eliminated at Stage 1
    resp_num = client.post("/api/debug/semantics", json={"text": "5 Boyutlu Sinema"})
    assert resp_num.status_code == 200
    d_num = resp_num.json()
    assert d_num["cascade_summary"]["stage1_eliminated_count"] == 1
    assert d_num["eliminated_candidates"][0]["elimination_rule_code"] == "STRANDED_QUANTIFIER_NUMERAL"
    assert d_num["candidates"][0]["brackets"] == "[[5 Boyutlu] Sinema]"
    assert d_num["candidates"][0]["posterior_prob"] == 1.0
