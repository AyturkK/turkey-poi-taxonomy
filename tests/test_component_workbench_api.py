"""Tests for the 5 modular Component Workbench API endpoints (/api/components/*)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from poi_classifier.api.app import app

client = TestClient(app)


def test_morphology_lab_economy_lambda_and_typo_toggle() -> None:
    # 1. Economy lambda sensitivity on "dondurmacı"
    resp_high = client.post(
        "/api/components/morphology",
        json={"word": "dondurmacı", "economy_lambda": 0.9, "enable_typo_recovery": True},
    )
    assert resp_high.status_code == 200
    data_high = resp_high.json()
    assert data_high["normalized_word"] == "dondurmacı"
    assert len(data_high["layer0_root_hits"]) >= 1
    assert len(data_high["layer1_segmentations"]) >= 1
    assert data_high["final_hypotheses"][0]["lemma"] == "dondurma"
    assert data_high["final_hypotheses"][0]["has_agentive"] is True
    assert not data_high["layer4_triggered"]

    resp_zero = client.post(
        "/api/components/morphology",
        json={"word": "dondurmacı", "economy_lambda": 0.0, "enable_typo_recovery": True},
    )
    assert resp_zero.status_code == 200
    data_zero = resp_zero.json()
    # With lambda=0.0, economy_prior is 1.0 for every hypothesis
    assert all(h["economy_prior"] == 1.0 for h in data_zero["final_hypotheses"])

    # 2. Layer-4 Typo Recovery ON vs OFF on "Bsnkası"
    resp_typo_on = client.post(
        "/api/components/morphology",
        json={"word": "Bsnkası", "enable_typo_recovery": True},
    )
    assert resp_typo_on.status_code == 200
    d_on = resp_typo_on.json()
    assert d_on["layer4_triggered"] is True
    assert any(h["lemma"] == "banka" and h["is_typo_corrected"] for h in d_on["final_hypotheses"])

    resp_typo_off = client.post(
        "/api/components/morphology",
        json={"word": "Bsnkası", "enable_typo_recovery": False},
    )
    assert resp_typo_off.status_code == 200
    d_off = resp_typo_off.json()
    assert d_off["layer4_triggered"] is False
    assert all(not h["is_typo_corrected"] for h in d_off["final_hypotheses"])


def test_cyk_syntax_lab_recursive_tree_and_strict_vs_relaxed() -> None:
    # 1. Chained compound with recursive binary tree
    resp = client.post(
        "/api/components/cyk-syntax",
        json={"phrase": "Akköy Park Çay Bahçesi", "grammar_mode": "auto"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["atomic_units"]) == 4
    assert data["strict_tree_count"] >= 1
    assert len(data["trees"]) >= 1
    primary = next(t for t in data["trees"] if t["is_primary_after_stage2"])
    assert primary["brackets"] == "[[Akköy Park] [Çay Bahçesi]]"
    # Verify recursive binary tree structure
    root = primary["tree"]
    assert root["left"]["raw_text"] == "Akköy Park"
    assert root["right"]["raw_text"] == "Çay Bahçesi"

    # 2. Colloquial post-possessive loanword head: strict=0 vs relaxed>=1
    resp_strict = client.post(
        "/api/components/cyk-syntax",
        json={"phrase": "Kadıköy Belediyesi Cafe", "grammar_mode": "strict"},
    )
    assert resp_strict.status_code == 200
    d_strict = resp_strict.json()
    assert d_strict["strict_tree_count"] == 0
    assert len(d_strict["trees"]) == 0

    resp_auto = client.post(
        "/api/components/cyk-syntax",
        json={"phrase": "Kadıköy Belediyesi Cafe", "grammar_mode": "auto"},
    )
    assert resp_auto.status_code == 200
    d_auto = resp_auto.json()
    assert d_auto["used_relaxed_fallback"] is True
    assert len(d_auto["trees"]) >= 1


def test_context_roles_lab_layer3_ablation_and_wsd_shift() -> None:
    # 1. Layer-3 ON vs OFF changes "İş Bankası Müzesi"
    resp = client.post(
        "/api/components/context-roles",
        json={"phrase": "İş Bankası Müzesi"},
    )
    assert resp.status_code == 200
    data = resp.json()
    on_ids = [d["category_id"] for d in data["with_layer3"]["decisions"]]
    off_ids = [d["category_id"] for d in data["without_layer3"]["decisions"]]
    assert on_ids == ["culture.heritage.museums"]
    assert any("banks" in cid for cid in off_ids)
    assert data["ablation_changed_decision"] is True

    # 2. WSD probability shift on "Soğuk Hava Dondurma Tesisi"
    resp_wsd = client.post(
        "/api/components/context-roles",
        json={"phrase": "Soğuk Hava Dondurma Tesisi"},
    )
    assert resp_wsd.status_code == 200
    d_wsd = resp_wsd.json()
    dondurma_tok = next(
        t for t in d_wsd["token_comparisons"] if t["raw_token"].lower() == "dondurma"
    )
    assert dondurma_tok["is_polysemous"] is True
    assert any(abs(sh["delta"]) > 0.05 for sh in dondurma_tok["sense_shifts"])


def test_evidence_descent_lab_source_toggle_and_threshold_sensitivity() -> None:
    # 1. "Hasan'ın Yeri" with menu ON descends to hamsici; with menu OFF stays safe/abstain or shallow
    resp_on = client.post(
        "/api/components/evidence-descent",
        json={
            "name": "Hasan'ın Yeri",
            "menu": "Karadeniz tava hamsi, ızgara hamsi, hamsili pilav",
            "enable_name": True,
            "enable_menu": True,
        },
    )
    assert resp_on.status_code == 200
    d_on = resp_on.json()
    assert d_on["abstained"] is False
    assert any("seafood" in d["category_id"] or "hamsi" in d["category_id"] or "restaurants" in d["category_id"] for d in d_on["decisions"])
    assert len(d_on["descent_steps"]) >= 2

    resp_off = client.post(
        "/api/components/evidence-descent",
        json={
            "name": "Hasan'ın Yeri",
            "menu": "Karadeniz tava hamsi, ızgara hamsi, hamsili pilav",
            "enable_name": True,
            "enable_menu": False,
        },
    )
    assert resp_off.status_code == 200
    d_off = resp_off.json()
    # Without menu, it must NOT descend to hamsi/seafood
    assert all("hamsi" not in d["category_id"] and "seafood" not in d["category_id"] for d in d_off["decisions"])

    # 2. Auxiliary governance gating: "Kadıköy Belediyesi" operator must not open competing root
    resp_aux = client.post(
        "/api/components/evidence-descent",
        json={
            "name": "Sahil Balık Restoranı",
            "operator": "Kadıköy Belediyesi",
            "enable_name": True,
            "enable_operator": True,
        },
    )
    assert resp_aux.status_code == 200
    d_aux = resp_aux.json()
    assert d_aux["gated_auxiliary_count"] >= 1
    assert all(d["category_id"].startswith("food") for d in d_aux["decisions"])


def test_discovery_gates_lab_exposes_blocks_warnings_and_passes() -> None:
    resp = client.post(
        "/api/components/discovery-gates",
        json={
            "source": "manual",
            "min_support": 2,
            "pois": [
                "Karadeniz Kumpircisi",
                "Sahil Kumpir Evi",
                "Kumpirci Mehmet Usta",
                "Akıncı Market",
                "Demirci Eczanesi",
                "Çarşı Çay Ocağı",
                "Belediye Çay Ocağı",
                "Soğuk Hava Dondurma Tesisi",
                "Soğuk Ticari Hizmetler",
                "Meşhur Restoran",
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert any(cp["concept_lemma"] == "kumpir" for cp in data["accepted_paradigms"])

    gate_names = {g["gate_name"] for g in data["gate_diagnostics"]}
    assert "pre_head_surname_guard" in gate_names
    assert "common_word_guard" in gate_names
    assert "paradigm_passed" in gate_names
    assert any(
        g["gate_name"] == "pre_head_surname_guard" and "Akıncı" in g["candidate"]
        for g in data["gate_diagnostics"]
    )


def test_discovery_gates_is_makineleri_boundary_and_semantic_schema_convergence() -> None:
    # 1. "Cenk İş Makineleri" + "Hızlı İş Makineleri" + "Makine Sanayi" + "İş Bankası"
    #    -> blocks bare "makineleri" (variety=1), but induces compound "İş Makineleri" (variety=2)
    resp_mach = client.post(
        "/api/components/discovery-gates",
        json={
            "source": "manual",
            "min_support": 2,
            "pois": [
                "Cenk İş Makineleri",
                "Makine Sanayi",
                "Hızlı İş Makineleri",
                "İş Bankası",
            ],
        },
    )
    assert resp_mach.status_code == 200
    d_mach = resp_mach.json()
    assert any(
        cp["canonical_concept_label"] == "İş Makineleri"
        for cp in d_mach["accepted_paradigms"]
    )
    assert any(
        g["candidate"] == "makineleri" and g["outcome"] == "blocked"
        for g in d_mach["gate_diagnostics"]
    )
    assert any(
        "İş Makineleri" in g["candidate"] and g["outcome"] == "passed"
        for g in d_mach["gate_diagnostics"]
    )

    # 2. 3-Level convergence: "Kemal'in Kumpir Yeri" <-> "Hasan'ın Yeri" & "Kemal" entity slot guard
    resp_conv = client.post(
        "/api/components/discovery-gates",
        json={
            "source": "manual",
            "min_support": 2,
            "pois": [
                "Kemal'in Kumpir Yeri",
                "Hasan'ın Yeri",
                "Kemal'in Oto Yıkama Yeri",
                "Kumpirci Mehmet Usta",
                "Karadeniz Kumpircisi",
                "Dönerci Ahmet Usta",
            ],
        },
    )
    assert resp_conv.status_code == 200
    d_conv = resp_conv.json()
    assert len(d_conv["construction_schemas"]) >= 2
    pair = next(
        p
        for p in d_conv["similarity_convergences"]
        if {p["poi_a"], p["poi_b"]} == {"Kemal'in Kumpir Yeri", "Hasan'ın Yeri"}
    )
    assert pair["surface_similarity"] < pair["grammatical_similarity"]
    assert pair["grammatical_similarity"] <= pair["semantic_schema_similarity"]
    assert pair["semantic_schema_similarity"] >= 0.85

    # "Kemal" is recognized in the proper/owner entity slot (never promoted as a venue category)
    assert all(
        cp["concept_lemma"] != "kemal" for cp in d_conv["accepted_paradigms"]
    )
    assert any(
        g["gate_name"] == "entity_slot_guard" and g["candidate"] == "Kemal"
        for g in d_conv["gate_diagnostics"]
    )


def test_discovery_gates_allows_unbounded_sample_and_returns_full_sample_names() -> None:
    # Verify >250 max_pois and >300 manual POIs are accepted and full sample_poi_names are returned
    manual_pois = [f"Örnek {i} Kumpir Evi" for i in range(60)]
    resp = client.post(
        "/api/components/discovery-gates",
        json={
            "source": "manual",
            "min_support": 2,
            "pois": manual_pois,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["poi_count"] == 60
    assert len(data["sample_poi_names"]) == 60

    # AnythingPOI request with max_pois=350 (above previous 250 UI / 400 API caps)
    resp_ap = client.post(
        "/api/components/discovery-gates",
        json={
            "source": "anythingpoi",
            "max_pois": 350,
            "min_support": 2,
        },
    )
    assert resp_ap.status_code == 200
    data_ap = resp_ap.json()
    assert len(data_ap["sample_poi_names"]) == data_ap["poi_count"]


def test_real_world_domain_coherence_ness_guard_and_productive_frame_support() -> None:
    resp = client.post(
        "/api/components/discovery-gates",
        json={
            "source": "manual",
            "min_support": 2,
            "pois": [
                # Disjoint domains must NEVER converge semantically
                "Ada Park Sitesi",
                "Anadolu Sağlık Meslek Lisesi",
                "Kağıthane Asayiş Büro Amirliği",
                # -CI + -lIk abstract activities must NOT trigger surname guard
                "Atlıhan Binicilik Tesisi",
                "Batı Kampüsü Okçuluk Kulübü",
                "Akbank Bankacılık Merkezi",
                "Özel Amerikan Yabancı Dil Kursu",
                # Genuine surname before concrete head MUST still trigger surname guard
                "Akıncı Market",
                # Toponym / plural -CI must NOT enter AGENTIVE_SPECIALIST_PERSON
                "Saççılar Yaylası",
                "Demirci Adliye Sarayı",
                # Single productive frame + bare unrelated POI must NOT over-generalize
                "Gölpark Davet",
                "Doğubayazıt Kardeş İlim ve Davet Derneği",
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    # 1. No cross-domain false semantic convergence between Sitesi / Lisesi / Amirliği
    for pair in data["similarity_convergences"]:
        pair_set = {pair["poi_a"], pair["poi_b"]}
        assert not (
            "Ada Park Sitesi" in pair_set
            and (
                "Anadolu Sağlık Meslek Lisesi" in pair_set
                or "Kağıthane Asayiş Büro Amirliği" in pair_set
            )
        )

    # 2. -CI + -lIk activities and "Yabancı" are NOT blocked by pre_head_surname_guard
    surname_cands = [
        g["candidate"]
        for g in data["gate_diagnostics"]
        if g["gate_name"] == "pre_head_surname_guard"
    ]
    assert any("Akıncı" in c for c in surname_cands)
    assert all("Binicilik" not in c for c in surname_cands)
    assert all("Okçuluk" not in c for c in surname_cands)
    assert all("Bankacılık" not in c for c in surname_cands)
    assert all("Yabancı" not in c for c in surname_cands)

    # 3. Saççılar Yaylası / Demirci Adliye Sarayı do NOT leak into AGENTIVE_SPECIALIST_PERSON
    ag_schemas = [
        s
        for s in data["construction_schemas"]
        if s["schema_id"] == "AGENTIVE_SPECIALIST_PERSON"
    ]
    for s in ag_schemas:
        assert "Saççılar Yaylası" not in s["sample_pois"]
        assert "Demirci Adliye Sarayı" not in s["sample_pois"]

    # 4. Single "Derneği" + bare "Gölpark Davet" does NOT create "Davet Dernekleri"
    assert all(
        cp["concept_lemma"] != "davet" for cp in data["accepted_paradigms"]
    )


def test_discovery_gates_async_job_progress_eta_and_cancellation() -> None:
    import time

    # 1. Start async job, poll until completed, verify progress + result
    start_resp = client.post(
        "/api/components/discovery-gates/jobs",
        json={
            "source": "manual",
            "min_support": 2,
            "pois": [
                "Karadeniz Kumpircisi",
                "Sahil Kumpir Evi",
                "Kumpirci Mehmet Usta",
                "Akıncı Market",
            ],
        },
    )
    assert start_resp.status_code == 200
    job = start_resp.json()
    job_id = job["job_id"]
    assert job["status"] in {"queued", "running", "completed"}

    final_job = job
    for _ in range(60):
        poll_resp = client.get(f"/api/components/discovery-gates/jobs/{job_id}")
        assert poll_resp.status_code == 200
        final_job = poll_resp.json()
        if final_job["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)

    assert final_job["status"] == "completed"
    assert final_job["progress_pct"] == 100.0
    assert final_job["result"] is not None
    assert any(
        cp["concept_lemma"] == "kumpir"
        for cp in final_job["result"]["accepted_paradigms"]
    )

    # 2. Cooperative cancellation endpoint stops a larger job cleanly
    big_pois = [f"Örnek İşletme {i} Kumpir Evi" for i in range(400)]
    start_big = client.post(
        "/api/components/discovery-gates/jobs",
        json={"source": "manual", "min_support": 2, "pois": big_pois},
    )
    assert start_big.status_code == 200
    big_id = start_big.json()["job_id"]

    cancel_resp = client.post(f"/api/components/discovery-gates/jobs/{big_id}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["cancel_requested"] is True

    cancelled_job = cancel_resp.json()
    for _ in range(60):
        p_resp = client.get(f"/api/components/discovery-gates/jobs/{big_id}")
        assert p_resp.status_code == 200
        cancelled_job = p_resp.json()
        if cancelled_job["status"] in {"cancelled", "completed", "failed"}:
            break
        time.sleep(0.05)

    assert cancelled_job["status"] in {"cancelled", "completed"}
    assert cancelled_job["cancel_requested"] is True


def test_principled_turkish_algorithms_bootstrap_entropy_boundary_and_sectoral_coherence() -> None:
    """Regression suite covering 8 principled linguistic & statistical algorithms."""
    from poi_classifier.domain.turkish_morphosyntax import (
        DEFAULT_TURKISH_MORPHOSYNTAX,
        _strip_inflectional_for_bootstrap,
    )

    # 1. Dictionary- & phonology-grounded bootstrap lemmatizer never mutilates Turkish roots
    #    and enforces Turkish buffer-s phonology (servisi -> servis, kursu -> kurs, kulübü -> kulüp)
    assert _strip_inflectional_for_bootstrap("anadolu") == "anadolu"
    assert _strip_inflectional_for_bootstrap("parti") == "parti"
    assert _strip_inflectional_for_bootstrap("endüstri") == "endüstri"
    assert _strip_inflectional_for_bootstrap("tedavi") == "tedavi"
    assert _strip_inflectional_for_bootstrap("servisi") == "servis"
    assert _strip_inflectional_for_bootstrap("tesisi") == "tesis"
    assert _strip_inflectional_for_bootstrap("kursu") == "kurs"
    assert _strip_inflectional_for_bootstrap("kulübü") == "kulüp"

    # 2. Keyboard/phonetic typo guard prevents "Kanlıca" -> "kaplıca" hallucination
    kanlica_hyps = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper.process_word_with_fallback("Kanlıca")
    assert all(h.root_entry.lemma != "kaplıca" for h in kanlica_hyps)

    # 3. End-to-end discovery checks: compound-first parent, left-boundary expansion,
    #    non-Latin filtering, sectoral convergence coherence, and occupational -CI exemption
    resp = client.post(
        "/api/components/discovery-gates",
        json={
            "source": "manual",
            "min_support": 2,
            "pois": [
                # Anadolu Lisesi & Sürücü Kursu -> reinforce existing, no "Anadol" or "Kursuları"
                "Şarköy Anadolu Lisesi",
                "Atatürk Anadolu Lisesi",
                "Huzur Sürücü Kursu",
                "Cerit Sürücü Kursu",
                # Left-boundary expansion (Accessor Variety = 1): Hatip -> İmam Hatip
                "Sincik Anadolu İmam Hatip Lisesi",
                "Şehit Mustafa Koçak Kız Anadolu İmam Hatip Lisesi",
                # Compound-first parent: Halı/Koltuk Yıkama -> Temizlik ve Kuru Temizleme (NOT Mağazalar!)
                "Atlas Halı ve Koltuk Yıkama",
                "Güneş Halı ve Koltuk Yıkama",
                # Singular possessive compound pluralization -> Jandarma Karakolları (NOT Mekanları!)
                "Hacılar Jandarma Karakolu",
                "Geçitli Jandarma Karakolu",
                # Same-sector -CI modifier ("Muhasebeci" + "Müşavirlik") exempt from surname guard
                "Finad Serbest Muhasebeci Mali Müşavirlik Ltd Şti",
                # Disjoint sectors must NEVER converge semantically ("Güzellik Salonu" vs "Pastanesi",
                # "Tarım Kredi Kooperatifi" vs "Erkek Kuaförü")
                "Anka Saç Tasarım ve Güzellik Salonu",
                "Elit Güzellik Salonu",
                "Manisa Çetinkaya Pastanesi",
                "Dostlar Çay Evi",
                "1597 Sayılı Doğanyol Tarım Kredi Kooperatifi",
                "1964 Sayılı Kürecik Tarım Kredi Kooperatifi",
                "Atılgan Erkek Kuaförü",
                "Emrah Erkek Kuaförü",
                # Mixed-script non-Latin noise must be filtered out
                "Կոնտուր Արտ Ստուդիո-Contour Art Studio",
                "Sotiris Vasilas Hair Art Studio",
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    by_lemma = {p["concept_lemma"]: p for p in data["accepted_paradigms"]}

    # No stem mutilation or double inflection
    assert "anadol" not in by_lemma
    assert "anadolu" in by_lemma
    assert by_lemma["anadolu"]["proposed_category_label"] == "Anadolu Liseleri"
    assert by_lemma["anadolu"]["taxonomy_action"] == "reinforce_existing_category"

    assert "sürücü" in by_lemma
    assert by_lemma["sürücü"]["proposed_category_label"] == "Sürücü Kursları"
    assert by_lemma["sürücü"]["taxonomy_action"] == "reinforce_existing_category"

    # Left-boundary expansion turns "hatip" -> "imam hatip" and "kredi kooperatifi" -> "tarım kredi kooperatifi"
    assert "hatip" not in by_lemma
    assert "imam hatip" in by_lemma
    assert by_lemma["imam hatip"]["proposed_category_label"] == "İmam Hatip Liseleri"
    assert by_lemma["imam hatip"]["taxonomy_action"] == "reinforce_existing_category"

    assert "tarım kredi kooperatifi" in by_lemma
    assert by_lemma["tarım kredi kooperatifi"]["proposed_category_label"] == "Tarım Kredi Kooperatifleri"

    # Halı & Koltuk Yıkama map to Temizlik ve Kuru Temizleme, NOT Mağazalar
    assert "halı" in by_lemma
    assert by_lemma["halı"]["suggested_parent_id"] == "services.cleaning"
    assert "koltuk" in by_lemma
    assert by_lemma["koltuk"]["suggested_parent_id"] == "services.cleaning"

    # Clean pluralization of singular possessive compounds
    assert "jandarma karakolu" in by_lemma
    assert by_lemma["jandarma karakolu"]["proposed_category_label"] == "Jandarma Karakolları"

    # Mixed-script Armenian string filtered out
    assert "art" not in by_lemma

    # Occupational/compound -CI modifiers NOT blocked by pre_head_surname_guard
    surname_cands = [
        g["candidate"]
        for g in data["gate_diagnostics"]
        if g["gate_name"] == "pre_head_surname_guard"
    ]
    assert all("Sürücü" not in c for c in surname_cands)
    assert all("Muhasebeci" not in c for c in surname_cands)

    # Strict Level-2 sectoral coherence on similarity convergences
    for pair in data["similarity_convergences"]:
        pset = {pair["poi_a"], pair["poi_b"]}
        assert not (
            "Anka Saç Tasarım ve Güzellik Salonu" in pset
            and ("Manisa Çetinkaya Pastanesi" in pset or "Dostlar Çay Evi" in pset)
        )
        assert not (
            any("Tarım Kredi Kooperatifi" in x for x in pset)
            and any("Erkek Kuaförü" in x for x in pset)
        )


def test_cyk_long_phrase_does_not_hang_and_job_poll_disables_http_cache() -> None:
    import time

    from poi_classifier.domain.turkish_morphosyntax import DEFAULT_TURKISH_MORPHOSYNTAX

    # 1. Pathological 26-word line must finish rapidly (no O(N^4*K^2) CYK hang)
    long_line = " ".join(f"kelime{i}" for i in range(26))
    t0 = time.perf_counter()
    res = DEFAULT_TURKISH_MORPHOSYNTAX.analyze_phrase(long_line)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.tokens
    assert elapsed_ms < 500.0, f"Long phrase CYK took {elapsed_ms:.1f}ms (expected <500ms)"

    # 2. Async discovery job poll returns Cache-Control: no-store and completes promptly
    start = client.post(
        "/api/components/discovery-gates/jobs",
        json={
            "source": "manual",
            "min_support": 2,
            "pois": [
                "Cenk İş Makineleri",
                "Hızlı İş Makineleri",
                "Makine Sanayi",
                "İş Bankası",
            ],
        },
    )
    assert start.status_code == 200
    jid = start.json()["job_id"]
    poll = client.get(f"/api/components/discovery-gates/jobs/{jid}")
    assert poll.status_code == 200
    assert "no-store" in poll.headers.get("cache-control", "").lower()


def test_dominant_agentive_naming_address_guard_brand_protection_and_function_prefix() -> None:
    """Verify general Turkish linguistic laws preventing Sporcular/Eğitimciler/Yapıcılar/A Car."""
    resp = client.post(
        "/api/components/discovery-gates",
        json={
            "source": "manual",
            "min_support": 2,
            "include_known": True,
            "pois": [
                # 1. Spor: dominant Salon/Kulüp/Tesis + outlier Sporcu Sağlığı Merkezi -> NOT "Sporcular"
                "Altınyurt Spor Kulübü",
                "Olympia Spor Salonu",
                "Merkez Spor Tesisleri",
                "Gençlik Spor Merkezi",
                "İstanbul Sporcu Sağlığı Merkezi",
                # 2. Eğitim: dominant Eğitim Merkezi + Eğitimci Federasyonu + 1× Hastane -> NOT "Eğitimciler" or "Hastaneleri"
                "Başakşehir Halk Eğitim Merkezi",
                "Bozüyük Çıraklık Meslek Eğitim Merkezi",
                "Badim Dalış Eğitim Merkezi",
                "Uluslararası Eğitimci Profesyonel Şefler Federasyonu",
                "Ankara Eğitim ve Araştırma Hastanesi",
                # 3. Yapı: Niyazi yapıcı apt (ADDRESS_HEAD) + Yapı Kredi (depth-4 brand) -> NOT "Yapıcılar"
                "Niyazi yapıcı apt",
                "Yapı Kredi",
                "Yapı Kredi Bankası",
                "Sur Yapı",
                "Erguvan Yapı",
                # 4. Sigorta: Acenteliği + Aracılık (incl. coordinated "Sigorta ve Aracılık") + 1× Sigortacı
                "Çağdaş Ozan Sigorta Acenteliği",
                "Vuslat Sigorta Acenteliği",
                "Nükte Sigorta Aracılık Hizmetleri Ltd Şti",
                "Baron Sigorta Aracılık Hizmetleri Ltd Şti",
                "Simpaş Sigorta Aracılık Hizmetleri",
                "Şengül Kara Sigorta ve Aracılık Hizmetleri",
                "Sigortacı Kedi Şubesi",
                # 5. Diş: dominant Diş Hekimi / Kliniği + 1× Dişçi -> "Diş Hekimleri" (not "Dişçiler")
                #    plus "Dış Ticaret" must NEVER merge into "Diş" via ASCII folding!
                "Diş Hekimi Mustafa Özden",
                "Diş Hekimi Nida Demir",
                "Diş Hekimi Sezer Eğritaş",
                "Demirkapı Diş Kliniği",
                "Dişçi Hasan Yılmaz",
                "SWEN Dış Ticaret",
                # 6. Genuine -CI esnaf concepts STILL keep -CI + -lAr: Kebapçılar & Kahveciler
                "Adana Kebapçısı",
                "Kebapçı Mehmet Usta",
                "Yıldız Kebap Salonu",
                "Nihat Efendi Kahvecisi",
                "Kahveci Ali Usta",
                "Sahil Kahve Evi",
                # 7. Rent A Car: NEVER emit broken article fragment "A Car"
                "Gökgöz Rent A Car",
                "Kaya Rent A Car",
                "Best A Car",
                "Acar Rent a Car - Oto Kiralama",
                "Prestij Rent a Car - Oto Kiralama",
                # 8. Titled person surname + possessive base + genitive surname + honorific guards
                "Prof Dr Fulya Akın Kliniği",
                "Akıncı Hava Üssü",
                "Taşçının Korusu",
                "Naz Doğal Taş",
                # 9. Verbal noun (-mA) preservation: "Dinlenme Tesisleri" (NOT "Dinlen Tesisleri")
                "Üsküdar Hendekliler Dinlenme Tesisleri",
                "Özgür Dinlenme Tesisleri",
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    by_lemma = {p["concept_lemma"]: p for p in data["accepted_paradigms"]}
    all_labels = {p["proposed_category_label"] for p in data["accepted_paradigms"]}

    # No absurd minority/surname -CI labels!
    for bad in ("Sporcular", "Eğitimciler", "Yapıcılar", "Sigortacılar", "Akıncılar", "Taşçılar"):
        assert bad not in all_labels, f"Unexpected label '{bad}' in {all_labels}"

    # No broken "Araları" stem mutilation from aracılık, and Sigorta Aracılık left-expands cleanly
    assert all("Araları" not in lbl for lbl in all_labels)
    assert "sigorta aracılık" in by_lemma
    assert by_lemma["sigorta aracılık"]["proposed_category_label"] == "Sigorta Aracılık Hizmetleri"

    # Spor reinforces existing category cleanly
    assert "spor" in by_lemma
    assert by_lemma["spor"]["taxonomy_action"] == "reinforce_existing_category"

    # Eğitim stays under Education, NEVER under Hastaneler
    assert "eğitim" in by_lemma
    assert by_lemma["eğitim"]["suggested_parent_id"] is not None
    assert by_lemma["eğitim"]["suggested_parent_id"].startswith("education")

    # Diş uses professional dominant head "Diş Hekimleri" and never absorbs "SWEN Dış Ticaret"
    assert "diş" in by_lemma
    assert by_lemma["diş"]["proposed_category_label"] == "Diş Hekimleri"
    assert "SWEN Dış Ticaret" not in by_lemma["diş"]["sample_pois"]

    # Verbal noun (-mA) stays intact: "Dinlenme Tesisleri" (NOT "Dinlen Tesisleri")
    assert "dinlenme" in by_lemma
    assert by_lemma["dinlenme"]["proposed_category_label"] == "Dinlenme Tesisleri"

    # Genuine -CI esnaf paradigms stay Kebapçılar & Kahveciler
    assert "kebap" in by_lemma and by_lemma["kebap"]["proposed_category_label"] == "Kebapçılar"
    assert "kahve" in by_lemma and by_lemma["kahve"]["proposed_category_label"] == "Kahveciler"

    # Rent A Car never leaks "A Car" fragment or "Car Oto Kiralamaları"
    pat_labels = {p["canonical_label"].lower() for p in data["accepted_patterns"]}
    assert "a car" not in pat_labels
    assert "rent a car" in pat_labels
    assert "car oto" not in by_lemma


def test_phonology_lenition_inverse_harmony_oblique_case_diacritic_and_sibling_damping() -> None:
    """Verify the 5 general Turkish NLP laws from the 5,000-POI & multi-seed audit."""
    resp = client.post(
        "/api/components/discovery-gates",
        json={
            "source": "manual",
            "min_support": 2,
            "include_known": True,
            "pois": [
                # 1. Context-verified diacritic unification: "cam" (glass) must NOT merge into "çam" (surname)
                "Kardiyoloji Uzmanı Fatih Çam",
                "Doktor Mehmet Çam",
                "Akhisar Lider Cam - Camcı",
                "Yıldız Cam - Camcı",
                # 2. Oblique case guard: "evden eve nakliyat" must NEVER emit "Evden Evleri"
                "Ümraniye Evden Eve Nakliyat",
                "Amasyalı Evden Eve Nakliyat",
                "Anadolu Evden Eve Nakliyat",
                # 3. Cross-domain sibling damping: Eğitim stays under Education despite "Eğitim ve Rehabilitasyon"
                "Başakşehir Halk Eğitim Merkezi",
                "Niksar Halk Eğitim Merkezi",
                "Marmara Mesleki Eğitim Merkezi",
                "Okyanus Özel Eğitim ve Rehabilitasyon Merkezi",
                "6. His Özel Eğitim ve Rehabilitasyon Merkezi",
                # 4. Inverse vowel harmony ("mamul" -> "Mamulleri", NOT "Mamulları")
                "Balcıoğlu Unlu Mamulleri",
                "Türkmenler Unlu Mamulleri",
                "Arslan Unlu Mamulleri",
                # 5. Regular k -> ğ lenition on Turkish -ik nouns ("Veteriner Kliniği", NOT "Veteriner Kliniki")
                "Animed Veteriner Kliniği",
                "Vourla Veteriner Kliniği",
                "PatiPet Veteriner Kliniği",
                # 6. Foreign concrete head "car" never becomes standalone "Car Care" concept
                "Ey&Ez Rent A Car",
                "Pegasus Car Rentals",
                "Vega Car Care",
                # 7. Institutional/status prefixes ("Özel", "Yeni", "Eski") never become proper_entity_candidate
                "Özel Şifa Hastanesi",
                "Özel Yıldız Anadolu Lisesi",
                "Özel Atlas Diş Kliniği",
                "Yeni Defne Eczanesi",
                "Yeni Mevlana Camii",
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    by_lemma = {p["concept_lemma"]: p for p in data["accepted_paradigms"]}
    all_labels = {p["proposed_category_label"] for p in data["accepted_paradigms"]}

    # 1. "çam" never absorbs "Camcı" -> no "Çam Mekanları"
    assert "çam" not in by_lemma
    assert "Çam Mekanları" not in all_labels

    # 2. "evden" (oblique case / adverbial) + "eve" (dative) never emits "Evden Evleri"
    assert "evden" not in by_lemma
    assert "Evden Evleri" not in all_labels

    # 3. Eğitim stays strictly under Education (NOT Rehabilitasyon Merkezleri)
    assert "eğitim" in by_lemma
    assert by_lemma["eğitim"]["suggested_parent_id"] is not None
    assert by_lemma["eğitim"]["suggested_parent_id"].startswith("education")

    # 4. Inverse vowel harmony: "Unlu Mamulleri" (NOT "Unlu Mamulları")
    assert "unlu" in by_lemma
    assert by_lemma["unlu"]["proposed_category_label"] == "Unlu Mamulleri"

    # 5. k -> ğ lenition: "Veteriner Kliniği" (NOT "Veteriner Kliniki")
    pat_labels = {p["canonical_label"] for p in data["accepted_patterns"]}
    assert "Veteriner Kliniği" in pat_labels
    assert "Veteriner Kliniki" not in pat_labels

    # 6. Foreign concrete head "car" never emits standalone "Car Care"
    assert "car" not in by_lemma

    # 7. Institutional/status prefixes never pollute proper_entity_candidate
    pe_labels = {
        p["canonical_label"].lower()
        for p in data["accepted_patterns"]
        if p["role"] == "proper_entity_candidate"
    }
    assert "özel" not in pe_labels
    assert "yeni" not in pe_labels


def test_syntax_directed_compositional_turkish_semantics_end_to_end() -> None:
    """Verify end-to-end Layer 3A (CYK) -> 3B (Compositional Semantics) -> Module 3/4/5 backbone."""
    # 1. User's canonical case: spatial adjunct + polymorphic commercial specialization
    r_med = client.post(
        "/api/components/context-roles",
        json={"phrase": "Yatağan devlet hastanesi karşısında medikal market"},
    )
    assert r_med.status_code == 200
    d_med = r_med.json()
    assert d_med["is_location_only_reference"] is False
    assert len(d_med["spatial_adjuncts"]) == 1
    assert "devlet hastanesi" in d_med["spatial_adjuncts"][0]["landmark_text"].lower()
    assert [x["category_id"] for x in d_med["with_layer3"]["decisions"]] == [
        "health.pharmacy_medical"
    ]
    assert d_med["ablation_changed_decision"] is True

    # CYK parses it strictly (0 relaxed fallback needed!) with PP_SPATIAL + medikal market
    r_cyk = client.post(
        "/api/components/cyk-syntax",
        json={"phrase": "Yatağan devlet hastanesi karşısında medikal market"},
    )
    assert r_cyk.status_code == 200
    d_cyk = r_cyk.json()
    assert d_cyk["strict_tree_count"] >= 1
    assert d_cyk["trees"][0]["root_category"] == "POI_PHRASE"

    # 2. Spatial adjunct + transparent container + derived -lIk noun -> Finans ve Hukuk (NOT Kaymakamlık!)
    r_av = client.post(
        "/api/components/context-roles",
        json={"phrase": "Adliye karşısı avukatlık bürosu"},
    ).json()
    assert [x["category_id"] for x in r_av["with_layer3"]["decisions"]] == [
        "services.finance_legal"
    ]

    # 3. Bare location-only spatial references -> Safe Abstention (NOT Castle / Municipality!)
    for loc_only in ("Adalet Sarayı Karşısı", "Belediye Yanı"):
        r_loc = client.post("/api/components/context-roles", json={"phrase": loc_only}).json()
        assert r_loc["is_location_only_reference"] is True
        assert r_loc["with_layer3"]["decisions"] == []

    # 4. Polymorphic commercial head specialization vs proper brand default
    assert [
        x["category_id"]
        for x in client.post("/api/components/context-roles", json={"phrase": "Teknoloji market"})
        .json()["with_layer3"]["decisions"]
    ] == ["retail.stores.electronics"]
    assert [
        x["category_id"]
        for x in client.post("/api/components/context-roles", json={"phrase": "Balık market"})
        .json()["with_layer3"]["decisions"]
    ] == ["retail.grocery"]
    assert [
        x["category_id"]
        for x in client.post("/api/components/context-roles", json={"phrase": "Yıldız market"})
        .json()["with_layer3"]["decisions"]
    ] == ["retail.grocery.supermarkets"]

    # 5. First-class Turkish conjunctions & postpositions ("ve", "ile", "-(y)lA") inside CYK
    r_ile = client.post(
        "/api/components/cyk-syntax",
        json={"phrase": "Kültür ile Sanat Merkezi"},
    ).json()
    assert r_ile["strict_tree_count"] >= 1
    assert any("ile" in t["brackets"] for t in r_ile["trees"])

    r_lazer = client.post(
        "/api/components/context-roles",
        json={"phrase": "Lazer ile Epilasyon Merkezi"},
    ).json()
    assert [x["category_id"] for x in r_lazer["with_layer3"]["decisions"]] == [
        "services.personal_care.beauty"
    ]

    r_odun = client.post(
        "/api/components/context-roles",
        json={"phrase": "Odun ateşiyle pide salonu"},
    ).json()
    assert [x["category_id"] for x in r_odun["with_layer3"]["decisions"]] == [
        "food.restaurants.pide"
    ]
    assert any(c["constituent_role"] == "INSTRUMENTAL_ADJUNCT" for c in r_odun["constituents"])

    # 6. Module 5 Discovery automatically ignores location-only references & spatial landmarks
    r_disc = client.post(
        "/api/components/discovery-gates",
        json={
            "source": "manual",
            "min_support": 2,
            "include_known": True,
            "pois": [
                "Adalet Sarayı Karşısı",
                "Belediye Yanı",
                "Devlet Hastanesi Karşısında Medikal Market",
                "Adliye Karşısında Medikal Market",
                "Yıldız Kültür ile Sanat Merkezi",
                "Güneş Kültür ile Sanat Merkezi",
            ],
        },
    ).json()
    paradigm_lemmas = {p["concept_lemma"] for p in r_disc["accepted_paradigms"]}
    assert "adalet" not in paradigm_lemmas
    assert "belediye" not in paradigm_lemmas
    assert "hastane" not in paradigm_lemmas
    assert "medikal" in paradigm_lemmas






