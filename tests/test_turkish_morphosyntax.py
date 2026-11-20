"""Unit tests for the 4-layer Turkish morpho-syntactic & lexical engine."""

from poi_classifier.domain.turkish_morphosyntax import (
    DEFAULT_TURKISH_MORPHOSYNTAX,
    MorphotacticAndSenseScorer,
    RootEntry,
    RootFirstMorphemeSegmenter,
    RootLexicon,
    build_default_morphosyntax_resolver,
)
from poi_classifier.hierarchy.evidence_classifier import KnowledgeGuidedHybridInducer
from poi_classifier.models import POI


def test_root_first_lattice_generates_don_and_dondurma_without_phantom_roots() -> None:
    segmenter = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper.segmenter

    # Pure Layer-1 guarantee: strictly unique surface chains, zero function duplication
    segs_ci = segmenter.segment_word("dondurmacı")
    chains_ci = [s.format_chain() for s in segs_ci]
    assert chains_ci == ["don + -dur + -ma + -cı", "dondurma + -cı"]

    segs_cilar = segmenter.segment_word("dondurmacılar")
    chains_cilar = [s.format_chain() for s in segs_cilar]
    assert chains_cilar == ["don + -dur + -ma + -cı + -lar", "dondurma + -cı + -lar"]

    # Pure-ASCII input also produces unique Turkish-restored chains (no -cı/-ci/-çı/-çi dupes)
    segs_ascii = segmenter.segment_word("Dondurmaci")
    assert [s.format_chain() for s in segs_ascii] == [
        "don + -dur + -ma + -cı",
        "dondurma + -cı",
    ]

    segs = segmenter.segment_word("dondurmacısı")
    roots = {s.root_entry.lemma for s in segs}
    chains = [s.format_chain() for s in segs]
    assert "don" in roots
    assert "dondurma" in roots
    assert "dondur" not in roots
    assert chains == ["don + -dur + -ma + -cı + -sı", "dondurma + -cı + -sı"]

    # Pronominal-n surface chain ("caddesinde" -> cadde + -si + -nde)
    cadde_segs = segmenter.segment_word("caddesinde")
    assert [s.format_chain() for s in cadde_segs] == ["cadde + -si + -nde"]

    # Phantom roots like "sin" must never be produced for "sinema"
    sinema_segs = segmenter.segment_word("sinema")
    assert [s.format_chain() for s in sinema_segs] == ["sinema"]


def test_pure_layer1_surface_split_and_layer2_disambiguation_for_yapmamali() -> None:
    segmenter = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper.segmenter
    scorer = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper.scorer

    # Layer 1 is function-agnostic: emits ONLY the 2 valid surface chains
    segs = segmenter.segment_word("yapmamalı")
    assert [s.format_chain() for s in segs] == [
        "yap + -ma + -malı",
        "yap + -ma + -ma + -lı",
    ]

    # Layer 2 expands grammatical functions and ranks NEGATION + NECESSITATIVE #1
    hyps = scorer.score_segmentations(segs)
    assert hyps
    top = hyps[0]
    assert top.format_chain(include_functions=True) == (
        "yap[VERB] + -ma[NEGATION] + -malı[NECESSITATIVE]"
    )
    assert top.combined_word_prob > 0.85
    assert top.effective_pos == "VERB"

    # Syntactically conceivable marginal branch (yap-ma[NEG]-ma[VN]-lı[WITH_ATTR]) stays low
    marginal = [
        h
        for h in hyps
        if [a.function for a in h.applied_suffixes]
        == ["NEGATION", "VERBAL_NOUN", "WITH_ATTR"]
    ]
    assert len(marginal) == 1
    assert 0.0 < marginal[0].combined_word_prob < 0.15

    # Double negation (NEG -> NEG -> WITH_ATTR) and VN -> NECESSITATIVE collapse near 0
    invalid = [
        h
        for h in hyps
        if [a.function for a in h.applied_suffixes]
        in (
            ["NEGATION", "NEGATION", "WITH_ATTR"],
            ["VERBAL_NOUN", "NECESSITATIVE"],
            ["VERBAL_NOUN", "NEGATION", "WITH_ATTR"],
        )
    ]
    assert len(invalid) == 3
    assert all(h.combined_word_prob < 0.005 for h in invalid)


def test_dynamic_custom_root_registration() -> None:
    lexicon = RootLexicon()
    lexicon.register_root(
        RootEntry(
            surface="ğir",
            lemma="ğir",
            pos="VERB",
            head_role="DOMAIN_MODIFIER",
        )
    )
    lexicon.register_root(
        RootEntry(
            surface="yap",
            lemma="yap",
            pos="VERB",
            head_role="DOMAIN_MODIFIER",
        )
    )
    lexicon.register_root(
        RootEntry(
            surface="su",
            lemma="su",
            pos="NOUN",
            head_role="DOMAIN_MODIFIER",
        )
    )
    # Homonymous root sharing the same surface with two POS tags
    lexicon.register_root(
        RootEntry(
            surface="gül",
            lemma="gül",
            pos="NOUN",
            head_role="DOMAIN_MODIFIER",
        )
    )
    lexicon.register_root(
        RootEntry(
            surface="gül",
            lemma="gül",
            pos="VERB",
            head_role="DOMAIN_MODIFIER",
        )
    )

    segmenter = RootFirstMorphemeSegmenter(lexicon)
    scorer = MorphotacticAndSenseScorer()

    # Layer 1 sees only surface suffix ("mek"); Layer 2 assigns INFINITIVE
    gir_segs = segmenter.segment_word("ğirmek")
    assert len(gir_segs) == 1
    assert gir_segs[0].root_entry.lemma == "ğir"
    assert [s.surface for s in gir_segs[0].suffixes] == ["mek"]
    gir_hyps = scorer.score_segmentations(gir_segs)
    assert [a.function for a in gir_hyps[0].applied_suffixes] == ["INFINITIVE"]

    # Homonymous root "gül" yields ONE surface chain in Layer 1, expanded by POS in Layer 2
    gulme_segs = segmenter.segment_word("gülme")
    assert [s.format_chain() for s in gulme_segs] == ["gül + -me"]
    gulme_hyps = scorer.score_segmentations(gulme_segs)
    assert gulme_hyps[0].root_entry.pos == "VERB"
    noun_gulme = [h for h in gulme_hyps if h.root_entry.pos == "NOUN"]
    assert noun_gulme and all(h.morphotactic_prob <= 0.01 for h in noun_gulme)

    yap_hyps = scorer.score_word_lattice("yapmak", segmenter)
    assert yap_hyps and yap_hyps[0].morphotactic_prob >= 0.9

    # "su"[NOUN] + "-mak"[INFINITIVE] is morphotactically invalid
    su_hyps = scorer.score_word_lattice("sumak", segmenter)
    assert su_hyps
    assert su_hyps[0].morphotactic_prob <= 0.01


def test_morphotactic_scorer_penalizes_negation_before_agentive() -> None:
    wrapper = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper
    hyps = wrapper.process_word_with_fallback("dondurmacı")
    assert hyps

    # Lexicalized NOUN("dondurma") + -cı wins
    top = hyps[0]
    assert top.root_entry.lemma == "dondurma"
    assert top.sense is not None and top.sense.sense_id == "SENSE_ICE_CREAM"
    assert top.combined_word_prob > 0.50
    assert top.format_chain(include_functions=True) == "dondurma[NOUN] + -cı[AGENTIVE]"

    # NEGATION(-ma) -> AGENTIVE(-cı) is penalized to near zero in Layer 2
    neg_hyps = [
        h
        for h in hyps
        if any(a.function == "NEGATION" for a in h.applied_suffixes)
    ]
    assert neg_hyps
    assert all(h.combined_word_prob < 0.02 for h in neg_hyps)

    # VERBAL_NOUN(-ma) -> AGENTIVE(-cı) survives as a plausible secondary branch
    vn_hyps = [
        h
        for h in hyps
        if any(a.function == "VERBAL_NOUN" for a in h.applied_suffixes)
    ]
    assert vn_hyps and vn_hyps[0].combined_word_prob > 0.10
    assert vn_hyps[0].format_chain(include_functions=True) == (
        "don[VERB] + -dur[CAUSATIVE] + -ma[VERBAL_NOUN] + -cı[AGENTIVE]"
    )

    # Context conditioning: "Soğuk Hava Dondurma Tesisi" shifts to industrial sense
    industrial = DEFAULT_TURKISH_MORPHOSYNTAX.analyze_phrase(
        "Soğuk Hava Dondurma Tesisi"
    )
    dondurma_tok = industrial.tokens[2]
    assert dondurma_tok.selected_hypothesis is not None
    assert dondurma_tok.selected_hypothesis.sense is not None
    assert (
        dondurma_tok.selected_hypothesis.sense.concept_id
        == "services.business.industrial"
    )


def test_compound_np_concrete_head_suppresses_left_institution() -> None:
    inducer = KnowledgeGuidedHybridInducer(min_dynamic_support=None)

    d_museum = inducer.classify_poi(POI(id="m1", name="İş Bankası Müzesi"))
    assert [d.category_path for d in d_museum] == [
        ("Kültür", "Müzeler ve Tarihi Mekanlar", "Müzeler")
    ]

    d_atm = inducer.classify_poi(
        POI(id="m2", name="DenizBank Universal Aksaray Hastanesi ATM")
    )
    assert all(d.category_path[0] == "Hizmetler" for d in d_atm)
    assert all("Hastaneler" not in d.category_path for d in d_atm)


def test_compound_np_transparent_container_head_promotes_left_domain_modifier() -> None:
    inducer = KnowledgeGuidedHybridInducer(min_dynamic_support=None)

    d_ins = inducer.classify_poi(
        POI(id="m3", name="CRN Sigorta Aracılık Hizmetleri Limited Şirketi")
    )
    assert [d.category_path for d in d_ins] == [
        ("Hizmetler", "Finans ve Hukuk", "Sigorta Acenteleri")
    ]

    analysis = DEFAULT_TURKISH_MORPHOSYNTAX.analyze_phrase(
        "CRN Sigorta Aracılık Hizmetleri Limited Şirketi"
    )
    roles = {t.raw_token: t.phrase_role for t in analysis.tokens}
    assert roles["Limited"] == "PEELED_LEGAL_SHELL"
    assert roles["Şirketi"] == "PEELED_LEGAL_SHELL"
    assert roles["Hizmetleri"] == "TRANSPARENT_CONTAINER_HEAD"
    assert roles["Sigorta"] == "GOVERNING_DOMAIN_MODIFIER"


def test_compound_np_preserves_same_branch_subtype_modifiers() -> None:
    inducer = KnowledgeGuidedHybridInducer(min_dynamic_support=None)

    d_fish = inducer.classify_poi(POI(id="m4", name="Balık Restoranı"))
    assert [d.category_path for d in d_fish] == [
        ("Yeme & İçme", "Restoranlar", "Balık Restoranları")
    ]

    d_hs = inducer.classify_poi(POI(id="m5", name="Kızılcahamam Anadolu Lisesi"))
    assert [d.category_path for d in d_hs] == [
        ("Eğitim", "Okullar", "Liseler", "Anadolu Liseleri")
    ]

    # Coordinated multi-venue names ("Market & Cafe") remain dual-headed
    d_coord = inducer.classify_poi(POI(id="m6", name="Altınoğlu Market&Cafe"))
    roots = {d.category_path[0] for d in d_coord}
    assert "Alışveriş" in roots and "Yeme & İçme" in roots


def test_typo_fallback_recovers_distance1_roots() -> None:
    wrapper = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper

    # Clean word uses fast path (not typo-corrected)
    clean_hyps = wrapper.process_word_with_fallback("bankası")
    assert clean_hyps
    assert clean_hyps[0].segmentation.is_typo_corrected is False
    assert clean_hyps[0].segmentation.root_entry.lemma == "banka"

    # Typo word "Bsnkası" is recovered via Layer-4 Trie distance-1 -> "bankası"
    typo_hyps = wrapper.process_word_with_fallback("Bsnkası")
    assert typo_hyps
    assert typo_hyps[0].segmentation.is_typo_corrected is True
    assert typo_hyps[0].segmentation.root_entry.lemma == "banka"

    inducer = KnowledgeGuidedHybridInducer(min_dynamic_support=None)
    d_typo = inducer.classify_poi(POI(id="m7", name="Türkiye İş Bsnkası"))
    assert d_typo
    assert d_typo[0].category_path[:3] == ("Hizmetler", "Finans ve Hukuk", "Bankalar")
    assert any("Typo-corrected" in ev.reason for ev in d_typo[0].evidence)


def test_consonant_lenition_and_proper_name_context_disambiguation() -> None:
    resolver = build_default_morphosyntax_resolver()
    seg_kebap = resolver.wrapper.segmenter.segment_word("kebabı")
    assert any(s.root_entry.lemma == "kebap" for s in seg_kebap)

    seg_sokak = resolver.wrapper.segmenter.segment_word("sokağı")
    assert any(s.root_entry.lemma == "sokak" for s in seg_sokak)

    inducer = KnowledgeGuidedHybridInducer(min_dynamic_support=None)
    d_savas = inducer.classify_poi(POI(id="m8", name="Savaş Erkek Kuaförü"))
    assert [d.category_path for d in d_savas] == [
        ("Hizmetler", "Kişisel Bakım", "Kuaförler ve Berberler", "Erkek Berberleri")
    ]


def test_algorithmic_vowel_drop_directional_elision_and_accusative() -> None:
    segmenter = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper.segmenter
    scorer = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper.scorer

    # 1. Vowel drop ("şehrinde") yields both POSSESSIVE_3SG + -nde and POSSESSIVE_2SG + -de
    sehrinde_segs = segmenter.segment_word("şehrinde")
    assert [s.format_chain() for s in sehrinde_segs] == [
        "şehir + -i + -nde",
        "şehir + -in + -de",
    ]
    sehrinde_hyps = scorer.score_segmentations(sehrinde_segs)
    valid_top = {
        h.format_chain(include_functions=True)
        for h in sehrinde_hyps
        if h.combined_word_prob > 0.20
    }
    assert "şehir[NOUN] + -i[POSSESSIVE_3SG] + -nde[LOCATIVE]" in valid_top
    assert "şehir[NOUN] + -in[POSSESSIVE_2SG] + -de[LOCATIVE]" in valid_top
    gen_loc = [
        h
        for h in sehrinde_hyps
        if [a.function for a in h.applied_suffixes] == ["GENITIVE", "LOCATIVE"]
    ]
    assert gen_loc and all(h.combined_word_prob < 0.01 for h in gen_loc)

    # Other core vowel-drop & lenited-syncope nouns
    for inflected, expected_chain in (
        ("burnu", "burun + -u"),
        ("ağzı", "ağız + -ı"),
        ("aklı", "akıl + -ı"),
        ("kaybı", "kayıp + -ı"),
        ("ömrü", "ömür + -ü"),
        ("vakfı", "vakıf + -ı"),
    ):
        assert expected_chain in [s.format_chain() for s in segmenter.segment_word(inflected)]

    # 2. Algorithmic vowel drop on brand-new dynamically registered unseen roots
    custom_lex = RootLexicon()
    for unseen in ("nesil", "hüküm", "zehir", "kutup"):
        custom_lex.register_root(
            RootEntry(
                surface=unseen,
                lemma=unseen,
                pos="NOUN",
                head_role="DOMAIN_MODIFIER",
            )
        )
    custom_seg = RootFirstMorphemeSegmenter(custom_lex)
    assert [s.format_chain() for s in custom_seg.segment_word("neslinde")] == [
        "nesil + -i + -nde",
        "nesil + -in + -de",
    ]
    assert [s.format_chain() for s in custom_seg.segment_word("hükmü")] == ["hüküm + -ü"]
    assert [s.format_chain() for s in custom_seg.segment_word("zehre")] == ["zehir + -e"]
    assert [s.format_chain() for s in custom_seg.segment_word("kutbu")] == ["kutup + -u"]

    # 3. Buffer -(y)I accusative & -(s)I + -nI accusative ("arabayı", "arabasını")
    arabayi_segs = segmenter.segment_word("arabayı")
    assert "araba + -yı" in [s.format_chain() for s in arabayi_segs]
    arabayi_hyps = scorer.score_segmentations(arabayi_segs)
    assert arabayi_hyps[0].format_chain(include_functions=True) == "araba[NOUN] + -yı[ACCUSATIVE]"

    arabasini_segs = segmenter.segment_word("arabasını")
    assert "araba + -sı + -nı" in [s.format_chain() for s in arabasini_segs]
    arabasini_hyps = scorer.score_segmentations(arabasini_segs)
    assert (
        arabasini_hyps[0].format_chain(include_functions=True)
        == "araba[NOUN] + -sı[POSSESSIVE_3SG] + -nı[ACCUSATIVE]"
    )

    # 4. Directional elision ("içeride" vs "içerde") with Layer-2 disambiguation over verb "içer-"
    for form, expected_l2 in (
        ("içeride", "içeri[NOUN] + -de[LOCATIVE]"),
        ("içerde", "içeri[NOUN] + -de[LOCATIVE]"),
        ("içerden", "içeri[NOUN] + -den[ABLATIVE]"),
    ):
        segs = segmenter.segment_word(form)
        assert expected_l2.replace("[NOUN]", "").replace("[LOCATIVE]", "").replace("[ABLATIVE]", "") in [
            s.format_chain() for s in segs
        ]
        hyps = scorer.score_segmentations(segs)
        assert hyps[0].format_chain(include_functions=True) == expected_l2
    assert "içeri" in [s.format_chain() for s in segmenter.segment_word("içeri")]
    assert "içeri + -si" in [s.format_chain() for s in segmenter.segment_word("içerisi")]

    # 5. Vowel harmony check ("kelebekler" valid vs "kelebeklar" empty)
    assert [s.format_chain() for s in segmenter.segment_word("kelebekler")] == [
        "kelebek + -ler"
    ]
    assert segmenter.segment_word("kelebeklar") == []


def test_zemberek_full_dictionary_phonology_doubling_and_inverse_harmony() -> None:
    lexicon = DEFAULT_TURKISH_MORPHOSYNTAX.lexicon
    segmenter = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper.segmenter
    scorer = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper.scorer

    # Full Zemberek root lexicon is loaded (> 20,000 unique Turkish roots)
    assert len(lexicon.all_root_surfaces()) > 20_000

    # Inverse harmony ([A:InverseHarmony]): saat -> saati/saatler, petrol -> petrolü, alkol -> alkolsüz, kalp -> kalbi
    assert [s.format_chain() for s in segmenter.segment_word("saati")] == ["saat + -i"]
    assert [s.format_chain() for s in segmenter.segment_word("saatler")] == ["saat + -ler"]
    assert [s.format_chain() for s in segmenter.segment_word("petrolü")] == ["petrol + -ü"]
    assert [s.format_chain() for s in segmenter.segment_word("alkolsüz")] == ["alkol + -süz"]
    assert "kalp + -i" in [s.format_chain() for s in segmenter.segment_word("kalbi")]
    assert [s.format_chain() for s in segmenter.segment_word("harfi")] == ["harf + -i"]

    # Consonant doubling ([A:Doubling]): hak -> hakkı, sır -> sırrı, af -> affı, tıp -> tıbbı
    assert [s.format_chain() for s in segmenter.segment_word("hakkı")] == ["hak + -ı"]
    assert [s.format_chain() for s in segmenter.segment_word("sırrı")] == ["sır + -ı"]
    assert [s.format_chain() for s in segmenter.segment_word("affı")] == ["af + -ı"]
    assert [s.format_chain() for s in segmenter.segment_word("tıbbı")] == ["tıp + -ı"]

    # Pure-ASCII POI tokens ("Muzesi", "Kuaforu") still resolve to Turkish roots despite "muz" in dict
    assert [s.format_chain() for s in segmenter.segment_word("Muzesi")] == ["müze + -si"]
    assert scorer.score_word_lattice("Muzesi", segmenter)[0].root_entry.lemma == "müze"
    assert [s.format_chain() for s in segmenter.segment_word("Kuaforu")] == ["kuaför + -ü"]


def test_abbreviation_guard_and_atmamali_with_optional_atma_root() -> None:
    segmenter = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper.segmenter
    scorer = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper.scorer

    # Standalone "ATM" works, while "atmamalı" is NOT hijacked by abbreviation "atm"
    assert [s.format_chain() for s in segmenter.segment_word("ATM")] == ["atm"]
    at_segs = segmenter.segment_word("atmamalı")
    assert [s.format_chain() for s in at_segs] == [
        "at + -ma + -malı",
        "at + -ma + -ma + -lı",
    ]
    at_hyps = scorer.score_segmentations(at_segs)
    assert at_hyps[0].format_chain(include_functions=True) == (
        "at[VERB] + -ma[NEGATION] + -malı[NECESSITATIVE]"
    )
    assert at_hyps[0].combined_word_prob > 0.85
    marginal = [
        h
        for h in at_hyps
        if h.root_entry.pos == "VERB"
        and [a.function for a in h.applied_suffixes]
        == ["NEGATION", "VERBAL_NOUN", "WITH_ATTR"]
    ]
    assert len(marginal) == 1 and marginal[0].combined_word_prob < 0.15

    # When a separate noun root "atma" IS in the lexicon, Layer 1 adds "atma" branches
    lex_with_atma = RootLexicon()
    lex_with_atma.register_root(
        RootEntry(surface="at", lemma="at", pos="VERB", head_role="DOMAIN_MODIFIER")
    )
    lex_with_atma.register_root(
        RootEntry(surface="atma", lemma="atma", pos="NOUN", head_role="DOMAIN_MODIFIER")
    )
    seg_with_atma = RootFirstMorphemeSegmenter(lex_with_atma)
    assert [s.format_chain() for s in seg_with_atma.segment_word("atmamalı")] == [
        "at + -ma + -malı",
        "at + -ma + -ma + -lı",
        "atma + -malı",
        "atma + -ma + -lı",
    ]
    hyps_with_atma = scorer.score_word_lattice("atmamalı", seg_with_atma)
    assert hyps_with_atma[0].format_chain(include_functions=True) == (
        "at[VERB] + -ma[NEGATION] + -malı[NECESSITATIVE]"
    )
    atma_noun_mali = [
        h
        for h in hyps_with_atma
        if h.root_entry.lemma == "atma" and h.applied_suffixes[0].function == "NECESSITATIVE"
    ]
    assert atma_noun_mali and all(h.morphotactic_prob <= 0.01 for h in atma_noun_mali)
