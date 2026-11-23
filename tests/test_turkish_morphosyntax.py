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
    assert chains_ci == [
        "do + -n + -dur + -ma + -cı",
        "don + -dur + -ma + -cı",
        "dondurma + -cı",
    ]
    assert len(chains_ci) == len(set(chains_ci))

    segs_cilar = segmenter.segment_word("dondurmacılar")
    chains_cilar = [s.format_chain() for s in segs_cilar]
    assert chains_cilar == [
        "do + -n + -dur + -ma + -cı + -lar",
        "don + -dur + -ma + -cı + -lar",
        "dondurma + -cı + -lar",
    ]

    # Pure-ASCII input also produces unique Turkish-restored chains (no -cı/-ci/-çı/-çi dupes)
    segs_ascii = segmenter.segment_word("Dondurmaci")
    assert [s.format_chain() for s in segs_ascii] == [
        "do + -n + -dur + -ma + -cı",
        "don + -dur + -ma + -cı",
        "dondurma + -cı",
    ]

    segs = segmenter.segment_word("dondurmacısı")
    roots = {s.root_entry.lemma for s in segs}
    chains = [s.format_chain() for s in segs]
    assert "don" in roots
    assert "dondurma" in roots
    assert "dondur" not in roots
    assert chains == [
        "do + -n + -dur + -ma + -cı + -sı",
        "don + -dur + -ma + -cı + -sı",
        "dondurma + -cı + -sı",
    ]

    # Pronominal-n surface chain ("caddesinde" -> cadde + -si + -nde; surface -si + -n + -de is crushed in Layer 2)
    cadde_segs = segmenter.segment_word("caddesinde")
    assert [s.format_chain() for s in cadde_segs] == [
        "cadde + -si + -nde",
        "cadde + -si + -n + -de",
    ]
    cadde_hyps = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper.scorer.score_segmentations(cadde_segs)
    assert cadde_hyps[0].format_chain(include_functions=True) == (
        "cadde[NOUN] + -si[POSSESSIVE_3SG] + -nde[LOCATIVE]"
    )
    assert cadde_hyps[0].combined_word_prob > 0.95

    # Phantom roots like "sin" must never be produced for "sinema"
    sinema_segs = segmenter.segment_word("sinema")
    assert [s.format_chain() for s in sinema_segs] == ["sinema"]


def test_pure_layer1_surface_split_and_layer2_disambiguation_for_yapmamali() -> None:
    segmenter = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper.segmenter
    scorer = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper.scorer

    # Layer 1 is function-agnostic: emits ONLY unique phonologically valid surface chains
    segs = segmenter.segment_word("yapmamalı")
    assert [s.format_chain() for s in segs] == [
        "yap + -ma + -malı",
        "yap + -ma + -ma + -lı",
        "yap + -ma + -m + -a + -lı",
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

    # 1. Vowel drop ("şehrinde") yields POSSESSIVE_3SG + -nde, POSSESSIVE_2SG + -de (and surface -i + -n + -de crushed in L2)
    sehrinde_segs = segmenter.segment_word("şehrinde")
    assert [s.format_chain() for s in sehrinde_segs] == [
        "şehir + -i + -nde",
        "şehir + -in + -de",
        "şehir + -i + -n + -de",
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
        "nesil + -i + -n + -de",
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
        "at + -ma + -m + -a + -lı",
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
        "at + -ma + -m + -a + -lı",
        "atma + -malı",
        "atma + -ma + -lı",
        "atma + -m + -a + -lı",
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


def test_syntactic_constituent_grouping_acronyms_locations_and_titled_compounds() -> None:
    resolver = DEFAULT_TURKISH_MORPHOSYNTAX
    inducer = KnowledgeGuidedHybridInducer(min_dynamic_support=None)

    # 1. Initialism / acronym grouping ("E.M.L. Koleji")
    eml = resolver.analyze_phrase("E.M.L. Koleji")
    assert [(c.decomposition, c.constituent_role) for c in eml.constituents] == [
        ("E.M.L.", "PROPER_ACRONYM"),
        ("kolej + -i", "CONCEPT_HEAD"),
    ]

    # 2. Post-head location qualifiers do not block concrete head resolution
    hotel = resolver.analyze_phrase("Radisson Blu Hotel Ankara Cankaya")
    assert [(c.decomposition, c.constituent_role) for c in hotel.constituents] == [
        ("Radisson Blu", "PROPER_ENTITY"),
        ("hotel", "CONCEPT_HEAD"),
        ("Ankara Cankaya", "LOCATION_QUALIFIER"),
    ]
    assert hotel.tokens[2].phrase_role == "PRIMARY_CONCRETE_HEAD"
    hotel_decs = inducer.classify_poi(POI(id="h1", name="Radisson Blu Hotel Ankara Cankaya"))
    assert [d.category_path for d in hotel_decs] == [("Konaklama", "Oteller")]

    # 3. Honorific title + person name + compound concept head ("Dr Behcet uz çocuk vakfı")
    vakif = resolver.analyze_phrase("Dr Behcet uz çocuk vakfı")
    assert [(c.decomposition, c.constituent_role) for c in vakif.constituents] == [
        ("Dr [Ünvan] · Behcet uz", "TITLED_PERSON"),
        ("çocuk + vakıf + -ı", "COMPOUND_CONCEPT_HEAD"),
    ]
    vakif_decs = inducer.classify_poi(POI(id="v1", name="Dr Behcet uz çocuk vakfı"))
    assert [d.category_path for d in vakif_decs] == [
        ("Kamu ve Yerel Yönetim", "Kamu Hizmetleri", "Federasyon ve Dernekler")
    ]
    assert all(d.category_path[0] != "Sağlık" for d in vakif_decs)

    # 4. Trailing location preserves left-side possessor suppression ("İş Bankası Müzesi Ankara Çankaya")
    museum = resolver.analyze_phrase("İş Bankası Müzesi Ankara Çankaya")
    assert [(c.decomposition, c.constituent_role) for c in museum.constituents] == [
        ("iş + banka + -sı", "SUPPRESSED_POSSESSOR_MODIFIER"),
        ("müze + -si", "CONCEPT_HEAD"),
        ("Ankara Çankaya", "LOCATION_QUALIFIER"),
    ]
    museum_decs = inducer.classify_poi(POI(id="m_ank", name="İş Bankası Müzesi Ankara Çankaya"))
    assert [d.category_path for d in museum_decs] == [
        ("Kültür", "Müzeler ve Tarihi Mekanlar", "Müzeler")
    ]

    # 5. Legal acronym tail ("A.Ş.") is peeled cleanly
    corp = resolver.analyze_phrase("Anadolu Tarım A.Ş.")
    assert corp.constituents[-1].decomposition == "A.Ş."
    assert corp.constituents[-1].constituent_role == "PEELED_LEGAL_SHELL"

    # 6. Industrial factory compound head + cross-sector suppression ("Çaykur Çiftlik Çay Fabrikası")
    cay = resolver.analyze_phrase("Çaykur Çiftlik Çay Fabrikası")
    assert [(c.decomposition, c.constituent_role) for c in cay.constituents] == [
        ("Çaykur", "PROPER_ENTITY"),
        ("çiftlik", "SUPPRESSED_POSSESSOR_MODIFIER"),
        ("çay + fabrika + -sı", "COMPOUND_CONCEPT_HEAD"),
    ]
    cay_decs = inducer.classify_poi(POI(id="cay1", name="Çaykur Çiftlik Çay Fabrikası"))
    assert [d.category_path for d in cay_decs] == [
        ("Hizmetler", "İş, İnşaat ve Sanayi", "Sanayi ve Üretim")
    ]
    assert cay_decs[0].confidence >= 0.90
    assert all("Tarım ve Hayvancılık" not in d.category_path for d in cay_decs)


def test_compositional_tamlama_resolution_for_tea_garden_turf_and_nested_possessor() -> None:
    resolver = DEFAULT_TURKISH_MORPHOSYNTAX
    inducer = KnowledgeGuidedHybridInducer(min_dynamic_support=None)

    # 1. "Akköy Park Çay Bahçesi": "Park" is suppressed before "Çay Bahçesi" compound head
    akkoy = resolver.analyze_phrase("Akköy Park Çay Bahçesi")
    assert [(c.decomposition, c.constituent_role) for c in akkoy.constituents] == [
        ("Akköy", "PROPER_ENTITY"),
        ("park", "SUPPRESSED_POSSESSOR_MODIFIER"),
        ("çay + bahçe + -si", "COMPOUND_CONCEPT_HEAD"),
    ]
    akkoy_decs = inducer.classify_poi(POI(id="t1", name="Akköy Park Çay Bahçesi"))
    assert [d.category_path for d in akkoy_decs] == [
        ("Yeme & İçme", "Kafe ve Çay Mekanları", "Çay Bahçeleri")
    ]

    # 2. "Hasanoğlu Çay Bahçesi": zero UNRESOLVED tokens; compound explanation attached
    hasan = resolver.analyze_phrase("Hasanoğlu Çay Bahçesi")
    assert [(c.decomposition, c.constituent_role) for c in hasan.constituents] == [
        ("Hasanoğlu", "PROPER_ENTITY"),
        ("çay + bahçe + -si", "COMPOUND_CONCEPT_HEAD"),
    ]
    assert "Belirtisiz isim tamlaması" in hasan.constituents[1].explanation

    # 3. "Hamsici Hüseyin": specialist agentive derivation with food role explanation
    hamsi = resolver.analyze_phrase("Hamsici Hüseyin")
    assert [(c.decomposition, c.constituent_role) for c in hamsi.constituents] == [
        ("hamsi + -ci", "CONCEPT_HEAD"),
        ("Hüseyin", "PROPER_ENTITY"),
    ]
    assert "Uzmanlık türetimi" in hamsi.constituents[0].explanation

    # 4. "Balık Lokantası": same-branch modifier merged into possessive compound head
    balik = resolver.analyze_phrase("Balık Lokantası")
    assert [(c.decomposition, c.constituent_role) for c in balik.constituents] == [
        ("balık + lokanta + -sı", "COMPOUND_CONCEPT_HEAD"),
    ]

    # 5. "Güneyler Halı Saha": "halı" does not trigger carpet/furniture store; turf pitch wins
    saha = resolver.analyze_phrase("Güneyler Halı Saha")
    assert [(c.decomposition, c.constituent_role) for c in saha.constituents] == [
        ("Güneyler", "PROPER_ENTITY"),
        ("halı + saha", "COMPOUND_CONCEPT_HEAD"),
    ]
    saha_decs = inducer.classify_poi(POI(id="t5", name="Güneyler Halı Saha"))
    assert [d.category_path for d in saha_decs] == [
        ("Spor ve Açık Alan", "Spor Tesisleri", "Halı Sahalar")
    ]
    assert all(d.category_path[0] != "Alışveriş" for d in saha_decs)

    # 6. "İş Bankası Müzesi": inner possessor compound merged as suppressed institution
    isbank_museum = resolver.analyze_phrase("İş Bankası Müzesi")
    assert [(c.decomposition, c.constituent_role) for c in isbank_museum.constituents] == [
        ("iş + banka + -sı", "SUPPRESSED_POSSESSOR_MODIFIER"),
        ("müze + -si", "CONCEPT_HEAD"),
    ]


def test_turkish_concept_discovery_engine_discovers_compounds_and_recovers_typos() -> None:
    from poi_classifier.domain.concept_discovery import (
        SeedConceptDefinition,
        TurkishConceptDiscoveryEngine,
    )

    corpus = [
        POI(id="p1", name="Güzelyalı Çay Bahçesi"),
        POI(id="p2", name="Kentpark Çay Bahçesi"),
        POI(id="p3", name="Hasanoğlu Çay Bahcesi"),
        POI(id="p4", name="Çankaya Futbol Sahası"),
        POI(id="p5", name="Gölbaşı Futbol Sahası"),
        POI(id="p6", name="Belediye Futbol Sahasi"),
        POI(id="p7", name="Hamsici Hüseyin"),
        POI(id="p8", name="Karadeniz Hamsici Ali"),
        POI(id="p9", name="İş Bankası Müzesi"),
        POI(id="p10", name="Kadıköy Pilates Stüdyosu"),
        POI(id="p11", name="Moda Pilates Studyosu"),
    ]

    engine = TurkishConceptDiscoveryEngine()
    proposals = engine.discover_concepts(corpus, min_support=2)
    by_label = {p.canonical_label: p for p in proposals}

    futbol = by_label["Futbol Sahası"]
    assert futbol.morphosyntactic_chain == "futbol + saha + -sı"
    assert futbol.construction_type == "possessive_compound"
    assert futbol.support == 3
    assert futbol.typo_recovered_count >= 1
    assert futbol.suggested_concept_id == "sports_outdoors.facilities.turf"

    cay = by_label["Çay Bahçesi"]
    assert cay.morphosyntactic_chain == "çay + bahçe + -si"
    assert cay.construction_type == "possessive_compound"
    assert cay.support == 3
    assert cay.typo_recovered_count >= 1
    assert cay.suggested_concept_id == "food.cafe.tea_gardens"

    hamsici = by_label["Hamsici"]
    assert hamsici.morphosyntactic_chain == "hamsi + -ci"
    assert hamsici.construction_type == "agentive_specialist"
    assert hamsici.support == 2

    pilates = by_label["Pilates Stüdyosu"]
    assert pilates.is_novel_discovery is True
    assert pilates.suggested_concept_id == "sports_outdoors.facilities.gyms"

    # Suppressed possessor "İş Bankası" must NEVER be proposed as the venue category of the museum
    assert "İş Bankası" not in by_label

    # Custom user seed concept support
    custom_engine = TurkishConceptDiscoveryEngine(
        custom_concepts=(
            SeedConceptDefinition(
                concept_id="food.drinks.boza",
                label="Bozacılar",
                keywords=("boza salonu",),
                parent_id="food",
            ),
        )
    )
    boza_props = custom_engine.discover_concepts(
        [POI(id="b1", name="Vefa Boza Salonu"), POI(id="b2", name="tarihi Boza Salonu")],
        min_support=2,
    )
    boza = next(p for p in boza_props if p.canonical_label == "Boza Salonu")
    assert boza.suggested_concept_id == "food.drinks.boza"
    assert boza.is_novel_discovery is False


def test_hava_dondurma_tesisi_prefilters_unbound_head_and_emits_two_structural_branches() -> None:
    analysis = DEFAULT_TURKISH_MORPHOSYNTAX.analyze_phrase("Hava Dondurma Tesisi")
    assert len(analysis.parse_branches) == 2
    by_kind = {b.branch_kind: b for b in analysis.parse_branches}

    assert set(by_kind.keys()) == {"full_compound", "entity_plus_compound"}

    b_full = by_kind["full_compound"]
    assert "hava dondurma tesisi" in b_full.candidate_patterns
    assert "dondurma tesisi" in b_full.candidate_patterns
    assert b_full.target_concept_id == "services.business.industrial"
    assert len(b_full.constituents) == 1
    assert b_full.constituents[0].constituent_role == "COMPOUND_CONCEPT_HEAD"

    b_ent_comp = by_kind["entity_plus_compound"]
    assert b_ent_comp.candidate_patterns == ("dondurma tesisi",)
    assert [c.constituent_role for c in b_ent_comp.constituents] == [
        "PROPER_ENTITY",
        "COMPOUND_CONCEPT_HEAD",
    ]
    assert b_ent_comp.constituents[0].raw_text == "Hava"
    assert b_ent_comp.constituents[1].raw_text == "Dondurma Tesisi"
    # Stage-2 evaluates both semantic readings over the bound tamlanan compound
    assert {
        "services.business.industrial",
        "food.bakery_dessert.patisserie",
    }.issubset(set(b_ent_comp.candidate_concept_ids))
    assert len(b_ent_comp.semantic_readings) == 2

    # Constituent grouping never leaves "Tesisi" dangling alone
    assert all(
        c.constituent_role != "TRANSPARENT_CONTAINER_HEAD"
        for c in analysis.constituents
    )


def test_multi_branch_concept_discovery_finds_shared_dondurma_tesisi_across_pois() -> None:
    from poi_classifier.domain.concept_discovery import TurkishConceptDiscoveryEngine

    corpus = [
        POI(id="d1", name="Hava Dondurma Tesisi"),
        POI(id="d2", name="Akdeniz Dondurma Tesisi"),
        POI(id="d3", name="Maraş Dondurma Tesisi"),
    ]
    engine = TurkishConceptDiscoveryEngine()
    proposals = engine.discover_concepts(corpus, min_support=2)
    by_label = {p.canonical_label: p for p in proposals}

    assert "Dondurma Tesisi" in by_label
    assert "Hava Dondurma Tesisi" not in by_label
    prop = by_label["Dondurma Tesisi"]
    assert prop.support == 3
    assert prop.left_context_diversity == 3
    assert prop.is_novel_discovery is True
    assert {"Sanayi ve Üretim", "Pastaneler"}.issubset(
        set(prop.possible_category_labels)
    )


def test_chained_nominal_compound_generates_tamlayan_tamlanan_branches() -> None:
    res3 = DEFAULT_TURKISH_MORPHOSYNTAX.analyze_phrase("çaykur çiftlik fabrikası")
    splits3 = {(b.tamlayan_text, b.tamlanan_text) for b in res3.parse_branches}
    assert splits3 == {
        ("çaykur", "çiftlik fabrikası"),
        ("çaykur çiftlik", "fabrikası"),
    }

    res4 = DEFAULT_TURKISH_MORPHOSYNTAX.analyze_phrase("çaykur çiftlik çay fabrikası")
    splits4 = {(b.tamlayan_text, b.tamlanan_text) for b in res4.parse_branches}
    assert splits4 == {
        ("çaykur", "çiftlik çay fabrikası"),
        ("çaykur çiftlik", "çay fabrikası"),
        ("çaykur çiftlik çay", "fabrikası"),
    }
    primary4 = next(b for b in res4.parse_branches if b.is_primary_branch)
    assert (primary4.tamlayan_text, primary4.tamlanan_text) == (
        "çaykur çiftlik",
        "çay fabrikası",
    )

    # Internal 3sg possessive ("Bankası") blocks ungrammatical "[İş] + [Bankası Müzesi]"
    res_bank = DEFAULT_TURKISH_MORPHOSYNTAX.analyze_phrase("İş Bankası Müzesi")
    assert [(b.tamlayan_text, b.tamlanan_text) for b in res_bank.parse_branches] == [
        ("İş Bankası", "Müzesi")
    ]


def test_formal_turkish_np_cyk_grammar_generates_complete_constituency_trees() -> None:
    # 1. 4-token Akköy Park Çay Bahçesi yields all 5 Catalan trees, ranking [[Akköy Park] [Çay Bahçesi]] #1
    akkoy = DEFAULT_TURKISH_MORPHOSYNTAX.analyze_phrase("Akköy Park Çay Bahçesi")
    akkoy_trees = {b.tree_brackets for b in akkoy.parse_branches}
    assert akkoy_trees == {
        "[[Akköy Park] [Çay Bahçesi]]",
        "[Akköy [Park [Çay Bahçesi]]]",
        "[Akköy [[Park Çay] Bahçesi]]",
        "[[[Akköy Park] Çay] Bahçesi]",
        "[[Akköy [Park Çay]] Bahçesi]",
    }
    top_akkoy = akkoy.parse_branches[0]
    assert top_akkoy.is_primary_branch is True
    assert top_akkoy.tree_brackets == "[[Akköy Park] [Çay Bahçesi]]"
    assert (top_akkoy.tamlayan_text, top_akkoy.tamlanan_text) == (
        "Akköy Park",
        "Çay Bahçesi",
    )
    assert [c.raw_text for c in top_akkoy.constituents] == [
        "Akköy Park",
        "Çay Bahçesi",
    ]

    # 2. Double-compound zincirleme tamlamalar (NP_POSS + NP_POSS) uniquely parse into 1 strict tree
    kultur = DEFAULT_TURKISH_MORPHOSYNTAX.analyze_phrase("İş Bankası Kültür Merkezi")
    assert [b.tree_brackets for b in kultur.parse_branches] == [
        "[[İş Bankası] [Kültür Merkezi]]"
    ]
    tip = DEFAULT_TURKISH_MORPHOSYNTAX.analyze_phrase("İstanbul Üniversitesi Tıp Fakültesi")
    assert [b.tree_brackets for b in tip.parse_branches] == [
        "[[İstanbul Üniversitesi] [Tıp Fakültesi]]"
    ]

    # 3. Türk Dil Kurumu Sözlüğü yields all 3 strict Turkish syntactic trees
    tdk = DEFAULT_TURKISH_MORPHOSYNTAX.analyze_phrase("Türk Dil Kurumu Sözlüğü")
    assert {b.tree_brackets for b in tdk.parse_branches} == {
        "[[Türk [Dil Kurumu]] Sözlüğü]",
        "[[[Türk Dil] Kurumu] Sözlüğü]",
        "[Türk [[Dil Kurumu] Sözlüğü]]",
    }

    # 4. Definite genitive compound (Ali Usta'nın Çay Bahçesi) fuses apostrophe-genitive
    #    and forbids ungrammatical "[[[Ali Usta'nın] Çay] Bahçesi]"
    ali = DEFAULT_TURKISH_MORPHOSYNTAX.analyze_phrase("Ali Usta'nın Çay Bahçesi")
    assert {b.tree_brackets for b in ali.parse_branches} == {
        "[[Ali Usta'nın] [Çay Bahçesi]]",
        "[Ali [Usta'nın [Çay Bahçesi]]]",
    }
    assert ali.parse_branches[0].tree_brackets == "[[Ali Usta'nın] [Çay Bahçesi]]"

    # 5. Clause-initial proper-name homograph ("Hakkı") & colloquial dropped-possessive fallback
    hakki = DEFAULT_TURKISH_MORPHOSYNTAX.analyze_phrase("Hakkı Usta Lokantası")
    assert {b.tree_brackets for b in hakki.parse_branches} == {
        "[[Hakkı Usta] Lokantası]",
        "[Hakkı [Usta Lokantası]]",
    }
    cafe = DEFAULT_TURKISH_MORPHOSYNTAX.analyze_phrase("Kadıköy Belediyesi Cafe")
    assert [b.tree_brackets for b in cafe.parse_branches] == [
        "[[Kadıköy Belediyesi] Cafe]"
    ]

    # 6. Turkish numeral + adjective modifier phrase ("5 boyutlu sinema")
    cin = DEFAULT_TURKISH_MORPHOSYNTAX.analyze_phrase("5 boyutlu sinema")
    assert cin.parse_branches[0].tree_brackets == "[[5 boyutlu] sinema]"


def test_distributional_cyk_pattern_discovery_with_accessor_variety_and_common_word_guard() -> None:
    from poi_classifier.domain.concept_discovery import TurkishConceptDiscoveryEngine

    engine = TurkishConceptDiscoveryEngine()

    # 1. Without a second unrelated right continuation, "Soğuk" must NOT be falsely proposed;
    #    only "Soğuk Hava Dondurma" (R=2: Tesisi, Hizmetleri) emerges as domain_modifier_pattern.
    c_mod = [
        POI(id="s1", name="Soğuk Hava Dondurma Tesisi"),
        POI(id="s2", name="Soğuk Hava Dondurma Hizmetleri"),
    ]
    props_mod = engine.discover_distributional_patterns(c_mod, min_support=2)
    by_key_mod = {p.pattern_key: p for p in props_mod}
    assert "domain_modifier_pattern:soğuk hava dondurma" in by_key_mod
    assert by_key_mod["domain_modifier_pattern:soğuk hava dondurma"].right_accessor_variety == 2
    assert "proper_entity_candidate:soğuk" not in by_key_mod

    # 2. Adding "Soğuk Ticari Hizmetler" raises "Soğuk"'s right accessor variety to 2 (hava, ticari),
    #    surfacing it for expert review WITH the Lexical Common-Word Guard warning.
    c_guard = [*c_mod, POI(id="s3", name="Soğuk Ticari Hizmetler")]
    props_guard = engine.discover_distributional_patterns(c_guard, min_support=2)
    by_key_guard = {p.pattern_key: p for p in props_guard}
    assert "proper_entity_candidate:soğuk" in by_key_guard
    soguk = by_key_guard["proper_entity_candidate:soğuk"]
    assert soguk.is_common_dictionary_word is True
    assert soguk.requires_expert_review is True
    assert soguk.confidence <= 0.60
    assert "Sözlük Kelimesi Freni" in soguk.expert_review_note

    # 3. Venue concepts ("Çay Ocağı", "5 Boyutlu Sinema") and OOV brands ("Çaykur")
    c_mixed = [
        POI(id="v1", name="Güzelyalı Çay Ocağı"),
        POI(id="v2", name="Esnaf Çay Ocağı"),
        POI(id="v3", name="Forum 5 Boyutlu Sinema"),
        POI(id="v4", name="Optimum 5 Boyutlu Sinema"),
        POI(id="v5", name="Çaykur Çiftlik Fabrikası"),
        POI(id="v6", name="Çaykur Çay Fabrikası"),
    ]
    props_mixed = engine.discover_distributional_patterns(c_mixed, min_support=2)
    by_key_mixed = {p.pattern_key: p for p in props_mixed}
    assert "venue_concept:çay ocağı" in by_key_mixed
    assert by_key_mixed["venue_concept:çay ocağı"].left_accessor_variety == 2
    assert "venue_concept:5 boyutlu sinema" in by_key_mixed
    assert by_key_mixed["venue_concept:5 boyutlu sinema"].suggested_category_label == "Sinemalar"
    # Sub-fragments with left accessor variety 1 ("boyutlu sinema", "ocağı") are pruned automatically
    assert "venue_concept:boyutlu sinema" not in by_key_mixed
    assert "proper_entity_candidate:çaykur" in by_key_mixed
    assert by_key_mixed["proper_entity_candidate:çaykur"].is_common_dictionary_word is False
    assert by_key_mixed["proper_entity_candidate:çaykur"].confidence >= 0.80


def test_cross_domain_concept_paradigm_unification_and_zero_shot_taxonomy_induction() -> None:
    from dataclasses import replace

    from poi_classifier.domain.concept_discovery import TurkishConceptDiscoveryEngine
    from poi_classifier.domain.turkiye_ontology import TURKIYE_ONTOLOGY_SPECS

    # 1. Cross-domain corpus uniting agentive (-CI), focused venue heads, and coordinated siblings
    corpus = [
        POI(id="d1", name="Antik Yalıkatı Dönercisi"),
        POI(id="d2", name="Çarşı Döner Restoran"),
        POI(id="d3", name="Gündoğdu Döner ve İskender Salonu"),
        POI(id="d4", name="Dönerci Ahmet"),
        POI(id="k1", name="Karadeniz Kumpircisi"),
        POI(id="k2", name="Sahil Kumpir Evi"),
        POI(id="k3", name="Kumpirci Mehmet Usta"),
        POI(id="s1", name="İzmir Söğüşçüsü"),
        POI(id="s2", name="Kemeraltı Söğüş Salonu"),
        POI(id="s3", name="Söğüş ve Kokoreç Evi"),
        POI(id="c1", name="Yıldız Seramik Atölyesi"),
        POI(id="c2", name="Anadolu Seramik Galerisi"),
        POI(id="c3", name="Seramikçi Ayşe"),
        POI(id="p1", name="Marmara Perdecisi"),
        POI(id="p2", name="Ege Perde ve Tül Mağazası"),
        POI(id="p3", name="Perdeci Hasan"),
        POI(id="l1", name="Kardeşler Lastikçisi"),
        POI(id="l2", name="Otoyol Lastik ve Jant Servisi"),
        POI(id="l3", name="Lastikçi Ali Usta"),
    ]
    engine = TurkishConceptDiscoveryEngine()
    paradigms = engine.discover_concept_paradigms(corpus, min_support=2)
    by_lemma = {p.concept_lemma: p for p in paradigms}

    # Optimal basic-level granularity: unified concepts extracted, neither instances nor generic heads
    assert {"döner", "kumpir", "söğüş", "seramik", "perde", "lastik"} <= set(by_lemma)
    for over_broad in ("restoran", "salon", "ev", "atölye", "mağaza", "servis"):
        assert over_broad not in by_lemma
    assert "ahmet" not in by_lemma

    doner = by_lemma["döner"]
    assert doner.support == 4
    assert doner.paradigm_richness == 3
    assert doner.has_agentive_specialization is True
    assert "Restoran" in doner.focused_venue_heads
    assert "İskender" in doner.coordinated_siblings

    # Novel unseeded food concepts induce new subcategories with Turkish morphology
    kumpir = by_lemma["kumpir"]
    assert kumpir.taxonomy_action == "create_new_subcategory"
    assert kumpir.proposed_category_label == "Kumpirciler"
    assert kumpir.suggested_parent_id == "food.restaurants"

    sogus = by_lemma["söğüş"]
    assert sogus.taxonomy_action == "create_new_subcategory"
    assert sogus.proposed_category_label == "Söğüşçüler"
    assert sogus.suggested_parent_id == "food.restaurants.kebab"
    assert "Kokoreç" in sogus.coordinated_siblings

    # Non-food domains induce accurately without hardcoding
    seramik = by_lemma["seramik"]
    assert seramik.taxonomy_action == "create_new_subcategory"
    assert seramik.proposed_category_label == "Seramikçiler"
    assert seramik.suggested_parent_id == "services.business"

    perde = by_lemma["perde"]
    assert perde.taxonomy_action == "create_new_subcategory"
    assert perde.proposed_category_label == "Perdeciler"
    assert perde.suggested_parent_id == "retail.stores.furniture"

    lastik = by_lemma["lastik"]
    assert lastik.support == 3
    assert "Servis" in lastik.focused_venue_heads
    assert "Jant" in lastik.coordinated_siblings
    assert lastik.suggested_parent_id == "services.automotive"

    # 2. Zero-Shot Ablation: remove 'donerci' & 'döner' completely from the seed ontology;
    #    the system must STILL induce 'Döner' -> NEW subcategory 'Dönerciler' under kebab!
    ablated_specs = []
    for spec in TURKIYE_ONTOLOGY_SPECS:
        if spec.id == "food.restaurants.kebab.donerci":
            continue
        ablated_specs.append(
            replace(
                spec,
                keywords=tuple(
                    k for k in spec.keywords if "döner" not in k and "doner" not in k
                ),
                attribute_keywords=tuple(
                    k for k in spec.attribute_keywords if "döner" not in k and "doner" not in k
                ),
                agentive_stems=tuple(
                    k for k in spec.agentive_stems if "döner" not in k and "doner" not in k
                ),
            )
        )
    zero_engine = TurkishConceptDiscoveryEngine(specs=tuple(ablated_specs))
    zero_paradigms = zero_engine.discover_concept_paradigms(corpus[:4], min_support=2)
    assert len(zero_paradigms) == 1
    z_doner = zero_paradigms[0]
    assert z_doner.concept_lemma == "döner"
    assert z_doner.taxonomy_action == "create_new_subcategory"
    assert z_doner.proposed_category_label == "Dönerciler"
    assert z_doner.suggested_parent_id == "food.restaurants.kebab"

    seed_def = zero_engine.proposal_to_seed_concept(z_doner)
    assert seed_def.concept_id == "food.restaurants.kebab.donerci"
    assert seed_def.label == "Dönerciler"
    assert seed_def.parent_id == "food.restaurants.kebab"
    assert "döner" in seed_def.agentive_stems
    assert "dönerci" in seed_def.keywords


def test_real_world_turkish_induction_guards_idioms_surnames_purity_lik_and_script() -> None:
    from poi_classifier.domain.concept_discovery import TurkishConceptDiscoveryEngine

    engine = TurkishConceptDiscoveryEngine()
    noisy_corpus = [
        # 1. Non-compositional idiom: Halı Saha must stay under Sports, never Retail/Mağazalar
        POI(id="h1", name="Güneyler Halı Saha"),
        POI(id="h2", name="Yıldız Halı Saha"),
        # 2. Low-purity container head ('Merkez'/'Hizmet'): Eğitim stays under Education,
        #    Temizlik maps to services.cleaning, while an unseeded -lIk noun (Rehberlik)
        #    keeps its derived -lIk stem and safely abstains instead of Health!
        POI(id="e1", name="Anadolu Eğitim Merkezi"),
        POI(id="e2", name="Başarı Eğitim Hizmetleri"),
        POI(id="t1", name="Marmara Temizlik Hizmetleri"),
        POI(id="t2", name="Ege Temizlik Dünyası"),
        POI(id="r1", name="Marmara Rehberlik Hizmetleri"),
        POI(id="r2", name="Ege Rehberlik Dünyası"),
        # 3. Pre-concrete-head surname -CI & plural surname guard: Akıncı Market / Saççılar
        POI(id="a1", name="Akıncı Market"),
        POI(id="a2", name="Akıncı Eczanesi"),
        POI(id="sc1", name="Saççılar Mobilya"),
        POI(id="sc2", name="Elit Saç Tasarım"),
        POI(id="sc3", name="Moda Sac Tasarım"),
        # 4. Unadapted English head & non-Latin OSM noise: Hair Design (not Designleri), no Armenian script
        POI(id="hd1", name="Studio Hair Design"),
        POI(id="hd2", name="Elite Hair Design"),
        POI(id="nl1", name="Güzellik ve Սրահ Salonu"),
        POI(id="nl2", name="Moda Güzellik Salonu"),
        POI(id="nl3", name="Elit Güzellik Merkezi"),
        # 5. Asyndetic product+product pairs: Pide Lahmacun -> siblings, NOT "Pide Lahmacunları"
        POI(id="p1", name="Karadeniz Pide Lahmacun Salonu"),
        POI(id="p2", name="Meşhur Pide Salonu"),
        POI(id="p3", name="Antep Pide Lahmacun"),
        # 6. Function word "ve" must never become a proper_entity_candidate
        POI(id="v1", name="Yıldız ve Kardeşler Market"),
        POI(id="v2", name="Güneş ve Oğulları Fırın"),
    ]

    paradigms = engine.discover_concept_paradigms(noisy_corpus, min_support=2)
    by_lemma = {p.concept_lemma: p for p in paradigms}

    # Idiom preserved under Sports
    assert "halı saha" in by_lemma
    assert "halı" not in by_lemma
    assert by_lemma["halı saha"].suggested_parent_id == "sports_outdoors.facilities"

    # Transparent container heads don't hijack Education or fabricate Health for unseeded -lIk nouns
    assert "eğitim" in by_lemma
    assert by_lemma["eğitim"].suggested_parent_id is not None
    assert by_lemma["eğitim"].suggested_parent_id.startswith("education")
    assert "temizlik" in by_lemma
    assert "temiz" not in by_lemma
    assert by_lemma["temizlik"].suggested_parent_id == "services.cleaning"
    assert "rehberlik" in by_lemma
    assert "rehber" not in by_lemma
    assert by_lemma["rehberlik"].suggested_parent_id is None
    assert by_lemma["rehberlik"].taxonomy_action == "review_domain_concept"

    # Surname -CI & plural surname guards + ASCII variant unification (Saç + Sac -> Saç)
    assert "akın" not in by_lemma
    assert "saç" in by_lemma
    assert "sac" not in by_lemma
    assert by_lemma["saç"].has_agentive_specialization is False
    assert by_lemma["saç"].proposed_category_label == "Saç Tasarımları"

    # Foreign head not mangled with Turkish -leri; non-Latin script filtered; no self-parenting
    assert "hair" in by_lemma
    assert by_lemma["hair"].proposed_category_label == "Hair Design"
    assert "güzellik" in by_lemma
    assert "Սրահ" not in by_lemma["güzellik"].coordinated_siblings
    assert by_lemma["güzellik"].suggested_parent_label != by_lemma["güzellik"].proposed_category_label

    # Product+product juxtaposition produces sibling, never "Pide Lahmacunları"
    assert "pide" in by_lemma
    assert "Lahmacun" in by_lemma["pide"].coordinated_siblings
    assert "Lahmacun" not in by_lemma["pide"].focused_venue_heads
    assert by_lemma["pide"].proposed_category_label == "Pide Salonları"

    # Closed-class function word "ve" never leaks into proper_entity_candidate
    patterns = engine.discover_distributional_patterns(noisy_corpus, min_support=2)
    pat_keys = {p.pattern_key for p in patterns}
    assert "proper_entity_candidate:ve" not in pat_keys


def test_clitic_ascii_coherence_market_shift_and_franchise_guards() -> None:
    from poi_classifier.domain.concept_discovery import TurkishConceptDiscoveryEngine

    engine = TurkishConceptDiscoveryEngine()
    corpus = [
        # 1. Apostrophe genitive clitic 'nın/'Nin must never become a concept ("Nın Yerleri")
        POI(id="g1", name="Kokoreççi Mustafa'nın Yeri"),
        POI(id="g2", name="Pepe'Nin Yeri"),
        # 2. ASCII-folded generic modifier "Ilce" & product "Kofte"
        POI(id="i1", name="Silopi Ilce Emniyet Mudurlugu"),
        POI(id="i2", name="Maden Ilçe Jandarma Komutanlığı"),
        POI(id="ko1", name="Sülo Kokoreç"),
        POI(id="ko2", name="Ali Dayi Kuyu Kokorec Kofte Sucuk"),
        # 3. Plural surname before nature head ("Saççılar yaylası") & cross-sector polysemy ("Ziraat")
        POI(id="sy1", name="Saççılar yaylası"),
        POI(id="sy2", name="Serdar Bayram Saç Tasarım"),
        POI(id="z1", name="Ziraat Bankası Yıldırım Beyazıt Şubesi"),
        POI(id="z2", name="Ziraat Fakültesi"),
        # 4. Unseeded non-food modifier + Market -> retail.stores (Mağazalar), NOT retail.grocery
        POI(id="hm1", name="Marmara Oyuncak Market"),
        POI(id="hm2", name="Anadolu Oyuncak Market"),
        # 5. Same franchise with two city names -> distinct_instance_count == 1 (toponym stripped)
        POI(id="hv1", name="Helvacı Ali Van"),
        POI(id="hv2", name="Helvacı Ali Kastamonu"),
    ]
    paradigms = engine.discover_concept_paradigms(corpus, min_support=2)
    by_lemma = {p.concept_lemma: p for p in paradigms}

    assert "nın" not in by_lemma
    assert "nin" not in by_lemma
    assert "ilce" not in by_lemma
    assert "ilçe" not in by_lemma
    assert "ziraat" not in by_lemma
    assert "saç" not in by_lemma  # only 1 valid Saç POI once Saççılar yaylası is rejected!
    assert "oyuncak" in by_lemma
    assert by_lemma["oyuncak"].suggested_parent_id == "retail.stores"
    if "kokoreç" in by_lemma:
        assert "Kofte" not in by_lemma["kokoreç"].focused_venue_heads
    if "helva" in by_lemma:
        assert by_lemma["helva"].distinct_instance_count == 1


def test_custom_ontology_store_persists_and_merges_expert_concepts(tmp_path) -> None:
    from poi_classifier.domain.concept_discovery import SeedConceptDefinition
    from poi_classifier.domain.custom_ontology_store import CustomOntologyStore

    store_file = tmp_path / "custom_concepts.json"
    store1 = CustomOntologyStore(storage_path=store_file, persist=True)
    store1.upsert(
        SeedConceptDefinition(
            concept_id="food.restaurants.kumpirci",
            label="Kumpirciler",
            parent_id="food.restaurants",
            keywords=("kumpirci", "kumpir ev", "kumpir"),
            agentive_stems=("kumpir",),
        ),
        sample_poi="Boğaziçi Kumpir Evi",
    )
    assert store_file.exists()

    # Fresh store instance reloads persisted expert concepts from disk
    store2 = CustomOntologyStore(storage_path=store_file, persist=True)
    items = store2.list_items()
    assert len(items) == 1
    assert items[0].definition.concept_id == "food.restaurants.kumpirci"
    assert items[0].sample_poi == "Boğaziçi Kumpir Evi"
    merged_ids = {s.id for s in store2.merged_specs()}
    assert "food.restaurants.kumpirci" in merged_ids


def test_derived_agentive_lik_fused_oov_compounds_and_compound_service_dominance() -> None:
    from poi_classifier.hierarchy.evidence_classifier import KnowledgeGuidedHybridInducer

    inducer = KnowledgeGuidedHybridInducer(min_dynamic_support=None, calibrate_cues=False)
    cases = [
        ("Baydöner", "food.restaurants.kebab.donerci"),
        ("Stüdyo Fotoğrafçılık", "services.crafts_repair"),
        ("Koçtaş Yapı Market", "retail.stores.hardware"),
        ("Anadolu Halı Yıkama", "services.cleaning"),
        ("Pati Veteriner Kliniği", "health.pharmacy_medical.vet"),
        ("Dry Clean Kuru Temizleme", "services.cleaning"),
        ("Çilingir Ali", "services.crafts_repair"),
    ]
    for name, expected_cid in cases:
        poi = POI(id=f"c-{name}", name=name)
        decs = inducer._classify_from_signals(poi, inducer.extract_poi_evidence(poi))
        assert decs, f"Expected classification for {name}"
        assert decs[0].category_id == expected_cid, (
            f"{name}: expected {expected_cid}, got {decs[0].category_id}"
        )


def test_step1_clean_upstream_handoff_no_root_pruning_or_prelocking() -> None:
    """Verify Step 1 clean Layer 1-3A -> Layer 3B handoff invariants (zero per-word patches)."""
    from poi_classifier.api.debug_inspector import SemanticsDebugRequest, inspect_semantics_debug

    # 1. Non-destructive CYK root collection: "Usta Mehmet'in Yeri" must preserve BOTH
    #    NP_POSS [[Usta Mehmet'in] Yeri] (#1 winner!) and minority POI_PHRASE (us+-ta),
    #    never letting POI_PHRASE wipe out NP_POSS before Layer 3B!
    usta = inspect_semantics_debug(SemanticsDebugRequest(text="Usta Mehmet'in Yeri"))
    usta_cats = {c.root_category for c in usta.candidates}
    assert {"NP_POSS", "POI_PHRASE"} <= usta_cats
    assert usta.candidates[0].brackets == "[[Usta Mehmet'in] Yeri]"
    assert usta.candidates[0].root_category == "NP_POSS"
    assert usta.eliminated_candidates == []  # contextual "Usta" is NOT hard-eliminated

    # 2. Same non-destructive guarantee on "Hasta Bakım Merkezi" and "Sucu Ali"
    hasta = inspect_semantics_debug(SemanticsDebugRequest(text="Hasta Bakım Merkezi"))
    assert "NP_POSS" in {c.root_category for c in hasta.candidates}
    assert hasta.candidates[0].root_category == "NP_POSS"

    sucu = inspect_semantics_debug(SemanticsDebugRequest(text="Sucu Ali"))
    assert {"NP_BARE", "NP_POSS"} <= {c.root_category for c in sucu.candidates}
    assert sucu.candidates[0].root_category == "NP_BARE"
    assert sucu.candidates[0].semantic_slots[0].slot_kind == "PROFESSION_AGENTIVE"

    # 3. Whole-word lexicalization vs 2-letter stub + contextual title non-elimination:
    #    "Hacı Hüseyin'in Yeri" ranks hacı[NOUN] #1 (not ha+-cı!), preserves [Hacı [Hüseyin'in Yeri]]
    #    without Stage-1 hard elimination, and formats apostrophe-fused stem cleanly.
    haci = inspect_semantics_debug(SemanticsDebugRequest(text="Hacı Hüseyin'in Yeri"))
    assert haci.candidates[0].brackets == "[[Hacı Hüseyin'in] Yeri]"
    assert any(
        m.annotated_chain == "hacı[NOUN]" for m in haci.candidates[0].leaf_morph_assignments
    )
    assert any(
        c.brackets == "[Hacı [Hüseyin'in Yeri]]" for c in haci.candidates
    )
    assert haci.eliminated_candidates == []
    assert any(
        m.annotated_chain == "Hüseyin[PROPER_STEM] + -in[GENITIVE]"
        for m in haci.candidates[0].leaf_morph_assignments
    )

    # 4. Unconditional abbreviated titles ("Dr") STILL hard-eliminate orphan parses in Stage 1
    dr = inspect_semantics_debug(SemanticsDebugRequest(text="Dr Behçet Uz Çocuk Hastanesi"))
    assert len(dr.eliminated_candidates) >= 5
    assert all(e.elimination_rule_code == "ORPHAN_HONORIFIC_TITLE" for e in dr.eliminated_candidates)

    # 5. Complete Turkish apostrophe proper-noun inflections:
    #    "Hasan'ın Yeri" -> proper stem (never hasa+-n / haşa+-n),
    #    "İzmir'de Kafe" -> fused NP_LOC -> POI_PHRASE (never verb "de")
    hasan = inspect_semantics_debug(SemanticsDebugRequest(text="Hasan'ın Yeri"))
    assert len(hasan.candidates) == 1
    assert any(
        m.annotated_chain == "Hasan[PROPER_STEM] + -ın[GENITIVE]"
        for m in hasan.candidates[0].leaf_morph_assignments
    )
    izmir = inspect_semantics_debug(SemanticsDebugRequest(text="İzmir'de Kafe"))
    assert izmir.candidates[0].root_category == "POI_PHRASE"
    assert izmir.candidates[0].brackets == "[İzmir'de Kafe]"
    assert izmir.candidates[0].composed_concept_ids == ["food.cafe"]
    assert any(
        m.annotated_chain == "İzmir[PROPER_STEM] + -de[LOCATIVE]"
        for m in izmir.candidates[0].leaf_morph_assignments
    )

    # 6. Zero early WSD leakage into Layer 3B: "Antalya Kebap Salonu" still composes kebab
    #    purely from raw Layer 1-2 hypotheses!
    kebap = inspect_semantics_debug(SemanticsDebugRequest(text="Antalya Kebap Salonu"))
    assert kebap.candidates[0].composed_concept_ids == ["food.restaurants.kebab"]
    assert kebap.candidates[0].brackets == "[Antalya [Kebap Salonu]]"

    # 7. Open-class proper stem & strict morph-semantic self-consistency:
    #    - "Haşlamacı Hasan" #1 pairs Haşlamacı (-CI) with Hasan[PROPER_OR_OOV] (PERSON_NAME),
    #      while minority hasa+-n / haşa+-n branches MUST NOT falsely claim PERSON_NAME!
    #    - "Haşlamacı Emre" parses cleanly via open-class Emre[PROPER_OR_OOV] (not 0 parses!)
    #    - "Berber Sinan" rejects morphotactically invalid sına[VERB]+-n (morph_prob=0.001)
    haslamaci = inspect_semantics_debug(SemanticsDebugRequest(text="Haşlamacı Hasan"))
    assert haslamaci.token_provenance_and_wsd[1].cyk_assigned_categories == [
        "NP_BARE",
        "NP_POSS_PERS",
    ]
    assert len(haslamaci.candidates) == 3
    top_h = haslamaci.candidates[0]
    assert top_h.root_category == "NP_BARE"
    assert top_h.semantic_slots[1].slot_kind == "PERSON_NAME"
    assert any(
        m.annotated_chain == "Hasan[PROPER_OR_OOV]" for m in top_h.leaf_morph_assignments
    )
    for alt_h in haslamaci.candidates[1:]:
        assert alt_h.root_category == "NP_POSS_PERS"
        assert alt_h.semantic_slots[1].slot_kind != "PERSON_NAME"
        assert alt_h.semantic_slots[1].slot_label_tr == "İyelikli Ad (1./2. Kişi)"

    # Genuine 1st/2nd-person possessive POIs parse cleanly via NP_POSS_PERS rules
    evim = inspect_semantics_debug(SemanticsDebugRequest(text="Evim Emlak"))
    assert evim.token_provenance_and_wsd[0].cyk_assigned_categories == ["NP_POSS_PERS"]
    assert evim.candidates[0].root_rule == "PERS_POSS_MODIFICATION"
    koyumuz = inspect_semantics_debug(SemanticsDebugRequest(text="Köyümüz Lokantası"))
    assert koyumuz.token_provenance_and_wsd[0].cyk_assigned_categories == ["NP_POSS_PERS"]
    assert koyumuz.candidates[0].root_rule == "INDEFINITE_COMPOUND"

    # Stage-2 CYK debug endpoint mirrors NP_POSS_PERS + open-class NP_BARE identically
    from poi_classifier.api.debug_inspector import CYKDebugRequest, inspect_cyk_debug

    cyk_hasan = inspect_cyk_debug(CYKDebugRequest(text="Haşlamacı Hasan"))
    assert cyk_hasan.atomic_units[1].categories == ["NP_BARE", "NP_POSS_PERS"]
    assert {t.root_category for t in cyk_hasan.complete_trees} == {"NP_BARE", "NP_POSS_PERS"}
    cyk_evim = inspect_cyk_debug(CYKDebugRequest(text="Evim Emlak"))
    assert cyk_evim.atomic_units[0].categories == ["NP_POSS_PERS"]

    emre = inspect_semantics_debug(SemanticsDebugRequest(text="Haşlamacı Emre"))
    assert emre.candidates
    assert emre.candidates[0].semantic_slots[1].slot_kind == "PERSON_NAME"
    assert any(
        m.annotated_chain == "Emre[PROPER_OR_OOV]"
        for m in emre.candidates[0].leaf_morph_assignments
    )

    sinan = inspect_semantics_debug(SemanticsDebugRequest(text="Berber Sinan"))
    assert sinan.candidates
    assert any(
        m.annotated_chain == "Sinan[PROPER_OR_OOV]"
        for m in sinan.candidates[0].leaf_morph_assignments
    )


def test_upstream_layer12_and_cyk_handoff_invariants() -> None:
    """Regression suite for L1-2 morphology & L3A CYK upstream handoff invariants (zero word hacks)."""
    from poi_classifier.api.debug_inspector import (
        CYKDebugRequest,
        SemanticsDebugRequest,
        inspect_cyk_debug,
        inspect_semantics_debug,
    )

    # 1. Closed-class vowel syncope: "tatil" must NOT generate phantom syncope "tatl",
    #    so "Tatlı" in "Ağzı Tatlı Pastanesi" stays strictly NP_BARE (no bogus N_POSS3/NP_ACC),
    #    while genuine Turkish syncope ("Ağzı" = ağız+-ı) still works cleanly.
    tatli_cyk = inspect_cyk_debug(CYKDebugRequest(text="Ağzı Tatlı Pastanesi"))
    tatli_sem = inspect_semantics_debug(SemanticsDebugRequest(text="Ağzı Tatlı Pastanesi"))
    assert tatli_cyk.atomic_units[1].categories == ["NP_BARE"]
    assert tatli_sem.token_provenance_and_wsd[1].cyk_assigned_categories == ["NP_BARE"]
    assert not any(
        "tatil" in ch for ch in tatli_sem.token_provenance_and_wsd[1].layer2_competing_chains
    )
    assert tatli_sem.token_provenance_and_wsd[0].layer2_competing_chains[0].startswith(
        "ağız[NOUN] + -ı[POSSESSIVE_3SG]"
    )

    # 2. Irregular y-buffer nominal stem ("su" -> "suy-") + ASCII diacritic-mismatch penalty +
    #    productive -mIş participle ("Sıkılmış" -> sıkıl[VERB] + -mış[PARTICIPLE_MIS]):
    suyu_cyk = inspect_cyk_debug(CYKDebugRequest(text="Taze Sıkılmış Portakal Suyu Büfesi"))
    suyu_sem = inspect_semantics_debug(
        SemanticsDebugRequest(text="Taze Sıkılmış Portakal Suyu Büfesi")
    )
    assert suyu_sem.token_provenance_and_wsd[1].layer2_competing_chains[0].startswith(
        "sıkıl[VERB] + -mış[PARTICIPLE_MIS]"
    )
    assert suyu_sem.token_provenance_and_wsd[3].layer2_competing_chains[0].startswith(
        "su[NOUN] + -u[POSSESSIVE_3SG]"
    )
    assert "N_POSS3" in suyu_cyk.atomic_units[3].categories
    assert any("[Portakal Suyu]" in t.brackets for t in suyu_cyk.complete_trees[:3])

    # 3. Longest-stem 2-char stub economy law: "Sesi" ranks ses+-i[POSS3] #1 above 2-char se+-si
    sesi_sem = inspect_semantics_debug(SemanticsDebugRequest(text="Tıbbın Sesi Eczanesi"))
    assert sesi_sem.token_provenance_and_wsd[1].layer2_competing_chains[0].startswith(
        "ses[NOUN] + -i[POSSESSIVE_3SG]"
    )
    # Genuine 2-char roots with no longer competing stem stay unaffected
    sucu_sem = inspect_semantics_debug(SemanticsDebugRequest(text="Sucu Ali"))
    assert sucu_sem.token_provenance_and_wsd[0].layer2_competing_chains[0].startswith(
        "su[NOUN] + -cu[AGENTIVE]"
    )

    # 4. Productive -(y)An participle + impossible-chain guard ("Kaybolan" & "Berber Sinan")
    kaybolan_sem = inspect_semantics_debug(
        SemanticsDebugRequest(text="Kaybolan Yıllar Kıraathanesi")
    )
    assert kaybolan_sem.token_provenance_and_wsd[0].layer2_competing_chains[0].startswith(
        "kaybol[VERB] + -an[PARTICIPLE_AN]"
    )
    sinan_hyps = DEFAULT_TURKISH_MORPHOSYNTAX.wrapper.process_word_with_fallback("Sinan")
    assert all(h.combined_word_prob <= 0.05 for h in sinan_hyps)

    # 5. Precision PROPER_OR_OOV smoothing (no spurious NP_BARE on genuine genitive/ablative nouns)
    #    + NP_ABL nominal/participial modification ("Güneşten Gelen Enerji Sistemleri"):
    for phrase, expected_cats in (
        ("Bebeğin Dünyası", ["NP_POSS_PERS", "NP_GEN"]),
        ("Tıbbın Sesi Eczanesi", ["NP_POSS_PERS", "NP_GEN"]),
        ("Gönlümün Sultanı Çay Bahçesi", ["NP_GEN"]),
        ("Güneşten Gelen Enerji Sistemleri", ["NP_ABL"]),
    ):
        cyk_r = inspect_cyk_debug(CYKDebugRequest(text=phrase))
        sem_r = inspect_semantics_debug(SemanticsDebugRequest(text=phrase))
        assert cyk_r.atomic_units[0].categories == expected_cats, phrase
        assert sem_r.token_provenance_and_wsd[0].cyk_assigned_categories == expected_cats, phrase
        assert "NP_BARE" not in cyk_r.atomic_units[0].categories, phrase

    gunes_cyk = inspect_cyk_debug(CYKDebugRequest(text="Güneşten Gelen Enerji Sistemleri"))
    assert not gunes_cyk.used_relaxed_fallback
    assert any("[[Güneşten Gelen] [Enerji Sistemleri]]" == t.brackets for t in gunes_cyk.complete_trees)

    # 6. Pre-coordination modifier scope + diversity-preserving top-K selection:
    cilingir_cyk = inspect_cyk_debug(CYKDebugRequest(text="24 Saat Açık Çilingir ve Anahtarcı"))
    assert any("[Çilingir [ve Anahtarcı]]" in t.brackets for t in cilingir_cyk.complete_trees)

    evden_cyk = inspect_cyk_debug(CYKDebugRequest(text="Evden Eve Nakliyat ve Depolama"))
    assert any("[[Evden Eve] [Nakliyat [ve Depolama]]]" == t.brackets for t in evden_cyk.complete_trees)
    assert any("[[[Evden Eve] Nakliyat] [ve Depolama]]" == t.brackets for t in evden_cyk.complete_trees)

    oto_cyk = inspect_cyk_debug(CYKDebugRequest(text="1. Sınıf Oto Yıkama ve Yağ Değişimi"))
    oto_root_cats = {t.root_category for t in oto_cyk.complete_trees}
    assert {"NP_POSS", "NP_COORD_MULTI"} <= oto_root_cats

    # 7. Apostrophe-suffix & post-nominal honorific guard:
    doner_sem = inspect_semantics_debug(SemanticsDebugRequest(text="Dönerci Ali Usta'nın Yeri"))
    toks_d = doner_sem.token_provenance_and_wsd
    assert toks_d[1].raw_token == "Ali" and toks_d[1].is_titled_person_member is True
    assert toks_d[2].raw_token == "Usta" and toks_d[2].is_honorific_title is True
    assert toks_d[3].raw_token == "nın" and toks_d[3].is_titled_person_member is False

    gozluk_sem = inspect_semantics_debug(SemanticsDebugRequest(text="Gözlükçü Mehmet Efendi"))
    toks_g = gozluk_sem.token_provenance_and_wsd
    assert toks_g[1].raw_token == "Mehmet" and toks_g[1].is_titled_person_member is True
    assert toks_g[2].raw_token == "Efendi" and toks_g[2].is_honorific_title is True
