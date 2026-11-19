"""Unit and integration tests for modular taxonomy induction pipelines."""

import numpy as np

from poi_classifier.candidate_extraction import (
    CompositeCandidateExtractor,
    ExactNameCandidateExtractor,
    MorphologicalPhraseCandidateExtractor,
    NameNgramCandidateExtractor,
    SupportRangeCandidateFilter,
)
from poi_classifier.domain import (
    CuePatternMiner,
    EmpiricalBayesCueCalibrator,
    detect_venue_idioms,
    extract_agentive_stem,
    is_noise_candidate_label,
)
from poi_classifier.evaluation import (
    evaluate_intrinsic_taxonomy_quality,
    evaluate_taxonomy_soft,
    summarize_taxonomy_structure,
    wu_palmer_path_similarity,
)
from poi_classifier.hierarchy import (
    HierarchicalClusteringTaxonomyInducer,
    HybridRelationProposer,
    KnowledgeGuidedHybridInducer,
    LexicalHeadSubsumptionProposer,
    RelationGraphTaxonomyInducer,
    SubsumptionTaxonomyExpander,
    SupportSubsumptionProposer,
)
from poi_classifier.models import AttributeObservation, POI, TermCandidate
from poi_classifier.pipeline import (
    DirectTaxonomyPipeline,
    StagedTaxonomyPipeline,
    compare_pipelines,
)
from poi_classifier.taxonomy import (
    POICategoryAssignment,
    Taxonomy,
    TaxonomyEdge,
    TaxonomyEdgeCandidate,
    TaxonomyNode,
)


def _sample_turkish_pois() -> list[POI]:
    return [
        POI(id="p1", name="Mavi Balık Restoranı"),
        POI(id="p2", name="Boğaz Balık Restoranı"),
        POI(id="p3", name="Ege Balık Restoran"),
        POI(id="p4", name="Adana Kebap Salonu"),
        POI(id="p5", name="Urfa Kebap Salonu"),
        POI(id="p6", name="Gaziantep Kebap Restoranı"),
        POI(id="p7", name="Merkez Kahve Evi"),
        POI(id="p8", name="Butik Kahve Evi"),
        POI(id="p9", name="Osman Restoran"),
    ]


def test_morphological_phrase_extractor_groups_turkish_suffixes_and_suppresses_subphrases():
    pois = [
        POI(id="1", name="Osman Restoran"),
        POI(id="2", name="Yıldız Restoranı"),
        POI(id="3", name="Yılmaz Halı Saha"),
        POI(id="4", name="Merkez Halı Saha"),
    ]

    candidates = MorphologicalPhraseCandidateExtractor(min_support=2).extract(pois)
    by_label = {c.label.casefold(): c for c in candidates}

    assert "restoran" in by_label or "restoranı" in by_label
    restoran = next(
        c for c in candidates if c.label.casefold().startswith("restoran")
    )
    assert restoran.poi_ids == ("1", "2")
    assert restoran.id.startswith("morph-phrase:")

    # "Halı" and "Saha" appear in the exact same POIs as "Halı Saha", so they are suppressed.
    assert "halı saha" in by_label
    assert "halı" not in by_label
    assert "saha" not in by_label


def test_exact_name_and_composite_candidate_extractors():
    pois = [
        POI(id="1", name="Şehir Müzesi"),
        POI(id="2", name="şehir müzesi"),
        POI(id="3", name="Anadolu Kahve Evi"),
        POI(id="4", name="Boğaz Kahve Evi"),
    ]

    exact = ExactNameCandidateExtractor(min_support=2).extract(pois)
    assert len(exact) == 1
    assert exact[0].id.startswith("exact-name:")
    assert exact[0].poi_ids == ("1", "2")

    composite = CompositeCandidateExtractor(
        [
            ExactNameCandidateExtractor(min_support=2),
            MorphologicalPhraseCandidateExtractor(min_support=2),
        ]
    ).extract(pois)
    labels = {c.label.casefold() for c in composite}
    assert "şehir müzesi" in labels
    assert "kahve evi" in labels
    assert all(c.id.startswith("composite:") for c in composite)


def test_support_range_candidate_filter():
    pois = [POI(id=str(i), name=f"Mekan {i}") for i in range(4)]
    candidates = [
        TermCandidate(id="c1", label="Nadir", poi_ids=("0",), evidence_fields=("name",)),
        TermCandidate(id="c2", label="Orta", poi_ids=("0", "1"), evidence_fields=("name",)),
        TermCandidate(id="c3", label="Çok Genel", poi_ids=("0", "1", "2", "3"), evidence_fields=("name",)),
    ]

    filtered = SupportRangeCandidateFilter(min_support=2, max_support_ratio=0.75).filter(
        candidates, pois
    )
    assert [c.id for c in filtered] == ["c2"]


def test_lexical_head_and_hybrid_relation_proposers():
    candidates = [
        TermCandidate(id="t_restoran", label="Restoran", poi_ids=("1", "2", "3"), evidence_fields=("name",)),
        TermCandidate(id="t_balik", label="Balık Restoranı", poi_ids=("4", "5"), evidence_fields=("name",)),
        TermCandidate(id="t_kebap", label="Kebap Salonu", poi_ids=("6", "7"), evidence_fields=("name",)),
        TermCandidate(id="t_adana", label="Adana Kebap Salonu", poi_ids=("6", "8"), evidence_fields=("name",)),
    ]

    lexical = LexicalHeadSubsumptionProposer(min_support=2).propose(candidates)
    pairs = {(edge.parent_candidate_id, edge.child_candidate_id) for edge in lexical}
    assert ("t_restoran", "t_balik") in pairs
    assert ("t_kebap", "t_adana") in pairs

    hybrid = HybridRelationProposer(
        [
            LexicalHeadSubsumptionProposer(min_support=2),
            SupportSubsumptionProposer(min_support=2),
        ]
    ).propose(candidates)
    hybrid_pairs = {(edge.parent_candidate_id, edge.child_candidate_id) for edge in hybrid}
    assert ("t_restoran", "t_balik") in hybrid_pairs
    assert ("t_kebap", "t_adana") in hybrid_pairs


def test_relation_graph_inducer_resolves_cycles_transitive_shortcuts_and_most_specific_assignments():
    candidates = [
        TermCandidate(id="a", label="Restoran", poi_ids=("p1", "p2", "p3", "p4"), evidence_fields=("name",)),
        TermCandidate(id="b", label="Kebap Restoranı", poi_ids=("p1", "p2", "p3"), evidence_fields=("name",)),
        TermCandidate(id="c", label="Adana Kebap Restoranı", poi_ids=("p1", "p2"), evidence_fields=("name",)),
    ]

    class _MockProposer:
        def propose(self, _candidates):
            return [
                TaxonomyEdgeCandidate("a", "b", 1.0, 0.75, ("p1", "p2", "p3")),
                TaxonomyEdgeCandidate("b", "c", 1.0, 0.67, ("p1", "p2")),
                # Transitive shortcut that should be removed by reduction:
                TaxonomyEdgeCandidate("a", "c", 1.0, 0.50, ("p1", "p2")),
                # Reverse lower-score edge that would create a cycle:
                TaxonomyEdgeCandidate("c", "a", 0.5, 1.0, ("p1", "p2")),
            ]

    taxonomy = RelationGraphTaxonomyInducer(proposer=_MockProposer()).induce(candidates)
    taxonomy.validate({"p1", "p2", "p3", "p4"})

    assert set(taxonomy.edges) == {
        TaxonomyEdge(parent_id="a", child_id="b"),
        TaxonomyEdge(parent_id="b", child_id="c"),
    }
    assignments_by_poi = {a.poi_id: a.category_id for a in taxonomy.assignments}
    assert assignments_by_poi == {
        "p1": "c",
        "p2": "c",
        "p3": "b",
        "p4": "a",
    }


def test_subsumption_taxonomy_expander_preserves_seed_and_attaches_subtypes():
    seed = Taxonomy(
        nodes=(
            TaxonomyNode(id="seed_food", label="Yeme & İçme"),
            TaxonomyNode(id="seed_restoran", label="Restoran"),
        ),
        edges=(TaxonomyEdge(parent_id="seed_food", child_id="seed_restoran"),),
        assignments=(),
    )
    pois = _sample_turkish_pois()
    candidates = MorphologicalPhraseCandidateExtractor(min_support=2).extract(pois)

    expanded = SubsumptionTaxonomyExpander().expand(seed, candidates)
    expanded.validate({poi.id for poi in pois})

    node_labels = {node.id: node.label for node in expanded.nodes}
    assert "seed_food" in node_labels
    assert "seed_restoran" in node_labels

    # "Balık Restoranı" should attach under seed_restoran via lexical head matching.
    balik_node = next(
        node for node in expanded.nodes if "balık" in node.label.casefold()
    )
    assert TaxonomyEdge(parent_id="seed_restoran", child_id=balik_node.id) in expanded.edges
    assert TaxonomyEdge(parent_id="seed_food", child_id="seed_restoran") in expanded.edges

    # Unrelated candidate "Kahve Evi" stays out when allow_new_roots=False.
    assert all("kahve" not in node.label.casefold() for node in expanded.nodes)

    assigned_pois = {a.poi_id for a in expanded.assignments}
    assert {"p1", "p2", "p3", "p9"}.issubset(assigned_pois)


def test_direct_hierarchical_clustering_inducer_without_candidate_extraction():
    pois = _sample_turkish_pois()
    inducer = HierarchicalClusteringTaxonomyInducer(
        distance_thresholds=(0.82, 0.45),
        min_cluster_size=2,
    )

    taxonomy = inducer.induce_from_pois(pois)
    taxonomy.validate({poi.id for poi in pois})

    assert len(taxonomy.nodes) >= 3
    assert len(taxonomy.assignments) >= 6

    pipeline = DirectTaxonomyPipeline(name="direct-tfidf", inducer=inducer)
    result = pipeline.run(pois)
    assert result.paradigm == "direct_inducer"
    assert result.candidates == ()
    assert result.structure_metrics.node_count == len(taxonomy.nodes)
    assert result.structure_metrics.poi_coverage > 0.5


def test_direct_clustering_accepts_custom_vectorizer():
    pois = [
        POI(id="1", name="Alpha"),
        POI(id="2", name="Beta"),
        POI(id="3", name="Gamma"),
        POI(id="4", name="Delta"),
    ]

    def _custom_vec(_pois):
        return np.array(
            [
                [1.0, 0.0],
                [0.99, 0.05],
                [0.0, 1.0],
                [0.05, 0.99],
            ]
        )

    inducer = HierarchicalClusteringTaxonomyInducer(
        distance_thresholds=(0.3,),
        min_cluster_size=2,
        vectorizer=_custom_vec,
    )
    taxonomy = inducer.induce_from_pois(pois)
    assert len(taxonomy.nodes) == 2
    assert len(taxonomy.assignments) == 4


def test_compare_pipelines_and_structure_metrics():
    pois = _sample_turkish_pois()
    seed = Taxonomy(
        nodes=(
            TaxonomyNode(id="food", label="Yeme & İçme"),
            TaxonomyNode(id="restoran", label="Restoran"),
        ),
        edges=(TaxonomyEdge(parent_id="food", child_id="restoran"),),
    )
    reference = Taxonomy(
        nodes=(
            TaxonomyNode(id="r_restoran", label="Restoran"),
            TaxonomyNode(id="r_balik", label="Balık Restoranı"),
            TaxonomyNode(id="r_kebap", label="Kebap Salonu"),
            TaxonomyNode(id="r_kahve", label="Kahve Evi"),
        ),
        edges=(
            TaxonomyEdge(parent_id="r_restoran", child_id="r_balik"),
            TaxonomyEdge(parent_id="r_restoran", child_id="r_kebap"),
        ),
        assignments=(
            POICategoryAssignment("p1", "r_balik"),
            POICategoryAssignment("p2", "r_balik"),
            POICategoryAssignment("p3", "r_balik"),
            POICategoryAssignment("p4", "r_kebap"),
            POICategoryAssignment("p5", "r_kebap"),
            POICategoryAssignment("p6", "r_restoran"),
            POICategoryAssignment("p7", "r_kahve"),
            POICategoryAssignment("p8", "r_kahve"),
            POICategoryAssignment("p9", "r_restoran"),
        ),
    )

    pipelines = [
        StagedTaxonomyPipeline(
            name="ngram-subsumption",
            extractor=NameNgramCandidateExtractor(min_support=2),
            inducer=RelationGraphTaxonomyInducer(
                proposer=SupportSubsumptionProposer(min_support=2)
            ),
        ),
        StagedTaxonomyPipeline(
            name="morph-hybrid",
            extractor=MorphologicalPhraseCandidateExtractor(min_support=2),
            inducer=RelationGraphTaxonomyInducer(
                proposer=HybridRelationProposer(
                    [
                        LexicalHeadSubsumptionProposer(min_support=2),
                        SupportSubsumptionProposer(min_support=2),
                    ]
                )
            ),
        ),
        StagedTaxonomyPipeline(
            name="seeded-expansion",
            extractor=MorphologicalPhraseCandidateExtractor(min_support=2),
            expander=SubsumptionTaxonomyExpander(allow_new_roots=True),
            seed=seed,
        ),
        DirectTaxonomyPipeline(
            name="direct-clustering",
            inducer=HierarchicalClusteringTaxonomyInducer(
                distance_thresholds=(0.82, 0.45),
                min_cluster_size=2,
            ),
        ),
    ]

    results = compare_pipelines(pipelines, pois, reference=reference)
    assert len(results) == 4
    assert [r.pipeline_name for r in results] == [
        "ngram-subsumption",
        "morph-hybrid",
        "seeded-expansion",
        "direct-clustering",
    ]
    assert all(r.evaluation is not None for r in results)
    assert all(r.structure_metrics.node_count > 0 for r in results)
    assert results[3].candidates == ()
    assert len(results[1].candidates) > 0

    ref_summary = summarize_taxonomy_structure(reference, poi_ids={p.id for p in pois})
    assert ref_summary.node_count == 4
    assert ref_summary.root_count == 2
    assert ref_summary.leaf_count == 3
    assert ref_summary.max_depth == 2
    assert ref_summary.poi_coverage == 1.0


def test_benchmark_pipelines_and_report():
    from poi_classifier.benchmark import (
        build_benchmark_pipelines,
        format_comparison_report,
        format_taxonomy_tree,
    )

    pois = _sample_turkish_pois()
    pipelines = build_benchmark_pipelines(min_support=2)
    assert len(pipelines) == 6

    results = compare_pipelines(pipelines, pois)
    assert [r.pipeline_name for r in results] == [
        "1-ngram-subsumption",
        "2-morph-subsumption",
        "3-morph-lexical-hybrid",
        "4-seeded-expansion",
        "5-direct-clustering",
        "6-turkiye-hybrid-engine",
    ]
    assert all(r.structure_metrics.node_count > 0 for r in results)

    report = format_comparison_report(
        results,
        pois,
        seed=2026,
        per_partition=9,
        partition_counts={"Food_and_Beverage": 9},
    )
    assert "Yöntem Karşılaştırma Tablosu" in report
    assert "Bilgi-Kuramsal ve Yapısal Kalite Ölçütleri" in report
    assert "Yarı-Otomatik Kalıp Madenciliği ve Empirical Bayes Kalibrasyonu" in report
    assert "`3-morph-lexical-hybrid`" in report
    assert "`5-direct-clustering`" in report
    assert "`6-turkiye-hybrid-engine`" in report
    assert "Balık Restoranı" in report
    assert "Örnek Tam Yol Dalları" in report
    assert "Örnek POI'ler Üzerinde Yöntemlerin Yan Yana Atama Karşılaştırması" in report
    assert "Çok Kanıtlı Türkiye Vaka İncelemeleri" in report

    tree_md = format_taxonomy_tree(results[-1], pois)
    assert "Türkiye Özgü Hibrit Taksonomi Ağacı" in tree_md
    assert "Hiyerarşi Ağacı" in tree_md
    assert "Yeme & İçme" in tree_md


def test_turkish_nlp_noise_agentive_and_idioms():
    assert is_noise_candidate_label("A.Ş.") is True
    assert is_noise_candidate_label("Ltd. Şti.") is True
    assert is_noise_candidate_label("Mahallesi") is True
    assert is_noise_candidate_label("Sokak") is True
    assert is_noise_candidate_label("Balık Restoranı") is False

    assert extract_agentive_stem("Hamsici") == "hamsi"
    assert extract_agentive_stem("Hamsicisi") == "hamsi"
    assert extract_agentive_stem("Kebapçısı") == "kebap"
    assert extract_agentive_stem("Kokoreççi") == "kokoreç"
    assert extract_agentive_stem("Künefecisi") == "künefe"

    eatery_idioms = detect_venue_idioms("Hasan'ın Yeri")
    assert any(sig.concept_id == "food.restaurants" for sig in eatery_idioms)

    # Archaeological site "Ören Yeri" must not trigger the eatery idiom.
    assert detect_venue_idioms("Efes Ören Yeri") == []


def test_knowledge_guided_hybrid_inducer_case_studies():
    inducer = KnowledgeGuidedHybridInducer(min_dynamic_support=None)

    # 1. Specialist name: Hamsici Hasan
    d1 = inducer.classify_poi(POI(id="c1", name="Hamsici Hasan"))
    assert len(d1) == 1
    assert d1[0].category_path == (
        "Yeme & İçme",
        "Restoranlar",
        "Balık Restoranları",
        "Hamsici",
    )
    assert d1[0].stopping_reason == "reached_most_specific_concept"

    # 2. Cultural / religious: Ayasofya Camisi
    d2 = inducer.classify_poi(POI(id="c2", name="Ayasofya Camisi"))
    assert len(d2) == 1
    assert d2[0].category_path == (
        "Kültür",
        "Dini Mekanlar",
        "İslami Mekanlar",
        "Camiler",
    )

    # 3a. Sparse name-only idiom: Hasan'ın Yeri stops safely at Restoranlar
    d3a = inducer.classify_poi(POI(id="c3a", name="Hasan'ın Yeri"))
    assert len(d3a) == 1
    assert d3a[0].category_path == ("Yeme & İçme", "Restoranlar")
    assert d3a[0].stopping_reason == "stopped_at_supported_ancestor"

    # 3b. Rich multi-evidence (name + hamsi menu): descends to Hamsici
    poi_rich = POI(
        id="c3b",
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
    d3b = inducer.classify_poi(poi_rich)
    assert len(d3b) == 1
    assert d3b[0].category_path == (
        "Yeme & İçme",
        "Restoranlar",
        "Balık Restoranları",
        "Hamsici",
    )
    assert d3b[0].confidence > d3a[0].confidence

    # Mixed kebab menu with only one hamsi dish must NOT trigger Hamsici
    poi_mixed = POI(
        id="c4",
        name="Hasan'ın Yeri",
        attribute_observations=(
            AttributeObservation(
                key="menu",
                raw_value=(
                    "Adana kebap, urfa kebap, kuzu şiş, pirzola, hamsi tava"
                ),
                source="menu_scrape",
            ),
        ),
    )
    d4 = inducer.classify_poi(poi_mixed)
    assert all("Hamsici" not in dec.category_path for dec in d4)

    # Martyr dedication in school name must NOT misclassify as police/gendarmerie
    d_school = inducer.classify_poi(
        POI(id="c5", name="Kayapa Şehit Jandarma Er Eyüp Gürsoy İlkokulu")
    )
    assert [dec.category_path for dec in d_school] == [
        ("Eğitim", "Okullar", "İlkokullar")
    ]

    # Ambulance station must classify as health clinic, NOT rail station
    d_amb = inducer.classify_poi(
        POI(id="c6", name="İl Ambulans Servisi 2 Nolu İstasyonu")
    )
    assert [dec.category_path for dec in d_amb] == [
        ("Sağlık", "Poliklinikler ve Merkezler")
    ]

    # 3c. Kahvehane reviews override name-only eatery prior cleanly
    poi_kahvehane = POI(
        id="c3c",
        name="Hasan'ın Yeri",
        attribute_observations=(
            AttributeObservation(
                key="reviews",
                raw_value="Köy kahvesi, demleme çay ocağı, tavla, okey, pişti",
                source="review_text",
            ),
        ),
    )
    d3c = inducer.classify_poi(poi_kahvehane)
    assert [dec.category_path for dec in d3c] == [
        ("Yeme & İçme", "Kafe ve Çay Mekanları", "Kıraathaneler")
    ]
    assert all("Restoranlar" not in dec.category_path for dec in d3c)

    # Compound sub-span & morpho-syntactic NP modifier disambiguation
    assert [
        d.category_path
        for d in inducer.classify_poi(POI(id="c7", name="Aytaç Halı Saha"))
    ] == [("Spor ve Açık Alan", "Spor Tesisleri", "Halı Sahalar")]
    assert [
        d.category_path
        for d in inducer.classify_poi(POI(id="c8", name="Konak Mobilya"))
    ] == [("Alışveriş", "Mağazalar", "Mobilya ve Halı")]
    assert [
        d.category_path
        for d in inducer.classify_poi(POI(id="c9", name="Hisar Apartmanı"))
    ] == [("Konaklama", "Konut ve Siteler")]
    assert [
        d.category_path
        for d in inducer.classify_poi(POI(id="c10", name="Adliye Taksi"))
    ] == [("Ulaşım", "İstasyon ve Duraklar", "Taksi ve Otoparklar")]

    # Corporate noise alone produces no spurious taxonomy node
    taxonomy = inducer.induce_from_pois(
        [
            POI(id="c1", name="Hamsici Hasan"),
            POI(id="c2", name="Ayasofya Camisi"),
            POI(id="c3a", name="Hasan'ın Yeri"),
            POI(id="noise", name="ABC A.Ş. Ltd. Şti."),
        ]
    )
    taxonomy.validate({"c1", "c2", "c3a", "noise"})
    assigned_ids = {a.poi_id for a in taxonomy.assignments}
    assert assigned_ids == {"c1", "c2", "c3a"}
    assert "noise" not in assigned_ids


def test_cue_pattern_miner_and_empirical_bayes_calibrator():
    pois = [
        POI(id="m1", name="Hasan'ın Yeri"),
        POI(id="m2", name="Dayının Yeri"),
        POI(id="m3", name="Necip Usta'nın Yeri Kahvehane"),
        POI(id="m4", name="19 Mayıs Anadolu Lisesi"),
        POI(id="m5", name="Atatürk Anadolu Lisesi"),
        POI(id="m6", name="Hamsici Hasan"),
        POI(id="m7", name="Hamsici Ali"),
    ]
    candidates = CuePatternMiner().mine_from_pois(pois, min_support=2)
    cue_types = {c.pattern_type for c in candidates}
    assert "possessive_idiom" in cue_types
    assert "head_frame" in cue_types
    assert "agentive_suffix" in cue_types
    assert any(c.cue_id == "cue:idiom:possessive_yeri" and c.support == 3 for c in candidates)

    anchors = {
        "m1": ["food.cafe.kiraathane"],
        "m2": ["food.cafe.kiraathane"],
        "m3": ["food.cafe.kiraathane"],
    }
    calibrated = EmpiricalBayesCueCalibrator().calibrate(pois, anchors)
    yeri_rule = next(r for r in calibrated if r.cue_id == "cue:idiom:possessive_yeri")
    assert yeri_rule.support == 3
    assert yeri_rule.empirical_counts["food.cafe.kiraathane"] == 3
    assert (
        yeri_rule.posterior_distribution["food.cafe.kiraathane"]
        > yeri_rule.prior_distribution["food.cafe.kiraathane"]
    )
    assert (
        yeri_rule.posterior_distribution["food.restaurants"]
        < yeri_rule.prior_distribution["food.restaurants"]
    )


def test_soft_wu_palmer_and_intrinsic_quality_metrics():
    sim = wu_palmer_path_similarity(
        ("Yeme & İçme", "Restoranlar", "Hamsici"),
        ("Yeme & İçme", "Restoranlar", "Balık Restoranları", "Hamsici"),
    )
    assert abs(sim - (6.0 / 7.0)) < 1e-6
    assert sim > 0.80

    pois = [POI(id="p1", name="Hamsici Hasan"), POI(id="p2", name="Ayasofya Camisi")]
    pred = Taxonomy(
        nodes=(
            TaxonomyNode(id="food", label="Yeme & İçme"),
            TaxonomyNode(id="rest", label="Restoranlar"),
            TaxonomyNode(id="hamsi", label="Hamsici"),
        ),
        edges=(
            TaxonomyEdge(parent_id="food", child_id="rest"),
            TaxonomyEdge(parent_id="rest", child_id="hamsi"),
        ),
        assignments=(POICategoryAssignment(poi_id="p1", category_id="hamsi"),),
    )
    ref = Taxonomy(
        nodes=(
            TaxonomyNode(id="food", label="Yeme & İçme"),
            TaxonomyNode(id="rest", label="Restoranlar"),
            TaxonomyNode(id="fish", label="Balık Restoranları"),
            TaxonomyNode(id="hamsi", label="Hamsici"),
        ),
        edges=(
            TaxonomyEdge(parent_id="food", child_id="rest"),
            TaxonomyEdge(parent_id="rest", child_id="fish"),
            TaxonomyEdge(parent_id="fish", child_id="hamsi"),
        ),
        assignments=(POICategoryAssignment(poi_id="p1", category_id="hamsi"),),
    )
    soft_eval = evaluate_taxonomy_soft(pred, ref, poi_ids=("p1", "p2"))
    assert soft_eval.covered_pair_count == 1
    assert soft_eval.mean_wu_palmer_similarity > 0.80
    assert soft_eval.ancestor_f1 is not None and soft_eval.ancestor_f1 > 0.50
    assert soft_eval.mean_wu_palmer_similarity > soft_eval.ancestor_f1

    # Clean disjoint hierarchy beats noisy flat clustering on intrinsic quality
    clean_pois = [
        POI(id="a1", name="Karadeniz Hamsici Hasan"),
        POI(id="a2", name="Mavi Hamsici Ali"),
        POI(id="b1", name="Fatih Camisi"),
        POI(id="b2", name="Ahmet Camii"),
    ]
    clean_tree = KnowledgeGuidedHybridInducer(min_dynamic_support=None).induce_from_pois(clean_pois)
    flat_tree = Taxonomy(
        nodes=(TaxonomyNode(id="flat", label="Hepsi"),),
        edges=(),
        assignments=tuple(POICategoryAssignment(poi_id=p.id, category_id="flat") for p in clean_pois),
    )
    q_clean = evaluate_intrinsic_taxonomy_quality(clean_tree, clean_pois)
    q_flat = evaluate_intrinsic_taxonomy_quality(flat_tree, clean_pois)
    assert q_clean.sibling_divergence >= 0.0
    assert q_clean.structural_balance > q_flat.structural_balance
    assert q_clean.overall_quality_score > q_flat.overall_quality_score


def test_turkiye_general_linguistic_and_domain_coverage() -> None:
    inducer = KnowledgeGuidedHybridInducer(min_dynamic_support=None)

    # Open-air pazar yeri must NOT be classified as a restaurant
    d_pazar = inducer.classify_poi(POI(id="g1", name="Gümüşyaka Pazar Yeri"))
    assert all("Restoranlar" not in dec.category_path for dec in d_pazar)

    # Address-headed street with doctor title must resolve to roads, NOT clinics
    d_street = inducer.classify_poi(
        POI(id="g2", name="Prof. Dr. Atakan Yalçın Caddesi")
    )
    assert [dec.category_path for dec in d_street] == [
        ("Ulaşım", "Yollar, Caddeler ve Sokaklar")
    ]

    # Medical practitioner title without address head resolves to clinics
    d_doc = inducer.classify_poi(POI(id="g3", name="Op. Dr. Celal Alioğlu"))
    assert [dec.category_path for dec in d_doc] == [
        ("Sağlık", "Poliklinikler ve Merkezler")
    ]

    # Mid-phrase street modifier before a business head resolves to construction, NOT road
    d_biz = inducer.classify_poi(
        POI(id="g4", name="Şahinbey Caddesi Edk İnşaat")
    )
    assert [dec.category_path for dec in d_biz] == [
        ("Hizmetler", "İş, İnşaat ve Sanayi", "İnşaat ve Yapı")
    ]


def test_hybrid_inducer_applies_empirical_bayes_cue_calibration() -> None:
    inducer = KnowledgeGuidedHybridInducer(min_dynamic_support=None, calibrate_cues=True)
    corpus = [
        POI(id="eb1", name="Ali'nin Yeri Kebap Salonu"),
        POI(id="eb2", name="Veli'nin Yeri Restoran"),
        POI(id="eb3", name="Hasan'ın Yeri"),
    ]
    inducer.induce_from_pois(corpus)
    assert inducer.calibrated_cue_supports.get("cue:idiom:possessive_yeri", 0) >= 2

    decision = inducer.classify_poi(POI(id="eb3", name="Hasan'ın Yeri"))
    assert len(decision) == 1
    assert decision[0].category_path == ("Yeme & İçme", "Restoranlar")
    assert any(
        "Empirical Bayes calibrated" in ev.reason
        for ev in decision[0].evidence
    )


def test_multi_source_real_observations_and_source_reliability() -> None:
    inducer = KnowledgeGuidedHybridInducer(min_dynamic_support=None)

    # Ambiguous foreign name resolved via website slug
    poi_hotel = POI(
        id="ms1",
        name="Die Wassermühle",
        attribute_observations=(
            AttributeObservation(
                key="website",
                raw_value="https://wassermuehle-hotel.com/",
                source="osm_website",
            ),
        ),
    )
    d_hotel = inducer.classify_poi(poi_hotel)
    assert [d.category_path for d in d_hotel] == [("Konaklama", "Oteller")]

    # Turkish academic domain TLD (.edu.tr) resolves abbreviated university name
    poi_uni = POI(
        id="ms2",
        name="İTÜ",
        attribute_observations=(
            AttributeObservation(
                key="website",
                raw_value="https://www.itu.edu.tr",
                source="official_web",
            ),
        ),
    )
    d_uni = inducer.classify_poi(poi_uni)
    assert [d.category_path for d in d_uni] == [
        ("Eğitim", "Yükseköğretim", "Üniversiteler ve Fakülteler")
    ]

    # Municipal operator / .bel.tr must NOT hijack an explicit park name
    poi_park = POI(
        id="ms3",
        name="Moda Parkı",
        attribute_observations=(
            AttributeObservation(
                key="operator",
                raw_value="Kadıköy Belediyesi",
                source="osm_operator",
            ),
            AttributeObservation(
                key="website",
                raw_value="https://www.kadikoy.bel.tr",
                source="osm_website",
            ),
        ),
    )
    d_park = inducer.classify_poi(poi_park)
    assert [d.category_path for d in d_park] == [
        ("Spor ve Açık Alan", "Parklar ve Rekreasyon", "Parklar")
    ]

    # Wikipedia title with language prefix resolves landform
    poi_wiki = POI(
        id="ms4",
        name="Kelebekler",
        attribute_observations=(
            AttributeObservation(
                key="wikipedia",
                raw_value="tr:Kelebekler Vadisi",
                source="wikipedia",
            ),
        ),
    )
    d_wiki = inducer.classify_poi(poi_wiki)
    assert [d.category_path for d in d_wiki] == [
        ("Spor ve Açık Alan", "Doğal Alanlar ve Yer Şekilleri", "Tepeler ve Yaylalar")
    ]

    # Low source_reliability prevents noisy observation from forcing leaf descent
    poi_low_rel = POI(
        id="ms5",
        name="Hasan'ın Yeri",
        attribute_observations=(
            AttributeObservation(
                key="menu",
                raw_value="Karadeniz tava hamsi, ızgara hamsi, hamsi kuşu, hamsili pilav",
                source="noisy_scrape",
                source_reliability=0.30,
            ),
        ),
    )
    d_low = inducer.classify_poi(poi_low_rel)
    assert all("Hamsici" not in d.category_path for d in d_low)

    # Wikipedia comma-separated district qualifier ("tr:Çaylaköy, Saray") must NOT trigger castles
    poi_wiki_disambig = POI(
        id="ms6",
        name="Çayla",
        attribute_observations=(
            AttributeObservation(
                key="wikipedia",
                raw_value="tr:Çaylaköy, Saray",
                source="wikipedia",
            ),
        ),
    )
    d_wiki_disambig = inducer.classify_poi(poi_wiki_disambig)
    assert all("Kaleler ve Saraylar" not in d.category_path for d in d_wiki_disambig)

    # English tourist heritage term ("Tomb") resolves to Türbeler
    d_tomb = inducer.classify_poi(POI(id="ms7", name="Sultan Tombs Of Hagia Sophia"))
    assert [d.category_path for d in d_tomb] == [
        ("Kültür", "Dini Mekanlar", "İslami Mekanlar", "Türbeler")
    ]


def test_semantic_fallback_dual_gate_abstention_and_cascade() -> None:
    from collections.abc import Sequence
    import numpy as np
    from poi_classifier.hierarchy.semantic_fallback import SemanticFallbackMatcher

    def fake_encode(texts: Sequence[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            low = t.lower()
            if "ayakkabı" in low or "kundura" in low or "giyim" in low:
                vecs.append([1.0, 0.0, 0.0])
            elif "restoran" in low or "yemek" in low or "kebap" in low:
                vecs.append([0.0, 1.0, 0.0])
            elif "belirsiz iki kök" in low:
                # Equally close to retail and food -> fails margin gate
                vecs.append([0.707, 0.707, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)

    matcher = SemanticFallbackMatcher(
        encode_passages=fake_encode,
        encode_queries=fake_encode,
        model_label="fake-e5",
        min_similarity=0.85,
        min_margin=0.05,
        anchor_blend_weight=0.0,
    )
    inducer = KnowledgeGuidedHybridInducer(
        min_dynamic_support=None,
        semantic_fallback=matcher,
    )

    pois = [
        POI(id="s1", name="Hamsici Hasan"),
        POI(id="s2", name="Menikoğlu Kundura"),
        POI(id="s3", name="Belirsiz İki Kök"),
        POI(id="s4", name="Xyz999"),
    ]
    taxonomy = inducer.induce_from_pois(pois)
    assigned_by_poi = {a.poi_id: a.category_id for a in taxonomy.assignments}

    # s1 resolved deterministically (never overwritten by semantic fallback)
    assert assigned_by_poi["s1"] == "food.restaurants.fish.hamsici"
    assert "s1" not in inducer.last_semantic_decisions

    # s2 ("Menikoğlu Kundura") resolved cleanly via semantic fallback
    assert "s2" in inducer.last_semantic_decisions
    assert inducer.last_semantic_decisions["s2"].stopping_reason == "semantic_fallback_match"
    assert inducer.last_semantic_decisions["s2"].evidence[0].field == "semantic_fallback"
    assert assigned_by_poi["s2"].startswith("retail.")

    # s3 (tied across roots -> fails margin gate) & s4 (orthogonal -> fails similarity gate) abstain
    assert "s3" not in assigned_by_poi
    assert "s4" not in assigned_by_poi
