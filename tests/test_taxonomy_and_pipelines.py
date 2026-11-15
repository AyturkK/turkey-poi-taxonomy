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
    detect_venue_idioms,
    extract_agentive_stem,
    is_noise_candidate_label,
)
from poi_classifier.evaluation import summarize_taxonomy_structure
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
