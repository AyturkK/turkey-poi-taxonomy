from pathlib import Path

from poi_classifier.gold_eval import (
    GOLD_DIR,
    evaluate_against_gold,
    export_ontology_codebook,
    load_gold_csv,
)


def test_curated_gold_csv_loads_and_multi_source_beats_name_only() -> None:
    gold_path = GOLD_DIR / "turkiye-curated-gold-v1.csv"
    assert gold_path.exists()

    records = load_gold_csv(gold_path)
    assert len(records) == 50

    m_name = evaluate_against_gold(
        records,
        condition="A: Name-Only",
        use_external_observations=False,
    )
    m_multi = evaluate_against_gold(
        records,
        condition="B: Name + Multi-Source",
        use_external_observations=True,
    )

    assert m_multi.covered_resolvable > m_name.covered_resolvable
    assert m_multi.hierarchical_f1 > m_name.hierarchical_f1
    assert m_multi.mean_wu_palmer_all_resolvable > m_name.mean_wu_palmer_all_resolvable
    # Must safely abstain on unresolvable / noisy records
    assert m_multi.safe_abstention_rate == 1.0
    assert m_multi.root_accuracy >= 0.95


def test_export_ontology_codebook_writes_valid_markdown(tmp_path: Path) -> None:
    out = export_ontology_codebook(tmp_path / "codebook.md")
    text = out.read_text(encoding="utf-8")
    assert "`food.restaurants.fish.hamsici`" in text
    assert "`transport.roads`" in text
    assert "resolvable_from_evidence" in text
