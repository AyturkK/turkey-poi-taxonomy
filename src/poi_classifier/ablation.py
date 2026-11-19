"""Multi-source observation fusion ablation & large-scale Empirical Bayes study."""

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

from poi_classifier.benchmark import DEFAULT_ARCHIVE
from poi_classifier.data.anythingpoi_turkey import AnythingPOITurkeyAdapter
from poi_classifier.domain.cue_graph import (
    CalibratedCueRule,
    EmpiricalBayesCueCalibrator,
)
from poi_classifier.evaluation import evaluate_intrinsic_taxonomy_quality
from poi_classifier.hierarchy.evidence_classifier import (
    KnowledgeGuidedHybridInducer,
    POIClassificationDecision,
)
from poi_classifier.hierarchy.semantic_fallback import SemanticFallbackMatcher
from poi_classifier.models import AttributeObservation, POI
from poi_classifier.paths import DATA_DIR
from poi_classifier.taxonomy import Taxonomy

NON_LEAKAGE_EXTERNAL_FIELDS: tuple[str, ...] = (
    "brand",
    "operator",
    "website",
    "wikipedia",
)
_MISSING_TEXT = {"", "nan", "none", "null", "<na>"}


@dataclass(frozen=True)
class AblationConditionSummary:
    """Quantitative metrics for one ablation condition."""

    name: str
    total_pois: int
    covered_pois: int
    coverage_rate: float
    enriched_subset_size: int
    enriched_covered_pois: int
    enriched_coverage_rate: float
    node_count: int
    root_count: int
    max_depth: int
    mean_assignment_depth: float
    branch_cohesion: float
    sibling_divergence: float
    structural_balance: float
    overall_quality: float


@dataclass(frozen=True)
class AblationExampleDiff:
    """One concrete POI whose classification improved with external observations."""

    poi_id: str
    poi_name: str
    diff_type: str  # "newly_covered" or "deepened"
    name_only_path: str
    multi_source_path: str
    multi_source_confidence: float
    external_observations: tuple[str, ...]
    supporting_evidence: tuple[str, ...]


def _clean_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text.casefold() in _MISSING_TEXT:
        return None
    return text


def build_ablation_datasets(
    sampled_by_partition: Mapping[str, Sequence[POI]],
    *,
    external_fields: Sequence[str] = NON_LEAKAGE_EXTERNAL_FIELDS,
) -> tuple[list[POI], list[POI], set[str], dict[str, int]]:
    """Build paired leak-free Name-Only and Multi-Source POI lists."""

    name_only_pois: list[POI] = []
    multi_source_pois: list[POI] = []
    enriched_ids: set[str] = set()
    field_fill_counts: Counter[str] = Counter()

    seen_ids: set[str] = set()
    for partition in sorted(sampled_by_partition):
        for raw_poi in sampled_by_partition[partition]:
            if raw_poi.id in seen_ids:
                continue
            seen_ids.add(raw_poi.id)

            name_only_pois.append(POI(id=raw_poi.id, name=raw_poi.name))

            observations: list[AttributeObservation] = []
            for field in external_fields:
                cleaned = _clean_text(raw_poi.attributes.get(field))
                if cleaned is not None:
                    field_fill_counts[field] += 1
                    observations.append(
                        AttributeObservation(
                            key=field,
                            raw_value=cleaned,
                            source=f"anythingpoi.{field}",
                        )
                    )
            if observations:
                enriched_ids.add(raw_poi.id)
            multi_source_pois.append(
                POI(
                    id=raw_poi.id,
                    name=raw_poi.name,
                    attribute_observations=tuple(observations),
                )
            )

    return name_only_pois, multi_source_pois, enriched_ids, dict(field_fill_counts)


def _evaluate_condition(
    *,
    name: str,
    pois: Sequence[POI],
    enriched_ids: set[str],
    min_dynamic_support: int | None,
    collect_calibrated_rules: bool = False,
    semantic_fallback: SemanticFallbackMatcher | None = None,
) -> tuple[
    AblationConditionSummary,
    Taxonomy,
    dict[str, list[POIClassificationDecision]],
    list[CalibratedCueRule],
    dict[str, POIClassificationDecision],
]:
    inducer = KnowledgeGuidedHybridInducer(
        min_dynamic_support=min_dynamic_support,
        calibrate_cues=True,
        semantic_fallback=semantic_fallback,
    )
    taxonomy = inducer.induce_from_pois(pois)
    semantic_decisions = dict(inducer.last_semantic_decisions)
    decisions_by_id: dict[str, list[POIClassificationDecision]] = {}
    for poi in pois:
        if poi.id in semantic_decisions:
            decisions_by_id[poi.id] = [semantic_decisions[poi.id]]
        else:
            decisions_by_id[poi.id] = inducer._classify_from_signals(
                poi, inducer.extract_poi_evidence(poi)
            )

    assigned_ids = {a.poi_id for a in taxonomy.assignments}
    enriched_covered = len(assigned_ids & enriched_ids)

    depths: list[int] = []
    for decs in decisions_by_id.values():
        if decs:
            depths.append(max(len(d.category_path) for d in decs))
    mean_depth = (sum(depths) / len(depths)) if depths else 0.0

    quality = evaluate_intrinsic_taxonomy_quality(taxonomy, pois)

    calibrated_rules: list[CalibratedCueRule] = []
    if collect_calibrated_rules:
        anchor_assignments: dict[str, list[str]] = {}
        for poi in pois:
            anchor_signals = [
                sig
                for sig in inducer.extract_poi_evidence(poi)
                if sig.cue_group is None
            ]
            if anchor_signals:
                anchor_decs = inducer._classify_from_signals(poi, anchor_signals)
                if anchor_decs:
                    anchor_assignments[poi.id] = [d.category_id for d in anchor_decs]
        calibrated_rules = EmpiricalBayesCueCalibrator(
            specs=tuple(inducer.specs_by_id.values())
        ).calibrate(pois, anchor_assignments)

    parent_by_child = {edge.child_id: edge.parent_id for edge in taxonomy.edges}
    roots = [n.id for n in taxonomy.nodes if n.id not in parent_by_child]

    def _node_depth(nid: str) -> int:
        d = 1
        cur = nid
        while cur in parent_by_child:
            cur = parent_by_child[cur]
            d += 1
        return d

    max_depth = max((_node_depth(n.id) for n in taxonomy.nodes), default=0)

    summary = AblationConditionSummary(
        name=name,
        total_pois=len(pois),
        covered_pois=len(assigned_ids),
        coverage_rate=round(len(assigned_ids) / len(pois), 4) if pois else 0.0,
        enriched_subset_size=len(enriched_ids),
        enriched_covered_pois=enriched_covered,
        enriched_coverage_rate=(
            round(enriched_covered / len(enriched_ids), 4)
            if enriched_ids
            else 0.0
        ),
        node_count=len(taxonomy.nodes),
        root_count=len(roots),
        max_depth=max_depth,
        mean_assignment_depth=round(mean_depth, 3),
        branch_cohesion=round(quality.intra_branch_coherence, 4),
        sibling_divergence=round(quality.sibling_divergence, 4),
        structural_balance=round(quality.structural_balance, 4),
        overall_quality=round(quality.overall_quality_score, 4),
    )
    return summary, taxonomy, decisions_by_id, calibrated_rules, semantic_decisions


def _collect_diffs(
    multi_source_pois: Sequence[POI],
    name_only_decisions: Mapping[str, Sequence[POIClassificationDecision]],
    multi_decisions: Mapping[str, Sequence[POIClassificationDecision]],
) -> tuple[int, int, list[AblationExampleDiff]]:
    newly_covered_count = 0
    deepened_count = 0
    newly_examples: list[AblationExampleDiff] = []
    deepened_examples: list[AblationExampleDiff] = []

    for poi in multi_source_pois:
        if not poi.attribute_observations:
            continue
        base = name_only_decisions.get(poi.id, ())
        rich = multi_decisions.get(poi.id, ())
        if not rich:
            continue

        top_rich = rich[0]
        obs_desc = tuple(
            f"{obs.key}={str(obs.raw_value)[:70]}" for obs in poi.attribute_observations
        )
        ev_desc = tuple(
            f"[{ev.field}] {ev.matched_text} -> {ev.concept_id} ({ev.weight:.2f})"
            for ev in top_rich.evidence[:4]
        )

        if not base:
            newly_covered_count += 1
            if len(newly_examples) < 15:
                newly_examples.append(
                    AblationExampleDiff(
                        poi_id=poi.id,
                        poi_name=poi.name or "",
                        diff_type="newly_covered",
                        name_only_path="(kapsam dışı)",
                        multi_source_path=" > ".join(top_rich.category_path),
                        multi_source_confidence=round(top_rich.confidence, 3),
                        external_observations=obs_desc,
                        supporting_evidence=ev_desc,
                    )
                )
        else:
            top_base = base[0]
            if (
                len(top_rich.category_path) > len(top_base.category_path)
                and top_rich.category_path[: len(top_base.category_path)]
                == top_base.category_path
            ):
                deepened_count += 1
                if len(deepened_examples) < 15:
                    deepened_examples.append(
                        AblationExampleDiff(
                            poi_id=poi.id,
                            poi_name=poi.name or "",
                            diff_type="deepened",
                            name_only_path=" > ".join(top_base.category_path),
                            multi_source_path=" > ".join(top_rich.category_path),
                            multi_source_confidence=round(top_rich.confidence, 3),
                            external_observations=obs_desc,
                            supporting_evidence=ev_desc,
                        )
                    )

    return newly_covered_count, deepened_count, newly_examples + deepened_examples


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def format_ablation_report(
    *,
    seed: int,
    per_partition: int,
    field_fill_counts: Mapping[str, int],
    name_only: AblationConditionSummary,
    multi_source: AblationConditionSummary,
    newly_covered_count: int,
    deepened_count: int,
    examples: Sequence[AblationExampleDiff],
    calibrated_rules: Sequence[CalibratedCueRule],
    semantic_summary: AblationConditionSummary | None = None,
    semantic_decisions: Mapping[str, POIClassificationDecision] | None = None,
) -> str:
    lines: list[str] = [
        "# Çoklu-Kaynak Gözlem Füzyonu Ablasyonu ve Büyük Ölçekli Empirical Bayes Raporu",
        "",
        "## Deney Koşulu (Sızıntısız Gerçek Türkiye Verisi)",
        f"- Toplam POI: **{name_only.total_pois}** (`18` Parquet bölümü × ~`{per_partition}` kayıt, `seed={seed}`)",
        f"- Dış gözlem içeren alt-küme (`enriched subset`): **{name_only.enriched_subset_size}** POI (%{name_only.enriched_subset_size / max(1, name_only.total_pois) * 100:.1f})",
        "- Kullanılan sızıntısız dış alanlar: "
        + ", ".join(
            f"`{k}` ({field_fill_counts.get(k, 0)})"
            for k in NON_LEAKAGE_EXTERNAL_FIELDS
        ),
        "- Yasaklı/sızıntı sütunlar (`tier1`, `tier2`, `osm_category`, `overture_category`, `overture_categories`) kesinlikle kullanılmadı.",
        "",
        "## Ablasyon Karşılaştırması (`Name-Only` vs `Multi-Source` vs `Semantic Fallback`)",
        "",
        "| Koşul | Genel Kapsama | Dış Gözlemli Alt-Küme Kapsaması | Düğüm / Kök | Ort. Derinlik | Kardeş Ayrışması (JSD) | Yapısal Denge | Bilgi-Kuramsal Kalite |",
        "| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
        f"| `A: Name-Only` | {name_only.covered_pois} ({name_only.coverage_rate * 100:.1f}%) | {name_only.enriched_covered_pois}/{name_only.enriched_subset_size} ({name_only.enriched_coverage_rate * 100:.1f}%) | {name_only.node_count} / {name_only.root_count} | {name_only.mean_assignment_depth:.3f} | {name_only.sibling_divergence:.3f} | {name_only.structural_balance:.3f} | {name_only.overall_quality:.3f} |",
        f"| `B: Name + Multi-Source` | {multi_source.covered_pois} ({multi_source.coverage_rate * 100:.1f}%) | {multi_source.enriched_covered_pois}/{multi_source.enriched_subset_size} ({multi_source.enriched_coverage_rate * 100:.1f}%) | {multi_source.node_count} / {multi_source.root_count} | {multi_source.mean_assignment_depth:.3f} | {multi_source.sibling_divergence:.3f} | {multi_source.structural_balance:.3f} | {multi_source.overall_quality:.3f} |",
    ]
    if semantic_summary is not None:
        lines.append(
            f"| `C: Multi-Source + Semantic Fallback` | {semantic_summary.covered_pois} ({semantic_summary.coverage_rate * 100:.1f}%) | {semantic_summary.enriched_covered_pois}/{semantic_summary.enriched_subset_size} ({semantic_summary.enriched_coverage_rate * 100:.1f}%) | {semantic_summary.node_count} / {semantic_summary.root_count} | {semantic_summary.mean_assignment_depth:.3f} | {semantic_summary.sibling_divergence:.3f} | {semantic_summary.structural_balance:.3f} | {semantic_summary.overall_quality:.3f} |"
        )
    lines.extend(
        [
            "",
            f"- **Yalnızca isimle kapsanamayıp dış gözlemle yeni çözülen POI:** **{newly_covered_count}**",
            f"- **İsimle üst düğümde kalıp dış gözlemle alt düğüme derinleşen POI:** **{deepened_count}**",
        ]
    )
    if semantic_decisions is not None:
        lines.append(
            f"- **Anlamsal (embedding) fallback ile uzun kuyruktan kurtarılan POI:** **{len(semantic_decisions)}**"
        )
    lines.extend(
        [
            "",
            "## Büyük Ölçekli Empirical Bayes Kalıp Kalibrasyonu (`P_hat(c | cue)`)",
            "",
            "| Kalıp (Cue) | Bağımsız Çapa Destek (`n`) | Öncül -> Kalibre Dağılım (İlk 3) |",
            "| --- | ---: | --- |",
        ]
    )

    for rule in calibrated_rules:
        top_items = list(rule.posterior_distribution.items())[:3]
        formatted = ", ".join(
            f"`{cid}`: {rule.prior_distribution.get(cid, 0.0):.2f} -> **{post:.2f}** (n={rule.empirical_counts.get(cid, 0)})"
            for cid, post in top_items
        )
        lines.append(f"| {_escape_md(rule.label)} | {rule.support} | {formatted} |")

    newly = [ex for ex in examples if ex.diff_type == "newly_covered"]
    deepened = [ex for ex in examples if ex.diff_type == "deepened"]

    if newly:
        lines.extend(
            [
                "",
                "## Somut Örnekler: İsimle Çözülemeyip Dış Gözlemle Çözülen POI'ler",
                "",
                "| POI Adı | Dış Gözlem(ler) | Yeni Taksonomi Yolu | Güven |",
                "| --- | --- | --- | ---: |",
            ]
        )
        for ex in newly[:12]:
            lines.append(
                f"| {_escape_md(ex.poi_name)} | {_escape_md('; '.join(ex.external_observations))} | {_escape_md(ex.multi_source_path)} | {ex.multi_source_confidence:.2f} |"
            )

    if deepened:
        lines.extend(
            [
                "",
                "## Somut Örnekler: Dış Gözlemle Daha Derin Alt Kategoriye İnen POI'ler",
                "",
                "| POI Adı | Sadece İsim Yolu | Çoklu-Kaynak Yolu | Dış Gözlem(ler) |",
                "| --- | --- | --- | --- |",
            ]
        )
        for ex in deepened[:12]:
            lines.append(
                f"| {_escape_md(ex.poi_name)} | {_escape_md(ex.name_only_path)} | {_escape_md(ex.multi_source_path)} | {_escape_md('; '.join(ex.external_observations))} |"
            )

    if semantic_decisions:
        sorted_sem = sorted(
            semantic_decisions.values(),
            key=lambda d: (-d.confidence, d.poi_name),
        )
        lines.extend(
            [
                "",
                "## Somut Örnekler: Anlamsal (Embedding) Fallback ile Uzun Kuyruktan Kurtarılan POI'ler",
                "",
                "| POI Adı | Anlamsal Taksonomi Yolu | Güven | Kanıt (Benzerlik & Marj) |",
                "| --- | --- | ---: | --- |",
            ]
        )
        sample_sem = sorted_sem[:12] + (sorted_sem[-6:] if len(sorted_sem) > 18 else [])
        for dec in sample_sem:
            reason = dec.evidence[0].reason if dec.evidence else ""
            lines.append(
                f"| {_escape_md(dec.poi_name)} | {_escape_md(' > '.join(dec.category_path))} | {dec.confidence:.2f} | {_escape_md(reason)} |"
            )

    return "\n".join(lines) + "\n"


def run_ablation(
    *,
    archive: Path = DEFAULT_ARCHIVE,
    per_partition: int = 500,
    seed: int = 9999,
    min_dynamic_support: int | None = 3,
    output_dir: Path | None = None,
    with_semantic_fallback: bool = False,
    min_similarity: float = 0.855,
    min_margin: float = 0.025,
) -> dict[str, object]:
    adapter = AnythingPOITurkeyAdapter(archive)
    sampled = adapter.sample_per_partition(
        per_partition,
        seed=seed,
        columns=NON_LEAKAGE_EXTERNAL_FIELDS,
    )
    name_only_pois, multi_source_pois, enriched_ids, fill_counts = (
        build_ablation_datasets(sampled)
    )

    name_summary, _, name_decs, _, _ = _evaluate_condition(
        name="Name-Only",
        pois=name_only_pois,
        enriched_ids=enriched_ids,
        min_dynamic_support=min_dynamic_support,
    )
    multi_summary, _, multi_decs, cal_rules, _ = _evaluate_condition(
        name="Name + Multi-Source",
        pois=multi_source_pois,
        enriched_ids=enriched_ids,
        min_dynamic_support=min_dynamic_support,
        collect_calibrated_rules=True,
    )

    semantic_summary: AblationConditionSummary | None = None
    semantic_decisions: dict[str, POIClassificationDecision] | None = None
    if with_semantic_fallback:
        matcher = SemanticFallbackMatcher(
            min_similarity=min_similarity,
            min_margin=min_margin,
        )
        semantic_summary, _, _, _, semantic_decisions = _evaluate_condition(
            name="Multi-Source + Semantic Fallback",
            pois=multi_source_pois,
            enriched_ids=enriched_ids,
            min_dynamic_support=min_dynamic_support,
            semantic_fallback=matcher,
        )

    newly_count, deepened_count, examples = _collect_diffs(
        multi_source_pois, name_decs, multi_decs
    )
    report = format_ablation_report(
        seed=seed,
        per_partition=per_partition,
        field_fill_counts=fill_counts,
        name_only=name_summary,
        multi_source=multi_summary,
        newly_covered_count=newly_count,
        deepened_count=deepened_count,
        examples=examples,
        calibrated_rules=cal_rules,
        semantic_summary=semantic_summary,
        semantic_decisions=semantic_decisions,
    )

    out = output_dir or (
        DATA_DIR / "interim" / f"ablation-seed-{seed}-n-{per_partition}"
    )
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "ablation_report.md"
    metrics_path = out / "ablation_metrics.json"
    report_path.write_text(report, encoding="utf-8")

    payload = {
        "seed": seed,
        "per_partition": per_partition,
        "field_fill_counts": fill_counts,
        "name_only": asdict(name_summary),
        "multi_source": asdict(multi_summary),
        "semantic_fallback": asdict(semantic_summary) if semantic_summary else None,
        "semantic_rescued_count": len(semantic_decisions) if semantic_decisions is not None else 0,
        "newly_covered_count": newly_count,
        "deepened_count": deepened_count,
        "examples": [asdict(ex) for ex in examples],
    }
    metrics_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "report": report,
        "report_path": str(report_path),
        "metrics_path": str(metrics_path),
        "payload": payload,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Run leak-free Name-Only vs Multi-Source vs Semantic Fallback ablation."
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--per-partition", type=int, default=500)
    parser.add_argument("--seed", type=int, default=9999)
    parser.add_argument("--min-support", type=int, default=3)
    parser.add_argument("--with-semantic-fallback", action="store_true")
    parser.add_argument("--min-similarity", type=float, default=0.855)
    parser.add_argument("--min-margin", type=float, default=0.025)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    result = run_ablation(
        archive=args.archive,
        per_partition=args.per_partition,
        seed=args.seed,
        min_dynamic_support=args.min_support,
        output_dir=args.output_dir,
        with_semantic_fallback=args.with_semantic_fallback,
        min_similarity=args.min_similarity,
        min_margin=args.min_margin,
    )
    print(result["report"])
    print(f"Report written to: {result['report_path']}")


if __name__ == "__main__":
    main()
