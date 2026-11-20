"""Gold-set annotation export, hierarchical evaluation, and external hold-out audit."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

from poi_classifier.ablation import (
    NON_LEAKAGE_EXTERNAL_FIELDS,
    build_ablation_datasets,
)
from poi_classifier.benchmark import DEFAULT_ARCHIVE
from poi_classifier.data.anythingpoi_turkey import AnythingPOITurkeyAdapter
from poi_classifier.domain.turkiye_ontology import (
    TURKIYE_ONTOLOGY_SPECS,
    OntologyConceptSpec,
)
from poi_classifier.evaluation import wu_palmer_path_similarity
from poi_classifier.hierarchy.evidence_classifier import (
    KnowledgeGuidedHybridInducer,
    POIClassificationDecision,
)
from poi_classifier.hierarchy.semantic_fallback import SemanticFallbackMatcher
from poi_classifier.models import AttributeObservation, POI
from poi_classifier.paths import DATA_DIR, PROJECT_ROOT

GOLD_DIR = PROJECT_ROOT / "experiments" / "gold"

# External audit alignment map (used ONLY for post-hoc evaluation, NEVER as input).
# Maps clear AnythingPOI tier1 partitions to semantically consistent root IDs in our
# Türkiye taxonomy. Ambiguous catch-all partitions (e.g. Other___Uncategorized) are
# excluded from strict root alignment precision.
EXTERNAL_TIER1_TO_VALID_ROOTS: dict[str, frozenset[str]] = {
    "Education": frozenset({"education"}),
    "Healthcare": frozenset({"health"}),
    "Food_and_Beverage": frozenset({"food"}),
    "Finance": frozenset({"services"}),
    "Accommodation": frozenset({"lodging"}),
    "Government": frozenset({"public"}),
    "Transportation": frozenset({"transport", "services"}),
    "Retail": frozenset({"retail", "food", "services", "health"}),
    "Sports_and_Fitness": frozenset({"sports_outdoors", "education"}),
    "Parks_and_Nature": frozenset({"sports_outdoors", "public", "culture"}),
    "Culture_and_History": frozenset({"culture", "public", "sports_outdoors"}),
    "Services": frozenset({"services", "public", "health", "retail"}),
    "Professional_and_Business": frozenset({"services", "retail", "public"}),
    "Entertainment": frozenset({"culture", "sports_outdoors", "food", "services"}),
}
STRICT_SINGLE_DOMAIN_PARTITIONS: frozenset[str] = frozenset(
    {
        "Education",
        "Healthcare",
        "Food_and_Beverage",
        "Finance",
        "Accommodation",
        "Government",
    }
)


@dataclass(frozen=True)
class GoldRecord:
    """One human-annotated POI record from a gold evaluation CSV."""

    poi: POI
    gold_concept_id: str | None
    gold_path: tuple[str, ...]
    resolvable: str  # "yes", "ambiguous_stop_high", or "unresolvable"
    notes: str = ""


@dataclass(frozen=True)
class GoldErrorCase:
    """One mismatched prediction on the gold set for transparent error analysis."""

    poi_id: str
    poi_name: str
    gold_path: str
    pred_path: str
    wu_palmer: float
    error_type: str  # "wrong_branch" or "false_positive_on_unresolvable"
    evidence_summary: str


@dataclass(frozen=True)
class GoldEvaluationMetrics:
    """Hierarchical evaluation metrics following Non-Mandatory Leaf-Node Prediction."""

    condition: str
    total_pois: int
    resolvable_pois: int
    unresolvable_pois: int
    covered_resolvable: int
    resolvable_coverage: float
    exact_match_rate: float
    safe_ancestor_or_exact_rate: float
    root_accuracy: float
    hierarchical_precision: float
    hierarchical_recall: float
    hierarchical_f1: float
    mean_wu_palmer_covered: float
    mean_wu_palmer_all_resolvable: float
    safe_abstention_rate: float
    semantic_rescued_count: int
    error_cases: tuple[GoldErrorCase, ...]


@dataclass(frozen=True)
class ExternalAuditMetrics:
    """Post-hoc external root alignment on unseen hold-out AnythingPOI partitions."""

    condition: str
    total_pois: int
    covered_pois: int
    coverage_rate: float
    evaluated_aligned_pois: int
    external_alignment_precision: float
    strict_6domain_evaluated: int
    strict_6domain_precision: float
    semantic_rescued_count: int


def _build_spec_paths(
    specs: Sequence[OntologyConceptSpec] = TURKIYE_ONTOLOGY_SPECS,
) -> dict[str, tuple[str, ...]]:
    by_id = {s.id: s for s in specs}
    paths: dict[str, tuple[str, ...]] = {}
    for spec in specs:
        chain: list[str] = []
        cur: OntologyConceptSpec | None = spec
        while cur is not None:
            chain.append(cur.label)
            cur = by_id.get(cur.parent_id) if cur.parent_id is not None else None
        chain.reverse()
        paths[spec.id] = tuple(chain)
    return paths


def export_ontology_codebook(
    output_path: Path,
    *,
    specs: Sequence[OntologyConceptSpec] = TURKIYE_ONTOLOGY_SPECS,
) -> Path:
    """Write a human-readable ontology codebook mapping concept_id -> full path."""

    paths = _build_spec_paths(specs)
    lines = [
        "# Türkiye POI Ontolojisi Etiketleme Rehberi (Codebook)",
        "",
        "Bu rehber, kör altın değerlendirme setini (`gold-holdout-*.csv`) etiketleyen uzmanlar için geçerli `gold_concept_id` ve `gold_path` kodlarını listeler.",
        "",
        "## `resolvable_from_evidence` Değerleri",
        "- `yes`: Ad ve/veya dış gözlemlerden kesin alt kategori belirlenebilir.",
        "- `ambiguous_stop_high`: Yalnızca üst/orta kategori belirlenebilir (ör. `Hasan'ın Yeri` -> `food.restaurants`).",
        "- `unresolvable`: Verilen kanıtlardan kategori güvenle çıkarılamaz (sistem çekinmeli / abstain etmelidir; `gold_concept_id` boş bırakılır).",
        "",
        "## Geçerli Kavram Kodları",
        "",
        "| `concept_id` | Hiyerarşik Yol (`gold_path`) | Örnek Anahtar Sözcükler |",
        "| --- | --- | --- |",
    ]
    for spec in specs:
        path_str = " > ".join(paths[spec.id])
        kw_preview = ", ".join(spec.keywords[:6]) if spec.keywords else "-"
        lines.append(f"| `{spec.id}` | {path_str} | {kw_preview} |")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def export_gold_annotation_package(
    *,
    archive: Path = DEFAULT_ARCHIVE,
    seed: int = 2027,
    per_partition: int = 12,
    output_dir: Path = GOLD_DIR,
) -> dict[str, Path]:
    """Export a leak-free, stratified blind hold-out CSV template for human annotation."""

    adapter = AnythingPOITurkeyAdapter(archive)
    sampled = adapter.sample_per_partition(
        per_partition,
        seed=seed,
        columns=NON_LEAKAGE_EXTERNAL_FIELDS,
    )
    _, multi_pois, _, fill_counts = build_ablation_datasets(sampled)

    audit_partition_by_id: dict[str, str] = {}
    for partition, pois in sampled.items():
        for poi in pois:
            audit_partition_by_id[poi.id] = partition

    output_dir.mkdir(parents=True, exist_ok=True)
    template_path = output_dir / f"gold-holdout-seed-{seed}-template.csv"
    manifest_path = output_dir / f"gold-holdout-seed-{seed}-manifest.json"
    codebook_path = export_ontology_codebook(output_dir / "ontology-codebook.md")

    # Deterministic shuffled order without revealing source partition
    ordered_pois = sorted(multi_pois, key=lambda p: p.id)

    fieldnames = [
        "poi_id",
        "poi_name",
        "brand",
        "operator",
        "website",
        "wikipedia",
        "menu",
        "reviews",
        "description",
        "gold_concept_id",
        "gold_path",
        "resolvable_from_evidence",
        "notes",
    ]
    with template_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for poi in ordered_pois:
            obs_map = {obs.key: str(obs.raw_value) for obs in poi.attribute_observations}
            writer.writerow(
                {
                    "poi_id": poi.id,
                    "poi_name": poi.name or "",
                    "brand": obs_map.get("brand", ""),
                    "operator": obs_map.get("operator", ""),
                    "website": obs_map.get("website", ""),
                    "wikipedia": obs_map.get("wikipedia", ""),
                    "menu": "",
                    "reviews": "",
                    "description": "",
                    "gold_concept_id": "",
                    "gold_path": "",
                    "resolvable_from_evidence": "",
                    "notes": "",
                }
            )

    manifest = {
        "seed": seed,
        "per_partition": per_partition,
        "total_pois": len(ordered_pois),
        "field_fill_counts": fill_counts,
        "template_csv": template_path.name,
        "codebook": codebook_path.name,
        "audit_partition_by_poi_id": audit_partition_by_id,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "template_csv": template_path,
        "manifest_json": manifest_path,
        "codebook_md": codebook_path,
    }


def load_gold_csv(
    csv_path: Path,
    *,
    specs: Sequence[OntologyConceptSpec] = TURKIYE_ONTOLOGY_SPECS,
) -> list[GoldRecord]:
    """Load an annotated gold evaluation CSV into typed GoldRecord objects."""

    spec_paths = _build_spec_paths(specs)
    records: list[GoldRecord] = []
    obs_fields = (
        "brand",
        "operator",
        "website",
        "wikipedia",
        "menu",
        "reviews",
        "description",
    )

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            poi_id = (row.get("poi_id") or "").strip()
            poi_name = (row.get("poi_name") or "").strip()
            if not poi_id:
                continue

            observations: list[AttributeObservation] = []
            for key in obs_fields:
                val = (row.get(key) or "").strip()
                if val:
                    observations.append(
                        AttributeObservation(
                            key=key,
                            raw_value=val,
                            source=f"gold.{key}",
                        )
                    )

            resolvable = (row.get("resolvable_from_evidence") or "").strip().lower()
            if resolvable not in {"yes", "ambiguous_stop_high", "unresolvable"}:
                resolvable = "yes" if (row.get("gold_concept_id") or "").strip() else "unresolvable"

            gold_cid = (row.get("gold_concept_id") or "").strip() or None
            raw_gold_path = (row.get("gold_path") or "").strip()
            if gold_cid is not None:
                if gold_cid not in spec_paths:
                    raise ValueError(
                        f"Unknown gold_concept_id {gold_cid!r} for POI {poi_id!r}."
                    )
                gold_path = spec_paths[gold_cid]
            elif raw_gold_path:
                gold_path = tuple(p.strip() for p in raw_gold_path.split(">") if p.strip())
            else:
                gold_path = ()

            records.append(
                GoldRecord(
                    poi=POI(
                        id=poi_id,
                        name=poi_name or None,
                        attribute_observations=tuple(observations),
                    ),
                    gold_concept_id=gold_cid,
                    gold_path=gold_path,
                    resolvable=resolvable,
                    notes=(row.get("notes") or "").strip(),
                )
            )

    return records


def _ancestor_prefixes(path: tuple[str, ...]) -> set[tuple[str, ...]]:
    return {path[:i] for i in range(1, len(path) + 1)}


def evaluate_against_gold(
    records: Sequence[GoldRecord],
    *,
    condition: str,
    use_external_observations: bool = True,
    semantic_fallback: SemanticFallbackMatcher | None = None,
    min_dynamic_support: int | None = None,
) -> GoldEvaluationMetrics:
    """Evaluate a classifier configuration on a human-annotated gold set."""

    pois = [
        rec.poi
        if use_external_observations
        else POI(id=rec.poi.id, name=rec.poi.name)
        for rec in records
    ]
    inducer = KnowledgeGuidedHybridInducer(
        min_dynamic_support=min_dynamic_support,
        calibrate_cues=True,
        semantic_fallback=semantic_fallback,
    )
    inducer.induce_from_pois(pois)
    sem_decs = dict(inducer.last_semantic_decisions)

    decisions_by_id: dict[str, list[POIClassificationDecision]] = {}
    for poi in pois:
        if poi.id in sem_decs:
            decisions_by_id[poi.id] = [sem_decs[poi.id]]
        else:
            decisions_by_id[poi.id] = inducer._classify_from_signals(
                poi, inducer.extract_poi_evidence(poi)
            )

    resolvable_recs = [r for r in records if r.resolvable != "unresolvable" and r.gold_path]
    unresolvable_recs = [r for r in records if r.resolvable == "unresolvable"]

    covered_resolvable = 0
    exact_matches = 0
    safe_ancestor_or_exact = 0
    root_matches = 0
    wp_scores_covered: list[float] = []
    wp_scores_all: list[float] = []

    hier_tp = 0
    hier_pred_total = 0
    hier_gold_total = 0
    error_cases: list[GoldErrorCase] = []

    for rec in resolvable_recs:
        gold_path = rec.gold_path
        gold_anc = _ancestor_prefixes(gold_path)
        hier_gold_total += len(gold_anc)

        decs = decisions_by_id.get(rec.poi.id, ())
        if not decs:
            wp_scores_all.append(0.0)
            continue

        covered_resolvable += 1
        # Pick best-matching predicted branch if multi-label
        best_dec = max(
            decs,
            key=lambda d: (wu_palmer_path_similarity(d.category_path, gold_path), d.confidence),
        )
        pred_path = best_dec.category_path
        pred_anc = _ancestor_prefixes(pred_path)
        hier_pred_total += len(pred_anc)
        hier_tp += len(pred_anc & gold_anc)

        wp = wu_palmer_path_similarity(pred_path, gold_path)
        wp_scores_covered.append(wp)
        wp_scores_all.append(wp)

        is_exact = pred_path == gold_path
        is_safe_ancestor = (
            len(pred_path) <= len(gold_path)
            and gold_path[: len(pred_path)] == pred_path
        )
        if is_exact:
            exact_matches += 1
        if is_safe_ancestor:
            safe_ancestor_or_exact += 1
        if pred_path and gold_path and pred_path[0] == gold_path[0]:
            root_matches += 1

        if not is_safe_ancestor and wp < 0.75:
            ev_txt = "; ".join(
                f"[{ev.field}] {ev.matched_text}->{ev.concept_id} ({ev.weight:.2f})"
                for ev in best_dec.evidence[:3]
            )
            error_cases.append(
                GoldErrorCase(
                    poi_id=rec.poi.id,
                    poi_name=rec.poi.name or "",
                    gold_path=" > ".join(gold_path),
                    pred_path=" > ".join(pred_path),
                    wu_palmer=round(wp, 3),
                    error_type="wrong_branch",
                    evidence_summary=ev_txt,
                )
            )

    safe_abstentions = 0
    for rec in unresolvable_recs:
        decs = decisions_by_id.get(rec.poi.id, ())
        if not decs:
            safe_abstentions += 1
        else:
            best_dec = decs[0]
            ev_txt = "; ".join(
                f"[{ev.field}] {ev.matched_text}->{ev.concept_id} ({ev.weight:.2f})"
                for ev in best_dec.evidence[:3]
            )
            error_cases.append(
                GoldErrorCase(
                    poi_id=rec.poi.id,
                    poi_name=rec.poi.name or "",
                    gold_path="(unresolvable / abstain)",
                    pred_path=" > ".join(best_dec.category_path),
                    wu_palmer=0.0,
                    error_type="false_positive_on_unresolvable",
                    evidence_summary=ev_txt,
                )
            )

    hp = (hier_tp / hier_pred_total) if hier_pred_total else 0.0
    hr = (hier_tp / hier_gold_total) if hier_gold_total else 0.0
    hf1 = (2 * hp * hr / (hp + hr)) if (hp + hr) > 0 else 0.0

    return GoldEvaluationMetrics(
        condition=condition,
        total_pois=len(records),
        resolvable_pois=len(resolvable_recs),
        unresolvable_pois=len(unresolvable_recs),
        covered_resolvable=covered_resolvable,
        resolvable_coverage=round(covered_resolvable / max(1, len(resolvable_recs)), 4),
        exact_match_rate=round(exact_matches / max(1, covered_resolvable), 4),
        safe_ancestor_or_exact_rate=round(
            safe_ancestor_or_exact / max(1, covered_resolvable), 4
        ),
        root_accuracy=round(root_matches / max(1, covered_resolvable), 4),
        hierarchical_precision=round(hp, 4),
        hierarchical_recall=round(hr, 4),
        hierarchical_f1=round(hf1, 4),
        mean_wu_palmer_covered=round(
            sum(wp_scores_covered) / max(1, len(wp_scores_covered)), 4
        ),
        mean_wu_palmer_all_resolvable=round(
            sum(wp_scores_all) / max(1, len(wp_scores_all)), 4
        ),
        safe_abstention_rate=round(
            safe_abstentions / max(1, len(unresolvable_recs)), 4
        )
        if unresolvable_recs
        else 1.0,
        semantic_rescued_count=len(sem_decs),
        error_cases=tuple(error_cases),
    )


def evaluate_external_holdout_alignment(
    *,
    archive: Path = DEFAULT_ARCHIVE,
    seed: int = 2027,
    per_partition: int = 100,
    with_semantic_fallback: bool = False,
    min_similarity: float = 0.855,
    min_margin: float = 0.025,
) -> list[ExternalAuditMetrics]:
    """Run leak-free A/B/C conditions on an unseen hold-out sample and audit tier1 alignment."""

    adapter = AnythingPOITurkeyAdapter(archive)
    sampled = adapter.sample_per_partition(
        per_partition,
        seed=seed,
        columns=NON_LEAKAGE_EXTERNAL_FIELDS,
    )
    name_only_pois, multi_pois, _, _ = build_ablation_datasets(sampled)

    partition_by_id: dict[str, str] = {}
    for partition, pois in sampled.items():
        for poi in pois:
            partition_by_id[poi.id] = partition

    conditions: list[tuple[str, Sequence[POI], SemanticFallbackMatcher | None]] = [
        ("A: Name-Only", name_only_pois, None),
        ("B: Name + Multi-Source", multi_pois, None),
    ]
    if with_semantic_fallback:
        conditions.append(
            (
                "C: Multi-Source + Semantic Fallback",
                multi_pois,
                SemanticFallbackMatcher(
                    min_similarity=min_similarity,
                    min_margin=min_margin,
                ),
            )
        )

    results: list[ExternalAuditMetrics] = []
    for cond_name, pois, fallback in conditions:
        inducer = KnowledgeGuidedHybridInducer(
            min_dynamic_support=3,
            calibrate_cues=True,
            semantic_fallback=fallback,
        )
        taxonomy = inducer.induce_from_pois(pois)
        assigned_by_poi: dict[str, list[str]] = defaultdict(list)
        for assign in taxonomy.assignments:
            assigned_by_poi[assign.poi_id].append(assign.category_id)

        eval_total = 0
        eval_aligned = 0
        strict_total = 0
        strict_aligned = 0

        for poi_id, cids in assigned_by_poi.items():
            part = partition_by_id.get(poi_id)
            if part not in EXTERNAL_TIER1_TO_VALID_ROOTS:
                continue
            valid_roots = EXTERNAL_TIER1_TO_VALID_ROOTS[part]
            pred_roots = {
                inducer.root_by_id.get(cid, cid.split(".", 1)[0]) for cid in cids
            }
            is_aligned = bool(pred_roots & valid_roots)
            eval_total += 1
            if is_aligned:
                eval_aligned += 1
            if part in STRICT_SINGLE_DOMAIN_PARTITIONS:
                strict_total += 1
                if is_aligned:
                    strict_aligned += 1

        results.append(
            ExternalAuditMetrics(
                condition=cond_name,
                total_pois=len(pois),
                covered_pois=len(assigned_by_poi),
                coverage_rate=round(len(assigned_by_poi) / max(1, len(pois)), 4),
                evaluated_aligned_pois=eval_total,
                external_alignment_precision=round(
                    eval_aligned / max(1, eval_total), 4
                ),
                strict_6domain_evaluated=strict_total,
                strict_6domain_precision=round(
                    strict_aligned / max(1, strict_total), 4
                ),
                semantic_rescued_count=len(inducer.last_semantic_decisions),
            )
        )

    return results


def format_gold_evaluation_report(
    gold_metrics: Sequence[GoldEvaluationMetrics],
    external_metrics: Sequence[ExternalAuditMetrics] | None = None,
    *,
    gold_source_name: str,
    holdout_seed: int | None = None,
) -> str:
    lines: list[str] = [
        "# Hiyerarşik Altın Değerlendirme Seti (Gold-Set) ve Dışsal Hold-Out Raporu",
        "",
        f"## 1. Hiyerarşik Altın Set Sonuçları (`{gold_source_name}`)",
        "",
        "| Koşul | Çözülebilir Kapsama | Tam Eşleşme | Güvenli Ata/Tam | Kök Doğruluğu | hP | hR | **hF1** | Wu-Palmer (Kaps.) | Wu-Palmer (Tümü) | Güvenli Çekinme (Abstain) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in gold_metrics:
        lines.append(
            f"| `{m.condition}` | {m.covered_resolvable}/{m.resolvable_pois} ({m.resolvable_coverage*100:.1f}%) | "
            f"{m.exact_match_rate*100:.1f}% | {m.safe_ancestor_or_exact_rate*100:.1f}% | {m.root_accuracy*100:.1f}% | "
            f"{m.hierarchical_precision:.3f} | {m.hierarchical_recall:.3f} | **{m.hierarchical_f1:.3f}** | "
            f"{m.mean_wu_palmer_covered:.3f} | {m.mean_wu_palmer_all_resolvable:.3f} | {m.safe_abstention_rate*100:.1f}% |"
        )

    last_m = gold_metrics[-1] if gold_metrics else None
    if last_m and last_m.error_cases:
        lines.extend(
            [
                "",
                f"### Hata Analizi (`{last_m.condition}`)",
                "",
                "| POI Adı | Altın Yol | Tahmin Edilen Yol | Wu-Palmer | Hata Türü | Kanıt |",
                "| --- | --- | --- | ---: | --- | --- |",
            ]
        )
        for err in last_m.error_cases:
            lines.append(
                f"| {err.poi_name} | {err.gold_path} | {err.pred_path} | {err.wu_palmer:.3f} | `{err.error_type}` | {err.evidence_summary} |"
            )

    if external_metrics:
        lines.extend(
            [
                "",
                f"## 2. Hiç Görülmemiş Hold-Out Dışsal `tier1` Tutarlılık Denetimi (`seed={holdout_seed}`)",
                "",
                "*(Not: `tier1` sütunu modele KESİNLİKLE verilmemiştir; yalnızca değerlendirme anında dışsal kök tutarlılığı denetimi için kullanılmıştır.)*",
                "",
                "| Koşul | Toplam POI | Kapsama | 14-Bölüm Dışsal Kök Uyumu | 6-Çekirdek Alan Uyumu (Eğitim/Sağlık/Yeme/Finans/Konaklama/Kamu) | Anlamsal Kurtarma |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for e in external_metrics:
            lines.append(
                f"| `{e.condition}` | {e.total_pois} | {e.covered_pois} ({e.coverage_rate*100:.1f}%) | "
                f"{e.external_alignment_precision*100:.1f}% (n={e.evaluated_aligned_pois}) | "
                f"**{e.strict_6domain_precision*100:.1f}%** (n={e.strict_6domain_evaluated}) | {e.semantic_rescued_count} |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Export blind hold-out gold annotation templates and run hierarchical gold evaluation."
    )
    parser.add_argument("--export-template", action="store_true")
    parser.add_argument("--gold-csv", type=Path, default=None)
    parser.add_argument("--external-holdout", action="store_true")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--per-partition", type=int, default=100)
    parser.add_argument("--template-per-partition", type=int, default=12)
    parser.add_argument("--with-semantic-fallback", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "interim" / "gold-eval")
    args = parser.parse_args()

    if args.export_template:
        paths = export_gold_annotation_package(
            seed=args.seed,
            per_partition=args.template_per_partition,
        )
        print("Exported blind hold-out annotation package:")
        for k, v in paths.items():
            print(f"  {k}: {v}")

    gold_metrics: list[GoldEvaluationMetrics] = []
    if args.gold_csv is not None:
        records = load_gold_csv(args.gold_csv)
        gold_metrics.append(
            evaluate_against_gold(
                records,
                condition="A: Name-Only",
                use_external_observations=False,
            )
        )
        gold_metrics.append(
            evaluate_against_gold(
                records,
                condition="B: Name + Multi-Source",
                use_external_observations=True,
            )
        )
        if args.with_semantic_fallback:
            gold_metrics.append(
                evaluate_against_gold(
                    records,
                    condition="C: Multi-Source + Semantic Fallback",
                    use_external_observations=True,
                    semantic_fallback=SemanticFallbackMatcher(),
                )
            )

    ext_metrics: list[ExternalAuditMetrics] | None = None
    if args.external_holdout:
        ext_metrics = evaluate_external_holdout_alignment(
            seed=args.seed,
            per_partition=args.per_partition,
            with_semantic_fallback=args.with_semantic_fallback,
        )

    if gold_metrics or ext_metrics:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        report = format_gold_evaluation_report(
            gold_metrics,
            ext_metrics,
            gold_source_name=args.gold_csv.name if args.gold_csv else "none",
            holdout_seed=args.seed if args.external_holdout else None,
        )
        report_path = args.output_dir / "gold_eval_report.md"
        metrics_path = args.output_dir / "gold_eval_metrics.json"
        report_path.write_text(report, encoding="utf-8")
        metrics_path.write_text(
            json.dumps(
                {
                    "gold_metrics": [asdict(m) for m in gold_metrics],
                    "external_metrics": [asdict(e) for e in (ext_metrics or ())],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(report)
        print(f"Gold evaluation report written to: {report_path}")


if __name__ == "__main__":
    main()
