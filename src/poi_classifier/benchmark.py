"""Reproducible multi-partition blind benchmark for POI taxonomy pipelines."""

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from poi_classifier.candidate_extraction import (
    MorphologicalPhraseCandidateExtractor,
    NameNgramCandidateExtractor,
)
from poi_classifier.data.anythingpoi_turkey import AnythingPOITurkeyAdapter
from poi_classifier.hierarchy import (
    HierarchicalClusteringTaxonomyInducer,
    HybridRelationProposer,
    LexicalHeadSubsumptionProposer,
    RelationGraphTaxonomyInducer,
    SubsumptionTaxonomyExpander,
    SupportSubsumptionProposer,
)
from poi_classifier.models import POI
from poi_classifier.paths import DATA_DIR
from poi_classifier.pipeline import (
    DirectTaxonomyPipeline,
    StagedTaxonomyPipeline,
    TaxonomyPipeline,
    TaxonomyPipelineResult,
    compare_pipelines,
)
from poi_classifier.taxonomy import Taxonomy, TaxonomyEdge, TaxonomyNode
from poi_classifier.taxonomy_io import save_taxonomy

DEFAULT_ARCHIVE = DATA_DIR / "raw" / "anythingpoi_turkey_v0.1.zip"
DEFAULT_OUTPUT_DIR = DATA_DIR / "interim" / "benchmark"
DEFAULT_EXCLUDED_TOKENS = ("ve", "ile", "için", "de", "da", "bir", "no")


def build_default_seed_taxonomy() -> Taxonomy:
    """Return a compact multi-domain Turkish seed taxonomy for expansion tests."""

    nodes = (
        TaxonomyNode(id="root:food", label="Yeme & İçme"),
        TaxonomyNode(id="root:lodging", label="Konaklama"),
        TaxonomyNode(id="root:education", label="Eğitim"),
        TaxonomyNode(id="root:health", label="Sağlık"),
        TaxonomyNode(id="root:retail_service", label="Alışveriş & Hizmet"),
        TaxonomyNode(id="root:culture", label="Kültür & İbadet"),
        TaxonomyNode(id="root:transport", label="Ulaşım & Açık Alan"),
        TaxonomyNode(id="seed:restoran", label="Restoran"),
        TaxonomyNode(id="seed:kafe", label="Kafe"),
        TaxonomyNode(id="seed:otel", label="Otel"),
        TaxonomyNode(id="seed:okul", label="Okul"),
        TaxonomyNode(id="seed:lise", label="Lise"),
        TaxonomyNode(id="seed:eczane", label="Eczane"),
        TaxonomyNode(id="seed:hastane", label="Hastane"),
        TaxonomyNode(id="seed:market", label="Market"),
        TaxonomyNode(id="seed:kuafor", label="Kuaför"),
        TaxonomyNode(id="seed:banka", label="Banka"),
        TaxonomyNode(id="seed:cami", label="Cami"),
        TaxonomyNode(id="seed:muze", label="Müze"),
        TaxonomyNode(id="seed:park", label="Park"),
        TaxonomyNode(id="seed:istasyon", label="İstasyon"),
    )
    edges = (
        TaxonomyEdge(parent_id="root:food", child_id="seed:restoran"),
        TaxonomyEdge(parent_id="root:food", child_id="seed:kafe"),
        TaxonomyEdge(parent_id="root:lodging", child_id="seed:otel"),
        TaxonomyEdge(parent_id="root:education", child_id="seed:okul"),
        TaxonomyEdge(parent_id="root:education", child_id="seed:lise"),
        TaxonomyEdge(parent_id="root:health", child_id="seed:eczane"),
        TaxonomyEdge(parent_id="root:health", child_id="seed:hastane"),
        TaxonomyEdge(parent_id="root:retail_service", child_id="seed:market"),
        TaxonomyEdge(parent_id="root:retail_service", child_id="seed:kuafor"),
        TaxonomyEdge(parent_id="root:retail_service", child_id="seed:banka"),
        TaxonomyEdge(parent_id="root:culture", child_id="seed:cami"),
        TaxonomyEdge(parent_id="root:culture", child_id="seed:muze"),
        TaxonomyEdge(parent_id="root:transport", child_id="seed:park"),
        TaxonomyEdge(parent_id="root:transport", child_id="seed:istasyon"),
    )
    seed = Taxonomy(nodes=nodes, edges=edges, assignments=())
    seed.validate()
    return seed


def build_benchmark_pipelines(*, min_support: int = 3) -> list[TaxonomyPipeline]:
    """Construct the 5 comparable taxonomy pipelines across academic paradigms."""

    if min_support < 1:
        raise ValueError("min_support must be positive.")

    hybrid_proposer = HybridRelationProposer(
        (
            LexicalHeadSubsumptionProposer(min_support=min_support),
            SupportSubsumptionProposer(min_support=min_support),
        )
    )
    return [
        StagedTaxonomyPipeline(
            name="1-ngram-subsumption",
            extractor=NameNgramCandidateExtractor(
                min_support=min_support,
                excluded_tokens=DEFAULT_EXCLUDED_TOKENS,
            ),
            inducer=RelationGraphTaxonomyInducer(
                proposer=SupportSubsumptionProposer(min_support=min_support)
            ),
        ),
        StagedTaxonomyPipeline(
            name="2-morph-subsumption",
            extractor=MorphologicalPhraseCandidateExtractor(
                min_support=min_support,
                excluded_tokens=DEFAULT_EXCLUDED_TOKENS,
            ),
            inducer=RelationGraphTaxonomyInducer(
                proposer=SupportSubsumptionProposer(min_support=min_support)
            ),
        ),
        StagedTaxonomyPipeline(
            name="3-morph-lexical-hybrid",
            extractor=MorphologicalPhraseCandidateExtractor(
                min_support=min_support,
                excluded_tokens=DEFAULT_EXCLUDED_TOKENS,
            ),
            inducer=RelationGraphTaxonomyInducer(proposer=hybrid_proposer),
        ),
        StagedTaxonomyPipeline(
            name="4-seeded-expansion",
            extractor=MorphologicalPhraseCandidateExtractor(
                min_support=min_support,
                excluded_tokens=DEFAULT_EXCLUDED_TOKENS,
            ),
            expander=SubsumptionTaxonomyExpander(
                proposer=hybrid_proposer,
                allow_new_roots=False,
            ),
            seed=build_default_seed_taxonomy(),
        ),
        DirectTaxonomyPipeline(
            name="5-direct-clustering",
            inducer=HierarchicalClusteringTaxonomyInducer(
                distance_thresholds=(0.75, 0.45),
                min_cluster_size=min_support,
                excluded_tokens=DEFAULT_EXCLUDED_TOKENS,
            ),
        ),
    ]


def load_or_create_blind_sample(
    archive: Path,
    *,
    output_dir: Path,
    per_partition: int = 30,
    seed: int = 2026,
    partitions: Sequence[str] | None = None,
    refresh: bool = False,
) -> tuple[list[POI], dict[str, object]]:
    """Sample balanced POIs per partition while stripping all category/source fields."""

    if per_partition < 1:
        raise ValueError("per_partition must be positive.")

    part_label = ",".join(sorted(partitions)) if partitions else "all"
    part_hash = sha256(part_label.encode("utf-8")).hexdigest()[:8]
    cache_path = (
        output_dir / f"blind-sample-seed-{seed}-n-{per_partition}-{part_hash}.json"
    )

    if cache_path.is_file() and not refresh:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        pois = [
            POI(id=item["id"], name=item["name"])
            for item in payload["pois"]
        ]
        metadata = {
            "sample_path": str(cache_path),
            "cached": True,
            "partition_counts": payload["partition_counts"],
            "partitions": payload["partitions"],
            "total_pois": len(pois),
        }
        return pois, metadata

    if not archive.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {archive}")

    adapter = AnythingPOITurkeyAdapter(archive)
    sampled_by_partition = adapter.sample_per_partition(
        per_partition,
        seed=seed,
        partitions=partitions,
        columns=(),
    )

    partition_counts = {
        partition: len(items)
        for partition, items in sorted(sampled_by_partition.items())
    }
    audit_partition_by_poi_id: dict[str, str] = {}
    blind_by_id: dict[str, POI] = {}
    for partition, items in sorted(sampled_by_partition.items()):
        for poi in items:
            audit_partition_by_poi_id[poi.id] = partition
            if poi.id not in blind_by_id:
                blind_by_id[poi.id] = POI(id=poi.id, name=poi.name)

    blind_pois = [blind_by_id[poi_id] for poi_id in sorted(blind_by_id)]
    cache_payload = {
        "dataset": "AnythingPOI Turkey v0.1",
        "archive": str(archive),
        "seed": seed,
        "per_partition": per_partition,
        "partitions": sorted(partition_counts),
        "total_pois": len(blind_pois),
        "partition_counts": partition_counts,
        "input_fields": ["id", "name"],
        "pois": [{"id": poi.id, "name": poi.name} for poi in blind_pois],
        "audit_partition_by_poi_id": audit_partition_by_poi_id,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(cache_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    metadata = {
        "sample_path": str(cache_path),
        "cached": False,
        "partition_counts": partition_counts,
        "partitions": sorted(partition_counts),
        "total_pois": len(blind_pois),
    }
    return blind_pois, metadata


def format_comparison_report(
    results: Sequence[TaxonomyPipelineResult],
    pois: Sequence[POI],
    *,
    seed: int,
    per_partition: int,
    partition_counts: Mapping[str, int],
) -> str:
    """Render a readable Markdown report comparing pipeline metrics and sample branches."""

    pois_by_id = {poi.id: poi for poi in pois}
    lines = [
        "# POI Taksonomi Yöntem Karşılaştırma Raporu",
        "",
        "## Örneklem Koşulu (Sızıntısız / Kör Girdi)",
        f"- Toplam POI: **{len(pois)}** (`{len(partition_counts)}` Parquet bölümü × ~`{per_partition}` kayıt, `seed={seed}`)",
        "- Pipeline girdisi: yalnızca `id` ve `name` (kaynak `tier1`/`tier2`, `cuisine`, `osm_category` alanları verilmedi)",
        "",
        "## Yöntem Karşılaştırma Tablosu",
        "",
        "| Pipeline | Paradigma | Aday | Düğüm | Kök | Kenar | Maks Derinlik | Dallanma | Kapsanan POI | Kapsama |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for result in results:
        m = result.structure_metrics
        lines.append(
            f"| `{result.pipeline_name}` | `{result.paradigm}` | {len(result.candidates)} | "
            f"{m.node_count} | {m.root_count} | {m.edge_count} | {m.max_depth} | "
            f"{m.mean_branching_factor:.2f} | {m.covered_poi_count} | {m.poi_coverage * 100:.1f}% |"
        )

    for result in results:
        lines.extend(["", f"## {result.pipeline_name}"])
        taxonomy = result.taxonomy
        nodes_by_id = {node.id: node.label for node in taxonomy.nodes}
        children_map: dict[str, list[str]] = defaultdict(list)
        parents_map: dict[str, str] = {}
        for edge in taxonomy.edges:
            children_map[edge.parent_id].append(edge.child_id)
            parents_map[edge.child_id] = edge.parent_id

        direct_pois: dict[str, list[str]] = defaultdict(list)
        for assignment in taxonomy.assignments:
            direct_pois[assignment.category_id].append(assignment.poi_id)

        subtree_cache: dict[str, list[str]] = {}

        def _subtree_pois(cat_id: str) -> list[str]:
            if cat_id in subtree_cache:
                return subtree_cache[cat_id]
            collected = set(direct_pois.get(cat_id, ()))
            for child_id in children_map.get(cat_id, ()):
                collected.update(_subtree_pois(child_id))
            ordered = sorted(collected)
            subtree_cache[cat_id] = ordered
            return ordered

        lines.append("### Örnek Hiyerarşi Dalları (Ebeveyn > Çocuk)")
        if not taxonomy.edges:
            lines.append("- (Ebeveyn-çocuk kenarı üretilmedi)")
        else:
            sorted_edges = sorted(
                taxonomy.edges,
                key=lambda edge: (
                    -len(_subtree_pois(edge.child_id)),
                    nodes_by_id[edge.parent_id].casefold(),
                    nodes_by_id[edge.child_id].casefold(),
                ),
            )
            for edge in sorted_edges[:10]:
                child_pois = _subtree_pois(edge.child_id)
                examples = ", ".join(
                    pois_by_id[pid].name or pid for pid in child_pois[:3]
                )
                suffix = f": {examples}" if examples else ""
                lines.append(
                    f"- {nodes_by_id[edge.parent_id]} > {nodes_by_id[edge.child_id]} "
                    f"({len(child_pois)} POI{suffix})"
                )

        lines.append("### En Çok POI Kapsayan Kök Kategoriler")
        roots = [node.id for node in taxonomy.nodes if node.id not in parents_map]
        roots_with_support = [
            (root_id, _subtree_pois(root_id))
            for root_id in roots
            if _subtree_pois(root_id)
        ]
        if not roots_with_support:
            lines.append("- (Atanan POI yok)")
        else:
            roots_with_support.sort(
                key=lambda item: (-len(item[1]), nodes_by_id[item[0]].casefold())
            )
            for root_id, poi_ids in roots_with_support[:10]:
                examples = ", ".join(
                    pois_by_id[pid].name or pid for pid in poi_ids[:3]
                )
                lines.append(
                    f"- {nodes_by_id[root_id]} ({len(poi_ids)} POI: {examples})"
                )

    return "\n".join(lines) + "\n"


def run_benchmark(
    *,
    archive: Path = DEFAULT_ARCHIVE,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    per_partition: int = 30,
    seed: int = 2026,
    min_support: int = 3,
    partitions: Sequence[str] | None = None,
    refresh_sample: bool = False,
) -> tuple[list[TaxonomyPipelineResult], str, Path]:
    """Run all benchmark pipelines on a blind sample and persist artifacts."""

    pois, sample_meta = load_or_create_blind_sample(
        archive,
        output_dir=output_dir,
        per_partition=per_partition,
        seed=seed,
        partitions=partitions,
        refresh=refresh_sample,
    )
    pipelines = build_benchmark_pipelines(min_support=min_support)
    results = compare_pipelines(pipelines, pois)

    taxonomies_dir = output_dir / "taxonomies"
    for result in results:
        save_taxonomy(result.taxonomy, taxonomies_dir / f"{result.pipeline_name}.json")

    report = format_comparison_report(
        results,
        pois,
        seed=seed,
        per_partition=per_partition,
        partition_counts=sample_meta["partition_counts"],  # type: ignore[arg-type]
    )
    summary_path = output_dir / "summary.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(report, encoding="utf-8")

    manifest = {
        "experiment_id": "multi-partition-blind-benchmark",
        "sampling": {
            "sample_path": sample_meta["sample_path"],
            "cached": sample_meta["cached"],
            "seed": seed,
            "per_partition": per_partition,
            "total_pois": len(pois),
            "partition_counts": sample_meta["partition_counts"],
            "input_fields": ["id", "name"],
        },
        "parameters": {
            "min_support": min_support,
            "excluded_tokens": list(DEFAULT_EXCLUDED_TOKENS),
        },
        "pipelines": [
            {
                "pipeline_name": result.pipeline_name,
                "paradigm": result.paradigm,
                "candidate_count": len(result.candidates),
                "taxonomy_path": str(taxonomies_dir / f"{result.pipeline_name}.json"),
                "structure_metrics": asdict(result.structure_metrics),
            }
            for result in results
        ],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return results, report, output_dir


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Run a leak-free multi-partition benchmark across taxonomy pipelines."
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--per-partition", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-support", type=int, default=3)
    parser.add_argument("--partitions", nargs="*", default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--refresh-sample", action="store_true")
    args = parser.parse_args()

    try:
        _, report, out_dir = run_benchmark(
            archive=args.archive,
            output_dir=args.output_dir,
            per_partition=args.per_partition,
            seed=args.seed,
            min_support=args.min_support,
            partitions=args.partitions or None,
            refresh_sample=args.refresh_sample,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    print(report)
    print(f"Artifacts written to: {out_dir}")


if __name__ == "__main__":
    main()
