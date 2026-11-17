"""Reproducible multi-partition blind benchmark for POI taxonomy pipelines."""

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

from poi_classifier.candidate_extraction import (
    MorphologicalPhraseCandidateExtractor,
    NameNgramCandidateExtractor,
)
from poi_classifier.data.anythingpoi_turkey import AnythingPOITurkeyAdapter
from poi_classifier.domain import CuePatternMiner, EmpiricalBayesCueCalibrator
from poi_classifier.evaluation import evaluate_intrinsic_taxonomy_quality
from poi_classifier.hierarchy import (
    HierarchicalClusteringTaxonomyInducer,
    HybridRelationProposer,
    KnowledgeGuidedHybridInducer,
    LexicalHeadSubsumptionProposer,
    RelationGraphTaxonomyInducer,
    SubsumptionTaxonomyExpander,
    SupportSubsumptionProposer,
)
from poi_classifier.models import AttributeObservation, POI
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
        DirectTaxonomyPipeline(
            name="6-turkiye-hybrid-engine",
            inducer=KnowledgeGuidedHybridInducer(
                min_dynamic_support=min_support,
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


PREFERRED_COMPARISON_PIPELINES = (
    "1-ngram-subsumption",
    "3-morph-lexical-hybrid",
    "4-seeded-expansion",
    "5-direct-clustering",
    "6-turkiye-hybrid-engine",
)


@dataclass(frozen=True)
class _TaxonomyIndex:
    nodes_by_id: dict[str, str]
    children_map: dict[str, list[str]]
    parents_map: dict[str, str]
    direct_pois: dict[str, list[str]]
    subtree_pois: dict[str, list[str]]
    full_paths: dict[str, str]
    depths: dict[str, int]
    root_ids: tuple[str, ...]


def _index_taxonomy(taxonomy: Taxonomy) -> _TaxonomyIndex:
    nodes_by_id = {node.id: node.label for node in taxonomy.nodes}
    children_map: dict[str, list[str]] = defaultdict(list)
    parents_map: dict[str, str] = {}
    for edge in taxonomy.edges:
        children_map[edge.parent_id].append(edge.child_id)
        parents_map[edge.child_id] = edge.parent_id

    direct_sets: dict[str, set[str]] = defaultdict(set)
    for assignment in taxonomy.assignments:
        direct_sets[assignment.category_id].add(assignment.poi_id)
    direct_pois = {cat_id: sorted(poi_ids) for cat_id, poi_ids in direct_sets.items()}

    subtree_cache: dict[str, list[str]] = {}

    def _collect_subtree(cat_id: str) -> list[str]:
        if cat_id in subtree_cache:
            return subtree_cache[cat_id]
        collected = set(direct_sets.get(cat_id, ()))
        for child_id in children_map.get(cat_id, ()):
            collected.update(_collect_subtree(child_id))
        ordered = sorted(collected)
        subtree_cache[cat_id] = ordered
        return ordered

    full_paths: dict[str, str] = {}
    depths: dict[str, int] = {}
    for cat_id in nodes_by_id:
        _collect_subtree(cat_id)
        chain: list[str] = []
        cursor: str | None = cat_id
        seen: set[str] = set()
        while cursor is not None and cursor not in seen:
            seen.add(cursor)
            chain.append(nodes_by_id[cursor])
            cursor = parents_map.get(cursor)
        chain.reverse()
        full_paths[cat_id] = " > ".join(chain)
        depths[cat_id] = len(chain)

    root_ids = tuple(node.id for node in taxonomy.nodes if node.id not in parents_map)
    return _TaxonomyIndex(
        nodes_by_id=nodes_by_id,
        children_map=dict(children_map),
        parents_map=parents_map,
        direct_pois=direct_pois,
        subtree_pois=subtree_cache,
        full_paths=full_paths,
        depths=depths,
        root_ids=root_ids,
    )


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _format_poi_examples(
    poi_ids: Sequence[str],
    pois_by_id: Mapping[str, POI],
    *,
    limit: int = 3,
) -> str:
    names = sorted(
        (pois_by_id[pid].name or pid for pid in poi_ids),
        key=str.casefold,
    )
    shown = names[:limit]
    if len(names) > limit:
        return f"{', '.join(shown)}, +{len(names) - limit} diğer"
    return ", ".join(shown)


def _poi_paths_by_id(
    taxonomy: Taxonomy,
    index: _TaxonomyIndex,
) -> dict[str, list[tuple[int, str]]]:
    per_poi: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for assignment in taxonomy.assignments:
        depth = index.depths.get(assignment.category_id, 1)
        path = index.full_paths.get(assignment.category_id, assignment.category_id)
        per_poi[assignment.poi_id].append((depth, path))

    deduped: dict[str, list[tuple[int, str]]] = {}
    for poi_id, items in per_poi.items():
        items.sort(key=lambda item: (-item[0], item[1].casefold()))
        seen_paths: set[str] = set()
        unique_items: list[tuple[int, str]] = []
        for depth, path in items:
            if path not in seen_paths:
                seen_paths.add(path)
                unique_items.append((depth, path))
        deduped[poi_id] = unique_items
    return deduped


def _select_showcase_pois(
    pois: Sequence[POI],
    columns: Sequence[TaxonomyPipelineResult],
    paths_by_pipeline: Mapping[str, Mapping[str, list[tuple[int, str]]]],
    *,
    max_rows: int = 14,
) -> list[POI]:
    hybrid_name = "6-turkiye-hybrid-engine"
    other_names = [r.pipeline_name for r in columns if r.pipeline_name != hybrid_name]
    selected: list[POI] = []
    selected_ids: set[str] = set()

    def _other_cov(poi_id: str) -> int:
        return sum(1 for pname in other_names if poi_id in paths_by_pipeline.get(pname, {}))

    def _hybrid_info(poi_id: str) -> tuple[int, str, str]:
        entries = paths_by_pipeline.get(hybrid_name, {}).get(poi_id, [])
        if not entries:
            return 0, "", ""
        top_depth, top_path = entries[0]
        root_label = top_path.split(" > ", 1)[0]
        return top_depth, top_path, root_label

    def _take(candidates: Sequence[POI], quota: int, *, diversify_by_path: bool = False, diversify_by_root: bool = False) -> None:
        taken = 0
        seen_keys: set[str] = set()
        for poi in candidates:
            if len(selected) >= max_rows or taken >= quota:
                break
            if poi.id in selected_ids:
                continue
            _, top_path, root_label = _hybrid_info(poi.id)
            if diversify_by_path and top_path in seen_keys:
                continue
            if diversify_by_root and root_label in seen_keys:
                continue
            if diversify_by_path and top_path:
                seen_keys.add(top_path)
            elif diversify_by_root and root_label:
                seen_keys.add(root_label)
            selected.append(poi)
            selected_ids.add(poi.id)
            taken += 1

    depth4 = [p for p in pois if _hybrid_info(p.id)[0] >= 4]
    depth4.sort(key=lambda p: (-_other_cov(p.id), p.name.casefold()))
    _take(depth4, 5, diversify_by_path=True)

    depth3 = [p for p in pois if _hybrid_info(p.id)[0] == 3]
    depth3.sort(key=lambda p: (-_other_cov(p.id), p.name.casefold()))
    _take(depth3, 5, diversify_by_root=True)
    _take(depth3, max(0, 10 - len(selected)), diversify_by_path=True)

    depth2 = [p for p in pois if _hybrid_info(p.id)[0] == 2]
    depth2.sort(key=lambda p: (-_other_cov(p.id), p.name.casefold()))
    _take(depth2, 2, diversify_by_root=True)

    contrasts = [
        p
        for p in pois
        if _hybrid_info(p.id)[0] == 0 and _other_cov(p.id) > 0
    ]
    contrasts.sort(key=lambda p: (-_other_cov(p.id), p.name.casefold()))
    _take(contrasts, 3)

    remaining = sorted(
        pois,
        key=lambda p: (
            -(1 if _hybrid_info(p.id)[0] > 0 else 0),
            -_hybrid_info(p.id)[0],
            -_other_cov(p.id),
            p.name.casefold(),
        ),
    )
    _take(remaining, max_rows - len(selected))
    return selected


def format_side_by_side_poi_table(
    results: Sequence[TaxonomyPipelineResult],
    pois: Sequence[POI],
    indices_by_pipeline: Mapping[str, _TaxonomyIndex] | None = None,
    *,
    max_rows: int = 14,
) -> str:
    """Render a side-by-side table comparing category paths assigned to sample POIs."""

    by_name = {r.pipeline_name: r for r in results}
    columns = [by_name[name] for name in PREFERRED_COMPARISON_PIPELINES if name in by_name]
    if not columns:
        columns = list(results)
    if not columns or not pois:
        return ""

    idx_map = dict(indices_by_pipeline or {})
    paths_by_pipeline: dict[str, dict[str, list[tuple[int, str]]]] = {}
    for result in columns:
        idx = idx_map.get(result.pipeline_name) or _index_taxonomy(result.taxonomy)
        paths_by_pipeline[result.pipeline_name] = _poi_paths_by_id(result.taxonomy, idx)

    showcase_pois = _select_showcase_pois(
        pois, columns, paths_by_pipeline, max_rows=max_rows
    )
    header = "| POI | " + " | ".join(f"`{r.pipeline_name}`" for r in columns) + " |"
    sep = "| --- | " + " | ".join("---" for _ in columns) + " |"
    lines = [
        "## Örnek POI'ler Üzerinde Yöntemlerin Yan Yana Atama Karşılaştırması",
        "",
        header,
        sep,
    ]
    for poi in showcase_pois:
        poi_label = _escape_md_cell(poi.name or poi.id)
        cells: list[str] = []
        for col in columns:
            entries = paths_by_pipeline[col.pipeline_name].get(poi.id, [])
            if not entries:
                cells.append("—")
            else:
                cells.append(_escape_md_cell(" ; ".join(item[1] for item in entries)))
        lines.append(f"| {poi_label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def format_taxonomy_tree(
    result: TaxonomyPipelineResult,
    pois: Sequence[POI],
    *,
    max_examples_per_node: int = 5,
    max_unassigned_examples: int = 20,
) -> str:
    """Render the full populated hierarchy tree of a taxonomy with example POIs."""

    pois_by_id = {poi.id: poi for poi in pois}
    index = _index_taxonomy(result.taxonomy)
    metrics = result.structure_metrics
    active_nodes = sum(
        1 for node in result.taxonomy.nodes if index.subtree_pois.get(node.id)
    )
    lines = [
        f"# Türkiye Özgü Hibrit Taksonomi Ağacı (`{result.pipeline_name}`)",
        "",
        (
            f"- Kapsanan POI: **{metrics.covered_poi_count} / {len(pois)}** "
            f"(%{metrics.poi_coverage * 100:.1f})"
        ),
        (
            f"- Aktif / Toplam Düğüm: **{active_nodes} / {metrics.node_count}**, "
            f"Kök: **{metrics.root_count}**, Maksimum Derinlik: **{metrics.max_depth}**"
        ),
        "",
        "## Hiyerarşi Ağacı",
        "",
    ]

    populated_roots = [
        root_id for root_id in index.root_ids if index.subtree_pois.get(root_id)
    ]
    populated_roots.sort(
        key=lambda rid: (-len(index.subtree_pois[rid]), index.nodes_by_id[rid].casefold())
    )

    def _render_node(node_id: str, depth_level: int) -> None:
        total_pois = index.subtree_pois.get(node_id, ())
        if not total_pois:
            return
        direct = index.direct_pois.get(node_id, ())
        populated_children = [
            cid
            for cid in index.children_map.get(node_id, ())
            if index.subtree_pois.get(cid)
        ]
        populated_children.sort(
            key=lambda cid: (
                -len(index.subtree_pois[cid]),
                index.nodes_by_id[cid].casefold(),
            )
        )
        label = index.nodes_by_id[node_id]
        if direct and populated_children:
            count_text = f"toplam {len(total_pois)} POI, doğrudan {len(direct)}"
        else:
            count_text = f"{len(total_pois)} POI"

        examples = ""
        if direct:
            examples = (
                " — Örnekler: "
                + _format_poi_examples(
                    direct, pois_by_id, limit=max_examples_per_node
                )
            )
        indent = "  " * depth_level
        lines.append(f"{indent}- **{label}** ({count_text}){examples}")
        for child_id in populated_children:
            _render_node(child_id, depth_level + 1)

    if not populated_roots:
        lines.append("- (Hiçbir kategoriye POI atanmadı)")
    else:
        for root_id in populated_roots:
            _render_node(root_id, 0)

    assigned_ids = {a.poi_id for a in result.taxonomy.assignments}
    unassigned = [poi for poi in pois if poi.id not in assigned_ids]
    lines.extend(
        [
            "",
            f"## Kapsam Dışı Kalan POI'ler (Yetersiz / Belirsiz Kanıt: {len(unassigned)})",
            "",
        ]
    )
    if not unassigned:
        lines.append("- Tüm POI'ler en az bir kategoriye atandı.")
    else:
        step = max(1, len(unassigned) // max_unassigned_examples)
        sampled = unassigned[::step][:max_unassigned_examples]
        for poi in sampled:
            lines.append(f"- `{poi.name or poi.id}` (`{poi.id}`)")

    return "\n".join(lines) + "\n"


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
    indices = {result.pipeline_name: _index_taxonomy(result.taxonomy) for result in results}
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

    lines.extend(
        [
            "",
            "### Bilgi-Kuramsal ve Yapısal Kalite Ölçütleri (Referans Ağaçtan Bağımsız)",
            "",
            "| Pipeline | Dal İçi Kohezyon | Kardeş Ayrışması (JSD) | Yapısal Denge | Bilgi-Kuramsal Kalite |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for result in results:
        q = evaluate_intrinsic_taxonomy_quality(result.taxonomy, pois)
        lines.append(
            f"| `{result.pipeline_name}` | {q.intra_branch_coherence:.3f} | "
            f"{q.sibling_divergence:.3f} | {q.structural_balance:.3f} | "
            f"{q.overall_quality_score:.3f} |"
        )

    for result in results:
        lines.extend(["", f"## {result.pipeline_name}"])
        taxonomy = result.taxonomy
        idx = indices[result.pipeline_name]

        lines.append("### Örnek Tam Yol Dalları (Kök > ... > Alt Kategori)")
        non_root_nodes = [
            node.id
            for node in taxonomy.nodes
            if idx.depths[node.id] >= 2 and idx.subtree_pois.get(node.id)
        ]
        if not non_root_nodes:
            non_root_nodes = [node.id for node in taxonomy.nodes if idx.depths[node.id] >= 2]

        if not taxonomy.edges or not non_root_nodes:
            lines.append("- (Ebeveyn-çocuk kenarı üretilmedi)")
        else:
            non_root_nodes.sort(
                key=lambda cat_id: (
                    -idx.depths[cat_id],
                    -len(idx.subtree_pois.get(cat_id, ())),
                    idx.full_paths[cat_id].casefold(),
                )
            )
            for cat_id in non_root_nodes[:12]:
                branch_pois = idx.subtree_pois.get(cat_id, ())
                examples = _format_poi_examples(branch_pois, pois_by_id, limit=3)
                suffix = f": {examples}" if examples else ""
                lines.append(
                    f"- {idx.full_paths[cat_id]} ({len(branch_pois)} POI{suffix})"
                )

        lines.append("### En Çok POI Kapsayan Kök Kategoriler")
        roots_with_support = [
            (root_id, idx.subtree_pois[root_id])
            for root_id in idx.root_ids
            if idx.subtree_pois.get(root_id)
        ]
        if not roots_with_support:
            lines.append("- (Atanan POI yok)")
        else:
            roots_with_support.sort(
                key=lambda item: (-len(item[1]), idx.nodes_by_id[item[0]].casefold())
            )
            for root_id, poi_ids in roots_with_support[:10]:
                examples = _format_poi_examples(poi_ids, pois_by_id, limit=3)
                lines.append(
                    f"- {idx.nodes_by_id[root_id]} ({len(poi_ids)} POI: {examples})"
                )

    side_by_side = format_side_by_side_poi_table(results, pois, indices)
    if side_by_side:
        lines.extend(["", side_by_side.rstrip()])

    cue_section = format_cue_discovery_and_calibration(pois)
    if cue_section:
        lines.extend(["", cue_section.rstrip()])

    lines.extend(["", run_case_study_showcase().rstrip()])
    return "\n".join(lines) + "\n"


def format_cue_discovery_and_calibration(pois: Sequence[POI]) -> str:
    """Render semi-automatic Turkish cue mining and Empirical Bayes calibration summary."""

    if not pois:
        return ""

    min_sup = 3 if len(pois) >= 20 else 2
    mined = CuePatternMiner().mine_from_pois(pois, min_support=min_sup)

    anchor_inducer = KnowledgeGuidedHybridInducer(min_dynamic_support=None)
    anchor_assignments: dict[str, list[str]] = {}
    for poi in pois:
        sigs = anchor_inducer.extract_poi_evidence(poi)
        if not any(sig.cue_group is None for sig in sigs):
            continue
        decs = anchor_inducer.classify_poi(poi)
        if decs:
            anchor_assignments[poi.id] = [d.category_id for d in decs]

    calibrated = EmpiricalBayesCueCalibrator().calibrate(pois, anchor_assignments)

    lines = [
        "## Yarı-Otomatik Kalıp Madenciliği ve Empirical Bayes Kalibrasyonu",
        "",
        "### Veri Setinden Otomatik Çıkarılan İsim Kalıpları (`CuePatternMiner`)",
    ]
    if not mined:
        lines.append("- (Eşik üstü tekrar eden kalıp bulunamadı)")
    else:
        for cand in mined[:10]:
            concepts_preview = (
                ", ".join(
                    f"`{cid}` ({w:.2f})"
                    for cid, w in list(cand.suggested_concepts.items())[:2]
                )
                or "yeni aday kalıp"
            )
            examples = ", ".join(cand.example_pois[:3])
            lines.append(
                f"- `{cand.surface_pattern}` [`{cand.pattern_type}`, destek={cand.support}] "
                f"-> {concepts_preview} (örnek: {examples})"
            )

    lines.extend(
        [
            "",
            "### İsim İpucu Öncüllerinin Empirical Bayes Kalibrasyonu (`P_hat(c | cue)`)",
            "",
            "| Kalıp (Cue) | Bağımsız Çapa Destek (`n`) | İlk 2 Aday Kavram (`öncül -> kalibre`) |",
            "| --- | ---: | --- |",
        ]
    )
    for rule in calibrated:
        top_concepts = list(rule.posterior_distribution.items())[:3]
        summary = ", ".join(
            f"`{cid}`: {rule.prior_distribution.get(cid, 0.0):.2f} -> **{post:.2f}** "
            f"(n={rule.empirical_counts.get(cid, 0)})"
            for cid, post in top_concepts
        )
        lines.append(f"| {_escape_md_cell(rule.label)} | {rule.support} | {summary or '—'} |")

    return "\n".join(lines) + "\n"


def run_case_study_showcase() -> str:
    """Demonstrate calibrated multi-evidence classification on Türkiye case studies."""

    inducer = KnowledgeGuidedHybridInducer(min_dynamic_support=None)
    cases = [
        (
            "Uzmanlaşmış İsim (Sadece Ad)",
            POI(id="case-1", name="Hamsici Hasan"),
        ),
        (
            "Kültürel / Dini Mekân (Sadece Ad)",
            POI(id="case-2", name="Ayasofya Camisi"),
        ),
        (
            "Türkçe Mekan Deyimi — Yetersiz Kanıt (Sadece Ad)",
            POI(id="case-3a", name="Hasan'ın Yeri"),
        ),
        (
            "Türkçe Mekan Deyimi + Zengin Menü Gözlemi (Ad + Menü)",
            POI(
                id="case-3b",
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
            ),
        ),
        (
            "Türkçe Mekan Deyimi + Kahvehane/Oyun Gözlemi (Ad + Yorum/Özellik)",
            POI(
                id="case-3c",
                name="Hasan'ın Yeri",
                attribute_observations=(
                    AttributeObservation(
                        key="reviews",
                        raw_value="Köy kahvesi, demleme çay ocağı, tavla, okey, pişti",
                        source="review_text",
                    ),
                ),
            ),
        ),
    ]

    lines = ["## Çok Kanıtlı Türkiye Vaka İncelemeleri (Confidence-Gated)"]
    for title, poi in cases:
        decisions = inducer.classify_poi(poi)
        lines.append(f"### {title}: `{poi.name}`")
        if not decisions:
            lines.append("- Atama yapılmadı (yetersiz kanıt)")
            continue
        for decision in decisions:
            path_text = " > ".join(decision.category_path)
            lines.append(
                f"- **Taksonomi Yolu:** `{path_text}` "
                f"(güven: `{decision.confidence:.2f}`, durum: `{decision.stopping_reason}`)"
            )
            for sig in decision.evidence:
                lines.append(
                    f"  - Kanıt [`{sig.field}` | kaynak=`{sig.source}`]: "
                    f"`{sig.matched_text}` -> `{sig.concept_id}` "
                    f"(ağırlık=`{sig.weight:.2f}`; {sig.reason})"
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

    hybrid_result = next(
        (r for r in results if r.pipeline_name == "6-turkiye-hybrid-engine"),
        None,
    )
    hybrid_tree_path: Path | None = None
    if hybrid_result is not None:
        hybrid_tree_path = output_dir / "turkiye-hybrid-tree.md"
        hybrid_tree_path.write_text(
            format_taxonomy_tree(hybrid_result, pois),
            encoding="utf-8",
        )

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
        "artifacts": {
            "summary_path": str(summary_path),
            **(
                {"hybrid_tree_path": str(hybrid_tree_path)}
                if hybrid_tree_path is not None
                else {}
            ),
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
