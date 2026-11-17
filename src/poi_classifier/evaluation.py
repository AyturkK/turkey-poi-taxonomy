"""Reference-based metrics for taxonomy structure and POI assignments."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math

from poi_classifier.candidate_extraction.morphological_phrases import (
    normalize_token,
)
from poi_classifier.concept_extraction.phrase import TOKEN_PATTERN
from poi_classifier.domain.turkish_nlp import NOISE_TOKENS
from poi_classifier.models import POI
from poi_classifier.taxonomy import POICategoryAssignment, Taxonomy
from poi_classifier.text import normalize_label

CategoryPath = tuple[str, ...]


@dataclass(frozen=True)
class SetMetrics:
    """Exact set-overlap counts and precision/recall/F1."""

    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None
    f1: float | None


@dataclass(frozen=True)
class TaxonomyStructureMetrics:
    """Intrinsic structural summary of a taxonomy and its POI coverage."""

    node_count: int
    root_count: int
    leaf_count: int
    edge_count: int
    max_depth: int
    mean_branching_factor: float
    covered_poi_count: int
    poi_coverage: float
    mean_categories_per_covered_poi: float


@dataclass(frozen=True)
class TaxonomyEvaluation:
    """Strict reference comparison, with coverage reported separately."""

    nodes: SetMetrics
    edges: SetMetrics
    assignments: SetMetrics
    hierarchical_assignments: SetMetrics
    prediction_coverage: float
    reference_coverage: float
    poi_count: int


@dataclass(frozen=True)
class SoftTaxonomyEvaluation:
    """Structure-tolerant hierarchical comparison using Wu-Palmer LCS and ancestor overlap."""

    mean_wu_palmer_similarity: float
    ancestor_precision: float | None
    ancestor_recall: float | None
    ancestor_f1: float | None
    covered_pair_count: int


@dataclass(frozen=True)
class IntrinsicTaxonomyQuality:
    """Reference-free information-theoretic and structural taxonomy quality."""

    intra_branch_coherence: float
    sibling_divergence: float
    structural_balance: float
    overall_quality_score: float


def summarize_taxonomy_structure(
    taxonomy: Taxonomy,
    *,
    poi_ids: Iterable[str] | None = None,
) -> TaxonomyStructureMetrics:
    """Compute intrinsic tree shape and POI assignment coverage metrics."""

    known_poi_ids = set(poi_ids) if poi_ids is not None else None
    taxonomy.validate(known_poi_ids)

    node_count = len(taxonomy.nodes)
    edge_count = len(taxonomy.edges)
    if node_count == 0:
        return TaxonomyStructureMetrics(
            node_count=0,
            root_count=0,
            leaf_count=0,
            edge_count=0,
            max_depth=0,
            mean_branching_factor=0.0,
            covered_poi_count=0,
            poi_coverage=0.0,
            mean_categories_per_covered_poi=0.0,
        )

    parents: dict[str, str] = {}
    children: dict[str, list[str]] = defaultdict(list)
    for edge in taxonomy.edges:
        parents[edge.child_id] = edge.parent_id
        children[edge.parent_id].append(edge.child_id)

    roots = [node.id for node in taxonomy.nodes if node.id not in parents]
    leaves = [node.id for node in taxonomy.nodes if not children[node.id]]
    non_leaf_degrees = [
        len(children[node.id]) for node in taxonomy.nodes if children[node.id]
    ]
    mean_branching_factor = (
        sum(non_leaf_degrees) / len(non_leaf_degrees) if non_leaf_degrees else 0.0
    )

    max_depth = 0
    stack = [(root_id, 1) for root_id in roots]
    while stack:
        node_id, depth = stack.pop()
        if depth > max_depth:
            max_depth = depth
        for child_id in children[node_id]:
            stack.append((child_id, depth + 1))

    assigned_by_poi: dict[str, set[str]] = defaultdict(set)
    for assignment in taxonomy.assignments:
        assigned_by_poi[assignment.poi_id].add(assignment.category_id)

    covered_poi_count = len(assigned_by_poi)
    if known_poi_ids is not None:
        poi_coverage = (
            covered_poi_count / len(known_poi_ids) if known_poi_ids else 0.0
        )
    else:
        poi_coverage = 1.0 if covered_poi_count > 0 else 0.0

    mean_categories = (
        len(taxonomy.assignments) / covered_poi_count if covered_poi_count else 0.0
    )

    return TaxonomyStructureMetrics(
        node_count=node_count,
        root_count=len(roots),
        leaf_count=len(leaves),
        edge_count=edge_count,
        max_depth=max_depth,
        mean_branching_factor=mean_branching_factor,
        covered_poi_count=covered_poi_count,
        poi_coverage=poi_coverage,
        mean_categories_per_covered_poi=mean_categories,
    )


def evaluate_taxonomy(
    prediction: Taxonomy,
    reference: Taxonomy,
    *,
    poi_ids: Iterable[str],
) -> TaxonomyEvaluation:
    """Compare normalized category paths and POI assignments exactly.

    ``reference`` should be a human-reviewed taxonomy for the evaluated POI
    sample. Exact path metrics penalize different granularity or parentage;
    they do not replace expert review of whether a difference is acceptable.
    """

    poi_ids = set(poi_ids)
    prediction.validate(poi_ids)
    reference.validate(poi_ids)

    prediction_paths = _category_paths(prediction)
    reference_paths = _category_paths(reference)
    prediction_edges = _edge_paths(prediction, prediction_paths)
    reference_edges = _edge_paths(reference, reference_paths)
    prediction_assignments = {
        (item.poi_id, prediction_paths[item.category_id])
        for item in prediction.assignments
    }
    reference_assignments = {
        (item.poi_id, reference_paths[item.category_id])
        for item in reference.assignments
    }
    prediction_ancestor_assignments = _ancestor_assignments(
        prediction.assignments,
        prediction_paths,
    )
    reference_ancestor_assignments = _ancestor_assignments(
        reference.assignments,
        reference_paths,
    )

    prediction_covered = {poi_id for poi_id, _ in prediction_assignments}
    reference_covered = {poi_id for poi_id, _ in reference_assignments}
    denominator = len(poi_ids)

    return TaxonomyEvaluation(
        nodes=_set_metrics(
            set(prediction_paths.values()),
            set(reference_paths.values()),
        ),
        edges=_set_metrics(prediction_edges, reference_edges),
        assignments=_set_metrics(prediction_assignments, reference_assignments),
        hierarchical_assignments=_set_metrics(
            prediction_ancestor_assignments,
            reference_ancestor_assignments,
        ),
        prediction_coverage=(
            len(prediction_covered) / denominator if denominator else 0.0
        ),
        reference_coverage=(
            len(reference_covered) / denominator if denominator else 0.0
        ),
        poi_count=denominator,
    )


def _ancestor_assignments(
    assignments: Iterable[POICategoryAssignment],
    paths: dict[str, CategoryPath],
) -> set[tuple[str, CategoryPath]]:
    """Expand each POI label to its complete path, deduplicating ancestors."""

    expanded = set()
    for assignment in assignments:
        path = paths[assignment.category_id]
        for end in range(1, len(path) + 1):
            expanded.add((assignment.poi_id, path[:end]))
    return expanded


def _category_paths(taxonomy: Taxonomy) -> dict[str, CategoryPath]:
    nodes = {node.id: normalize_label(node.label) for node in taxonomy.nodes}
    parents: dict[str, str] = {}
    children: dict[str, list[str]] = defaultdict(list)
    for edge in taxonomy.edges:
        parents[edge.child_id] = edge.parent_id
        children[edge.parent_id].append(edge.child_id)

    paths: dict[str, CategoryPath] = {}
    roots = [node_id for node_id in nodes if node_id not in parents]
    queue = [(root, (nodes[root],)) for root in roots]
    while queue:
        node_id, path = queue.pop()
        paths[node_id] = path
        queue.extend(
            (child, (*path, nodes[child])) for child in children[node_id]
        )
    return paths


def _edge_paths(
    taxonomy: Taxonomy,
    paths: dict[str, CategoryPath],
) -> set[tuple[CategoryPath, str]]:
    labels = {node.id: normalize_label(node.label) for node in taxonomy.nodes}
    return {
        (paths[edge.parent_id], labels[edge.child_id])
        for edge in taxonomy.edges
    }


def _set_metrics(predicted: set, reference: set) -> SetMetrics:
    true_positives = len(predicted & reference)
    false_positives = len(predicted - reference)
    false_negatives = len(reference - predicted)
    precision = true_positives / len(predicted) if predicted else None
    recall = true_positives / len(reference) if reference else None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return SetMetrics(
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def wu_palmer_path_similarity(
    path_a: CategoryPath,
    path_b: CategoryPath,
) -> float:
    """Compute generalized Wu-Palmer similarity via Longest Common Subsequence (LCS).

    Using ordered label LCS along root-to-node paths tolerates equivalent trees
    that insert or omit an intermediate layer without over-penalizing granularity.
    """

    norm_a = [normalize_label(part) for part in path_a if normalize_label(part)]
    norm_b = [normalize_label(part) for part in path_b if normalize_label(part)]
    if not norm_a or not norm_b:
        return 0.0

    m, n = len(norm_a), len(norm_b)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if norm_a[i - 1] == norm_b[j - 1]:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = temp

    lcs_len = dp[n]
    return (2.0 * lcs_len) / (m + n)


def evaluate_taxonomy_soft(
    prediction: Taxonomy,
    reference: Taxonomy,
    *,
    poi_ids: Iterable[str],
) -> SoftTaxonomyEvaluation:
    """Compare prediction against an expert reference tolerating granularity shifts."""

    poi_ids_set = set(poi_ids)
    prediction.validate(poi_ids_set)
    reference.validate(poi_ids_set)

    pred_paths = _category_paths(prediction)
    ref_paths = _category_paths(reference)

    pred_by_poi: dict[str, list[CategoryPath]] = defaultdict(list)
    for item in prediction.assignments:
        pred_by_poi[item.poi_id].append(pred_paths[item.category_id])

    ref_by_poi: dict[str, list[CategoryPath]] = defaultdict(list)
    for item in reference.assignments:
        ref_by_poi[item.poi_id].append(ref_paths[item.category_id])

    shared_pois = sorted(set(pred_by_poi) & set(ref_by_poi))
    if not shared_pois:
        mean_wp = 0.0
    else:
        sims = [
            max(
                wu_palmer_path_similarity(pa, pb)
                for pa in pred_by_poi[pid]
                for pb in ref_by_poi[pid]
            )
            for pid in shared_pois
        ]
        mean_wp = sum(sims) / len(sims)

    hier = _set_metrics(
        _ancestor_assignments(prediction.assignments, pred_paths),
        _ancestor_assignments(reference.assignments, ref_paths),
    )
    return SoftTaxonomyEvaluation(
        mean_wu_palmer_similarity=mean_wp,
        ancestor_precision=hier.precision,
        ancestor_recall=hier.recall,
        ancestor_f1=hier.f1,
        covered_pair_count=len(shared_pois),
    )


def _poi_stem_counter(name: str | None) -> Counter[str]:
    if not name:
        return Counter()
    stems: list[str] = []
    for raw in TOKEN_PATTERN.findall(name):
        norm = normalize_label(raw)
        if len(norm) < 2 or norm.isdigit() or norm in NOISE_TOKENS:
            continue
        stem = normalize_token(norm)
        if stem and stem not in NOISE_TOKENS:
            stems.append(stem)
    return Counter(stems)


def _mean_pairwise_cosine(counters: Sequence[Counter[str]]) -> float:
    n = len(counters)
    if n < 2:
        return 0.0
    norms = [math.sqrt(sum(v * v for v in c.values())) for c in counters]
    total = 0.0
    pairs = 0
    for i in range(n):
        if norms[i] == 0.0:
            pairs += n - i - 1
            continue
        for j in range(i + 1, n):
            pairs += 1
            if norms[j] == 0.0:
                continue
            dot = sum(
                val * counters[j].get(tok, 0)
                for tok, val in counters[i].items()
            )
            total += dot / (norms[i] * norms[j])
    return total / pairs if pairs else 0.0


def _jensen_shannon_divergence_base2(
    counts_a: Counter[str],
    counts_b: Counter[str],
) -> float:
    total_a = sum(counts_a.values())
    total_b = sum(counts_b.values())
    if total_a == 0 or total_b == 0:
        return 0.0

    vocab = set(counts_a) | set(counts_b)
    jsd = 0.0
    for tok in vocab:
        pa = counts_a.get(tok, 0) / total_a
        pb = counts_b.get(tok, 0) / total_b
        m = 0.5 * (pa + pb)
        if pa > 0.0:
            jsd += 0.5 * pa * math.log2(pa / m)
        if pb > 0.0:
            jsd += 0.5 * pb * math.log2(pb / m)
    return min(max(jsd, 0.0), 1.0)


def _compute_structural_balance(metrics: TaxonomyStructureMetrics) -> float:
    if metrics.node_count == 0 or metrics.edge_count == 0:
        return 0.0

    depth = metrics.max_depth
    if 3 <= depth <= 5:
        depth_score = 1.0
    elif depth == 2:
        depth_score = 0.55
    elif depth <= 1:
        depth_score = 0.0
    else:
        depth_score = max(0.4, 1.0 - 0.1 * (depth - 5))

    roots = metrics.root_count
    if 5 <= roots <= 20:
        root_compactness = 1.0
    elif roots < 5:
        root_compactness = 0.4 + 0.15 * roots
    else:
        root_compactness = max(0.05, 20.0 / roots)

    hierarchy_ratio = metrics.edge_count / metrics.node_count
    return (
        0.40 * depth_score
        + 0.35 * root_compactness
        + 0.25 * hierarchy_ratio
    )


def evaluate_intrinsic_taxonomy_quality(
    taxonomy: Taxonomy,
    pois: Sequence[POI],
) -> IntrinsicTaxonomyQuality:
    """Measure semantic coherence, sibling separation (JSD), and structural balance."""

    poi_ids = {poi.id for poi in pois}
    metrics = summarize_taxonomy_structure(taxonomy, poi_ids=poi_ids)
    if metrics.node_count == 0:
        return IntrinsicTaxonomyQuality(
            intra_branch_coherence=0.0,
            sibling_divergence=0.0,
            structural_balance=0.0,
            overall_quality_score=0.0,
        )

    poi_stems = {poi.id: _poi_stem_counter(poi.name) for poi in pois}
    parents: dict[str, str] = {}
    children: dict[str, list[str]] = defaultdict(list)
    for edge in taxonomy.edges:
        parents[edge.child_id] = edge.parent_id
        children[edge.parent_id].append(edge.child_id)

    direct_pois: dict[str, set[str]] = defaultdict(set)
    for assignment in taxonomy.assignments:
        direct_pois[assignment.category_id].add(assignment.poi_id)

    subtree_cache: dict[str, set[str]] = {}

    def _subtree(node_id: str) -> set[str]:
        if node_id in subtree_cache:
            return subtree_cache[node_id]
        collected = set(direct_pois.get(node_id, ()))
        for child_id in children.get(node_id, ()):
            collected.update(_subtree(child_id))
        subtree_cache[node_id] = collected
        return collected

    subtree_token_counts: dict[str, Counter[str]] = {}
    for node in taxonomy.nodes:
        pids = _subtree(node.id)
        agg: Counter[str] = Counter()
        for pid in pids:
            agg.update(poi_stems.get(pid, Counter()))
        subtree_token_counts[node.id] = agg

    # 1. Intra-branch coherence across populated non-root nodes (or all populated if 0 edges).
    coherence_targets = [
        node.id
        for node in taxonomy.nodes
        if node.id in parents and len(_subtree(node.id)) >= 2
    ]
    if not coherence_targets and metrics.edge_count == 0:
        coherence_targets = [
            node.id
            for node in taxonomy.nodes
            if len(_subtree(node.id)) >= 2
        ]

    if coherence_targets:
        coherence_scores = [
            _mean_pairwise_cosine(
                [poi_stems.get(pid, Counter()) for pid in sorted(_subtree(cid))]
            )
            for cid in coherence_targets
        ]
        intra_coherence = sum(coherence_scores) / len(coherence_scores)
    else:
        intra_coherence = 0.0

    # 2. Normalized Jensen-Shannon divergence between sibling subtrees sharing a parent.
    jsd_values: list[float] = []
    for parent_id, child_ids in children.items():
        populated_children = [
            cid for cid in child_ids if sum(subtree_token_counts[cid].values()) > 0
        ]
        for i in range(len(populated_children)):
            for j in range(i + 1, len(populated_children)):
                jsd_values.append(
                    _jensen_shannon_divergence_base2(
                        subtree_token_counts[populated_children[i]],
                        subtree_token_counts[populated_children[j]],
                    )
                )
    sibling_div = sum(jsd_values) / len(jsd_values) if jsd_values else 0.0

    # 3. Structural balance and composite scientific quality score.
    structural_bal = _compute_structural_balance(metrics)
    overall = (
        0.30 * intra_coherence
        + 0.30 * sibling_div
        + 0.25 * structural_bal
        + 0.15 * metrics.poi_coverage
    )

    return IntrinsicTaxonomyQuality(
        intra_branch_coherence=intra_coherence,
        sibling_divergence=sibling_div,
        structural_balance=structural_bal,
        overall_quality_score=overall,
    )
