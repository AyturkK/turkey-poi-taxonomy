"""Reference-based metrics for taxonomy structure and POI assignments."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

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
