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
class TaxonomyEvaluation:
    """Strict reference comparison, with coverage reported separately."""

    nodes: SetMetrics
    edges: SetMetrics
    assignments: SetMetrics
    hierarchical_assignments: SetMetrics
    prediction_coverage: float
    reference_coverage: float
    poi_count: int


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
