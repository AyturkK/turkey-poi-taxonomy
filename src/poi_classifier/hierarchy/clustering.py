"""Concept-extraction-free direct hierarchical clustering for POI taxonomy induction."""

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
import math

import numpy as np

from poi_classifier.candidate_extraction.base import select_representative_label
from poi_classifier.candidate_extraction.morphological_phrases import (
    normalize_token,
)
from poi_classifier.concept_extraction.phrase import TOKEN_PATTERN
from poi_classifier.models import POI
from poi_classifier.taxonomy import (
    POICategoryAssignment,
    Taxonomy,
    TaxonomyEdge,
    TaxonomyNode,
)
from poi_classifier.text import normalize_label

Vectorizer = Callable[[Sequence[POI]], np.ndarray]


@dataclass
class _ClusterNode:
    member_indices: tuple[int, ...]
    level: int
    children: list["_ClusterNode"] = field(default_factory=list)
    node_id: str = ""
    label: str = ""
    morph_key: tuple[str, ...] = ()


class HierarchicalClusteringTaxonomyInducer:
    """Induce a taxonomy directly from POIs without upfront candidate extraction.

    Implements the hierarchical clustering + post-hoc cluster labeling paradigm
    (TaxaMiner / de Knijff et al.): POIs are vectorized and agglomeratively
    clustered across descending cosine-distance thresholds, and each resulting
    cluster node is labeled post-hoc using discriminative terms from its
    member POIs.
    """

    def __init__(
        self,
        *,
        distance_thresholds: Sequence[float] = (0.75, 0.45),
        min_cluster_size: int = 2,
        vectorizer: Vectorizer | None = None,
        max_label_ngram_size: int = 3,
        excluded_tokens: Sequence[str] = (),
    ) -> None:
        thresholds = tuple(float(value) for value in distance_thresholds)
        if not thresholds:
            raise ValueError("distance_thresholds must not be empty.")
        if any(not 0.0 < value <= 2.0 for value in thresholds):
            raise ValueError("Each distance threshold must be in (0, 2].")
        if any(
            thresholds[idx] <= thresholds[idx + 1]
            for idx in range(len(thresholds) - 1)
        ):
            raise ValueError(
                "distance_thresholds must be strictly descending from coarse to fine."
            )
        if min_cluster_size < 1:
            raise ValueError("min_cluster_size must be positive.")
        if max_label_ngram_size < 1:
            raise ValueError("max_label_ngram_size must be positive.")

        self.distance_thresholds = thresholds
        self.min_cluster_size = min_cluster_size
        self.vectorizer = vectorizer
        self.max_label_ngram_size = max_label_ngram_size
        self.excluded_tokens = {
            normalize_label(token) for token in excluded_tokens if token.strip()
        }

    def induce_from_pois(self, pois: Sequence[POI]) -> Taxonomy:
        if not pois:
            return Taxonomy()

        vectors = self._vectorize(pois)
        norms = np.linalg.norm(vectors, axis=1)
        valid_indices = [
            idx
            for idx, poi in enumerate(pois)
            if norms[idx] > 0.0 and (poi.name or "").strip()
        ]
        if not valid_indices:
            return Taxonomy()

        normalized_vectors = np.zeros_like(vectors, dtype=np.float64)
        normalized_vectors[valid_indices] = (
            vectors[valid_indices] / norms[valid_indices, np.newaxis]
        )
        dist_matrix = np.clip(1.0 - (normalized_vectors @ normalized_vectors.T), 0.0, 2.0)
        np.fill_diagonal(dist_matrix, 0.0)

        top_clusters = _cluster_subset(
            dist_matrix,
            valid_indices,
            self.distance_thresholds[0],
            self.min_cluster_size,
            pois,
        )
        if not top_clusters:
            return Taxonomy()

        roots = [
            _ClusterNode(
                member_indices=tuple(cluster),
                level=0,
                children=self._build_children(
                    dist_matrix,
                    cluster,
                    level_idx=1,
                    pois=pois,
                ),
            )
            for cluster in top_clusters
        ]

        poi_spans = [
            self._extract_poi_spans(poi.name or "") for poi in pois
        ]
        labeled_roots = self._label_and_prune(
            roots,
            parent_norm=None,
            parent_morph=None,
            valid_indices=valid_indices,
            poi_spans=poi_spans,
            pois=pois,
        )

        nodes: list[TaxonomyNode] = []
        edges: list[TaxonomyEdge] = []
        assignments: list[POICategoryAssignment] = []
        self._collect_taxonomy_parts(
            labeled_roots,
            parent_id=None,
            pois=pois,
            nodes=nodes,
            edges=edges,
            assignments=assignments,
        )

        taxonomy = Taxonomy(
            nodes=tuple(nodes),
            edges=tuple(edges),
            assignments=tuple(
                sorted(assignments, key=lambda item: (item.poi_id, item.category_id))
            ),
        )
        taxonomy.validate()
        return taxonomy

    def _vectorize(self, pois: Sequence[POI]) -> np.ndarray:
        if self.vectorizer is not None:
            matrix = np.asarray(self.vectorizer(pois), dtype=np.float64)
            if matrix.ndim != 2 or matrix.shape[0] != len(pois):
                raise ValueError(
                    "Custom vectorizer must return a 2D array with one row per POI."
                )
            return matrix
        return self._default_tfidf_vectors(pois)

    def _default_tfidf_vectors(self, pois: Sequence[POI]) -> np.ndarray:
        docs: list[Counter[str]] = []
        df: Counter[str] = Counter()

        for poi in pois:
            weights: Counter[str] = Counter()
            tokens = TOKEN_PATTERN.findall(poi.name or "")
            stems = []
            for token in tokens:
                raw_norm = normalize_label(token)
                stem = normalize_token(token)
                if not stem or stem in self.excluded_tokens or raw_norm in self.excluded_tokens:
                    continue
                stems.append(stem)
                weights[f"w:{stem}"] += 2.0
                padded = f"^{stem}$"
                for gram_size in (3, 4):
                    if len(padded) >= gram_size:
                        for pos in range(len(padded) - gram_size + 1):
                            weights[f"c:{padded[pos : pos + gram_size]}"] += 0.5

            for pos in range(len(stems) - 1):
                weights[f"b:{stems[pos]} {stems[pos + 1]}"] += 2.5

            docs.append(weights)
            for term in weights:
                df[term] += 1

        if not df:
            return np.zeros((len(pois), 1), dtype=np.float64)

        vocab = {term: idx for idx, term in enumerate(sorted(df))}
        n_docs = len(pois)
        idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0 for term in sorted(df)],
            dtype=np.float64,
        )
        matrix = np.zeros((n_docs, len(vocab)), dtype=np.float64)
        for row_idx, term_weights in enumerate(docs):
            for term, tf in term_weights.items():
                matrix[row_idx, vocab[term]] = tf * idf[vocab[term]]
        return matrix

    def _build_children(
        self,
        dist_matrix: np.ndarray,
        member_indices: Sequence[int],
        *,
        level_idx: int,
        pois: Sequence[POI],
    ) -> list[_ClusterNode]:
        if level_idx >= len(self.distance_thresholds):
            return []
        if len(member_indices) < self.min_cluster_size:
            return []

        sub_clusters = _cluster_subset(
            dist_matrix,
            member_indices,
            self.distance_thresholds[level_idx],
            self.min_cluster_size,
            pois,
        )
        if not sub_clusters:
            return []
        if len(sub_clusters) == 1 and len(sub_clusters[0]) == len(member_indices):
            return self._build_children(
                dist_matrix,
                member_indices,
                level_idx=level_idx + 1,
                pois=pois,
            )

        return [
            _ClusterNode(
                member_indices=tuple(sub),
                level=level_idx,
                children=self._build_children(
                    dist_matrix,
                    sub,
                    level_idx=level_idx + 1,
                    pois=pois,
                ),
            )
            for sub in sub_clusters
        ]

    def _extract_poi_spans(
        self,
        name: str,
    ) -> dict[tuple[str, ...], Counter[str]]:
        tokens = TOKEN_PATTERN.findall(name)
        raw_norm = [normalize_label(token) for token in tokens]
        stems = [normalize_token(token) for token in tokens]
        spans: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)

        for size in range(1, min(len(tokens), self.max_label_ngram_size) + 1):
            for start in range(len(tokens) - size + 1):
                key = tuple(stems[start : start + size])
                if not all(key):
                    continue
                if any(
                    stem in self.excluded_tokens or raw in self.excluded_tokens
                    for stem, raw in zip(key, raw_norm[start : start + size])
                ):
                    continue
                surface = " ".join(tokens[start : start + size])
                spans[key][surface] += 1

        return spans

    def _label_and_prune(
        self,
        siblings: list[_ClusterNode],
        *,
        parent_norm: str | None,
        parent_morph: tuple[str, ...] | None,
        valid_indices: list[int],
        poi_spans: list[dict[tuple[str, ...], Counter[str]]],
        pois: Sequence[POI],
    ) -> list[_ClusterNode]:
        kept: list[_ClusterNode] = []
        valid_set = set(valid_indices)

        for index, cluster in enumerate(siblings):
            member_set = set(cluster.member_indices)
            sibling_indices = [
                poi_idx
                for sib_idx, sib in enumerate(siblings)
                if sib_idx != index
                for poi_idx in sib.member_indices
            ]
            outside_indices = (
                sibling_indices
                if sibling_indices
                else [poi_idx for poi_idx in valid_set if poi_idx not in member_set]
            )

            chosen = _choose_cluster_label(
                cluster.member_indices,
                outside_indices,
                poi_spans,
                parent_norm=parent_norm,
                parent_morph=parent_morph,
            )
            if chosen is None:
                if parent_norm is None:
                    fallback = _fallback_cluster_label(cluster.member_indices, pois)
                    if fallback is None:
                        continue
                    label, morph_key = fallback
                else:
                    # Collapse redundant child whose label adds no specificity over parent.
                    promoted = self._label_and_prune(
                        cluster.children,
                        parent_norm=parent_norm,
                        parent_morph=parent_morph,
                        valid_indices=valid_indices,
                        poi_spans=poi_spans,
                        pois=pois,
                    )
                    kept.extend(promoted)
                    continue
            else:
                label, morph_key = chosen

            poi_signature = "|".join(
                sorted(pois[idx].id for idx in cluster.member_indices)
            )
            digest = sha256(poi_signature.encode("utf-8")).hexdigest()[:16]
            cluster.node_id = f"cluster:{cluster.level}:{digest}"
            cluster.label = label
            cluster.morph_key = morph_key
            cluster.children = self._label_and_prune(
                cluster.children,
                parent_norm=normalize_label(label),
                parent_morph=morph_key,
                valid_indices=valid_indices,
                poi_spans=poi_spans,
                pois=pois,
            )
            kept.append(cluster)

        return kept

    def _collect_taxonomy_parts(
        self,
        nodes_to_visit: list[_ClusterNode],
        *,
        parent_id: str | None,
        pois: Sequence[POI],
        nodes: list[TaxonomyNode],
        edges: list[TaxonomyEdge],
        assignments: list[POICategoryAssignment],
    ) -> None:
        for cluster in nodes_to_visit:
            nodes.append(TaxonomyNode(id=cluster.node_id, label=cluster.label))
            if parent_id is not None:
                edges.append(
                    TaxonomyEdge(parent_id=parent_id, child_id=cluster.node_id)
                )

            covered_by_children = {
                poi_idx
                for child in cluster.children
                for poi_idx in child.member_indices
            }
            for poi_idx in cluster.member_indices:
                if poi_idx not in covered_by_children:
                    assignments.append(
                        POICategoryAssignment(
                            poi_id=pois[poi_idx].id,
                            category_id=cluster.node_id,
                        )
                    )

            self._collect_taxonomy_parts(
                cluster.children,
                parent_id=cluster.node_id,
                pois=pois,
                nodes=nodes,
                edges=edges,
                assignments=assignments,
            )


def _cluster_subset(
    dist_matrix: np.ndarray,
    member_indices: Sequence[int],
    threshold: float,
    min_cluster_size: int,
    pois: Sequence[POI],
) -> list[list[int]]:
    """Average-linkage (UPGMA) agglomerative clustering in pure NumPy."""

    m = len(member_indices)
    if m == 0:
        return []
    if m == 1:
        return [list(member_indices)] if min_cluster_size <= 1 else []

    sub = dist_matrix[np.ix_(member_indices, member_indices)].astype(
        np.float64,
        copy=True,
    )
    np.fill_diagonal(sub, np.inf)

    clusters: list[list[int]] = [[idx] for idx in member_indices]
    sizes = np.ones(m, dtype=np.float64)
    active = np.ones(m, dtype=bool)

    while int(active.sum()) > 1:
        flat_idx = int(np.argmin(sub))
        i, j = divmod(flat_idx, m)
        min_dist = float(sub[i, j])
        if not math.isfinite(min_dist) or min_dist > threshold:
            break
        if i > j:
            i, j = j, i

        s_i = sizes[i]
        s_j = sizes[j]
        new_size = s_i + s_j
        updated = (s_i * sub[i, :] + s_j * sub[j, :]) / new_size
        sub[i, :] = updated
        sub[:, i] = updated
        sub[i, i] = np.inf
        sub[j, :] = np.inf
        sub[:, j] = np.inf

        active[j] = False
        sizes[i] = new_size
        clusters[i].extend(clusters[j])
        clusters[j] = []

    kept = [
        sorted(cluster)
        for is_active, cluster in zip(active, clusters)
        if is_active and len(cluster) >= min_cluster_size
    ]
    return sorted(
        kept,
        key=lambda cluster: (-len(cluster), tuple(pois[idx].id for idx in cluster)),
    )


def _choose_cluster_label(
    member_indices: Sequence[int],
    outside_indices: Sequence[int],
    poi_spans: list[dict[tuple[str, ...], Counter[str]]],
    *,
    parent_norm: str | None,
    parent_morph: tuple[str, ...] | None,
) -> tuple[str, tuple[str, ...]] | None:
    cluster_df: Counter[tuple[str, ...]] = Counter()
    surface_counts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)

    for idx in member_indices:
        for key, variants in poi_spans[idx].items():
            cluster_df[key] += 1
            surface_counts[key].update(variants)

    if not cluster_df:
        return None

    outside_df: Counter[tuple[str, ...]] = Counter()
    for idx in outside_indices:
        for key in poi_spans[idx]:
            outside_df[key] += 1

    cluster_size = len(member_indices)
    min_required_df = min(2, cluster_size)
    candidates: list[tuple[tuple[float, int, int, str, str], str, tuple[str, ...]]] = []

    for min_df in (min_required_df, 1):
        for key, df_val in cluster_df.items():
            if df_val < min_df:
                continue
            surface = select_representative_label(surface_counts[key])
            surface_norm = normalize_label(surface)
            if not surface_norm:
                continue
            if parent_norm is not None and (
                surface_norm == parent_norm or key == parent_morph
            ):
                continue

            idf = math.log((1.0 + len(outside_indices)) / (1.0 + outside_df[key])) + 1.0
            score = (df_val / cluster_size) * idf
            rank = (-round(score, 9), -df_val, -len(key), surface.casefold(), surface)
            candidates.append((rank, surface, key))

        if candidates:
            break

    if not candidates:
        return None

    _, best_label, best_key = min(candidates, key=lambda item: item[0])
    return best_label, best_key


def _fallback_cluster_label(
    member_indices: Sequence[int],
    pois: Sequence[POI],
) -> tuple[str, tuple[str, ...]] | None:
    names = Counter(
        " ".join((pois[idx].name or "").split())
        for idx in member_indices
        if (pois[idx].name or "").strip()
    )
    if not names:
        return None
    label = min(names, key=lambda s: (-names[s], len(s), s.casefold(), s))
    morph = tuple(normalize_token(t) for t in TOKEN_PATTERN.findall(label) if normalize_token(t))
    return label, morph
