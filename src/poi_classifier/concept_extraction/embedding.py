# TODO: This code needs review. For example, we should change the directory where the embedding model is downloaded, and load it from there.
from collections import Counter, defaultdict
from collections.abc import Sequence
from hashlib import sha256

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_distances

from poi_classifier.paths import MODELS_DIR
from poi_classifier.concept_extraction.name_only import _normalize_name
from poi_classifier.models import POI, Concept


class EmbeddingExtractor:
    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        eps: float = 0.15,
        min_samples: int = 2,
    ) -> None:
        if eps <= 0:
            raise ValueError("eps must be positive.")
        if min_samples < 2:
            raise ValueError("min_samples must be at least 2.")

        self.model_name = model_name
        self.eps = eps
        self.min_samples = min_samples

    def extract(self, pois: Sequence[POI]) -> list[Concept]:
        groups: dict[str, list[POI]] = defaultdict(list)

        for poi in pois:
            if poi.name is None:
                continue

            key = _normalize_name(poi.name)
            if key:
                groups[key].append(poi)

        if not groups:
            return []

        keys = sorted(groups)
        names = [
            min(
                Counter(
                    " ".join(poi.name.split())
                    for poi in groups[key]
                    if poi.name is not None
                ).items(),
                key=lambda item: (-item[1], item[0].casefold(), item[0]),
            )[0]
            for key in keys
        ]

        for i in range(min(5, len(keys))):
            group_key = keys[i]
            group_name = names[i]

            print(f"group_key: {group_key}\ngroup_name: {group_name}")
            print(groups[group_key])
        
        model = SentenceTransformer(str(MODELS_DIR / self.model_name))
        embeddings = model.encode(
            [f"query: {name}" for name in names],
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        print(f"embeddings shape: {embeddings.shape}")
        print(f"embedding sample: {str(embeddings[0][:3])[:-1]}, ...]")
        
        # neighbors = NearestNeighbors(
        #     radius=self.eps,
        #     metric="cosine",
        #     n_jobs=-1,
        # ).fit(embeddings)

        # graph = neighbors.radius_neighbors_graph(
        #     embeddings,
        #     mode="distance",
        #     include_self=True,
        # )
        # print(f"graph matrix shape: {graph.shape}")
        
        # graph = graph.maximum(graph.T)
        # graph.setdiag(1e-12)

        # labels = DBSCAN(
        #     eps=self.eps,
        #     min_samples=self.min_samples,
        #     metric="precomputed",
        # ).fit_predict(graph)
        
        labels = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples,
            metric="cosine",
            n_jobs=-1,
        ).fit_predict(embeddings)

        distances = cosine_distances(embeddings)
        for i, name in enumerate(names):
            nearest = sorted(
                (
                    (float(distances[i, j]), names[j])
                    for j in range(len(names))
                    if i != j
                ),
                key=lambda item: item[0],
            )[:3]

            print(f"\n{name}")
            for distance, neighbor in nearest:
                print(f"  {distance:.4f} -> {neighbor}")

        print("\nDBSCAN labels:", labels)

        clusters: dict[int, list[int]] = defaultdict(list)

        for index, label in enumerate(labels):
            clusters[-(index+2) if label == -1 else int(label)].append(index)

        concepts = []

        for indices in clusters.values():
            centroid = embeddings[indices].mean(axis=0)
            centroid /= np.linalg.norm(centroid)

            representative_index = min(
                indices,
                key=lambda index: (
                    -float(embeddings[index] @ centroid),
                    names[index].casefold(),
                    names[index],
                ),
            )

            member_keys = [keys[index] for index in indices]
            member_keys.sort()

            concept_id = sha256("\0".join(member_keys).encode("utf-8")).hexdigest()[:16]

            poi_ids = tuple(poi.id for key in member_keys for poi in groups[key])

            concepts.append(
                Concept(
                    id=f"embedding:{concept_id}",
                    name=names[representative_index],
                    poi_ids=poi_ids,
                )
            )

        return sorted(concepts, key=lambda concept: concept.id)
