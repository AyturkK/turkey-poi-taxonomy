"""Controlled semantic (embedding) fallback matcher for long-tail unresolved POIs.

Design principles (Neuro-Symbolic Cascade + Dual-Gate Abstention):
1. Runs *only* on POIs left unresolved by the deterministic morphological,
   ontology, and multi-source evidence engine.
2. Uses hierarchical concept prototypes (and optional high-confidence
   zero-leakage anchor centroids from pass-1 deterministic matches).
3. Enforces two abstention gates to prevent embedding hallucination:
   - ``min_similarity``: minimum cosine similarity to the best prototype.
   - ``min_margin``: minimum similarity gap over the best prototype belonging
     to a *different* root branch.
4. Marks every decision transparently with ``field="semantic_fallback"``.
"""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from poi_classifier.domain.turkiye_ontology import (
    TURKIYE_ONTOLOGY_SPECS,
    OntologyConceptSpec,
)
from poi_classifier.models import POI
from poi_classifier.paths import MODELS_DIR

DEFAULT_E5_MODEL_SUBPATH = Path("intfloat") / "multilingual-e5-small"
_ALPHA_RE = re.compile(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]")
_WORD_RE = re.compile(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]+")


def _is_eligible_for_semantic_query(text: str) -> bool:
    """Reject symbol-heavy noise and short single-word proper names before embedding."""

    stripped = text.strip()
    if not stripped:
        return False
    non_space = re.sub(r"\s+", "", stripped)
    alpha_chars = _ALPHA_RE.findall(stripped)
    if len(alpha_chars) < 3:
        return False
    if non_space and (len(alpha_chars) / len(non_space)) < 0.55:
        return False
    words = _WORD_RE.findall(stripped)
    if not words:
        return False
    if len(words) == 1 and len(words[0]) < 7:
        return False
    return True


@dataclass(frozen=True)
class SemanticMatch:
    """One accepted long-tail semantic fallback match."""

    poi_id: str
    concept_id: str
    similarity: float
    margin: float
    confidence: float
    source: str
    reason: str


class LocalE5Encoder:
    """Lazy wrapper around a local SentenceTransformer multilingual-e5 model."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        batch_size: int = 64,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else (
            MODELS_DIR / DEFAULT_E5_MODEL_SUBPATH
        )
        self.batch_size = batch_size
        self.model_label = self.model_path.name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Local embedding model not found at '{self.model_path}'."
                )
            self._model = SentenceTransformer(str(self.model_path))
        return self._model

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        model = self._load()
        prefixed = [f"passage: {t}" for t in texts]
        return np.asarray(
            model.encode(
                prefixed,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        model = self._load()
        prefixed = [f"query: {t}" for t in texts]
        return np.asarray(
            model.encode(
                prefixed,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def _compute_spec_metadata(
    specs: Sequence[OntologyConceptSpec],
) -> tuple[dict[str, tuple[str, ...]], dict[str, int], dict[str, str]]:
    by_id = {s.id: s for s in specs}
    paths: dict[str, tuple[str, ...]] = {}
    depths: dict[str, int] = {}
    roots: dict[str, str] = {}

    for spec in specs:
        chain_labels: list[str] = []
        cur: OntologyConceptSpec | None = spec
        root_id = spec.id
        while cur is not None:
            chain_labels.append(cur.label)
            root_id = cur.id
            cur = by_id.get(cur.parent_id) if cur.parent_id is not None else None
        chain_labels.reverse()
        paths[spec.id] = tuple(chain_labels)
        depths[spec.id] = len(chain_labels)
        roots[spec.id] = root_id

    return paths, depths, roots


def build_concept_prototype_text(
    spec: OntologyConceptSpec,
    path_labels: Sequence[str],
) -> str:
    """Build a descriptive Turkish prototype string for an ontology concept."""

    header = " > ".join(path_labels)
    terms = list(dict.fromkeys((*spec.keywords[:10], *spec.attribute_keywords[:6])))
    if terms:
        return f"{header}: {', '.join(terms)}"
    return header


def _build_poi_query_text(poi: POI) -> str:
    parts: list[str] = []
    if poi.name and poi.name.strip():
        parts.append(poi.name.strip())
    for obs in poi.attribute_observations:
        key = obs.key.strip().lower()
        if key in {"brand", "description", "summary", "menu", "tags", "wikipedia"}:
            val = obs.normalized_value if obs.normalized_value is not None else obs.raw_value
            if isinstance(val, str) and val.strip():
                text = val.strip()
                if key == "wikipedia":
                    text = re.sub(r"^[a-z]{2,3}:", "", text, flags=re.IGNORECASE)
                    text = text.split(",", 1)[0].strip()
                if text and text.casefold() != (poi.name or "").strip().casefold():
                    parts.append(text[:120])
    return " | ".join(parts)


class SemanticFallbackMatcher:
    """Dual-gate prototype matcher for unresolved long-tail POIs."""

    # Exclude address/residential concepts from semantic fallback to avoid
    # snapping arbitrary proper names into streets or residential estates.
    EXCLUDED_CONCEPTS: frozenset[str] = frozenset(
        {"transport.roads", "lodging.residential", "public.settlements.villages"}
    )

    def __init__(
        self,
        *,
        specs: Sequence[OntologyConceptSpec] = TURKIYE_ONTOLOGY_SPECS,
        encode_passages: Callable[[Sequence[str]], np.ndarray] | None = None,
        encode_queries: Callable[[Sequence[str]], np.ndarray] | None = None,
        model_label: str = "multilingual-e5-small",
        min_similarity: float = 0.855,
        min_margin: float = 0.025,
        min_target_depth: int = 2,
        max_target_depth: int = 3,
        anchor_blend_weight: float = 0.35,
        min_anchor_examples: int = 3,
    ) -> None:
        if not 0.0 < min_similarity <= 1.0:
            raise ValueError("min_similarity must be in (0, 1].")
        if min_margin < 0.0:
            raise ValueError("min_margin must be non-negative.")
        if not 0.0 <= anchor_blend_weight <= 1.0:
            raise ValueError("anchor_blend_weight must be in [0, 1].")

        if encode_passages is None or encode_queries is None:
            default_encoder = LocalE5Encoder()
            self._encode_passages = encode_passages or default_encoder.encode_passages
            self._encode_queries = encode_queries or default_encoder.encode_queries
            self.model_label = default_encoder.model_label
        else:
            self._encode_passages = encode_passages
            self._encode_queries = encode_queries
            self.model_label = model_label

        self.min_similarity = min_similarity
        self.min_margin = min_margin
        self.anchor_blend_weight = anchor_blend_weight
        self.min_anchor_examples = min_anchor_examples

        paths, depths, roots = _compute_spec_metadata(specs)
        self.paths_by_id = paths
        self.depths_by_id = depths
        self.roots_by_id = roots

        self.target_specs: tuple[OntologyConceptSpec, ...] = tuple(
            spec
            for spec in specs
            if min_target_depth <= depths[spec.id] <= max_target_depth
            and spec.id not in self.EXCLUDED_CONCEPTS
            and (spec.keywords or spec.attribute_keywords)
        )
        self.target_ids: tuple[str, ...] = tuple(s.id for s in self.target_specs)
        self.target_roots: tuple[str, ...] = tuple(roots[s.id] for s in self.target_specs)
        self._base_prototypes: np.ndarray | None = None
        self._active_prototypes: np.ndarray | None = None

    def _ensure_base_prototypes(self) -> np.ndarray:
        if self._base_prototypes is None:
            texts = [
                build_concept_prototype_text(spec, self.paths_by_id[spec.id])
                for spec in self.target_specs
            ]
            self._base_prototypes = _normalize_rows(self._encode_passages(texts))
            self._active_prototypes = self._base_prototypes.copy()
        return self._base_prototypes

    def fit_anchor_centroids(
        self,
        anchor_texts_by_concept: Mapping[str, Sequence[str]],
    ) -> int:
        """Refine concept prototypes using high-confidence deterministic anchors.

        Returns the number of target concepts enriched with corpus centroids.
        """

        base = self._ensure_base_prototypes()
        refined = base.copy()
        if self.anchor_blend_weight <= 0.0 or not anchor_texts_by_concept:
            self._active_prototypes = refined
            return 0

        # Roll up deeper anchor examples to their target ancestor if needed
        grouped: dict[str, list[str]] = defaultdict(list)
        target_set = set(self.target_ids)
        for cid, texts in anchor_texts_by_concept.items():
            if cid in target_set:
                grouped[cid].extend(texts)

        eligible_ids = [
            cid
            for cid in self.target_ids
            if len(grouped.get(cid, ())) >= self.min_anchor_examples
        ]
        if not eligible_ids:
            self._active_prototypes = refined
            return 0

        flat_texts: list[str] = []
        slices: dict[str, tuple[int, int]] = {}
        for cid in eligible_ids:
            sample = list(dict.fromkeys(grouped[cid]))[:40]
            start = len(flat_texts)
            flat_texts.extend(sample)
            slices[cid] = (start, len(flat_texts))

        encoded = _normalize_rows(self._encode_queries(flat_texts))
        id_to_idx = {cid: idx for idx, cid in enumerate(self.target_ids)}
        beta = self.anchor_blend_weight
        for cid, (start, end) in slices.items():
            centroid = encoded[start:end].mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm <= 1e-12:
                continue
            centroid /= norm
            idx = id_to_idx[cid]
            blended = (1.0 - beta) * base[idx] + beta * centroid
            b_norm = float(np.linalg.norm(blended))
            if b_norm > 1e-12:
                refined[idx] = blended / b_norm

        self._active_prototypes = refined
        return len(slices)

    def match_batch(self, pois: Sequence[POI]) -> dict[str, SemanticMatch]:
        """Match unresolved POIs against concept prototypes with dual-gate abstention."""

        if not pois or not self.target_ids:
            return {}

        self._ensure_base_prototypes()
        assert self._active_prototypes is not None

        valid_pois: list[POI] = []
        query_texts: list[str] = []
        for poi in pois:
            q = _build_poi_query_text(poi)
            if _is_eligible_for_semantic_query(q):
                valid_pois.append(poi)
                query_texts.append(q)

        if not valid_pois:
            return {}

        query_vecs = _normalize_rows(self._encode_queries(query_texts))
        sim_matrix = query_vecs @ self._active_prototypes.T

        matches: dict[str, SemanticMatch] = {}
        for row_idx, poi in enumerate(valid_pois):
            sims = sim_matrix[row_idx]
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])
            if best_sim < self.min_similarity:
                continue

            best_root = self.target_roots[best_idx]
            other_root_sims = [
                float(sims[j])
                for j in range(len(self.target_ids))
                if self.target_roots[j] != best_root
            ]
            second_other_sim = max(other_root_sims) if other_root_sims else 0.0
            margin = best_sim - second_other_sim
            if margin < self.min_margin:
                continue

            # Map similarity + margin safely into [0.56, 0.78] (strictly below
            # direct deterministic name keyword weights of 0.88-0.92).
            sim_span = max(1e-6, 1.0 - self.min_similarity)
            sim_norm = min(1.0, max(0.0, (best_sim - self.min_similarity) / sim_span))
            margin_boost = min(0.08, margin * 1.2)
            confidence = round(min(0.78, 0.58 + 0.14 * sim_norm + margin_boost), 4)

            concept_id = self.target_ids[best_idx]
            matches[poi.id] = SemanticMatch(
                poi_id=poi.id,
                concept_id=concept_id,
                similarity=round(best_sim, 4),
                margin=round(margin, 4),
                confidence=confidence,
                source=f"semantic:{self.model_label}",
                reason=(
                    f"Semantic prototype match (sim={best_sim:.3f}, "
                    f"margin={margin:.3f}, model={self.model_label})"
                ),
            )

        return matches
