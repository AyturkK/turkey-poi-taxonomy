"""Interpretable Turkish cue graph, corpus pattern miner, and Empirical Bayes calibrator."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import re

from poi_classifier.candidate_extraction.morphological_phrases import (
    normalize_token,
)
from poi_classifier.concept_extraction.phrase import TOKEN_PATTERN
from poi_classifier.domain.concept_discovery import TurkishConceptDiscoveryEngine
from poi_classifier.domain.turkish_nlp import (
    NOISE_TOKENS,
    detect_venue_idioms,
    extract_agentive_stem,
)
from poi_classifier.domain.turkiye_ontology import (
    TURKIYE_ONTOLOGY_SPECS,
    OntologyConceptSpec,
)
from poi_classifier.models import POI
from poi_classifier.text import normalize_label

_SKIP_HEAD_SUFFIXES = frozenset({"yeri", "yer", "şube", "şubesi", "sube", "subesi", "merkez", "merkezi"})
_POSSESSIVE_MARKER_RE = re.compile(
    r"[\wçğıöşü]+(?:'|\u2019)?(?:ın|in|un|ün|nın|nin|nun|nün)\s+yeri\b",
    re.IGNORECASE | re.UNICODE,
)


@dataclass(frozen=True)
class InterpretableCue:
    """Human-readable Turkish linguistic/structural cue with soft concept priors."""

    cue_id: str
    label: str
    pattern_type: str
    description: str
    prior_distribution: Mapping[str, float]
    prior_strength: float = 8.0


@dataclass(frozen=True)
class DiscoveredPatternCandidate:
    """A candidate interpretable pattern mined automatically from a POI corpus."""

    cue_id: str
    surface_pattern: str
    pattern_type: str
    support: int
    example_pois: tuple[str, ...]
    suggested_concepts: Mapping[str, float]


@dataclass(frozen=True)
class CalibratedCueRule:
    """Empirical Bayes calibrated conditional distribution P(concept | cue)."""

    cue_id: str
    label: str
    pattern_type: str
    support: int
    prior_distribution: Mapping[str, float]
    empirical_counts: Mapping[str, int]
    posterior_distribution: Mapping[str, float]


DEFAULT_TURKISH_CUES: tuple[InterpretableCue, ...] = (
    InterpretableCue(
        cue_id="cue:idiom:possessive_yeri",
        label="İyelikli Mekan Kalıbı ('<Kişi/Unvan>'ın Yeri')",
        pattern_type="possessive_idiom",
        description=(
            "Turkish possessive '<Name>+GEN Yeri' naming frame supporting "
            "eatery, cafe/kahvehane, and picnic hypotheses"
        ),
        prior_distribution={
            "food.restaurants": 0.58,
            "food.cafe.kiraathane": 0.42,
            "food.cafe.tea_gardens": 0.38,
            "sports_outdoors.parks.picnic": 0.25,
        },
        prior_strength=8.0,
    ),
    InterpretableCue(
        cue_id="cue:idiom:bare_yeri",
        label="Yalın '... Yeri' Mekan Kalıbı",
        pattern_type="head_frame",
        description="Turkish '<Modifier> Yeri' naming frame",
        prior_distribution={
            "food.restaurants": 0.54,
            "food.cafe.kiraathane": 0.36,
        },
        prior_strength=8.0,
    ),
    InterpretableCue(
        cue_id="cue:idiom:sofrasi_mutfagi",
        label="'<Ad> Sofrası / Mutfağı' Yemek Kalıbı",
        pattern_type="head_frame",
        description="Turkish culinary frame '<X> Sofrası / Mutfağı'",
        prior_distribution={
            "food.restaurants": 0.68,
            "food.restaurants.lokanta": 0.52,
        },
        prior_strength=8.0,
    ),
    InterpretableCue(
        cue_id="cue:idiom:konagi",
        label="'<Ad> Konağı' Ağırlama / Restoran Kalıbı",
        pattern_type="head_frame",
        description=(
            "Turkish '<X> Konağı' frame supporting restaurant, guesthouse, "
            "and heritage mansion"
        ),
        prior_distribution={
            "food.restaurants": 0.62,
            "lodging.pensions": 0.42,
            "culture.heritage": 0.35,
        },
        prior_strength=8.0,
    ),
    InterpretableCue(
        cue_id="cue:idiom:ocakbasi",
        label="'Ocakbaşı' Izgara/Kebap Kalıbı",
        pattern_type="lexical_compound",
        description="Turkish 'Ocakbaşı' grill-house naming idiom",
        prior_distribution={
            "food.restaurants.kebab.ocakbasi": 0.88,
        },
        prior_strength=8.0,
    ),
)

_CUES_BY_ID: dict[str, InterpretableCue] = {
    cue.cue_id: cue for cue in DEFAULT_TURKISH_CUES
}


def _build_ancestor_closure(
    specs: Sequence[OntologyConceptSpec],
) -> tuple[dict[str, tuple[str, ...]], dict[str, int]]:
    specs_by_id = {spec.id: spec for spec in specs}
    ancestors: dict[str, tuple[str, ...]] = {}
    depths: dict[str, int] = {}

    for spec in specs:
        chain: list[str] = [spec.id]
        cursor = spec.parent_id
        seen: set[str] = {spec.id}
        while cursor is not None and cursor in specs_by_id and cursor not in seen:
            seen.add(cursor)
            chain.append(cursor)
            cursor = specs_by_id[cursor].parent_id
        ancestors[spec.id] = tuple(chain)
        depths[spec.id] = len(chain)

    return ancestors, depths


def _suggest_concepts_for_stem(
    stem: str,
    specs: Sequence[OntologyConceptSpec],
) -> dict[str, float]:
    suggestions: dict[str, float] = {}
    for spec in specs:
        if spec.parent_id is None:
            continue
        matched = False
        for kw in spec.keywords:
            kw_tokens = [normalize_token(t) for t in TOKEN_PATTERN.findall(kw)]
            if kw_tokens and kw_tokens[-1] == stem:
                matched = True
                break
        if not matched and stem in {normalize_label(s) for s in spec.agentive_stems}:
            matched = True
        if matched:
            suggestions[spec.id] = spec.min_descent_confidence
    return dict(sorted(suggestions.items(), key=lambda item: (-item[1], item[0])))


class CuePatternMiner:
    """Mine interpretable linguistic and morphological POI patterns from corpus names."""

    def __init__(
        self,
        *,
        specs: Sequence[OntologyConceptSpec] = TURKIYE_ONTOLOGY_SPECS,
        cues: Sequence[InterpretableCue] = DEFAULT_TURKISH_CUES,
    ) -> None:
        self.specs = tuple(specs)
        self.cues_by_id = {cue.cue_id: cue for cue in cues}

    def mine_from_pois(
        self,
        pois: Sequence[POI],
        *,
        min_support: int = 2,
    ) -> list[DiscoveredPatternCandidate]:
        """Extract recurring possessive idioms, head frames, and '-ci/-cı' suffixes."""

        if min_support < 1:
            raise ValueError("min_support must be at least 1.")

        candidates: list[DiscoveredPatternCandidate] = []
        idiom_pois: dict[str, set[str]] = defaultdict(set)
        idiom_examples: dict[str, list[str]] = defaultdict(list)

        head_pois: dict[str, set[str]] = defaultdict(set)
        head_modifiers: dict[str, set[str]] = defaultdict(set)
        head_surfaces: dict[str, Counter[str]] = defaultdict(Counter)
        head_examples: dict[str, list[str]] = defaultdict(list)

        agentive_pois: dict[str, set[str]] = defaultdict(set)
        agentive_surfaces: dict[str, Counter[str]] = defaultdict(Counter)
        agentive_examples: dict[str, list[str]] = defaultdict(list)

        for poi in pois:
            if not poi.name or not poi.name.strip():
                continue
            raw_name = poi.name.strip()
            norm = normalize_label(raw_name)

            # 1. Linguistic venue idioms (e.g., "<X>'ın Yeri", "<X> Konağı")
            seen_cue_ids: set[str] = set()
            if _POSSESSIVE_MARKER_RE.search(norm):
                seen_cue_ids.add("cue:idiom:possessive_yeri")
            for sig in detect_venue_idioms(raw_name):
                seen_cue_ids.add(sig.cue_id)
            for cue_id in seen_cue_ids:
                if poi.id not in idiom_pois[cue_id]:
                    idiom_pois[cue_id].add(poi.id)
                    if len(idiom_examples[cue_id]) < 4:
                        idiom_examples[cue_id].append(raw_name)

            # 2. Meaningful tokens for head frames and agentive suffixes
            raw_tokens = TOKEN_PATTERN.findall(raw_name)
            meaningful_pairs: list[tuple[str, str]] = []
            for raw_tok in raw_tokens:
                norm_tok = normalize_label(raw_tok)
                if len(norm_tok) < 3 or norm_tok.isdigit() or norm_tok in NOISE_TOKENS:
                    continue
                meaningful_pairs.append((raw_tok, norm_tok))

            if len(meaningful_pairs) >= 2:
                head_raw, head_norm = meaningful_pairs[-1]
                mod_phrase = " ".join(pair[1] for pair in meaningful_pairs[:-1])
                head_stem = normalize_token(head_norm)
                if head_norm not in _SKIP_HEAD_SUFFIXES and len(head_stem) >= 3:
                    if poi.id not in head_pois[head_stem]:
                        head_pois[head_stem].add(poi.id)
                        if len(head_examples[head_stem]) < 4:
                            head_examples[head_stem].append(raw_name)
                    head_modifiers[head_stem].add(mod_phrase)
                    head_surfaces[head_stem][head_raw] += 1

            for raw_tok, norm_tok in meaningful_pairs:
                agentive = extract_agentive_stem(norm_tok)
                if agentive is None:
                    continue
                if poi.id not in agentive_pois[agentive]:
                    agentive_pois[agentive].add(poi.id)
                    if len(agentive_examples[agentive]) < 4:
                        agentive_examples[agentive].append(raw_name)
                agentive_surfaces[agentive][raw_tok] += 1

        for cue_id, poi_ids in idiom_pois.items():
            if len(poi_ids) < min_support:
                continue
            cue = self.cues_by_id.get(cue_id)
            candidates.append(
                DiscoveredPatternCandidate(
                    cue_id=cue_id,
                    surface_pattern=cue.label if cue else cue_id,
                    pattern_type=cue.pattern_type if cue else "possessive_idiom",
                    support=len(poi_ids),
                    example_pois=tuple(sorted(idiom_examples[cue_id])),
                    suggested_concepts=dict(cue.prior_distribution) if cue else {},
                )
            )

        for head_stem, poi_ids in head_pois.items():
            if len(poi_ids) < min_support or len(head_modifiers[head_stem]) < 2:
                continue
            surface = min(
                head_surfaces[head_stem],
                key=lambda s: (-head_surfaces[head_stem][s], s.casefold(), s),
            )
            digest = sha256(head_stem.encode("utf-8")).hexdigest()[:8]
            candidates.append(
                DiscoveredPatternCandidate(
                    cue_id=f"cue:head:{head_stem}:{digest}",
                    surface_pattern=f"<X> {surface}",
                    pattern_type="head_frame",
                    support=len(poi_ids),
                    example_pois=tuple(sorted(head_examples[head_stem])),
                    suggested_concepts=_suggest_concepts_for_stem(head_stem, self.specs),
                )
            )

        for agentive_stem, poi_ids in agentive_pois.items():
            if len(poi_ids) < min_support:
                continue
            surface = min(
                agentive_surfaces[agentive_stem],
                key=lambda s: (-agentive_surfaces[agentive_stem][s], s.casefold(), s),
            )
            digest = sha256(agentive_stem.encode("utf-8")).hexdigest()[:8]
            candidates.append(
                DiscoveredPatternCandidate(
                    cue_id=f"cue:agentive:{agentive_stem}:{digest}",
                    surface_pattern=f"'{surface}' (-ci/-cı -> '{agentive_stem}')",
                    pattern_type="agentive_suffix",
                    support=len(poi_ids),
                    example_pois=tuple(sorted(agentive_examples[agentive_stem])),
                    suggested_concepts=_suggest_concepts_for_stem(agentive_stem, self.specs),
                )
            )

        discovery_engine = TurkishConceptDiscoveryEngine(specs=self.specs)
        for prop in discovery_engine.discover_concepts(
            pois, min_support=min_support, include_known_concepts=True
        ):
            if prop.construction_type not in {"possessive_compound", "bare_compound"}:
                continue
            digest = sha256(prop.term_key.encode("utf-8")).hexdigest()[:8]
            suggested = (
                {prop.suggested_concept_id: prop.confidence}
                if prop.suggested_concept_id is not None
                else {}
            )
            candidates.append(
                DiscoveredPatternCandidate(
                    cue_id=f"cue:tamlama:{digest}",
                    surface_pattern=f"{prop.canonical_label} [{prop.morphosyntactic_chain}]",
                    pattern_type="compound_tamlama",
                    support=prop.support,
                    example_pois=prop.sample_pois[:4],
                    suggested_concepts=suggested,
                )
            )

        candidates.sort(key=lambda c: (-c.support, c.pattern_type, c.cue_id))
        return candidates


class EmpiricalBayesCueCalibrator:
    """Update heuristic expert cue priors with corpus co-occurrence evidence."""

    def __init__(
        self,
        cues: Sequence[InterpretableCue] = DEFAULT_TURKISH_CUES,
        *,
        specs: Sequence[OntologyConceptSpec] = TURKIYE_ONTOLOGY_SPECS,
        default_prior_strength: float = 8.0,
    ) -> None:
        if default_prior_strength <= 0.0:
            raise ValueError("default_prior_strength must be positive.")
        self.cues = tuple(cues)
        self.cues_by_id = {cue.cue_id: cue for cue in self.cues}
        self.default_prior_strength = default_prior_strength
        self.ancestors_by_id, self.depths_by_id = _build_ancestor_closure(specs)

    def calibrate(
        self,
        pois: Sequence[POI],
        anchor_assignments: Mapping[str, Sequence[str]],
    ) -> list[CalibratedCueRule]:
        """Compute P_hat(c | cue) = (n(c, cue) + alpha_0 * P_0(c)) / (n(cue) + alpha_0)."""

        cue_support: Counter[str] = Counter()
        cue_concept_counts: dict[str, Counter[str]] = defaultdict(Counter)

        for poi in pois:
            if not poi.name or poi.id not in anchor_assignments:
                continue
            assigned = [cid for cid in anchor_assignments[poi.id] if cid]
            if not assigned:
                continue

            matched_cues = {
                sig.cue_id
                for sig in detect_venue_idioms(
                    poi.name, include_secondary_hypotheses=False
                )
            }
            if not matched_cues:
                continue

            expanded_concepts: set[str] = set()
            for cid in assigned:
                expanded_concepts.add(cid)
                for anc_id in self.ancestors_by_id.get(cid, ()):
                    expanded_concepts.add(anc_id)

            for cue_id in matched_cues:
                cue_support[cue_id] += 1
                cue_obj = self.cues_by_id.get(cue_id)
                for cid in expanded_concepts:
                    # Exclude root-only rollups unless explicitly listed in the cue's prior.
                    in_prior = cue_obj is not None and cid in cue_obj.prior_distribution
                    if in_prior or cid in assigned or self.depths_by_id.get(cid, 1) >= 2:
                        cue_concept_counts[cue_id][cid] += 1

        calibrated: list[CalibratedCueRule] = []
        for cue in self.cues:
            alpha = cue.prior_strength if cue.prior_strength > 0 else self.default_prior_strength
            n_total = cue_support.get(cue.cue_id, 0)
            counts = cue_concept_counts.get(cue.cue_id, Counter())

            relevant_concepts = set(cue.prior_distribution.keys()) | set(counts.keys())
            posterior: dict[str, float] = {}
            for cid in relevant_concepts:
                p0 = cue.prior_distribution.get(cid, 0.0)
                c_count = counts.get(cid, 0)
                posterior[cid] = round((c_count + alpha * p0) / (n_total + alpha), 4)

            sorted_posterior = dict(
                sorted(posterior.items(), key=lambda item: (-item[1], item[0]))
            )
            sorted_counts = dict(
                sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            )
            calibrated.append(
                CalibratedCueRule(
                    cue_id=cue.cue_id,
                    label=cue.label,
                    pattern_type=cue.pattern_type,
                    support=n_total,
                    prior_distribution=dict(cue.prior_distribution),
                    empirical_counts=sorted_counts,
                    posterior_distribution=sorted_posterior,
                )
            )

        return calibrated
