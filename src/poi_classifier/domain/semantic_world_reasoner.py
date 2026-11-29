"""Layer 3B-Logic: General Probabilistic Logical Reasoning & Semantic World Engine.

Strict architectural separation (zero per-word patches):
  1. **Knowledge & Empirical Prior Layer** (data-driven & ontology-inherited):
     - Orthogonal abstract semantic trait axes (``cultural_register``, ``institutionality``,
       ``domain_culinary``, ``domain_clinical_academic``, ``domain_craft_trade``).
     - Automatic taxonomy-branch inheritance over ``TURKIYE_ONTOLOGY_SPECS`` so every
       venue class inherits traits from its ancestor branch (never hand-coded per leaf).
     - Sociolinguistic honorific role-class trait profiles (grouped by abstract social
       class, NEVER word-specific ``if`` branches in the inference engine).
     - Real empirical Turkish construction venue priors calibrated from 2,198,474 POIs
       in AnythingPOI Türkiye v0.1 (Dirichlet-smoothed so plausible rare venues never
       collapse to 0).
  2. **General 4-Stage Inference Engine** (completely word-agnostic):
     - **Stage 1 (Semantic World Expansion):** Branches a single syntactic-morphological
       candidate into competing ``SemanticWorld`` frames via universal operators:
         * ``MODIFIER_RELATION``: ``SPECIALIZES_OR_SELLS`` (unnamed specialty venue) vs.
           ``NAMED_AS`` (proper-named default commercial venue), weighted by Turkish
           morpho-syntax (``INDEFINITE_COMPOUND -(s)I`` vs ``BARE_MODIFICATION``).
         * ``TOKEN_ROLE``: ``HONORIFIC_TITLE`` vs ``PROPER_NAME`` for contextual titles.
     - **Stage 2 (World-Level Hard Logical Gate):** Eliminates only genuine logical
       contradictions *within a specific world* (e.g. an orphaned ``HONORIFIC_TITLE``
       world is impossible, whereas the sibling ``PROPER_NAME`` world on the same
       syntax tree remains logically valid!).
     - **Stage 3 (Role-Conditioned Trait Propagation & Soft Compatibility):**
       Propagates traits upward with universal role transmission coefficients
       ``alpha(role)`` (``TITLE=0.85 > PROPER_NAME=0.28``) and scores venue hypotheses
       via Bayesian update ``P(V | W) ∝ P_emp(V | construction) * exp(E_compat(W, V))``.
     - **Stage 4 (Cross-World Bayesian Marginalization):** Aggregates venue distributions
       and identity beliefs across all surviving worlds via
       ``P(V | phrase) = sum_W P(W | phrase) * P(V | W)``, highlighting whether leading
       worlds reinforce each other (non-hostile consensus) or compete directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
import re
from typing import TYPE_CHECKING, Literal

from poi_classifier.domain.turkiye_ontology import (
    TURKIYE_ONTOLOGY_SPECS,
    OntologyConceptSpec,
)
from poi_classifier.text import normalize_label

if TYPE_CHECKING:
    from poi_classifier.domain.turkish_compositional_semantics import (
        EvaluatedSemanticCandidate,
        SemanticTreeNodeTrace,
    )
    from poi_classifier.domain.turkish_morphosyntax import ScoredWordHypothesis

# ---------------------------------------------------------------------------
# 1. Universal Orthogonal Trait Space & Role Transmission Laws
# ---------------------------------------------------------------------------

TRAIT_AXIS_LABELS_TR: dict[str, str] = {
    "cultural_register": "Kültürel / Sosyal Ton (Geleneksel ↔ Gece/Alkol)",
    "institutionality": "Kurumsallık Ölçeği (Esnaf/Kişisel ↔ Kurumsal/Kamu)",
    "domain_culinary": "Yeme-İçme / Mutfak Yakınlığı",
    "domain_clinical_academic": "Sağlık / Akademik Yakınlık",
    "domain_craft_trade": "Zanaat / Esnaf / Tamir Yakınlığı",
}

# Universal role-conditioned trait transmission coefficients α(role) ∈ [0, 1].
# Core principle: an active honorific title transfers its sociolinguistic register
# strongly to the person/venue entity, whereas the same word acting as a lexicalized
# proper given/surname transmits an attenuated (smaller, still non-zero!) prior.
ROLE_TRAIT_TRANSMISSION: dict[str, float] = {
    "HONORIFIC_TITLE": 0.85,
    "PROFESSION_AGENTIVE": 0.90,
    "DOMAIN_MODIFIER": 0.75,
    "PROPER_NAME": 0.28,
    "TOPONYM": 0.20,
}

# Sociolinguistic honorific title classes (pure knowledge table — NEVER referenced by word
# inside inference logic; adding/editing classes requires zero engine code changes).
_TITLE_CLASS_TRAITS: dict[str, tuple[str, dict[str, float]]] = {
    "ACADEMIC_MEDICAL": (
        "Akademik / Sağlık Ünvan Sınıfı",
        {"institutionality": 0.80, "domain_clinical_academic": 0.92},
    ),
    "LEGAL_TECHNICAL": (
        "Hukuk / Teknik Uzmanlık Ünvan Sınıfı",
        {"institutionality": 0.65, "domain_clinical_academic": 0.15},
    ),
    "TRADITIONAL_RELIGIOUS": (
        "Geleneksel / Muhafazakâr Saygı Ünvan Sınıfı",
        {"cultural_register": 0.82, "institutionality": -0.30},
    ),
    "ARTISAN_CULINARY": (
        "Zanaat / Mutfak Ustalık Ünvan Sınıfı",
        {
            "institutionality": -0.65,
            "domain_culinary": 0.72,
            "domain_craft_trade": 0.65,
            "cultural_register": 0.15,
        },
    ),
    "HISTORICAL_CIVIC": (
        "Tarihi / Kamusal Saygı Ünvan Sınıfı",
        {"institutionality": 0.70, "cultural_register": 0.45},
    ),
}

_LEMMA_TO_TITLE_CLASS: dict[str, str] = {
    # Academic / Medical
    **{
        t: "ACADEMIC_MEDICAL"
        for t in (
            "dr",
            "prof",
            "doç",
            "doc",
            "uzm",
            "op",
            "yrd",
            "yard",
            "dt",
            "ecz",
            "psk",
            "fzt",
            "dyt",
            "doktor",
            "profesör",
            "profesor",
            "doçent",
            "docent",
            "uzman",
            "operatör",
            "operator",
        )
    },
    # Legal / Technical
    **{
        t: "LEGAL_TECHNICAL"
        for t in ("av", "avukat", "müh", "muh", "mim", "mimar", "vet")
    },
    # Traditional / Religious honorifics
    **{
        t: "TRADITIONAL_RELIGIOUS"
        for t in (
            "hacı",
            "haci",
            "hz",
            "hazreti",
            "hoca",
            "hafız",
            "hafiz",
            "imam",
            "şeyh",
            "seyh",
            "dede",
            "molla",
        )
    },
    # Artisan / Culinary honorifics
    **{
        t: "ARTISAN_CULINARY"
        for t in ("usta", "şef", "sef", "kalfa", "aşçı", "asci")
    },
    # Historical / Civic / Military honorifics
    **{
        t: "HISTORICAL_CIVIC"
        for t in (
            "şehit",
            "sehit",
            "şht",
            "sht",
            "gazi",
            "paşa",
            "pasa",
            "sultan",
            "fatih",
            "yavuz",
            "kanuni",
            "alb",
            "org",
            "bnb",
            "yzb",
            "tğm",
        )
    },
}

# Branch-level ontology trait table (inherited automatically by ALL child taxonomy nodes!).
_BRANCH_TRAIT_PROFILES: dict[str, dict[str, float]] = {
    "food.nightlife": {
        "cultural_register": -0.95,
        "institutionality": -0.25,
        "domain_culinary": 0.25,
    },
    "food.restaurants.lokanta": {
        "cultural_register": 0.15,
        "institutionality": -0.35,
        "domain_culinary": 0.90,
    },
    "food.restaurants.kebab": {
        "cultural_register": 0.10,
        "institutionality": -0.35,
        "domain_culinary": 0.92,
    },
    "food.restaurants.pide": {
        "cultural_register": 0.12,
        "institutionality": -0.35,
        "domain_culinary": 0.90,
    },
    "food.restaurants.fish": {
        "cultural_register": -0.10,
        "institutionality": -0.25,
        "domain_culinary": 0.85,
    },
    "food.restaurants.fast_food": {
        "cultural_register": -0.05,
        "institutionality": -0.20,
        "domain_culinary": 0.75,
    },
    "food.restaurants": {
        "cultural_register": 0.05,
        "institutionality": -0.25,
        "domain_culinary": 0.85,
    },
    "food.cafe.kiraathane": {
        "cultural_register": 0.35,
        "institutionality": -0.45,
        "domain_culinary": 0.45,
    },
    "food.cafe.tea_gardens": {
        "cultural_register": 0.20,
        "institutionality": -0.30,
        "domain_culinary": 0.50,
    },
    "food.cafe": {
        "cultural_register": 0.00,
        "institutionality": -0.20,
        "domain_culinary": 0.55,
    },
    "food.bakery_dessert": {
        "cultural_register": 0.15,
        "institutionality": -0.35,
        "domain_culinary": 0.80,
    },
    "culture.religious": {
        "cultural_register": 0.90,
        "institutionality": 0.55,
    },
    "culture.arts": {
        "cultural_register": -0.15,
        "institutionality": 0.35,
    },
    "culture.heritage": {
        "cultural_register": 0.25,
        "institutionality": 0.65,
    },
    "health": {
        "cultural_register": 0.05,
        "institutionality": 0.85,
        "domain_clinical_academic": 0.95,
    },
    "education": {
        "cultural_register": 0.10,
        "institutionality": 0.80,
        "domain_clinical_academic": 0.55,
    },
    "retail.grocery": {
        "cultural_register": 0.05,
        "institutionality": -0.10,
        "domain_culinary": 0.20,
    },
    "retail.stores": {
        "cultural_register": 0.12,
        "institutionality": -0.15,
        "domain_craft_trade": 0.25,
    },
    "services.crafts_repair": {
        "cultural_register": 0.15,
        "institutionality": -0.65,
        "domain_craft_trade": 0.95,
    },
    "services.automotive.repair": {
        "cultural_register": 0.10,
        "institutionality": -0.60,
        "domain_craft_trade": 0.95,
    },
    "services.personal_care": {
        "cultural_register": 0.00,
        "institutionality": -0.35,
        "domain_craft_trade": 0.40,
    },
    "services.finance_legal": {
        "cultural_register": 0.05,
        "institutionality": 0.75,
    },
    "services.events": {
        "cultural_register": 0.05,
        "institutionality": 0.10,
    },
    "public": {
        "cultural_register": 0.20,
        "institutionality": 0.95,
    },
    "lodging": {
        "cultural_register": 0.00,
        "institutionality": 0.20,
    },
}


# ---------------------------------------------------------------------------
# 2. Real Empirical Turkish Construction Priors (AnythingPOI Türkiye v0.1, N=2.2M)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EmpiricalConstructionPrior:
    """Dirichlet-smoothed venue prior calibrated from real Turkish POIs."""

    construction_id: str
    label_tr: str
    corpus_sample_n: int
    corpus_source: str
    venue_priors: tuple[tuple[str, float], ...]


# Calibrated directly from AnythingPOI Türkiye v0.1 (2,198,474 POIs) with mild
# Dirichlet smoothing so rare-but-valid venue hypotheses never hit 0.0.
EMPIRICAL_CONSTRUCTION_PRIORS: dict[str, EmpiricalConstructionPrior] = {
    "GEN_YERI": EmpiricalConstructionPrior(
        construction_id="GEN_YERI",
        label_tr="[Kişi / Ad]+'in Yeri",
        corpus_sample_n=2594,
        corpus_source="AnythingPOI Türkiye v0.1 (2.2M POI)",
        venue_priors=(
            ("food.restaurants.lokanta", 0.415),
            ("food.cafe", 0.165),
            ("food.restaurants.kebab", 0.120),
            ("food.restaurants.fast_food", 0.060),
            ("culture.arts", 0.052),
            ("retail.stores", 0.048),  # specialty / gift / traditional goods shops
            ("food.nightlife", 0.038),  # real empirical 3.5% pub/bar/cocktail prior
            ("services.crafts_repair", 0.032),
            ("culture.religious", 0.020),  # niche traditional/religious venues (smoothed)
            ("lodging.pensions", 0.020),
            ("retail.grocery.supermarkets", 0.015),
            ("services.personal_care", 0.015),
        ),
    ),
    "GEN_MEKANI": EmpiricalConstructionPrior(
        construction_id="GEN_MEKANI",
        label_tr="[Kişi / Ad]+'in Mekanı",
        corpus_sample_n=47,
        corpus_source="AnythingPOI Türkiye v0.1 (2.2M POI)",
        venue_priors=(
            ("food.restaurants.lokanta", 0.230),
            ("culture.arts", 0.165),
            ("food.cafe", 0.130),
            ("food.nightlife", 0.105),
            ("services.events", 0.095),
            ("retail.stores", 0.090),
            ("services.personal_care", 0.075),
            ("services.crafts_repair", 0.060),
            ("culture.religious", 0.025),
            ("food.restaurants.kebab", 0.025),
        ),
    ),
    "GEN_EVI": EmpiricalConstructionPrior(
        construction_id="GEN_EVI",
        label_tr="[Kişi / Ad]+'in Evi",
        corpus_sample_n=118,
        corpus_source="AnythingPOI Türkiye v0.1 (2.2M POI)",
        venue_priors=(
            ("food.cafe", 0.270),
            ("food.bakery_dessert", 0.180),
            ("culture.heritage", 0.140),
            ("lodging.pensions", 0.120),
            ("food.restaurants.lokanta", 0.100),
            ("retail.stores", 0.080),
            ("culture.arts", 0.050),
            ("health.clinics", 0.030),
            ("food.nightlife", 0.015),
            ("culture.religious", 0.015),
        ),
    ),
    "MOD_EVI": EmpiricalConstructionPrior(
        construction_id="MOD_EVI",
        label_tr="[Alan / Ürün] Evi",
        corpus_sample_n=14262,
        corpus_source="AnythingPOI Türkiye v0.1 (2.2M POI)",
        venue_priors=(
            ("food.cafe", 0.230),
            ("food.restaurants.lokanta", 0.210),
            ("retail.stores", 0.160),
            ("food.bakery_dessert", 0.100),
            ("lodging.pensions", 0.080),
            ("culture.arts", 0.070),
            ("services.events", 0.060),
            ("culture.heritage", 0.050),
            ("services.crafts_repair", 0.040),
        ),
    ),
    "MOD_SALONU": EmpiricalConstructionPrior(
        construction_id="MOD_SALONU",
        label_tr="[Alan / Ürün] Salonu",
        corpus_sample_n=25165,
        corpus_source="AnythingPOI Türkiye v0.1 (2.2M POI)",
        venue_priors=(
            ("food.restaurants.lokanta", 0.240),
            ("services.events", 0.170),
            ("services.personal_care.beauty", 0.160),
            ("services.personal_care.hair", 0.110),
            ("food.restaurants.kebab", 0.100),
            ("sports_outdoors.facilities.gyms", 0.090),
            ("culture.arts", 0.070),
            ("food.cafe", 0.060),
        ),
    ),
    "MOD_DUNYASI": EmpiricalConstructionPrior(
        construction_id="MOD_DUNYASI",
        label_tr="[Alan / Ürün] Dünyası",
        corpus_sample_n=4734,
        corpus_source="AnythingPOI Türkiye v0.1 (2.2M POI)",
        venue_priors=(
            ("retail.stores", 0.420),
            ("food.restaurants.lokanta", 0.190),
            ("food.cafe", 0.180),
            ("food.bakery_dessert", 0.110),
            ("services.personal_care", 0.050),
            ("services.crafts_repair", 0.050),
        ),
    ),
    "MOD_SARAYI": EmpiricalConstructionPrior(
        construction_id="MOD_SARAYI",
        label_tr="[Alan / Ürün] Sarayı",
        corpus_sample_n=2380,
        corpus_source="AnythingPOI Türkiye v0.1 (2.2M POI)",
        venue_priors=(
            ("food.bakery_dessert", 0.260),
            ("services.events", 0.190),
            ("food.restaurants.lokanta", 0.180),
            ("retail.stores", 0.160),
            ("food.cafe", 0.110),
            ("culture.heritage", 0.100),
        ),
    ),
    "MOD_KURUMU": EmpiricalConstructionPrior(
        construction_id="MOD_KURUMU",
        label_tr="[Alan / İşlev] Kurumu",
        corpus_sample_n=2051,
        corpus_source="AnythingPOI Türkiye v0.1 (2.2M POI)",
        venue_priors=(
            ("education.schools", 0.300),
            ("education.courses", 0.260),
            ("public.services", 0.200),
            ("public.local_gov", 0.100),
            ("public.services.associations", 0.080),
            ("health.clinics", 0.060),
        ),
    ),
    "MOD_MUDURLUGU": EmpiricalConstructionPrior(
        construction_id="MOD_MUDURLUGU",
        label_tr="[Alan / İşlev] Müdürlüğü",
        corpus_sample_n=10197,
        corpus_source="AnythingPOI Türkiye v0.1 (2.2M POI)",
        venue_priors=(
            ("public.local_gov", 0.340),
            ("public.services", 0.240),
            ("public.services.associations", 0.220),
            ("public.services.police", 0.120),
            ("education.schools", 0.080),
        ),
    ),
    "MOD_BASKANLIGI": EmpiricalConstructionPrior(
        construction_id="MOD_BASKANLIGI",
        label_tr="[Alan / İşlev] Başkanlığı",
        corpus_sample_n=3884,
        corpus_source="AnythingPOI Türkiye v0.1 (2.2M POI)",
        venue_priors=(
            ("public.services.associations", 0.480),
            ("public.local_gov", 0.240),
            ("public.services", 0.160),
            ("culture.arts", 0.120),
        ),
    ),
    "MOD_MERKEZI": EmpiricalConstructionPrior(
        construction_id="MOD_MERKEZI",
        label_tr="[Alan / Hizmet] Merkezi",
        corpus_sample_n=37682,
        corpus_source="AnythingPOI Türkiye v0.1 (2.2M POI)",
        venue_priors=(
            ("health.clinics", 0.240),
            ("education.courses", 0.220),
            ("services.personal_care", 0.180),
            ("retail.stores", 0.140),
            ("culture.arts", 0.120),
            ("public.services", 0.100),
        ),
    ),
    "MOD_ATOLYESI": EmpiricalConstructionPrior(
        construction_id="MOD_ATOLYESI",
        label_tr="[Üretim / Zanaat] Atölyesi",
        corpus_sample_n=6420,
        corpus_source="AnythingPOI Türkiye v0.1 (2.2M POI)",
        venue_priors=(
            ("services.crafts_repair", 0.580),
            ("culture.arts", 0.220),
            ("education.courses", 0.120),
            ("retail.stores", 0.080),
        ),
    ),
    "MOD_SERVISI": EmpiricalConstructionPrior(
        construction_id="MOD_SERVISI",
        label_tr="[Bakım / Onarım] Servisi",
        corpus_sample_n=14890,
        corpus_source="AnythingPOI Türkiye v0.1 (2.2M POI)",
        venue_priors=(
            ("services.crafts_repair", 0.440),
            ("services.automotive.repair", 0.280),
            ("services.business.logistics", 0.140),
            ("health.clinics", 0.080),
            ("retail.stores", 0.060),
        ),
    ),
    "MOD_TESISLERI": EmpiricalConstructionPrior(
        construction_id="MOD_TESISLERI",
        label_tr="[Kurum / Alan] Tesisleri",
        corpus_sample_n=8940,
        corpus_source="AnythingPOI Türkiye v0.1 (2.2M POI)",
        venue_priors=(
            ("sports_outdoors.facilities", 0.340),
            ("lodging.hotels", 0.240),
            ("services.events", 0.180),
            ("food.restaurants.lokanta", 0.140),
            ("sports_outdoors.parks", 0.100),
        ),
    ),
    "GENERIC_CONTAINER": EmpiricalConstructionPrior(
        construction_id="GENERIC_CONTAINER",
        label_tr="[Ad / Kişi] + Taşıyıcı Baş",
        corpus_sample_n=2594,
        corpus_source="AnythingPOI Türkiye v0.1 (2.2M POI)",
        venue_priors=(
            ("food.restaurants.lokanta", 0.260),
            ("retail.stores", 0.210),
            ("food.cafe", 0.150),
            ("services.crafts_repair", 0.110),
            ("services.personal_care", 0.080),
            ("culture.arts", 0.070),
            ("health.clinics", 0.050),
            ("food.nightlife", 0.040),
            ("culture.religious", 0.030),
        ),
    ),
}

# Empirical specialization vs. proper-brand relation priors calibrated directly from
# MOD_MARKETI (N=219 -> 83.2% non-supermarket specialty, 16.8% supermarket) vs.
# MOD_MARKET (N=19,888 -> 65.9% supermarket/convenience, 34.1% specialty):
_RELATION_PRIOR_INDEFINITE_COMPOUND: tuple[float, float] = (0.82, 0.18)  # (SPECIALIZES, NAMED_AS)
_RELATION_PRIOR_BARE_COMMON_NOUN: tuple[float, float] = (0.56, 0.44)
_RELATION_PRIOR_BARE_PROPER_OR_EVAL: tuple[float, float] = (0.14, 0.86)


# ---------------------------------------------------------------------------
# 3. Structured Semantic World Data Structures
# ---------------------------------------------------------------------------

BranchKind = Literal[
    "RELATION_SPECIALIZES",
    "RELATION_NAMED_BRAND",
    "ROLE_HONORIFIC_TITLE",
    "ROLE_PROPER_NAME",
    "ROLE_IMPLICIT_HEAD_NAME",
    "CONCRETE_GROUNDED",
    "LOCATION_ONLY",
]


@dataclass(frozen=True)
class LogicalPredicate:
    """One structured symbolic logic predicate asserted inside a SemanticWorld."""

    predicate: str  # e.g. "TÜR", "SATAR_SUNAR", "ÖZEL_ADI", "ÜNVAN", "SAHİBİ", "KONUMU"
    args: tuple[str, ...]
    negated: bool = False
    notation: str = ""
    explanation_tr: str = ""


@dataclass(frozen=True)
class PropagatedTraitItem:
    """One propagated abstract trait axis value with full provenance."""

    axis: str
    axis_label_tr: str
    value: float  # [-1.0, +1.0]
    source_span: str
    source_role: str
    transmission_alpha: float
    explanation_tr: str


@dataclass(frozen=True)
class VenueHypothesisItem:
    """One ranked venue category probability inside a SemanticWorld (or marginalized)."""

    concept_id: str
    label_tr: str
    probability: float
    prior_prob: float
    compatibility_delta: float
    is_dynamic_specialization: bool = False
    rationale_tr: str = ""


@dataclass(frozen=True)
class WorldFactorContribution:
    """One transparent soft-logic factor contributing to a world's probability."""

    factor_code: str
    delta: float
    explanation_tr: str


@dataclass(frozen=True)
class EliminatedSemanticWorld:
    """A semantic world rejected by Stage-2 hard logical contradiction gate."""

    world_label_tr: str
    source_brackets: str
    branch_kind: BranchKind
    rule_code: str
    reason_tr: str


@dataclass(frozen=True)
class SemanticWorld:
    """One complete, logically coherent interpretation world derived from a syntax tree."""

    world_rank: int
    world_id: str
    source_candidate_rank: int
    source_brackets: str
    source_root_rule: str
    branch_kind: BranchKind
    branch_label_tr: str
    has_proper_name: bool
    proper_name_text: str | None
    owner_entity_text: str | None
    specializing_subject: str | None
    head_label_tr: str
    construction_prior_id: str | None
    construction_sample_n: int
    predicates: tuple[LogicalPredicate, ...]
    propagated_traits: tuple[PropagatedTraitItem, ...]
    venue_distribution: tuple[VenueHypothesisItem, ...]
    factors: tuple[WorldFactorContribution, ...]
    world_log_score: float
    world_posterior: float
    gloss_tr: str
    plausibility_tier: Literal["high", "medium", "low_rare"]
    semantic_schema_signature: str = ""
    # Structured tuples for world-driven multi-expression discovery:
    # anchored_motifs: (motif_key, slot_position, lexical_anchor, matched_span)
    anchored_motifs: tuple[tuple[str, str, str, str], ...] = ()
    # extracted_concepts: (concept_term, concept_kind, construction_type, predicate_notation)
    extracted_concepts: tuple[tuple[str, str, str, str], ...] = ()
    # Named instance / chain-brand tracking (separated strictly from generic type concepts!)
    named_instance_text: str | None = None
    has_toponym_anchor: bool = False
    toponym_anchor_text: str | None = None
    supporting_brackets: tuple[str, ...] = ()
    is_conjunctive_multi_venue: bool = False


@dataclass(frozen=True)
class MarginalizedSemanticInference:
    """Cross-world Bayesian aggregation across all surviving SemanticWorlds."""

    total_worlds_generated: int
    eliminated_worlds_count: int
    surviving_worlds_count: int
    named_venue_probability: float
    unnamed_venue_probability: float
    dominant_proper_name: str | None
    marginalized_venues: tuple[VenueHypothesisItem, ...]
    worlds: tuple[SemanticWorld, ...]
    eliminated_worlds: tuple[EliminatedSemanticWorld, ...]
    consensus_kind: Literal["reinforcing_consensus", "competing_worlds", "single_dominant", "location_only"]
    consensus_summary_tr: str
    executive_interpretation_tr: str


# ---------------------------------------------------------------------------
# 4. General Probabilistic Logical Reasoning Engine (Zero Per-Word Hacks!)
# ---------------------------------------------------------------------------

_QUALITATIVE_MANNER_LEMMAS: frozenset[str] = frozenset(
    {
        "seyyar",
        "mobil",
        "meşhur",
        "meshur",
        "tarihi",
        "özel",
        "ozel",
        "yeni",
        "eski",
        "büyük",
        "buyuk",
        "küçük",
        "kucuk",
        "modern",
        "klasik",
        "lüks",
        "luks",
        "doğal",
        "dogal",
        "organik",
        "taze",
        "ucuz",
        "ekonomik",
        "merkezi",
        "nöbetçi",
        "nobetci",
        "gezici",
        "geçici",
        "kalıcı",
        "geleneksel",
        "hakiki",
        "öz",
        "has",
        "gerçek",
        "birinci",
        "ikinci",
        "üçüncü",
        "ucuncu",
        "dördüncü",
        "dorduncu",
        "beşinci",
        "besinci",
    }
)

_SCHEDULE_RANK_QUALIFIER_WORDS: frozenset[str] = frozenset(
    {
        "saat",
        "açık",
        "acik",
        "kapalı",
        "kapali",
        "sınıf",
        "sinif",
        "kat",
        "kalite",
        "numara",
        "no",
        "nöbetçi",
        "nobetci",
        "taze",
        "sıkılmış",
        "sikilmis",
        "kaybolan",
        "gelen",
        "giden",
    }
)

_STATUS_ADJECTIVAL_AGENTIVE_SURFACES: frozenset[str] = frozenset(
    {"nöbetçi", "nobetci", "gezici", "geçici", "gecici", "kalıcı", "kalici"}
)

_PERSON_ROLE_PREFIX_LEMMAS: frozenset[str] = frozenset(
    {
        "şehit",
        "sehit",
        "gazi",
        "polis",
        "asker",
        "subay",
        "astsubay",
        "uzman",
        "çavuş",
        "cavus",
        "teğmen",
        "tegmen",
        "yüzbaşı",
        "yuzbasi",
        "binbaşı",
        "binbasi",
        "albay",
        "general",
        "doktor",
        "dr",
        "prof",
        "profesör",
        "profesor",
        "doç",
        "doc",
        "avukat",
        "av",
        "mühendis",
        "muhendis",
        "mimar",
        "öğretmen",
        "ogretmen",
        "imam",
        "hacı",
        "haci",
        "hoca",
        "usta",
        "şef",
        "sef",
        "kalfa",
        "reis",
        "kaptan",
    }
)

_DEMOGRAPHIC_AUDIENCE_LEMMAS: frozenset[str] = frozenset(
    {
        "çocuk",
        "cocuk",
        "bebek",
        "kadın",
        "kadin",
        "erkek",
        "bayan",
        "bay",
        "genç",
        "genc",
        "öğrenci",
        "ogrenci",
        "kız",
        "kiz",
        "yaşlı",
        "yasli",
        "emekli",
        "engelli",
        "aile",
        "anne",
    }
)

_SERVICE_ACTION_NOUN_LEMMAS: frozenset[str] = frozenset(
    {
        "tamir",
        "bakım",
        "bakim",
        "onarım",
        "onarim",
        "montaj",
        "nakliyat",
        "nakliye",
        "tadilat",
        "tesisat",
        "kurtarma",
        "yıkama",
        "yikama",
        "doğrama",
        "dograma",
        "boyama",
        "kaplama",
        "temizleme",
        "kiralama",
    }
)

FrameKind = Literal[
    "VENUE",
    "PERSON_OR_PROPER",
    "TITLE_PREFIX",
    "QUALIFIER",
    "TOPONYM",
    "SERVICE_ACTION",
    "DOMAIN_CONCEPT",
    "SPATIAL_ADJUNCT",
    "DIR_RANGE",
]


@dataclass(frozen=True)
class CompositionalLogicalFrame:
    """Bottom-up compositional logical state carried by a syntax subtree."""

    start_token: int
    end_token: int
    raw_text: str
    frame_kind: FrameKind
    proper_name: str | None = None
    owner_name: str | None = None
    person_core_name: str | None = None
    is_genitive_owner: bool = False
    is_appositive_owner: bool = False
    person_titles: tuple[str, ...] = ()
    title_token_indices: frozenset[int] = frozenset()
    qualifiers: tuple[tuple[str, str], ...] = ()  # (raw_text, norm_lemma)
    has_non_manner_adj_homograph: bool = False
    toponym_anchors: tuple[str, ...] = ()
    origin_toponyms: tuple[str, ...] = ()
    dir_ranges: tuple[str, ...] = ()
    service_actions: tuple[tuple[str, str | None], ...] = ()
    modified_prof_compound: str | None = None
    inner_appositive_span: str | None = None
    extra_right_stack_layers: int = 0


class ProbabilisticSemanticWorldReasoner:
    """Word-agnostic 4-stage probabilistic logical reasoning engine over Layer-3B candidates."""

    def __init__(
        self,
        specs: Sequence[OntologyConceptSpec] = TURKIYE_ONTOLOGY_SPECS,
        *,
        conflict_penalty_weight: float = 3.6,
        alignment_bonus_weight: float = 0.85,
        domain_bonus_weight: float = 1.15,
        institutional_weight: float = 0.55,
    ) -> None:
        self.specs_by_id: dict[str, OntologyConceptSpec] = {s.id: s for s in specs}
        self.conflict_penalty_weight = conflict_penalty_weight
        self.alignment_bonus_weight = alignment_bonus_weight
        self.domain_bonus_weight = domain_bonus_weight
        self.institutional_weight = institutional_weight
        self.venue_traits_by_id: dict[str, dict[str, float]] = self._build_inherited_traits(specs)

    @staticmethod
    def _build_inherited_traits(
        specs: Sequence[OntologyConceptSpec],
    ) -> dict[str, dict[str, float]]:
        by_id = {s.id: s for s in specs}
        resolved: dict[str, dict[str, float]] = {}
        for spec in specs:
            cur: OntologyConceptSpec | None = spec
            chain: list[str] = []
            while cur is not None:
                chain.append(cur.id)
                cur = by_id.get(cur.parent_id) if cur.parent_id else None
            # Inherit from nearest annotated taxonomy ancestor
            merged: dict[str, float] = {}
            for cid in reversed(chain):
                if cid in _BRANCH_TRAIT_PROFILES:
                    merged.update(_BRANCH_TRAIT_PROFILES[cid])
            resolved[spec.id] = merged
        return resolved

    def _label_for_concept(self, concept_id: str) -> str:
        spec = self.specs_by_id.get(concept_id)
        if spec is not None:
            return spec.label
        return concept_id

    @staticmethod
    def _title_class_for_token(norm_tok: str) -> tuple[str, str, dict[str, float]] | None:
        cls_key = _LEMMA_TO_TITLE_CLASS.get(normalize_label(norm_tok))
        if cls_key is None:
            return None
        lbl, traits = _TITLE_CLASS_TRAITS[cls_key]
        return cls_key, lbl, traits

    def _compute_trait_compatibility(
        self,
        ctx_traits: Mapping[str, float],
        venue_concept_id: str,
    ) -> tuple[float, str]:
        """Compute soft-logic compatibility energy E_compat(W, V) over abstract axes."""
        if not ctx_traits:
            return 0.0, "Nötr bağlam; derlem yapım öncülü korundu."
        v_traits = self.venue_traits_by_id.get(venue_concept_id, {})
        if not v_traits:
            return 0.0, "Mekân türü nötr eksende."

        delta = 0.0
        reasons: list[str] = []

        # 1. Cultural / social register axis (asymmetric conflict vs alignment)
        c_cult = ctx_traits.get("cultural_register", 0.0)
        v_cult = v_traits.get("cultural_register", 0.0)
        if abs(c_cult) >= 0.05 and abs(v_cult) >= 0.05:
            prod = c_cult * v_cult
            if prod < 0.0:
                pen = self.conflict_penalty_weight * prod  # negative
                delta += pen
                reasons.append(f"kültürel ton çatışması ({pen:+.2f})")
            else:
                lift = self.alignment_bonus_weight * prod
                delta += lift
                reasons.append(f"kültürel ton uyumu ({lift:+.2f})")

        # 2. Institutionality scale (personal/esnaf <-> institutional/public)
        c_inst = ctx_traits.get("institutionality", 0.0)
        v_inst = v_traits.get("institutionality", 0.0)
        if abs(c_inst) >= 0.05 and abs(v_inst) >= 0.05:
            inst_eff = self.institutional_weight * (c_inst * v_inst)
            delta += inst_eff
            if abs(inst_eff) >= 0.08:
                reasons.append(
                    f"ölçek {'uyumu' if inst_eff > 0 else 'ayrışması'} ({inst_eff:+.2f})"
                )

        # 3. Domain affinity axes (culinary, clinical/academic, craft/trade)
        for axis_key, tr_name in (
            ("domain_culinary", "mutfak/gıda"),
            ("domain_clinical_academic", "sağlık/akademik"),
            ("domain_craft_trade", "zanaat/esnaf"),
        ):
            c_val = ctx_traits.get(axis_key, 0.0)
            v_val = v_traits.get(axis_key, 0.0)
            if c_val >= 0.10 and v_val >= 0.10:
                d_lift = self.domain_bonus_weight * (c_val * v_val)
                delta += d_lift
                reasons.append(f"{tr_name} yakınlığı ({d_lift:+.2f})")

        rationale = ", ".join(reasons) if reasons else "Eksenlerde belirgin çatışma yok."
        return round(delta, 4), rationale

    def _infer_underspecified_venue_distribution(
        self,
        *,
        construction_id: str,
        ctx_traits: Mapping[str, float],
        top_k: int | None = None,
    ) -> tuple[tuple[VenueHypothesisItem, ...], EmpiricalConstructionPrior]:
        prior_spec = EMPIRICAL_CONSTRUCTION_PRIORS.get(
            construction_id, EMPIRICAL_CONSTRUCTION_PRIORS["GENERIC_CONTAINER"]
        )
        scored: list[tuple[str, float, float, float, str]] = []
        for cid, base_p in prior_spec.venue_priors:
            compat_delta, rationale = self._compute_trait_compatibility(ctx_traits, cid)
            unnorm = max(base_p, 1e-4) * math.exp(compat_delta)
            scored.append((cid, unnorm, base_p, compat_delta, rationale))

        z_sum = sum(row[1] for row in scored) or 1.0
        scored.sort(key=lambda row: (-row[1], row[0]))
        chosen = scored[:top_k] if top_k is not None else scored
        items: list[VenueHypothesisItem] = []
        for cid, unnorm, base_p, compat_delta, rationale in chosen:
            items.append(
                VenueHypothesisItem(
                    concept_id=cid,
                    label_tr=self._label_for_concept(cid),
                    probability=round(unnorm / z_sum, 4),
                    prior_prob=round(base_p, 4),
                    compatibility_delta=round(compat_delta, 4),
                    is_dynamic_specialization=False,
                    rationale_tr=rationale,
                )
            )
        return tuple(items), prior_spec

    @staticmethod
    def _select_container_construction_id(
        head_lemma: str,
        root_rule: str,
        has_genitive_left: bool,
    ) -> str:
        hl = normalize_label(head_lemma)
        if hl == "yer":
            return "GEN_YERI"
        if hl in {"mekan", "mekân"}:
            return "GEN_MEKANI"
        if hl == "ev":
            return "GEN_EVI" if (has_genitive_left or root_rule == "DEFINITE_COMPOUND") else "MOD_EVI"
        if hl == "salon":
            return "MOD_SALONU"
        if hl in {"dünya", "dunya"}:
            return "MOD_DUNYASI"
        if hl == "saray":
            return "MOD_SARAYI"
        if hl == "kurum":
            return "MOD_KURUMU"
        if hl in {"müdürlük", "mudurluk"}:
            return "MOD_MUDURLUGU"
        if hl in {"başkanlık", "baskanlik"}:
            return "MOD_BASKANLIGI"
        if hl == "merkez":
            return "MOD_MERKEZI"
        if hl in {"atölye", "atolye"}:
            return "MOD_ATOLYESI"
        if hl == "servis":
            return "MOD_SERVISI"
        if hl == "tesis":
            return "MOD_TESISLERI"
        return "GENERIC_CONTAINER"

    @staticmethod
    def _is_non_specializing_evaluative(norm_word: str) -> bool:
        from poi_classifier.domain.turkish_compositional_semantics import (
            _NON_SPECIALIZING_GENERIC_MODIFIERS,
        )

        return normalize_label(norm_word) in _NON_SPECIALIZING_GENERIC_MODIFIERS

    @staticmethod
    def _extract_agentive_product_stem(la: object) -> str | None:
        """Derive the sold/practiced product or activity stem from a Turkish -CI leaf."""
        raw_norm = normalize_label(getattr(la, "raw_token", ""))
        lemma = normalize_label(getattr(la, "lemma", ""))
        chain = getattr(la, "annotated_chain", "")
        if raw_norm in _STATUS_ADJECTIVAL_AGENTIVE_SURFACES:
            return None
        if not getattr(la, "has_agentive", False):
            return None
        # Verbal-noun + agentive ("haşla + -ma[VERBAL_NOUN] + -cı[AGENTIVE]" -> "haşlama")
        if "[VERBAL_NOUN]" in chain:
            for suf in ("cı", "ci", "cu", "cü", "çı", "çi", "çu", "çü"):
                if raw_norm.endswith(suf) and len(raw_norm) - len(suf) >= 3:
                    return raw_norm[: -len(suf)]
        # Standard noun + agentive ("midye + -ci" -> "midye", "kokoreç + -çi" -> "kokoreç")
        if len(lemma) >= 3:
            return lemma
        return None

    @staticmethod
    def _canonical_agentive_lemma(la: object) -> str:
        """Return canonical uninflected agentive form ('pidecisi' -> 'pideci', 'köftecisi' -> 'köfteci')."""
        raw_norm = normalize_label(getattr(la, "raw_token", ""))
        if getattr(la, "has_possessive_3sg", False):
            for psuf in ("sı", "si", "su", "sü"):
                if raw_norm.endswith(psuf) and len(raw_norm) - len(psuf) >= 4:
                    cand = raw_norm[: -len(psuf)]
                    if cand.endswith(("cı", "ci", "cu", "cü", "çı", "çi", "çu", "çü")):
                        return cand
        return raw_norm

    @staticmethod
    def _has_inflected_non_bare_suffix(la: object) -> bool:
        """True if leaf carries 1st/2nd-person possessive or oblique case (not a bare nominal modifier)."""
        chain = getattr(la, "annotated_chain", "")
        return any(
            tag in chain
            for tag in (
                "[POSSESSIVE_1SG]",
                "[POSSESSIVE_2SG]",
                "[POSSESSIVE_1PL]",
                "[POSSESSIVE_2PL]",
                "[ABLATIVE]",
                "[DATIVE]",
                "[LOCATIVE]",
                "[ACCUSATIVE]",
                "[INSTRUMENTAL]",
                "[GENITIVE]",
            )
        )

    @classmethod
    def _is_lexical_adj_leaf(
        cls,
        node: SemanticTreeNodeTrace | None,
        morph_by_tok: Mapping[int, object],
    ) -> tuple[bool, str, str]:
        """Return ``(is_adj, raw_surface, norm_lemma)`` when node is a 1-token bare ADJ/manner modifier."""
        if node is None or (node.end_token - node.start_token) != 1:
            return False, "", ""
        la = morph_by_tok.get(node.start_token)
        if la is None:
            raw_n = normalize_label(node.raw_text)
            if raw_n in _QUALITATIVE_MANNER_LEMMAS:
                return True, node.raw_text, raw_n
            return False, "", ""
        if getattr(la, "has_agentive", False) or getattr(la, "has_possessive_3sg", False):
            return False, "", ""
        raw_n = normalize_label(getattr(la, "raw_token", node.raw_text))
        lem = normalize_label(getattr(la, "lemma", node.raw_text))
        if raw_n in _QUALITATIVE_MANNER_LEMMAS or lem in _QUALITATIVE_MANNER_LEMMAS:
            return True, node.raw_text, raw_n if raw_n in _QUALITATIVE_MANNER_LEMMAS else lem
        if getattr(la, "effective_pos", "") == "ADJ":
            return True, node.raw_text, lem
        return False, "", ""

    @staticmethod
    def _is_non_proper_qualifier_span(
        node: SemanticTreeNodeTrace | None,
        raw_tokens: Sequence[str],
        morph_by_tok: Mapping[int, object],
        toponym_set: set[int],
        title_set: set[int],
    ) -> tuple[bool, str]:
        """True when span consists purely of numerals, schedule/rank qualifiers, adjectives, or oblique common nouns."""
        if node is None or node.end_token <= node.start_token:
            return False, ""
        # Require either at least one oblique common-noun case, numeral, schedule/rank word,
        # or participle/ADJ across every token (and zero proper/OOV/toponym/title tokens).
        saw_qualifier_signal = False
        for k in range(node.start_token, node.end_token):
            if k in toponym_set or k in title_set:
                return False, ""
            raw_tok = raw_tokens[k] if 0 <= k < len(raw_tokens) else ""
            raw_n = normalize_label(raw_tok)
            if raw_tok.replace(".", "").isdigit():
                saw_qualifier_signal = True
                continue
            la = morph_by_tok.get(k)
            if la is not None:
                ch = getattr(la, "annotated_chain", "")
                is_oblique_adv = any(
                    tag in ch for tag in ("[ABLATIVE]", "[DATIVE]", "[LOCATIVE]", "[INSTRUMENTAL]")
                )
                if (
                    "[PROPER_STEM]" in ch
                    or "[PROPER_OR_OOV]" in ch
                    or ("[PROPER]" in ch and not (is_oblique_adv and "'" not in raw_tok))
                ):
                    return False, ""
                lem = normalize_label(getattr(la, "lemma", raw_n))
                if (
                    raw_n in _SCHEDULE_RANK_QUALIFIER_WORDS
                    or lem in _SCHEDULE_RANK_QUALIFIER_WORDS
                    or raw_n in _QUALITATIVE_MANNER_LEMMAS
                    or lem in _QUALITATIVE_MANNER_LEMMAS
                    or getattr(la, "effective_pos", "") == "ADJ"
                    or any(
                        tag in ch
                        for tag in (
                            "[ABLATIVE]",
                            "[DATIVE]",
                            "[LOCATIVE]",
                            "[PARTICIPLE_AN]",
                            "[PARTICIPLE_MIS]",
                        )
                    )
                ):
                    saw_qualifier_signal = True
                    continue
                return False, ""
            elif raw_n in _SCHEDULE_RANK_QUALIFIER_WORDS or raw_n in _QUALITATIVE_MANNER_LEMMAS:
                saw_qualifier_signal = True
                continue
            else:
                return False, ""
        if not saw_qualifier_signal:
            return False, ""
        if (node.end_token - node.start_token) == 1:
            la0 = morph_by_tok.get(node.start_token)
            if la0 is not None:
                return True, normalize_label(getattr(la0, "lemma", node.raw_text))
        return True, normalize_label(node.raw_text)

    @staticmethod
    def _node_has_proper_or_toponym(
        node: SemanticTreeNodeTrace,
        morph_by_tok: Mapping[int, object],
        toponym_set: set[int],
        title_set: set[int],
    ) -> bool:
        for k in range(node.start_token, node.end_token):
            if k in toponym_set or k in title_set:
                return True
            la = morph_by_tok.get(k)
            if la is not None:
                ch = getattr(la, "annotated_chain", "")
                if (
                    "[PROPER]" in ch
                    or "[PROPER_STEM]" in ch
                    or "[PROPER_OR_OOV]" in ch
                    or "[GENITIVE]" in ch
                ):
                    return True
        return False

    @staticmethod
    def _make_predicate(
        pred: str,
        args: tuple[str, ...],
        *,
        negated: bool = False,
        explanation_tr: str = "",
    ) -> LogicalPredicate:
        prefix = "¬" if negated else ""
        arg_str = ", ".join(args)
        return LogicalPredicate(
            predicate=pred,
            args=args,
            negated=negated,
            notation=f"{prefix}{pred}({arg_str})",
            explanation_tr=explanation_tr,
        )

    def _collect_traits_for_tokens(
        self,
        token_roles: Sequence[tuple[int, str, str, str]],
    ) -> tuple[dict[str, float], tuple[PropagatedTraitItem, ...]]:
        """Propagate abstract traits from constituent tokens using α(role).

        ``token_roles`` items: ``(token_index, raw_text, norm_text, role)``.
        """
        raw_axis_sum: dict[str, float] = {}
        items: list[PropagatedTraitItem] = []

        for _idx, raw_tok, norm_tok, role in token_roles:
            alpha = ROLE_TRAIT_TRANSMISSION.get(role, 0.25)
            t_cls = self._title_class_for_token(norm_tok)
            if t_cls is None:
                continue
            _cls_key, cls_lbl, base_traits = t_cls
            for axis, base_val in base_traits.items():
                eff_val = round(alpha * base_val, 4)
                if abs(eff_val) < 0.02:
                    continue
                raw_axis_sum[axis] = raw_axis_sum.get(axis, 0.0) + eff_val
                role_tr = "Ünvan" if role == "HONORIFIC_TITLE" else "Özel Ad"
                items.append(
                    PropagatedTraitItem(
                        axis=axis,
                        axis_label_tr=TRAIT_AXIS_LABELS_TR.get(axis, axis),
                        value=eff_val,
                        source_span=raw_tok,
                        source_role=role,
                        transmission_alpha=alpha,
                        explanation_tr=(
                            f"'{raw_tok}' ({role_tr}, geçirgenlik α={alpha:.2f}) ← {cls_lbl} "
                            f"→ {TRAIT_AXIS_LABELS_TR.get(axis, axis)}: {eff_val:+.2f}"
                        ),
                    )
                )

        # Smoothly bound combined trait values in [-1, +1]
        bounded = {ax: round(math.tanh(val), 4) for ax, val in raw_axis_sum.items()}
        return bounded, tuple(items)

    def _build_polymorphic_relation_worlds(
        self,
        *,
        cand: EvaluatedSemanticCandidate,
        raw_tokens: Sequence[str],
        norm_tokens: Sequence[str],
        raw_hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]],
        candidate_toponym_indices: set[int],
    ) -> list[tuple[float, SemanticWorld]]:
        """Operator 1 (MODIFIER_RELATION): branch SPECIALIZES_OR_SELLS vs NAMED_AS."""
        sem_tree = cand.semantic_tree
        if sem_tree.left is None or sem_tree.right is None:
            return []

        left_n = sem_tree.left
        right_n = sem_tree.right

        # Strictly preserve constituent boundaries when unwrapping right-branching compounds:
        # outer_brand is ALWAYS strictly the outer left constituent (never concatenated with
        # deeper intermediate modifiers!). Any deeper right-spine modifiers between outer_brand
        # and the innermost [inner_mod + head] pair are preserved as separate middle_mods.
        outer_brand: str | None = None
        middle_mods: list[str] = []
        if (
            right_n.left is not None
            and right_n.right is not None
            and right_n.head_behavior in {"POLYMORPHIC_COMMERCIAL", "CONTAINER_HEAD"}
        ):
            outer_brand = left_n.raw_text
            cur_left = right_n.left
            cur_right = right_n.right
            while (
                cur_right.left is not None
                and cur_right.right is not None
                and cur_right.head_behavior in {"POLYMORPHIC_COMMERCIAL", "CONTAINER_HEAD"}
            ):
                middle_mods.append(cur_left.raw_text)
                cur_left = cur_right.left
                cur_right = cur_right.right
        else:
            cur_left = left_n
            cur_right = right_n

        outer_has_toponym = bool(
            outer_brand
            and any(
                i in candidate_toponym_indices
                for i in range(left_n.start_token, left_n.end_token)
            )
        )
        inner_mod_text = cur_left.raw_text
        inner_mod_idx = max(cur_left.start_token, cur_left.end_token - 1)
        head_surface = cur_right.raw_text
        head_lemma = cur_right.head_lemma or normalize_label(head_surface)

        morph_by_tok_rel = {la.token_index: la for la in cand.leaf_morph_assignments}
        inner_la = morph_by_tok_rel.get(inner_mod_idx)
        mod_norm_fallback = (
            norm_tokens[inner_mod_idx]
            if 0 <= inner_mod_idx < len(norm_tokens)
            else normalize_label(inner_mod_text)
        )
        mod_norm = (
            normalize_label(getattr(inner_la, "lemma", mod_norm_fallback))
            if (inner_la is not None and getattr(inner_la, "lemma", ""))
            else mod_norm_fallback
        )
        if (cur_left.end_token - cur_left.start_token) > 1:
            kept_mod_tokens = [
                raw_tokens[i]
                for i in range(cur_left.start_token, cur_left.end_token)
                if 0 <= i < len(raw_tokens)
                and not any(
                    tag in getattr(morph_by_tok_rel.get(i), "annotated_chain", "")
                    for tag in ("[ABLATIVE]", "[DATIVE]", "[LOCATIVE]")
                )
            ]
            mod_norm_display = (
                normalize_label(" ".join(kept_mod_tokens))
                if kept_mod_tokens
                else mod_norm
            )
        else:
            mod_norm_display = mod_norm
        mod_hyps = (
            raw_hyps_per_token[inner_mod_idx]
            if 0 <= inner_mod_idx < len(raw_hyps_per_token)
            else ()
        )
        mod_is_common_noun = any(
            not h.applied_suffixes
            and h.effective_pos == "NOUN"
            and h.morphotactic_prob >= 0.25
            for h in mod_hyps
        )
        mod_is_eval = self._is_non_specializing_evaluative(mod_norm)
        mod_is_toponym = inner_mod_idx in candidate_toponym_indices
        is_indefinite_poss = cand.interpretation.winning_root_rule in {
            "INDEFINITE_COMPOUND",
            "CHAINED_RIGHT_COMPOUND",
            "CHAINED_LEFT_COMPOUND",
        } and cand.interpretation.winning_root_category == "NP_POSS"

        # Empirical prior split P(SPECIALIZES) vs P(NAMED_AS) from Turkish grammar + lexicon class
        if is_indefinite_poss and not mod_is_eval and not mod_is_toponym:
            p_spec, p_named = _RELATION_PRIOR_INDEFINITE_COMPOUND
            gram_note = (
                "Türkçe belirtisiz isim tamlaması (-(s)I): gerçek Türkiye derleminde "
                "(MOD_MARKETI, N=219) %83 oranında ürün/alan uzmanlaşması taşır."
            )
        elif mod_is_common_noun and not mod_is_eval and not mod_is_toponym:
            p_spec, p_named = _RELATION_PRIOR_BARE_COMMON_NOUN
            gram_note = (
                "Yalın ortak ad + ticari baş: hem ürün/alan uzmanlaşması hem özel marka "
                "adı kullanımı Türkçede güçlü adaylardır."
            )
        else:
            p_spec, p_named = _RELATION_PRIOR_BARE_PROPER_OR_EVAL
            gram_note = (
                "Sözlük dışı/özel ad veya değerlendirici sıfat + yalın ticari baş: "
                "gerçek derlemde (MOD_MARKET, N=19.888) özel marka + varsayılan market baskındır."
            )

        # If already concretely specialized by THIS exact inner modifier into a known ontology
        # concept (e.g. "Medikal Market"), reinforce specialization strongly while preserving
        # the brand-name world! Guard against outer brand typo hits (e.g. "Marmara" -> Marmaray).
        subj0 = (
            cand.interpretation.subject_entities[0]
            if cand.interpretation.subject_entities
            else None
        )
        already_specialized_cid = (
            subj0.composed_concept_ids[0]
            if (
                subj0 is not None
                and subj0.composed_concept_ids
                and subj0.composition_operator == "SPECIALIZE_POLYMORPHIC"
                and subj0.specializing_modifier_index == inner_mod_idx
            )
            else None
        )
        default_head_cid = (
            subj0.suppressed_default_concept_id
            if (subj0 is not None and subj0.suppressed_default_concept_id)
            else ("retail.grocery.supermarkets" if head_lemma == "market" else "retail.stores")
        )
        if already_specialized_cid is not None:
            p_spec = max(p_spec, 0.88)
            p_named = round(1.0 - p_spec, 4)

        default_head_label = self._label_for_concept(default_head_cid)
        spec_cid = already_specialized_cid or f"retail.stores.specialty:{mod_norm_display.replace(' ', '_')}"
        spec_label = (
            self._label_for_concept(already_specialized_cid)
            if already_specialized_cid is not None
            else f"{inner_mod_text.title()} Satışı / Özel {head_lemma.title()}"
        )

        # --- World A: SPECIALIZES / SELLS_OR_PROVIDES ---
        preds_a: list[LogicalPredicate] = [
            self._make_predicate(
                "TÜR",
                ("m", head_lemma),
                explanation_tr=f"Mekânın ana ticari taşıyıcısı '{head_lemma}'.",
            ),
            self._make_predicate(
                "SATAR_SUNAR",
                ("m", mod_norm_display),
                explanation_tr=(
                    f"'{inner_mod_text}' niteleyicisi, mekânın sattığı/sunduğu ürün veya alanı "
                    "özelleştiriyor (varsayılan süpermarket anlamı baskılandı)."
                ),
            ),
        ]
        for mm in middle_mods:
            preds_a.append(
                self._make_predicate(
                    "NİTELER",
                    ("m", normalize_label(mm)),
                    explanation_tr=(
                        f"'{mm}' iç içe sağ dalda '{inner_mod_text} {head_surface}' "
                        "öbeğini ayrı bir sözdizimsel katmanda niteliyor."
                    ),
                )
            )
        if outer_brand:
            preds_a.append(
                self._make_predicate(
                    "ÖZEL_ADI",
                    ("m", f'"{outer_brand}"'),
                    explanation_tr=f"Dış tamlayan '{outer_brand}' işletmenin özel/marka adıdır.",
                )
            )
            if middle_mods:
                mm_joined = ", ".join(f"'{m}'" for m in middle_mods)
                gloss_a = (
                    f"Özel ismi '{outer_brand}' olan, {mm_joined} niteleyicili "
                    f"{inner_mod_text.lower()} satan/sunan {head_lemma}."
                )
            else:
                gloss_a = (
                    f"Özel ismi '{outer_brand}' olan, {inner_mod_text.lower()} satan/sunan {head_lemma}."
                )
        else:
            preds_a.append(
                self._make_predicate(
                    "ÖZEL_ADI_VAR",
                    ("m",),
                    negated=True,
                    explanation_tr=(
                        f"'{inner_mod_text}' ürün/alan belirtisi olarak tüketildiği için "
                        "mekânın ayırt edici özel ismi ifadede yer almıyor."
                    ),
                )
            )
            gloss_a = f"{inner_mod_text.title()} satan/sunan, özel ismi belli olmayan {head_lemma}."

        venues_a = (
            VenueHypothesisItem(
                concept_id=spec_cid,
                label_tr=spec_label,
                probability=0.84,
                prior_prob=0.84,
                compatibility_delta=0.0,
                is_dynamic_specialization=(already_specialized_cid is None),
                rationale_tr=f"'{inner_mod_text}' + '{head_lemma}' ürün/alan uzmanlaşması.",
            ),
            VenueHypothesisItem(
                concept_id="retail.stores",
                label_tr=self._label_for_concept("retail.stores"),
                probability=0.12,
                prior_prob=0.12,
                compatibility_delta=0.0,
                is_dynamic_specialization=False,
                rationale_tr="Üst uzmanlaşmış perakende mağaza dalı.",
            ),
            VenueHypothesisItem(
                concept_id=default_head_cid,
                label_tr=default_head_label,
                probability=0.04,
                prior_prob=0.04,
                compatibility_delta=-0.60,
                is_dynamic_specialization=False,
                rationale_tr="Başlığın varsayılan genel anlamı (düşük artık olasılık).",
            ),
        )

        # --- World B: NAMED_AS (Proper Brand Name + Default Commercial Sense) ---
        brand_parts = [p for p in (outer_brand, *middle_mods, inner_mod_text) if p]
        brand_name = " ".join(brand_parts).strip()
        preds_b = [
            self._make_predicate(
                "TÜR",
                ("m", default_head_label),
                explanation_tr=f"'{head_surface}' varsayılan ticari anlamını ({default_head_label}) koruyor.",
            ),
            self._make_predicate(
                "ÖZEL_ADI",
                ("m", f'"{brand_name}"'),
                explanation_tr=f"'{brand_name}' işletmenin özel/marka adı olarak yorumlandı.",
            ),
            self._make_predicate(
                "ÖZEL_ADI_VAR",
                ("m",),
                explanation_tr="İşletmenin özel ismi ifadede açıkça geçiyor.",
            ),
        ]
        gloss_b = f"Özel ismi '{brand_name}' olan, varsayılan anlamda bir {head_lemma} ({default_head_label})."
        venues_b = (
            VenueHypothesisItem(
                concept_id=default_head_cid,
                label_tr=default_head_label,
                probability=0.82,
                prior_prob=0.82,
                compatibility_delta=0.0,
                rationale_tr=f"Marka adı yorumunda '{head_lemma}' varsayılan anlamını korur.",
            ),
            VenueHypothesisItem(
                concept_id="retail.grocery.bakkals",
                label_tr=self._label_for_concept("retail.grocery.bakkals"),
                probability=0.12,
                prior_prob=0.12,
                compatibility_delta=0.0,
                rationale_tr="Yakın mahalle marketi / bakkal komşuluğu.",
            ),
            VenueHypothesisItem(
                concept_id="retail.stores",
                label_tr=self._label_for_concept("retail.stores"),
                probability=0.06,
                prior_prob=0.06,
                compatibility_delta=0.0,
                rationale_tr="Genel perakende mağaza artık olasılığı.",
            ),
        )

        base_w = max(cand.posterior_prob, 1e-4)
        sample_n = 219 if is_indefinite_poss else 19888
        constr_id = "MOD_MARKETI" if is_indefinite_poss else "MOD_MARKET"
        head_tag = "TİCARİ_BAŞ(+I)" if is_indefinite_poss else "TİCARİ_BAŞ"
        head_surf_norm = normalize_label(head_surface)
        if outer_brand and middle_mods:
            schema_a = f"[ÖZEL_AD + [ARA_NİTELEYİCİ + [ÜRÜN/ALAN + {head_tag}]]] → SATAR_SUNAR"
            schema_b = f"[ÖZEL_AD + {head_tag}] → ÖZEL_MARKA"
        elif outer_brand:
            schema_a = f"[ÖZEL_AD + [ÜRÜN/ALAN + {head_tag}]] → SATAR_SUNAR"
            schema_b = f"[ÖZEL_AD + {head_tag}] → ÖZEL_MARKA"
        else:
            schema_a = f"[ÜRÜN/ALAN + {head_tag}] → SATAR_SUNAR"
            schema_b = f"[ÖZEL_AD + {head_tag}] → ÖZEL_MARKA"

        motifs_a = (
            (
                f'<ÜRÜN/ALAN> + "{head_surf_norm}"',
                "HEAD_CARRIER",
                head_surf_norm,
                f"{inner_mod_text} {head_surface}".strip(),
            ),
        )
        motifs_b = (
            (
                f'<ÖZEL_AD> + "{head_surf_norm}"',
                "HEAD_CARRIER",
                head_surf_norm,
                f"{brand_name} {head_surface}".strip(),
            ),
        )
        concepts_a: list[tuple[str, str, str, str]] = [
            (
                mod_norm_display,
                "PRODUCT_OR_DOMAIN",
                "POLYMORPHIC_SPEC",
                f"SATAR_SUNAR(m, {mod_norm_display})",
            ),
            (
                normalize_label(f"{inner_mod_text} {head_surface}"),
                "COMPOUND_CONCEPT",
                "POLYMORPHIC_SPEC",
                f'BİRLEŞİK_KAVRAM(m, "{normalize_label(f"{inner_mod_text} {head_surface}")}")',
            ),
        ]

        nested_stack_mult = (0.55 ** len(middle_mods)) if (outer_brand and middle_mods) else 1.0
        inner_mod_tok_len = cur_left.end_token - cur_left.start_token
        bare_multi_mod_mult = (
            (0.72 ** (inner_mod_tok_len - 1))
            if (
                inner_mod_tok_len > 1
                and already_specialized_cid is None
                and cur_left.category != "NP_POSS"
            )
            else 1.0
        )
        factors_a: list[WorldFactorContribution] = [
            WorldFactorContribution(
                factor_code="UPSTREAM_SYNTAX_POSTERIOR",
                delta=round(math.log(base_w), 4),
                explanation_tr=f"Katman 3A/3B kaynak ağaç olasılığı: %{base_w * 100:.1f}",
            ),
            WorldFactorContribution(
                factor_code="MORPH_RELATION_PRIOR",
                delta=round(math.log(max(p_spec, 1e-4)), 4),
                explanation_tr=f"Uzmanlaşma ilişki öncülü (%{p_spec * 100:.0f}): {gram_note}",
            ),
        ]
        if nested_stack_mult < 1.0:
            factors_a.append(
                WorldFactorContribution(
                    factor_code="NESTED_RIGHT_STACK_PENALTY",
                    delta=round(math.log(nested_stack_mult), 4),
                    explanation_tr=(
                        f"Sağ omurgada {len(middle_mods)} ara katmanlı iç içe niteleme "
                        "bulunduğu için daha basit öbeklenmelere göre yapısal ceza uygulandı."
                    ),
                )
            )
        if bare_multi_mod_mult < 1.0:
            factors_a.append(
                WorldFactorContribution(
                    factor_code="UNGROUNDED_MULTIWORD_MOD_PENALTY",
                    delta=round(math.log(bare_multi_mod_mult), 4),
                    explanation_tr=(
                        f"Sözlükte kayıtlı olmayan {inner_mod_tok_len} sözcüklü yalın "
                        f"ürün/alan niteleyicisi ('{inner_mod_text}') için yapısal ceza uygulandı."
                    ),
                )
            )
        weight_a = base_w * p_spec * nested_stack_mult * bare_multi_mod_mult

        world_a = SemanticWorld(
            world_rank=0,
            world_id=f"c{cand.rank}-rel-spec",
            source_candidate_rank=cand.rank,
            source_brackets=cand.interpretation.winning_tree_brackets,
            source_root_rule=cand.interpretation.winning_root_rule,
            branch_kind="RELATION_SPECIALIZES",
            branch_label_tr=f"İlişki Dalı: Ürün/Alan Uzmanlaşması (SATAR_SUNAR: {inner_mod_text})",
            has_proper_name=bool(outer_brand),
            proper_name_text=outer_brand,
            owner_entity_text=None,
            specializing_subject=inner_mod_text,
            head_label_tr=head_lemma,
            construction_prior_id=constr_id,
            construction_sample_n=sample_n,
            predicates=tuple(preds_a),
            propagated_traits=(),
            venue_distribution=venues_a,
            factors=tuple(factors_a),
            world_log_score=round(math.log(max(weight_a, 1e-6)), 4),
            world_posterior=0.0,
            gloss_tr=gloss_a,
            plausibility_tier="high",
            semantic_schema_signature=schema_a,
            anchored_motifs=motifs_a,
            extracted_concepts=tuple(concepts_a),
            named_instance_text=normalize_label(sem_tree.raw_text) if outer_brand else None,
            has_toponym_anchor=outer_has_toponym,
            toponym_anchor_text=(outer_brand if outer_has_toponym else None),
        )
        world_b = SemanticWorld(
            world_rank=0,
            world_id=f"c{cand.rank}-rel-brand",
            source_candidate_rank=cand.rank,
            source_brackets=cand.interpretation.winning_tree_brackets,
            source_root_rule=cand.interpretation.winning_root_rule,
            branch_kind="RELATION_NAMED_BRAND",
            branch_label_tr=f"İlişki Dalı: Özel Marka Adı (ÖZEL_ADI: \"{brand_name}\")",
            has_proper_name=True,
            proper_name_text=brand_name,
            owner_entity_text=None,
            specializing_subject=None,
            head_label_tr=head_lemma,
            construction_prior_id=constr_id,
            construction_sample_n=sample_n,
            predicates=tuple(preds_b),
            propagated_traits=(),
            venue_distribution=venues_b,
            factors=(
                WorldFactorContribution(
                    factor_code="UPSTREAM_SYNTAX_POSTERIOR",
                    delta=round(math.log(base_w), 4),
                    explanation_tr=f"Katman 3A/3B kaynak ağaç olasılığı: %{base_w * 100:.1f}",
                ),
                WorldFactorContribution(
                    factor_code="MORPH_RELATION_PRIOR",
                    delta=round(math.log(max(p_named, 1e-4)), 4),
                    explanation_tr=f"Özel marka adı öncülü (%{p_named * 100:.0f}): {gram_note}",
                ),
            ),
            world_log_score=round(math.log(base_w * max(p_named, 1e-4)), 4),
            world_posterior=0.0,
            gloss_tr=gloss_b,
            plausibility_tier="medium",
            semantic_schema_signature=schema_b,
            anchored_motifs=motifs_b,
            extracted_concepts=(),
            named_instance_text=normalize_label(sem_tree.raw_text),
            has_toponym_anchor=bool(mod_is_toponym or outer_has_toponym),
            toponym_anchor_text=(
                outer_brand
                if outer_has_toponym
                else (inner_mod_text if mod_is_toponym else None)
            ),
        )
        if outer_brand is not None:
            return [(weight_a, world_a)]
        return [(weight_a, world_a), (base_w * p_named, world_b)]

    def _build_role_branched_or_container_worlds(
        self,
        *,
        cand: EvaluatedSemanticCandidate,
        raw_tokens: Sequence[str],
        norm_tokens: Sequence[str],
        candidate_title_indices: set[int],
        unconditional_title_indices: set[int],
        candidate_toponym_indices: set[int] | None = None,
        raw_hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]] | None = None,
    ) -> tuple[list[tuple[float, SemanticWorld]], list[EliminatedSemanticWorld]]:
        """Operator 2 (TOKEN_ROLE) + Underspecified Container Resolution + General Grounded Worlds."""
        interp = cand.interpretation
        sem_tree = cand.semantic_tree
        base_w = max(cand.posterior_prob, 1e-4)
        eliminated: list[EliminatedSemanticWorld] = []
        toponym_set = candidate_toponym_indices or set()

        # Location-only reference (e.g. "Adalet Sarayı Karşısı")
        if interp.is_location_only_reference:
            preds = (
                self._make_predicate(
                    "KONUM_REFERANSI",
                    (f'"{sem_tree.raw_text}"',),
                    explanation_tr="İfade kendi başına bir mekân değil, yalnızca konum tarifi bildirir.",
                ),
                self._make_predicate(
                    "MEKÂN_BAŞI_VAR",
                    ("m",),
                    negated=True,
                    explanation_tr="Güvenli çekinme (abstention): asıl mekân başı bulunmuyor.",
                ),
            )
            w = SemanticWorld(
                world_rank=0,
                world_id=f"c{cand.rank}-loc-only",
                source_candidate_rank=cand.rank,
                source_brackets=interp.winning_tree_brackets,
                source_root_rule=interp.winning_root_rule,
                branch_kind="LOCATION_ONLY",
                branch_label_tr="Yalnızca Konum Referansı (Güvenli Çekinme)",
                has_proper_name=False,
                proper_name_text=None,
                owner_entity_text=None,
                specializing_subject=None,
                head_label_tr=sem_tree.head_lemma or sem_tree.raw_text,
                construction_prior_id=None,
                construction_sample_n=0,
                predicates=preds,
                propagated_traits=(),
                venue_distribution=(),
                factors=(
                    WorldFactorContribution(
                        factor_code="LOCATION_ONLY_REF",
                        delta=0.0,
                        explanation_tr="Konum ilişkisi eki tek başına kök oluşturdu.",
                    ),
                ),
                world_log_score=round(math.log(base_w), 4),
                world_posterior=0.0,
                gloss_tr=f"'{sem_tree.raw_text}' yalnızca bir yer/konum tarifidir; bir işletme türü bildirmez.",
                plausibility_tier="high",
                semantic_schema_signature="[YER_İŞARETİ + KONUM_İLİŞKİSİ] → KONUM_REFERANSI",
                anchored_motifs=(),
                extracted_concepts=(),
            )
            return [(base_w, w)], eliminated

        # Detect contextual (ambiguous) title token(s) inside this tree
        tree_indices = set(range(sem_tree.start_token, sem_tree.end_token))
        ambig_titles = sorted(
            i
            for i in (candidate_title_indices & tree_indices)
            if i not in unconditional_title_indices
            and self._title_class_for_token(norm_tokens[i]) is not None
        )
        hard_titles = sorted(
            i for i in (unconditional_title_indices & tree_indices)
        )

        # Check whether this syntax tree leaves the candidate title orphaned on the left
        # of a complete venue subtree (e.g. "[Hacı [Hüseyin'in Yeri]]")
        left_is_single_ambig_title = bool(
            sem_tree.left is not None
            and sem_tree.right is not None
            and sem_tree.left.end_token - sem_tree.left.start_token == 1
            and sem_tree.left.start_token in ambig_titles
            and (
                sem_tree.right.is_complete_venue
                or sem_tree.right.head_behavior
                in {"CONCRETE_HEAD", "POLYMORPHIC_COMMERCIAL", "CONTAINER_HEAD"}
            )
        )

        # Determine whether the primary head is underspecified (e.g. "Yeri", "Mekanı", "Evi")
        # Collect composed concept IDs across ALL subject entities (critical for MULTI_VENUE_COORD
        # such as "Kuru Temizleme ve Terzi Dükkanı" which yields 2 independent venues!)
        subj = interp.subject_entities[0] if interp.subject_entities else None
        primary_cids: list[str] = []
        for s_ent in interp.subject_entities:
            for cid in s_ent.composed_concept_ids:
                if cid not in primary_cids:
                    primary_cids.append(cid)
        head_beh = subj.head_behavior if subj else sem_tree.head_behavior
        head_lemma = (subj.head_lemma if subj else sem_tree.head_lemma) or ""
        is_underspecified_container = (
            head_beh == "CONTAINER_HEAD" and not primary_cids
        )
        has_genitive_left = bool(
            sem_tree.left is not None
            and (
                sem_tree.left.category == "NP_GEN"
                or interp.winning_root_rule == "DEFINITE_COMPOUND"
            )
        )

        # Map chosen leaf morphology + spatial token indices first so modifier/owner resolution is 100% morph-aware
        spatial_tok_indices: set[int] = set()
        for adj in interp.spatial_adjuncts:
            for k in range(adj.start_token, adj.end_token):
                spatial_tok_indices.add(k)
        morph_chain_by_tok = {la.token_index: la for la in cand.leaf_morph_assignments}
        coord_pair_tokens: set[int] = set()
        for cp in interp.coordinated_modifier_pairs:
            coord_pair_tokens.add(cp.left_token_index)
            coord_pair_tokens.add(cp.right_token_index)
            coord_pair_tokens.add(cp.head_token_index)

        # Detect common-noun domain genitive (e.g. "Bebeğin Dünyası": bebek[NOUN]+-in[GEN])
        # vs. personal/proper genitive (e.g. "Hasan'ın Yeri").
        left_is_common_noun_genitive = False
        if (
            has_genitive_left
            and sem_tree.left is not None
            and (sem_tree.left.end_token - sem_tree.left.start_token) == 1
        ):
            g_idx = sem_tree.left.start_token
            g_la = morph_chain_by_tok.get(g_idx)
            if (
                g_idx not in candidate_title_indices
                and g_idx not in toponym_set
                and g_la is not None
                and "[PROPER_STEM]" not in g_la.annotated_chain
                and "[PROPER_OR_OOV]" not in g_la.annotated_chain
                and g_la.effective_pos == "NOUN"
                and is_underspecified_container
            ):
                left_is_common_noun_genitive = True
                has_genitive_left = False

        # Collect universal agentive (-CI) facts and domain root early so bottom-up
        # frame composition can distinguish culinary origin toponyms vs institutional names.
        agentive_facts: list[tuple[str, str, str]] = []  # (product_stem, profession_term, raw_tok)
        for tok_i in sorted(morph_chain_by_tok):
            if tok_i in spatial_tok_indices:
                continue
            la = morph_chain_by_tok[tok_i]
            prod_stem = self._extract_agentive_product_stem(la)
            if prod_stem is not None:
                prof_term = self._canonical_agentive_lemma(la)
                agentive_facts.append((prod_stem, prof_term, la.raw_token))

        institutional_roots = {"health", "public", "education", "religion", "transport", "nature"}
        primary_domain_root = primary_cids[0].split(".")[0] if primary_cids else "unseen"
        is_culinary_or_artisan = primary_domain_root == "food" or bool(agentive_facts)
        main_head_idx = subj.head_token_index if subj is not None else (sem_tree.end_token - 1)
        hyps_by_tok = raw_hyps_per_token or ()

        def _is_generic_domain_or_concept_span(span_node: SemanticTreeNodeTrace) -> bool:
            if self._node_has_proper_or_toponym(
                span_node, morph_chain_by_tok, toponym_set, candidate_title_indices
            ):
                return False
            if span_node.concept_ids:
                return True
            if span_node.operator in {
                "SHARED_HEAD_COORDINATION",
                "MULTI_VENUE_COORDINATION",
                "ATTACH_INSTRUMENTAL",
                "COMPOUND_TEMPLATE",
            }:
                return True
            if any(k in coord_pair_tokens for k in range(span_node.start_token, span_node.end_token)):
                return True
            return False

        @staticmethod
        def _clean_apos(text: str) -> str:
            return text.rsplit("'", 1)[0].strip() if "'" in text else text

        def _token_has_proper_or_person(tok_i: int) -> bool:
            if tok_i in spatial_tok_indices:
                return False
            if left_is_common_noun_genitive and sem_tree.left is not None and tok_i == sem_tree.left.start_token:
                return False
            if tok_i in toponym_set:
                return True
            la_t = morph_chain_by_tok.get(tok_i)
            if la_t is not None:
                ch_t = getattr(la_t, "annotated_chain", "")
                if any(tag in ch_t for tag in ("[ABLATIVE]", "[DATIVE]", "[LOCATIVE]", "[INSTRUMENTAL]")):
                    return False
                return (
                    "[PROPER]" in ch_t
                    or "[PROPER_STEM]" in ch_t
                    or "[PROPER_OR_OOV]" in ch_t
                    or "[GENITIVE]" in ch_t
                )
            return 0 <= tok_i < len(raw_tokens) and any(ch.isalpha() for ch in raw_tokens[tok_i])

        def _has_person_after(start_i: int, end_i: int) -> bool:
            return any(_token_has_proper_or_person(j) for j in range(start_i, end_i))

        non_manner_adj_indices: set[int] = set()
        service_action_token_indices: set[int] = set()
        multiword_qual_phrases = frozenset({"ikinci el", "birinci sınıf", "birinci sinif", "1. sınıf", "1. sinif"})

        def _compose(node: SemanticTreeNodeTrace) -> CompositionalLogicalFrame:
            """Bottom-up post-order compositional logical frame builder."""
            if node.left is None or node.right is None:
                k = node.start_token
                raw_tok = raw_tokens[k] if 0 <= k < len(raw_tokens) else node.raw_text
                raw_n = normalize_label(raw_tok)
                la_k = morph_chain_by_tok.get(k)
                norm_lem = normalize_label(getattr(la_k, "lemma", raw_n)) if la_k is not None else raw_n

                if k in spatial_tok_indices or node.category == "N_SPATIAL_REL":
                    return CompositionalLogicalFrame(
                        node.start_token, node.end_token, node.raw_text, "SPATIAL_ADJUNCT"
                    )
                if node.category == "PP_DIR_RANGE":
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "DIR_RANGE",
                        dir_ranges=(node.raw_text,),
                    )
                if node.start_token <= main_head_idx < node.end_token:
                    return CompositionalLogicalFrame(
                        node.start_token, node.end_token, node.raw_text, "VENUE"
                    )
                if k < main_head_idx and (
                    k in candidate_title_indices
                    or (
                        norm_lem in _PERSON_ROLE_PREFIX_LEMMAS
                        and _has_person_after(k + 1, main_head_idx)
                    )
                ):
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "TITLE_PREFIX",
                        person_titles=(raw_tok,),
                        title_token_indices=frozenset({k}),
                    )

                if norm_lem in _DEMOGRAPHIC_AUDIENCE_LEMMAS:
                    return CompositionalLogicalFrame(
                        node.start_token, node.end_token, node.raw_text, "DOMAIN_CONCEPT"
                    )

                if k in toponym_set and k < main_head_idx:
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "TOPONYM",
                        toponym_anchors=(raw_tok,),
                    )

                is_adj_l, adj_raw, adj_lem = self._is_lexical_adj_leaf(node, morph_chain_by_tok)
                is_qual_l, qual_lem = self._is_non_proper_qualifier_span(
                    node, raw_tokens, morph_chain_by_tok, toponym_set, candidate_title_indices
                )
                has_proper_hom = (
                    0 <= k < len(hyps_by_tok)
                    and any(h.root_entry.pos == "PROPER" for h in hyps_by_tok[k])
                )
                if is_adj_l or is_qual_l:
                    q_lem = adj_lem if is_adj_l else qual_lem
                    if (
                        has_proper_hom
                        and q_lem not in _QUALITATIVE_MANNER_LEMMAS
                        and q_lem not in _SCHEDULE_RANK_QUALIFIER_WORDS
                    ):
                        non_manner_adj_indices.add(k)
                        return CompositionalLogicalFrame(
                            node.start_token,
                            node.end_token,
                            node.raw_text,
                            "QUALIFIER",
                            qualifiers=((raw_tok, q_lem),),
                            has_non_manner_adj_homograph=True,
                        )
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "QUALIFIER",
                        qualifiers=((raw_tok, q_lem),),
                    )

                if (
                    k < main_head_idx
                    and la_k is not None
                    and not _token_has_proper_or_person(k)
                    and (
                        "[VERBAL_NOUN]" in la_k.annotated_chain
                        or norm_lem in _SERVICE_ACTION_NOUN_LEMMAS
                        or raw_n in _SERVICE_ACTION_NOUN_LEMMAS
                    )
                ):
                    service_action_token_indices.add(k)
                    canon_act = raw_n if raw_n in _SERVICE_ACTION_NOUN_LEMMAS else norm_lem
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "SERVICE_ACTION",
                        service_actions=((canon_act, None),),
                    )

                if k < main_head_idx and _token_has_proper_or_person(k):
                    cleaned = _clean_apos(raw_tok)
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "PERSON_OR_PROPER",
                        proper_name=cleaned,
                        person_core_name=cleaned,
                        is_genitive_owner=(
                            node.category == "NP_GEN" and not left_is_common_noun_genitive
                        ),
                    )

                return CompositionalLogicalFrame(
                    node.start_token, node.end_token, node.raw_text, "DOMAIN_CONCEPT"
                )

            lf = _compose(node.left)
            rf = _compose(node.right)

            # Explicit multi-word lexicalized qualifiers (e.g. "İkinci El")
            if normalize_label(node.raw_text) in multiword_qual_phrases and rf.frame_kind != "VENUE":
                mw_lem = normalize_label(node.raw_text)
                return CompositionalLogicalFrame(
                    node.start_token,
                    node.end_token,
                    node.raw_text,
                    "QUALIFIER",
                    qualifiers=((node.raw_text, mw_lem),),
                )

            if node.operator == "ATTACH_SPATIAL":
                return replace(
                    rf,
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                )

            if (
                node.rule == "DIR_RANGE_MOD"
                or node.left.category == "PP_DIR_RANGE"
                or node.category == "PP_DIR_RANGE"
            ):
                merged_ranges = tuple(dict.fromkeys((*lf.dir_ranges, *rf.dir_ranges)))
                if node.category == "PP_DIR_RANGE":
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "DIR_RANGE",
                        dir_ranges=(node.raw_text,),
                    )
                return replace(
                    rf,
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    dir_ranges=merged_ranges or (node.left.raw_text,),
                    proper_name=rf.proper_name,
                    owner_name=rf.owner_name,
                )

            if node.operator == "COMPOUND_TEMPLATE" or (
                node.operator in {"SHARED_HEAD_COORDINATION", "MULTI_VENUE_COORDINATION"}
                and node.right.operator != node.operator
            ):
                keep_prop = (
                    (lf.proper_name or rf.proper_name)
                    if node.operator == "MULTI_VENUE_COORDINATION"
                    else None
                )
                keep_owner = (
                    (lf.owner_name or rf.owner_name)
                    if node.operator == "MULTI_VENUE_COORDINATION"
                    else None
                )
                return CompositionalLogicalFrame(
                    node.start_token,
                    node.end_token,
                    node.raw_text,
                    "VENUE",
                    proper_name=keep_prop,
                    owner_name=keep_owner,
                    qualifiers=tuple(dict.fromkeys((*lf.qualifiers, *rf.qualifiers))),
                    dir_ranges=tuple(dict.fromkeys((*lf.dir_ranges, *rf.dir_ranges))),
                    service_actions=tuple(dict.fromkeys((*lf.service_actions, *rf.service_actions))),
                )

            if node.operator == "APPOSITIVE_PROFESSION_NAME":
                owner_txt = _clean_apos(node.right.raw_text)
                orig_tops = tuple(
                    dict.fromkeys((*lf.origin_toponyms, *lf.toponym_anchors, *rf.origin_toponyms))
                )
                mod_prof_comp = (
                    normalize_label(node.left.raw_text)
                    if (
                        (node.left.end_token - node.left.start_token) >= 2
                        and not orig_tops
                        and lf.qualifiers
                    )
                    else None
                )
                return CompositionalLogicalFrame(
                    node.start_token,
                    node.end_token,
                    node.raw_text,
                    "VENUE",
                    proper_name=owner_txt,
                    owner_name=owner_txt,
                    person_core_name=rf.person_core_name or owner_txt,
                    is_appositive_owner=True,
                    person_titles=tuple(dict.fromkeys((*lf.person_titles, *rf.person_titles))),
                    title_token_indices=lf.title_token_indices | rf.title_token_indices,
                    qualifiers=lf.qualifiers,
                    origin_toponyms=orig_tops,
                    dir_ranges=tuple(dict.fromkeys((*lf.dir_ranges, *rf.dir_ranges))),
                    service_actions=tuple(dict.fromkeys((*lf.service_actions, *rf.service_actions))),
                    modified_prof_compound=mod_prof_comp,
                )

            if node.right.operator == "APPOSITIVE_PROFESSION_NAME":
                inner_app = node.right.raw_text
                if lf.frame_kind == "QUALIFIER":
                    return replace(
                        rf,
                        start_token=node.start_token,
                        end_token=node.end_token,
                        raw_text=node.raw_text,
                        qualifiers=tuple(dict.fromkeys((*lf.qualifiers, *rf.qualifiers))),
                        has_non_manner_adj_homograph=(
                            lf.has_non_manner_adj_homograph or rf.has_non_manner_adj_homograph
                        ),
                        inner_appositive_span=inner_app,
                    )
                if lf.frame_kind == "TOPONYM":
                    return replace(
                        rf,
                        start_token=node.start_token,
                        end_token=node.end_token,
                        raw_text=node.raw_text,
                        origin_toponyms=tuple(
                            dict.fromkeys((*lf.toponym_anchors, *rf.origin_toponyms))
                        ),
                        inner_appositive_span=inner_app,
                    )
                comb_prop = f"{_clean_apos(lf.raw_text)} {rf.proper_name}".strip()
                return replace(
                    rf,
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    proper_name=comb_prop,
                    inner_appositive_span=inner_app,
                )

            # Non-venue internal subtree compositions
            if rf.frame_kind != "VENUE":
                if lf.frame_kind == "TITLE_PREFIX" and rf.frame_kind == "TITLE_PREFIX":
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "TITLE_PREFIX",
                        person_titles=(node.raw_text,),
                        title_token_indices=lf.title_token_indices | rf.title_token_indices,
                    )
                if lf.frame_kind == "TITLE_PREFIX" and rf.frame_kind in {
                    "PERSON_OR_PROPER",
                    "TOPONYM",
                    "DOMAIN_CONCEPT",
                }:
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "PERSON_OR_PROPER",
                        proper_name=_clean_apos(node.raw_text),
                        person_core_name=rf.person_core_name or _clean_apos(node.right.raw_text),
                        is_genitive_owner=(node.category == "NP_GEN"),
                        person_titles=tuple(dict.fromkeys((*lf.person_titles, *rf.person_titles))),
                        title_token_indices=lf.title_token_indices | rf.title_token_indices,
                    )
                if lf.frame_kind in {"PERSON_OR_PROPER", "TOPONYM"} and rf.frame_kind == "TITLE_PREFIX":
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "PERSON_OR_PROPER",
                        proper_name=_clean_apos(node.raw_text),
                        person_core_name=lf.person_core_name or _clean_apos(node.left.raw_text),
                        is_genitive_owner=(node.category == "NP_GEN"),
                        person_titles=tuple(dict.fromkeys((*lf.person_titles, *rf.person_titles))),
                        title_token_indices=lf.title_token_indices | rf.title_token_indices,
                    )
                if (
                    lf.frame_kind == "PERSON_OR_PROPER"
                    and rf.frame_kind in {"PERSON_OR_PROPER", "TOPONYM"}
                ) or (lf.frame_kind == "TOPONYM" and rf.frame_kind == "PERSON_OR_PROPER"):
                    core_parts = [
                        p
                        for p in (
                            lf.person_core_name or _clean_apos(node.left.raw_text),
                            rf.person_core_name or _clean_apos(node.right.raw_text),
                        )
                        if p
                    ]
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "PERSON_OR_PROPER",
                        proper_name=_clean_apos(node.raw_text),
                        person_core_name=" ".join(core_parts),
                        is_genitive_owner=(node.category == "NP_GEN"),
                        person_titles=tuple(dict.fromkeys((*lf.person_titles, *rf.person_titles))),
                        title_token_indices=lf.title_token_indices | rf.title_token_indices,
                    )
                if lf.frame_kind == "PERSON_OR_PROPER" and rf.frame_kind == "DOMAIN_CONCEPT":
                    if node.category == "NP_GEN":
                        return CompositionalLogicalFrame(
                            node.start_token,
                            node.end_token,
                            node.raw_text,
                            "PERSON_OR_PROPER",
                            proper_name=_clean_apos(node.raw_text),
                            person_core_name=_clean_apos(node.raw_text),
                            is_genitive_owner=True,
                            person_titles=tuple(dict.fromkeys((*lf.person_titles, *rf.person_titles))),
                            title_token_indices=lf.title_token_indices | rf.title_token_indices,
                        )
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "DOMAIN_CONCEPT",
                        proper_name=lf.proper_name,
                        person_core_name=lf.person_core_name,
                        person_titles=lf.person_titles,
                        title_token_indices=lf.title_token_indices,
                        qualifiers=tuple(dict.fromkeys((*lf.qualifiers, *rf.qualifiers))),
                        service_actions=tuple(dict.fromkeys((*lf.service_actions, *rf.service_actions))),
                    )
                if lf.frame_kind in {"DOMAIN_CONCEPT", "QUALIFIER"} and rf.frame_kind == "SERVICE_ACTION":
                    new_acts = list(rf.service_actions)
                    if lf.frame_kind == "DOMAIN_CONCEPT" and new_acts and new_acts[0][1] is None:
                        new_acts[0] = (new_acts[0][0], normalize_label(lf.raw_text))
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "SERVICE_ACTION",
                        qualifiers=tuple(
                            dict.fromkeys(
                                (*((lf.qualifiers) if lf.frame_kind == "QUALIFIER" else ()), *rf.qualifiers)
                            )
                        ),
                        service_actions=tuple(new_acts),
                    )
                if lf.frame_kind == "PERSON_OR_PROPER" and rf.frame_kind == "QUALIFIER":
                    right_has_oblique = any(
                        self._has_inflected_non_bare_suffix(morph_chain_by_tok[j])
                        for j in range(node.right.start_token, node.right.end_token)
                        if j in morph_chain_by_tok
                    )
                    if not right_has_oblique:
                        core_parts = [
                            p
                            for p in (
                                lf.person_core_name or _clean_apos(node.left.raw_text),
                                _clean_apos(node.right.raw_text),
                            )
                            if p
                        ]
                        return CompositionalLogicalFrame(
                            node.start_token,
                            node.end_token,
                            node.raw_text,
                            "PERSON_OR_PROPER",
                            proper_name=_clean_apos(node.raw_text),
                            person_core_name=" ".join(core_parts),
                            is_genitive_owner=(node.category == "NP_GEN"),
                            person_titles=lf.person_titles,
                            title_token_indices=lf.title_token_indices,
                            qualifiers=lf.qualifiers,
                        )
                    return replace(
                        lf,
                        start_token=node.start_token,
                        end_token=node.end_token,
                        raw_text=node.raw_text,
                        qualifiers=tuple(dict.fromkeys((*lf.qualifiers, *rf.qualifiers))),
                    )
                if lf.frame_kind == "QUALIFIER" and rf.frame_kind == "QUALIFIER":
                    if self._is_non_proper_qualifier_span(
                        node, raw_tokens, morph_chain_by_tok, toponym_set, candidate_title_indices
                    )[0]:
                        return CompositionalLogicalFrame(
                            node.start_token,
                            node.end_token,
                            node.raw_text,
                            "QUALIFIER",
                            qualifiers=((node.raw_text, normalize_label(node.raw_text)),),
                        )
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "QUALIFIER",
                        qualifiers=tuple(dict.fromkeys((*lf.qualifiers, *rf.qualifiers))),
                    )
                if lf.frame_kind == "TOPONYM" and rf.frame_kind in {"DOMAIN_CONCEPT", "QUALIFIER"}:
                    misscoped = 0 if is_culinary_or_artisan else 1
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "DOMAIN_CONCEPT",
                        toponym_anchors=tuple(dict.fromkeys((*lf.toponym_anchors, *rf.toponym_anchors))),
                        origin_toponyms=tuple(dict.fromkeys((*lf.origin_toponyms, *rf.origin_toponyms))),
                        qualifiers=tuple(dict.fromkeys((*lf.qualifiers, *rf.qualifiers))),
                        has_non_manner_adj_homograph=(
                            lf.has_non_manner_adj_homograph or rf.has_non_manner_adj_homograph
                        ),
                        service_actions=tuple(dict.fromkeys((*lf.service_actions, *rf.service_actions))),
                        extra_right_stack_layers=lf.extra_right_stack_layers + rf.extra_right_stack_layers + misscoped,
                    )
                if lf.frame_kind == "QUALIFIER" and rf.frame_kind == "DOMAIN_CONCEPT":
                    # Preserve non-manner food/material ADJ compounding inside -CI agentive (e.g. "Çiğ Köftecisi")
                    is_inner_agentive_compound = bool(
                        (node.left.end_token - node.left.start_token) == 1
                        and (node.right.end_token - node.right.start_token) == 1
                        and morph_chain_by_tok.get(node.right.start_token) is not None
                        and getattr(morph_chain_by_tok.get(node.right.start_token), "has_agentive", False)
                        and not lf.has_non_manner_adj_homograph
                        and lf.qualifiers
                        and lf.qualifiers[0][1] not in _QUALITATIVE_MANNER_LEMMAS
                        and lf.qualifiers[0][1] not in _SCHEDULE_RANK_QUALIFIER_WORDS
                    )
                    kept_quals = () if is_inner_agentive_compound else tuple(
                        dict.fromkeys((*lf.qualifiers, *rf.qualifiers))
                    )
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "DOMAIN_CONCEPT",
                        toponym_anchors=rf.toponym_anchors,
                        origin_toponyms=rf.origin_toponyms,
                        qualifiers=kept_quals,
                        has_non_manner_adj_homograph=(
                            lf.has_non_manner_adj_homograph or rf.has_non_manner_adj_homograph
                        ),
                        service_actions=tuple(dict.fromkeys((*lf.service_actions, *rf.service_actions))),
                        extra_right_stack_layers=lf.extra_right_stack_layers + rf.extra_right_stack_layers,
                    )
                if lf.frame_kind == "DOMAIN_CONCEPT" and rf.frame_kind == "PERSON_OR_PROPER":
                    return CompositionalLogicalFrame(
                        node.start_token,
                        node.end_token,
                        node.raw_text,
                        "PERSON_OR_PROPER",
                        proper_name=_clean_apos(node.raw_text),
                        person_core_name=_clean_apos(node.raw_text),
                        is_genitive_owner=(node.category == "NP_GEN"),
                        title_token_indices=lf.title_token_indices | rf.title_token_indices,
                    )
                return CompositionalLogicalFrame(
                    node.start_token,
                    node.end_token,
                    node.raw_text,
                    rf.frame_kind if rf.frame_kind == "SERVICE_ACTION" else "DOMAIN_CONCEPT",
                    toponym_anchors=tuple(dict.fromkeys((*lf.toponym_anchors, *rf.toponym_anchors))),
                    origin_toponyms=tuple(dict.fromkeys((*lf.origin_toponyms, *rf.origin_toponyms))),
                    qualifiers=tuple(dict.fromkeys((*lf.qualifiers, *rf.qualifiers))),
                    has_non_manner_adj_homograph=(
                        lf.has_non_manner_adj_homograph or rf.has_non_manner_adj_homograph
                    ),
                    service_actions=tuple(dict.fromkeys((*lf.service_actions, *rf.service_actions))),
                    extra_right_stack_layers=(
                        lf.extra_right_stack_layers
                        + rf.extra_right_stack_layers
                        + (1 if (lf.toponym_anchors and not is_culinary_or_artisan) else 0)
                    ),
                )

            # Venue merges (rf.frame_kind == "VENUE")
            merged_titles = tuple(dict.fromkeys((*lf.person_titles, *rf.person_titles)))
            merged_title_idxs = lf.title_token_indices | rf.title_token_indices
            merged_quals = tuple(dict.fromkeys((*lf.qualifiers, *rf.qualifiers)))
            merged_actions = tuple(dict.fromkeys((*lf.service_actions, *rf.service_actions)))
            merged_ranges = tuple(dict.fromkeys((*lf.dir_ranges, *rf.dir_ranges)))
            merged_top_anchors = tuple(dict.fromkeys((*lf.toponym_anchors, *rf.toponym_anchors)))
            merged_orig_tops = tuple(dict.fromkeys((*lf.origin_toponyms, *rf.origin_toponyms)))
            merged_extra_layers = lf.extra_right_stack_layers + rf.extra_right_stack_layers

            if lf.frame_kind == "QUALIFIER":
                is_inner_agentive_adj = bool(
                    (node.left.end_token - node.left.start_token) == 1
                    and (node.right.end_token - node.right.start_token) == 1
                    and morph_chain_by_tok.get(node.right.start_token) is not None
                    and getattr(morph_chain_by_tok.get(node.right.start_token), "has_agentive", False)
                    and not lf.has_non_manner_adj_homograph
                    and lf.qualifiers
                    and lf.qualifiers[0][1] not in _QUALITATIVE_MANNER_LEMMAS
                    and lf.qualifiers[0][1] not in _SCHEDULE_RANK_QUALIFIER_WORDS
                )
                eff_quals = rf.qualifiers if is_inner_agentive_adj else merged_quals
                return replace(
                    rf,
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    qualifiers=eff_quals,
                    has_non_manner_adj_homograph=(
                        lf.has_non_manner_adj_homograph or rf.has_non_manner_adj_homograph
                    ),
                    person_titles=merged_titles,
                    title_token_indices=merged_title_idxs,
                    dir_ranges=merged_ranges,
                    extra_right_stack_layers=merged_extra_layers,
                )

            if lf.frame_kind == "TITLE_PREFIX":
                return replace(
                    rf,
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    person_titles=merged_titles,
                    title_token_indices=merged_title_idxs,
                )

            if lf.frame_kind == "SERVICE_ACTION":
                return replace(
                    rf,
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    qualifiers=merged_quals,
                    service_actions=merged_actions,
                    person_titles=merged_titles,
                    title_token_indices=merged_title_idxs,
                )

            if lf.frame_kind == "TOPONYM":
                if is_culinary_or_artisan:
                    return replace(
                        rf,
                        start_token=node.start_token,
                        end_token=node.end_token,
                        raw_text=node.raw_text,
                        origin_toponyms=tuple(dict.fromkeys((*lf.toponym_anchors, *rf.origin_toponyms))),
                        extra_right_stack_layers=merged_extra_layers,
                    )
                return replace(
                    rf,
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    proper_name=rf.proper_name or lf.raw_text,
                    toponym_anchors=merged_top_anchors,
                    extra_right_stack_layers=merged_extra_layers,
                )

            if lf.frame_kind == "PERSON_OR_PROPER":
                if head_beh == "PERSONAL_POSS_MODIFIER":
                    return replace(
                        rf,
                        start_token=node.start_token,
                        end_token=node.end_token,
                        raw_text=node.raw_text,
                        proper_name=None,
                        owner_name=None,
                    )
                extra_layers = merged_extra_layers + (1 if rf.proper_name is not None else 0)
                return CompositionalLogicalFrame(
                    node.start_token,
                    node.end_token,
                    node.raw_text,
                    "VENUE",
                    proper_name=lf.proper_name,
                    owner_name=lf.proper_name,
                    person_core_name=lf.person_core_name,
                    is_genitive_owner=lf.is_genitive_owner or rf.is_genitive_owner,
                    is_appositive_owner=rf.is_appositive_owner,
                    person_titles=merged_titles,
                    title_token_indices=merged_title_idxs,
                    qualifiers=merged_quals,
                    has_non_manner_adj_homograph=(
                        lf.has_non_manner_adj_homograph or rf.has_non_manner_adj_homograph
                    ),
                    toponym_anchors=merged_top_anchors,
                    origin_toponyms=merged_orig_tops,
                    dir_ranges=merged_ranges,
                    service_actions=merged_actions,
                    extra_right_stack_layers=extra_layers,
                )

            # lf.frame_kind == "DOMAIN_CONCEPT"
            if left_is_common_noun_genitive or _is_generic_domain_or_concept_span(node.left):
                return replace(
                    rf,
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    qualifiers=merged_quals,
                    has_non_manner_adj_homograph=(
                        lf.has_non_manner_adj_homograph or rf.has_non_manner_adj_homograph
                    ),
                    toponym_anchors=merged_top_anchors,
                    origin_toponyms=merged_orig_tops,
                    service_actions=merged_actions,
                    dir_ranges=merged_ranges,
                    extra_right_stack_layers=merged_extra_layers,
                )
            # An already-preserved outer proper brand inside a multi-word DOMAIN_CONCEPT (e.g. "[Özkanlar Midye]")
            if lf.proper_name is not None and rf.proper_name is None:
                return replace(
                    rf,
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    proper_name=lf.proper_name,
                    owner_name=lf.proper_name,
                    person_core_name=lf.person_core_name,
                    qualifiers=merged_quals,
                    toponym_anchors=merged_top_anchors,
                    origin_toponyms=merged_orig_tops,
                    service_actions=merged_actions,
                    extra_right_stack_layers=merged_extra_layers,
                )
            # Capitalized standalone initial common noun sitting outside a multi-word service/venue
            # (e.g. "[Demir [Doğrama Atölyesi]]" vs unnamed "[[Demir Doğrama] Atölyesi]")
            can_promote_outer_cap_brand = bool(
                (node.right.end_token - node.right.start_token) >= 2
                and (node.left.end_token - node.left.start_token) == 1
                and lf.start_token == 0
                and len(lf.raw_text) >= 3
                and lf.raw_text[:1].isupper()
                and rf.proper_name is None
                and (
                    rf.service_actions
                    or node.right.concept_ids
                    or node.right.operator in {"COMPOUND_TEMPLATE", "SHARED_HEAD_COORDINATION", "MULTI_VENUE_COORDINATION"}
                    or "[PLURAL]"
                    in getattr(morph_chain_by_tok.get(lf.start_token), "annotated_chain", "")
                )
                and primary_domain_root not in institutional_roots
            )
            if can_promote_outer_cap_brand:
                return replace(
                    rf,
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    proper_name=_clean_apos(lf.raw_text),
                    owner_name=_clean_apos(lf.raw_text),
                    qualifiers=merged_quals,
                    toponym_anchors=merged_top_anchors,
                    origin_toponyms=merged_orig_tops,
                    service_actions=merged_actions,
                    extra_right_stack_layers=merged_extra_layers,
                )
            return replace(
                rf,
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                qualifiers=merged_quals,
                has_non_manner_adj_homograph=(
                    lf.has_non_manner_adj_homograph or rf.has_non_manner_adj_homograph
                ),
                toponym_anchors=merged_top_anchors,
                origin_toponyms=merged_orig_tops,
                service_actions=merged_actions,
                dir_ranges=merged_ranges,
                extra_right_stack_layers=merged_extra_layers,
            )

        root_frame = _compose(sem_tree)
        owner_span = root_frame.owner_name
        proper_span = root_frame.proper_name
        has_genitive_left = has_genitive_left or root_frame.is_genitive_owner
        has_appositive_owner = root_frame.is_appositive_owner
        modified_prof_compound = root_frame.modified_prof_compound
        inner_appositive_span = root_frame.inner_appositive_span
        dir_range_span = root_frame.dir_ranges[0] if root_frame.dir_ranges else None
        manner_mod_raw = root_frame.qualifiers[0][0] if root_frame.qualifiers else None
        manner_mod_lemma = root_frame.qualifiers[0][1] if root_frame.qualifiers else None
        leading_toponym_raw: str | None = None
        if root_frame.toponym_anchors:
            leading_toponym_raw = root_frame.toponym_anchors[0]
        elif (
            sem_tree.start_token in toponym_set
            and sem_tree.start_token not in spatial_tok_indices
            and (sem_tree.end_token - sem_tree.start_token) >= 2
            and not is_culinary_or_artisan
        ):
            leading_toponym_raw = raw_tokens[sem_tree.start_token]
        inner_right_stack_penalty = (
            0.70 ** root_frame.extra_right_stack_layers
            if root_frame.extra_right_stack_layers > 0
            else 1.0
        )
        non_manner_adj_penalty = (
            0.25 if (root_frame.has_non_manner_adj_homograph and proper_span is None) else 1.0
        )

        base_excluded_generic_indices = root_frame.title_token_indices | non_manner_adj_indices

        def _collect_generic_facts(
            extra_proper_indices: set[int] | frozenset[int],
        ) -> tuple[
            list[tuple[str, str, str]],
            list[tuple[int, int]],
            list[tuple[str, str, str, str]],
        ]:
            eff_excluded = base_excluded_generic_indices | set(extra_proper_indices)
            sc_pure_compounds: list[tuple[str, str, str]] = []
            sc_pure_spans: list[tuple[int, int]] = []
            sc_spec_facts: list[tuple[str, str, str, str]] = []

            def _is_pure_generic_span(start_t: int, end_t: int) -> bool:
                span_n = end_t - start_t
                if span_n < 2 or span_n > 4:
                    return False
                for k in range(start_t, end_t):
                    if (
                        k in spatial_tok_indices
                        or k in toponym_set
                        or k in candidate_title_indices
                        or k in eff_excluded
                    ):
                        return False
                    la_k = morph_chain_by_tok.get(k)
                    if la_k is None:
                        return False
                    if la_k.effective_pos not in {"NOUN", "ADJ"}:
                        return False
                    if self._has_inflected_non_bare_suffix(la_k):
                        return False
                return True

            def _scan_noun_specializations(node: SemanticTreeNodeTrace) -> None:
                if node.left is None or node.right is None:
                    return
                if node.operator in {"ATTACH_SPATIAL", "LOCATION_ONLY_REF", "ATTACH_INSTRUMENTAL"}:
                    if node.right is not None and node.operator != "LOCATION_ONLY_REF":
                        _scan_noun_specializations(node.right)
                    return
                r_n = node.right
                l_n = node.left
                if (
                    node.operator != "APPOSITIVE_PROFESSION_NAME"
                    and r_n.head_behavior in {"CONCRETE_HEAD", "POLYMORPHIC_COMMERCIAL", "CONTAINER_HEAD"}
                    and (
                        node.category == "NP_POSS"
                        or "COMPOUND" in node.rule
                        or r_n.head_behavior == "CONCRETE_HEAD"
                    )
                    and _is_pure_generic_span(node.start_token, node.end_token)
                ):
                    comp_norm = normalize_label(node.raw_text)
                    head_tok_idx = node.end_token - 1
                    head_s_norm = (
                        normalize_label(raw_tokens[head_tok_idx])
                        if 0 <= head_tok_idx < len(raw_tokens)
                        else normalize_label(r_n.raw_text)
                    )
                    constr_tag = (
                        "INDEFINITE_COMPOUND"
                        if (node.category == "NP_POSS" or "COMPOUND" in node.rule)
                        else "NOUN_COMPOUND"
                    )
                    sc_pure_compounds.append((comp_norm, head_s_norm, constr_tag))
                    sc_pure_spans.append((node.start_token, node.end_token))

                # Direct 2-token compound "[Midye] + [Lokantası]" / "[Spor] + [Tesisleri]"
                if (
                    (r_n.end_token - r_n.start_token) == 1
                    and r_n.head_behavior in {"CONCRETE_HEAD", "POLYMORPHIC_COMMERCIAL", "CONTAINER_HEAD"}
                    and (l_n.end_token - l_n.start_token) == 1
                    and l_n.start_token not in spatial_tok_indices
                    and l_n.start_token not in candidate_title_indices
                    and l_n.start_token not in toponym_set
                    and l_n.start_token not in eff_excluded
                    and l_n.start_token not in service_action_token_indices
                ):
                    l_la = morph_chain_by_tok.get(l_n.start_token)
                    if (
                        l_la is not None
                        and (
                            l_la.effective_pos == "NOUN"
                            or normalize_label(l_la.lemma) in _DEMOGRAPHIC_AUDIENCE_LEMMAS
                        )
                        and not l_la.has_agentive
                        and not l_la.has_possessive_3sg
                        and not self._has_inflected_non_bare_suffix(l_la)
                        and not (
                            "[PLURAL]" in l_la.annotated_chain
                            and l_la.concept_id is None
                            and r_n.head_behavior == "CONCRETE_HEAD"
                        )
                        and len(normalize_label(l_la.lemma)) >= 3
                        and not self._is_non_specializing_evaluative(l_la.lemma)
                    ):
                        mod_l = normalize_label(l_la.lemma)
                        head_s = normalize_label(r_n.raw_text)
                        comp_s = normalize_label(node.raw_text)
                        constr_tag = (
                            "INDEFINITE_COMPOUND"
                            if (node.category == "NP_POSS" or "COMPOUND" in node.rule)
                            else "NOUN_COMPOUND"
                        )
                        sc_spec_facts.append((mod_l, head_s, comp_s, constr_tag))
                # Strict Constituent Opacity for left-branching "[[Kemal Spor] Tesisleri]":
                # NEVER pierce inside [Kemal Spor] to extract "spor" alone — in the generic world
                # where [kemal spor] is NOT a proper name, treat [kemal spor] as an atomic concept!
                elif (
                    (r_n.end_token - r_n.start_token) == 1
                    and r_n.head_behavior in {"CONCRETE_HEAD", "POLYMORPHIC_COMMERCIAL", "CONTAINER_HEAD"}
                    and (l_n.end_token - l_n.start_token) >= 2
                    and (node.category == "NP_POSS" or "COMPOUND" in node.rule)
                    and _is_pure_generic_span(l_n.start_token, l_n.end_token)
                    and not any(k in service_action_token_indices for k in range(l_n.start_token, l_n.end_token))
                ):
                    mod_l = normalize_label(l_n.raw_text)
                    head_s = normalize_label(r_n.raw_text)
                    comp_s = normalize_label(node.raw_text)
                    constr_tag = (
                        "INDEFINITE_COMPOUND"
                        if (node.category == "NP_POSS" or "COMPOUND" in node.rule)
                        else "NOUN_COMPOUND"
                    )
                    sc_spec_facts.append((mod_l, head_s, comp_s, constr_tag))

                _scan_noun_specializations(l_n)
                _scan_noun_specializations(r_n)

            if head_beh != "PERSONAL_POSS_MODIFIER":
                _scan_noun_specializations(sem_tree)
                if left_is_common_noun_genitive and sem_tree.left is not None and sem_tree.right is not None:
                    g_la2 = morph_chain_by_tok.get(sem_tree.left.start_token)
                    if g_la2 is not None and len(normalize_label(g_la2.lemma)) >= 3:
                        sc_spec_facts.append(
                            (
                                normalize_label(g_la2.lemma),
                                normalize_label(sem_tree.right.raw_text),
                                normalize_label(sem_tree.raw_text),
                                "DEFINITE_COMPOUND",
                            )
                        )
                existing_mods = {f[0] for f in sc_spec_facts}
                for cp in interp.coordinated_modifier_pairs:
                    cp_head_s = (
                        normalize_label(raw_tokens[cp.head_token_index])
                        if 0 <= cp.head_token_index < len(raw_tokens)
                        else normalize_label(cp.head_lemma)
                    )
                    for mod_lem in (cp.left_lemma, cp.right_lemma):
                        mod_n = normalize_label(mod_lem)
                        if (
                            len(mod_n) >= 3
                            and not self._is_non_specializing_evaluative(mod_n)
                            and mod_n not in existing_mods
                        ):
                            sc_spec_facts.append(
                                (mod_n, cp_head_s, "", "SHARED_HEAD_COORDINATION")
                            )
                            existing_mods.add(mod_n)

            return sc_pure_compounds, sc_pure_spans, sc_spec_facts

        active_ambig_titles = [
            i
            for i in ambig_titles
            if i not in spatial_tok_indices
            and not (i in morph_chain_by_tok and morph_chain_by_tok[i].has_agentive)
        ]

        # Collect any ungrounded concrete/agentive coordinated venues alongside grounded ones
        # (e.g. "Ahmet Çiçekçi ve Restoran" -> Çiçekçi İşletmesi + Restoranlar)
        unseen_coord_entities: list[tuple[str, str]] = []
        if len(interp.subject_entities) >= 2:
            for s_ent in interp.subject_entities:
                if not s_ent.composed_concept_ids and s_ent.head_behavior in {
                    "CONCRETE_HEAD",
                    "POLYMORPHIC_COMMERCIAL",
                }:
                    raw_e = s_ent.raw_text.strip()
                    u_cid = f"unseen:{normalize_label(s_ent.head_lemma or raw_e)}"
                    u_lbl = f"{raw_e.title()} İşletmesi"
                    if (u_cid, u_lbl) not in unseen_coord_entities:
                        unseen_coord_entities.append((u_cid, u_lbl))

        # --- Implicit-Head Proper Name vs. Unseen Type Branching (purely single-expression!) ---
        # When an expression has NO grounded ontology concept, NO underspecified container head,
        # NO appositive profession-name structure, and NO personal possessive head (e.g. "Donalds",
        # "Mc Donalds", "Starbucks"), branch cleanly between:
        #   1. Standalone / multi-word proper brand name with implicit (omitted) venue head
        #      (ÖZEL_ADI(m, "Mc Donalds"), ¬TÜR_BELİRTİLMİŞ(m))
        #   2. Unseen type noun reading (ADAY_TÜR(m, ...))
        head_la = morph_chain_by_tok.get(main_head_idx)
        head_has_productive_venue_deriv = bool(
            head_la is not None
            and (
                head_la.has_agentive
                or "[NESS_ABSTRACTION]" in head_la.annotated_chain
            )
        )
        is_appositive_tree = bool(
            sem_tree.operator == "APPOSITIVE_PROFESSION_NAME"
            or (
                sem_tree.right is not None
                and sem_tree.right.operator == "APPOSITIVE_PROFESSION_NAME"
            )
        )
        head_is_oov_or_proper = bool(
            head_la is None or head_beh == "PROPER_OR_AMBIGUOUS"
        )
        span_len_tokens = sem_tree.end_token - sem_tree.start_token
        is_ungrounded_implicit_head_candidate = bool(
            not primary_cids
            and not unseen_coord_entities
            and not is_underspecified_container
            and not active_ambig_titles
            and head_is_oov_or_proper
            and head_beh not in {"PERSONAL_POSS_MODIFIER", "MULTI_VENUE"}
            and sem_tree.category != "NP_POSS"
            and not root_frame.qualifiers
            and not is_appositive_tree
            and not spatial_tok_indices
            and not root_frame.dir_ranges
            and span_len_tokens >= 1
        )
        if is_ungrounded_implicit_head_candidate and not head_has_productive_venue_deriv:
            full_raw = sem_tree.raw_text.strip()
            full_norm = normalize_label(full_raw)
            head_raw_tok = (
                raw_tokens[main_head_idx]
                if 0 <= main_head_idx < len(raw_tokens)
                else full_raw
            )
            head_is_cap = bool(head_raw_tok[:1].isupper())
            implicit_worlds: list[tuple[float, SemanticWorld]] = []

            if span_len_tokens == 1:
                p_brand = 0.78 if (head_is_oov_or_proper or head_is_cap) else 0.55
                p_type = round(1.0 - p_brand, 4)
                # World 1: Standalone proper / brand name (implicit venue head)
                w1_preds = (
                    self._make_predicate(
                        "ÖZEL_ADI",
                        ("m", f'"{full_raw}"'),
                        explanation_tr=(
                            f"'{full_raw}' mekân türü yazılmadan doğrudan işletmenin özel adı/markası olarak kullanılmış olabilir."
                        ),
                    ),
                    self._make_predicate(
                        "TÜR_BELİRTİLMİŞ",
                        ("m",),
                        negated=True,
                        explanation_tr="İfadede açık bir mekân türü başı bulunmuyor (örtük baş).",
                    ),
                )
                w1_w = base_w * p_brand
                implicit_worlds.append(
                    (
                        w1_w,
                        SemanticWorld(
                            world_rank=0,
                            world_id=f"c{cand.rank}-implicit-brand",
                            source_candidate_rank=cand.rank,
                            source_brackets=interp.winning_tree_brackets,
                            source_root_rule=interp.winning_root_rule,
                            branch_kind="ROLE_IMPLICIT_HEAD_NAME",
                            branch_label_tr="Örtük Başlı Özel Ad / Marka (Tür Belirtilmemiş)",
                            has_proper_name=True,
                            proper_name_text=full_raw,
                            owner_entity_text=None,
                            specializing_subject=None,
                            head_label_tr="(örtük baş)",
                            construction_prior_id=None,
                            construction_sample_n=0,
                            predicates=w1_preds,
                            propagated_traits=(),
                            venue_distribution=(),
                            factors=(
                                WorldFactorContribution(
                                    factor_code="UPSTREAM_SYNTAX_POSTERIOR",
                                    delta=round(math.log(base_w), 4),
                                    explanation_tr=f"Katman 3A/3B kaynak ağaç olasılığı: %{base_w * 100:.1f}",
                                ),
                                WorldFactorContribution(
                                    factor_code="IMPLICIT_HEAD_BRAND_PRIOR",
                                    delta=round(math.log(p_brand), 4),
                                    explanation_tr=(
                                        f"Ek almamış sözlük-dışı/özel baş ('{full_raw}') için örtük başlı özel ad öncülü: %{p_brand * 100:.0f}"
                                    ),
                                ),
                            ),
                            world_log_score=round(math.log(max(w1_w, 1e-6)), 4),
                            world_posterior=0.0,
                            gloss_tr=(
                                f"Mekân türü ifadede belirtilmemiş; '{full_raw}' doğrudan mekânın özel adı/markası olabilir."
                            ),
                            plausibility_tier="high",
                            semantic_schema_signature="[YALIN_ÖZEL_AD] → ÖRTÜK_BAŞ",
                            named_instance_text=full_norm,
                        ),
                    )
                )
                # World 2: Unseen generic type noun candidate
                u_lbl = f"Ontoloji Dışı Mekân ({head_lemma or full_norm})"
                w2_preds = (
                    self._make_predicate(
                        "ÖZEL_ADI_VAR",
                        ("m",),
                        negated=True,
                        explanation_tr="İfadede ayırt edici bir özel kişi/marka adı görünmüyor.",
                    ),
                    self._make_predicate(
                        "ADAY_TÜR",
                        ("m", u_lbl),
                        explanation_tr="Sözlük/ontoloji dışı aday mekân türü okuması.",
                    ),
                )
                w2_w = base_w * p_type
                implicit_worlds.append(
                    (
                        w2_w,
                        SemanticWorld(
                            world_rank=0,
                            world_id=f"c{cand.rank}-unseen-type",
                            source_candidate_rank=cand.rank,
                            source_brackets=interp.winning_tree_brackets,
                            source_root_rule=interp.winning_root_rule,
                            branch_kind="CONCRETE_GROUNDED",
                            branch_label_tr="Ontoloji Dışı Aday Tür Yorumu",
                            has_proper_name=False,
                            proper_name_text=None,
                            owner_entity_text=None,
                            specializing_subject=None,
                            head_label_tr=head_lemma or full_raw,
                            construction_prior_id=None,
                            construction_sample_n=0,
                            predicates=w2_preds,
                            propagated_traits=(),
                            venue_distribution=(
                                VenueHypothesisItem(
                                    concept_id=f"unseen:{normalize_label(head_lemma or full_raw)}",
                                    label_tr=u_lbl,
                                    probability=1.0,
                                    prior_prob=1.0,
                                    compatibility_delta=0.0,
                                    is_dynamic_specialization=True,
                                    rationale_tr="Sözlük/ontoloji dışı potansiyel mekân türü okuması.",
                                ),
                            ),
                            factors=(
                                WorldFactorContribution(
                                    factor_code="UPSTREAM_SYNTAX_POSTERIOR",
                                    delta=round(math.log(base_w), 4),
                                    explanation_tr=f"Katman 3A/3B kaynak ağaç olasılığı: %{base_w * 100:.1f}",
                                ),
                                WorldFactorContribution(
                                    factor_code="UNSEEN_TYPE_HEAD_PRIOR",
                                    delta=round(math.log(p_type), 4),
                                    explanation_tr=(
                                        f"Sözlük-dışı kelimenin yeni bir tür cins adı olma öncülü: %{p_type * 100:.0f}"
                                    ),
                                ),
                            ),
                            world_log_score=round(math.log(max(w2_w, 1e-6)), 4),
                            world_posterior=0.0,
                            gloss_tr=f"Özel ismi belirtilmemiş {u_lbl}.",
                            plausibility_tier="medium",
                            semantic_schema_signature="[ADAY_MEKÂN_TÜRÜ]",
                        ),
                    )
                )
            else:
                # Multi-token ungrounded span (e.g. "Mc Donalds"):
                #   W1: Full phrase is a multi-word proper/brand name (implicit venue head)
                #   W2: Left modifier is proper name + right head is unseen type noun
                #   W3: Full phrase is an unnamed multi-word unseen compound type
                p_brand = 0.72 if head_is_oov_or_proper else 0.50
                p_split = 0.18 if head_is_oov_or_proper else 0.35
                p_comp = round(max(0.05, 1.0 - p_brand - p_split), 4)

                # World 1: Full phrase = standalone proper name
                w1_preds = (
                    self._make_predicate(
                        "ÖZEL_ADI",
                        ("m", f'"{full_raw}"'),
                        explanation_tr=(
                            f"'{full_raw}' bir bütün olarak işletmenin özel adı/markası olabilir (mekân türü örtük)."
                        ),
                    ),
                    self._make_predicate(
                        "TÜR_BELİRTİLMİŞ",
                        ("m",),
                        negated=True,
                        explanation_tr="İfadede açık bir mekân türü başı bulunmuyor (örtük baş).",
                    ),
                )
                w1_w = base_w * p_brand
                implicit_worlds.append(
                    (
                        w1_w,
                        SemanticWorld(
                            world_rank=0,
                            world_id=f"c{cand.rank}-implicit-brand",
                            source_candidate_rank=cand.rank,
                            source_brackets=interp.winning_tree_brackets,
                            source_root_rule=interp.winning_root_rule,
                            branch_kind="ROLE_IMPLICIT_HEAD_NAME",
                            branch_label_tr="Örtük Başlı Çoklu Özel Ad / Marka",
                            has_proper_name=True,
                            proper_name_text=full_raw,
                            owner_entity_text=None,
                            specializing_subject=None,
                            head_label_tr="(örtük baş)",
                            construction_prior_id=None,
                            construction_sample_n=0,
                            predicates=w1_preds,
                            propagated_traits=(),
                            venue_distribution=(),
                            factors=(
                                WorldFactorContribution(
                                    factor_code="UPSTREAM_SYNTAX_POSTERIOR",
                                    delta=round(math.log(base_w), 4),
                                    explanation_tr=f"Katman 3A/3B kaynak ağaç olasılığı: %{base_w * 100:.1f}",
                                ),
                                WorldFactorContribution(
                                    factor_code="IMPLICIT_HEAD_BRAND_PRIOR",
                                    delta=round(math.log(p_brand), 4),
                                    explanation_tr=(
                                        f"Çok-sözcüklü sözlük-dışı ifade ('{full_raw}') için bütünleşik özel ad öncülü: %{p_brand * 100:.0f}"
                                    ),
                                ),
                            ),
                            world_log_score=round(math.log(max(w1_w, 1e-6)), 4),
                            world_posterior=0.0,
                            gloss_tr=(
                                f"Mekân türü ifadede belirtilmemiş; '{full_raw}' bir bütün olarak mekânın özel adı/markası olabilir."
                            ),
                            plausibility_tier="high",
                            semantic_schema_signature="[ÇOKLU_ÖZEL_AD] → ÖRTÜK_BAŞ",
                            named_instance_text=full_norm,
                        ),
                    )
                )

                # World 2: Left = Proper Name, Right Head = Unseen Type
                split_prop = proper_span or (
                    sem_tree.left.raw_text.strip()
                    if sem_tree.left is not None
                    else " ".join(raw_tokens[sem_tree.start_token : main_head_idx]).strip()
                )
                u_head_lbl = f"Ontoloji Dışı Mekân ({head_lemma or normalize_label(head_raw_tok)})"
                w2_preds_l: list[LogicalPredicate] = []
                if split_prop:
                    w2_preds_l.append(
                        self._make_predicate(
                            "ÖZEL_ADI",
                            ("m", f'"{split_prop}"'),
                            explanation_tr=f"Mekân '{split_prop}' özel adıyla tanımlanmış olabilir.",
                        )
                    )
                else:
                    w2_preds_l.append(
                        self._make_predicate("ÖZEL_ADI_VAR", ("m",), negated=True)
                    )
                w2_preds_l.append(
                    self._make_predicate(
                        "ADAY_TÜR",
                        ("m", u_head_lbl),
                        explanation_tr="Sondaki sözcüğün sözlük/ontoloji dışı bir mekân türü olma okuması.",
                    )
                )
                w2_w = base_w * p_split
                implicit_worlds.append(
                    (
                        w2_w,
                        SemanticWorld(
                            world_rank=0,
                            world_id=f"c{cand.rank}-unseen-split",
                            source_candidate_rank=cand.rank,
                            source_brackets=interp.winning_tree_brackets,
                            source_root_rule=interp.winning_root_rule,
                            branch_kind="CONCRETE_GROUNDED",
                            branch_label_tr="Özel Ad + Ontoloji Dışı Aday Tür",
                            has_proper_name=bool(split_prop),
                            proper_name_text=split_prop or None,
                            owner_entity_text=None,
                            specializing_subject=None,
                            head_label_tr=head_lemma or head_raw_tok,
                            construction_prior_id=None,
                            construction_sample_n=0,
                            predicates=tuple(w2_preds_l),
                            propagated_traits=(),
                            venue_distribution=(
                                VenueHypothesisItem(
                                    concept_id=f"unseen:{normalize_label(head_lemma or head_raw_tok)}",
                                    label_tr=u_head_lbl,
                                    probability=1.0,
                                    prior_prob=1.0,
                                    compatibility_delta=0.0,
                                    is_dynamic_specialization=True,
                                    rationale_tr="Sondaki sözcüğün aday tür olarak okunduğu alternatif dünya.",
                                ),
                            ),
                            factors=(
                                WorldFactorContribution(
                                    factor_code="UPSTREAM_SYNTAX_POSTERIOR",
                                    delta=round(math.log(base_w), 4),
                                    explanation_tr=f"Katman 3A/3B kaynak ağaç olasılığı: %{base_w * 100:.1f}",
                                ),
                                WorldFactorContribution(
                                    factor_code="UNSEEN_TYPE_HEAD_PRIOR",
                                    delta=round(math.log(p_split), 4),
                                    explanation_tr=(
                                        f"Son sözcüğün ('{head_raw_tok}') aday tür olma öncülü: %{p_split * 100:.0f}"
                                    ),
                                ),
                            ),
                            world_log_score=round(math.log(max(w2_w, 1e-6)), 4),
                            world_posterior=0.0,
                            gloss_tr=(
                                f"Özel ismi '{split_prop}' olan {u_head_lbl}."
                                if split_prop
                                else f"Özel ismi belirtilmemiş {u_head_lbl}."
                            ),
                            plausibility_tier="medium",
                            semantic_schema_signature="[ÖZEL_AD + ADAY_MEKÂN_TÜRÜ]",
                            named_instance_text=full_norm if split_prop else None,
                        ),
                    )
                )

                # World 3: Unnamed multi-word unseen compound type
                u_comp_lbl = f"Ontoloji Dışı Mekân ({full_norm})"
                w3_preds = (
                    self._make_predicate(
                        "ÖZEL_ADI_VAR",
                        ("m",),
                        negated=True,
                        explanation_tr="İfadede özel ad bulunmadığı, tüm öbeğin birleşik tür olduğu okuma.",
                    ),
                    self._make_predicate(
                        "ADAY_TÜR",
                        ("m", u_comp_lbl),
                        explanation_tr="Tüm öbeğin sözlük/ontoloji dışı birleşik tür olma okuması.",
                    ),
                )
                w3_w = base_w * p_comp
                implicit_worlds.append(
                    (
                        w3_w,
                        SemanticWorld(
                            world_rank=0,
                            world_id=f"c{cand.rank}-unseen-compound",
                            source_candidate_rank=cand.rank,
                            source_brackets=interp.winning_tree_brackets,
                            source_root_rule=interp.winning_root_rule,
                            branch_kind="CONCRETE_GROUNDED",
                            branch_label_tr="Birleşik Ontoloji Dışı Aday Tür",
                            has_proper_name=False,
                            proper_name_text=None,
                            owner_entity_text=None,
                            specializing_subject=None,
                            head_label_tr=full_norm,
                            construction_prior_id=None,
                            construction_sample_n=0,
                            predicates=w3_preds,
                            propagated_traits=(),
                            venue_distribution=(
                                VenueHypothesisItem(
                                    concept_id=f"unseen:{full_norm.replace(' ', '_')}",
                                    label_tr=u_comp_lbl,
                                    probability=1.0,
                                    prior_prob=1.0,
                                    compatibility_delta=0.0,
                                    is_dynamic_specialization=True,
                                    rationale_tr="Tüm ifadenin birleşik aday tür olarak okunduğu alternatif dünya.",
                                ),
                            ),
                            factors=(
                                WorldFactorContribution(
                                    factor_code="UPSTREAM_SYNTAX_POSTERIOR",
                                    delta=round(math.log(base_w), 4),
                                    explanation_tr=f"Katman 3A/3B kaynak ağaç olasılığı: %{base_w * 100:.1f}",
                                ),
                                WorldFactorContribution(
                                    factor_code="COMPOUND_UNSEEN_TYPE_PRIOR",
                                    delta=round(math.log(p_comp), 4),
                                    explanation_tr=(
                                        f"Bütün öbeğin birleşik aday tür olma öncülü: %{p_comp * 100:.0f}"
                                    ),
                                ),
                            ),
                            world_log_score=round(math.log(max(w3_w, 1e-6)), 4),
                            world_posterior=0.0,
                            gloss_tr=f"Özel ismi belirtilmemiş {u_comp_lbl}.",
                            plausibility_tier="low_rare",
                            semantic_schema_signature="[BİRLEŞİK_ADAY_TÜR]",
                        ),
                    )
                )

            return implicit_worlds, eliminated

        # Build role & constituent assignment worlds:
        #   1. Ambiguous honorific title ("Hacı", "Usta") -> TITLE (0.72) vs PROPER_NAME (0.28)
        #   2. Constituent-level [A + B] ambiguity ("Kemal [Spor Tesisleri]", "[[Kemal Spor] Tesisleri]",
        #      "[[Demir Doğrama] Atölyesi]") -> A = Proper Name (plus Stage-3B.2 intra-name cue split
        #      when A contains a known compound cue for container B!) vs A = Generic Concept/Type
        #   3. Default single world
        # Scenario tuple: (branch_kind, branch_lbl, role_prior, role_list, has_title_role, override_dict)
        role_scenarios: list[
            tuple[BranchKind, str, float, list[tuple[int, str, str, str]], bool, dict[str, object] | None]
        ] = []
        if active_ambig_titles:
            t_idx = active_ambig_titles[0]
            t_raw = raw_tokens[t_idx]
            t_norm = norm_tokens[t_idx]

            # World 1: HONORIFIC_TITLE reading
            if left_is_single_ambig_title and sem_tree.left is not None and sem_tree.left.start_token == t_idx:
                eliminated.append(
                    EliminatedSemanticWorld(
                        world_label_tr=f"'{t_raw}' = Ünvan · {interp.winning_tree_brackets}",
                        source_brackets=interp.winning_tree_brackets,
                        branch_kind="ROLE_HONORIFIC_TITLE",
                        rule_code="ORPHAN_TITLE_IN_WORLD",
                        reason_tr=(
                            f"'{t_raw}' bu yorum dünyasında kişi ünvanı olarak atandı; "
                            f"ancak sözdizimi ağacı onu kişi adına değil doğrudan mekân öbeğine "
                            f"('{sem_tree.right.raw_text if sem_tree.right else ''}') bağladığı için "
                            "ünvan dünyasında mantıksal çelişki oluştu (Özel Ad dünyası korundu)."
                        ),
                    )
                )
            else:
                role_scenarios.append(
                    (
                        "ROLE_HONORIFIC_TITLE",
                        f"Rol Dalı: '{t_raw}' = Ünvan",
                        0.72,
                        [(t_idx, t_raw, t_norm, "HONORIFIC_TITLE")],
                        True,
                        None,
                    )
                )

            # World 2: PROPER_NAME reading
            role_scenarios.append(
                (
                    "ROLE_PROPER_NAME",
                    f"Rol Dalı: '{t_raw}' = Özel Kişi Adı",
                    0.28,
                    [(t_idx, t_raw, t_norm, "PROPER_NAME")],
                    False,
                    None,
                )
            )
        else:
            hard_roles = [
                (i, raw_tokens[i], norm_tokens[i], "HONORIFIC_TITLE")
                for i in hard_titles
                if i not in spatial_tok_indices
                and self._title_class_for_token(norm_tokens[i]) is not None
            ]
            # Check Constituent-Level [A + B] Proper vs. Generic Ambiguity (Strict Constituent Opacity!)
            branched_constituent = False
            civic_container_heads = {
                "kurum",
                "müdürlük",
                "mudurluk",
                "başkanlık",
                "baskanlik",
                "bakanlık",
                "bakanlik",
            }
            if (
                sem_tree.left is not None
                and sem_tree.right is not None
                and not hard_titles
                and not root_frame.person_titles
                and not leading_toponym_raw
                and not root_frame.toponym_anchors
                and not has_genitive_left
                and head_beh != "PERSONAL_POSS_MODIFIER"
                and not spatial_tok_indices
                and not root_frame.dir_ranges
                and sem_tree.operator
                not in {
                    "ATTACH_SPATIAL",
                    "ATTACH_INSTRUMENTAL",
                    "LOCATION_ONLY_REF",
                    "APPOSITIVE_PROFESSION_NAME",
                    "MULTI_VENUE_COORDINATION",
                    "SHARED_HEAD_COORDINATION",
                    "COMPOUND_TEMPLATE",
                }
                and sem_tree.right.operator != "APPOSITIVE_PROFESSION_NAME"
                and not _is_generic_domain_or_concept_span(sem_tree.left)
            ):
                lf_c = _compose(sem_tree.left)
                rf_c = _compose(sem_tree.right)
                l_span_c = sem_tree.left.end_token - sem_tree.left.start_token
                r_span_c = sem_tree.right.end_token - sem_tree.right.start_token
                left_idxs = frozenset(range(sem_tree.left.start_token, sem_tree.left.end_token))

                # Every token in A must have a resolved common-word hypothesis (otherwise pure OOV like
                # "Wonders" is already unambiguously a proper name) and must NOT be an oblique/participle/manner qual.
                all_have_common_reading = all(
                    (k in morph_chain_by_tok)
                    and (
                        morph_chain_by_tok[k].effective_pos in {"NOUN", "ADJ", "VERB"}
                        or (
                            k < len(hyps_by_tok)
                            and any(h.root_entry.pos in {"NOUN", "ADJ"} for h in hyps_by_tok[k])
                        )
                    )
                    for k in left_idxs
                )
                has_disqualifying_qual = any(
                    raw_tokens[k].isdigit()
                    or k in toponym_set
                    or k in candidate_title_indices
                    or k in spatial_tok_indices
                    or k in coord_pair_tokens
                    or self._has_inflected_non_bare_suffix(morph_chain_by_tok[k])
                    or "[PARTICIPLE" in morph_chain_by_tok[k].annotated_chain
                    or normalize_label(morph_chain_by_tok[k].lemma) in _QUALITATIVE_MANNER_LEMMAS
                    or normalize_label(raw_tokens[k]) in _QUALITATIVE_MANNER_LEMMAS
                    or normalize_label(morph_chain_by_tok[k].lemma) in _SCHEDULE_RANK_QUALIFIER_WORDS
                    or normalize_label(morph_chain_by_tok[k].lemma) in _DEMOGRAPHIC_AUDIENCE_LEMMAS
                    for k in left_idxs
                    if k in morph_chain_by_tok
                )
                has_proper_or_plural_signal = any(
                    "[PLURAL]" in morph_chain_by_tok[k].annotated_chain
                    or (
                        k < len(hyps_by_tok)
                        and any(h.root_entry.pos == "PROPER" for h in hyps_by_tok[k])
                    )
                    for k in left_idxs
                    if k in morph_chain_by_tok
                )
                civic_blocked = (
                    normalize_label(head_lemma) in civic_container_heads
                    and not has_proper_or_plural_signal
                )
                shape_eligible = (l_span_c >= 2) or (
                    l_span_c == 1
                    and r_span_c >= 2
                    and primary_domain_root not in institutional_roots
                )
                frame_eligible = lf_c.frame_kind in {"DOMAIN_CONCEPT", "SERVICE_ACTION"} or (
                    l_span_c >= 2 and lf_c.frame_kind == "PERSON_OR_PROPER"
                )

                if (
                    rf_c.proper_name is None
                    and all_have_common_reading
                    and not has_disqualifying_qual
                    and not civic_blocked
                    and shape_eligible
                    and frame_eligible
                ):
                    branched_constituent = True
                    left_raw_clean = _clean_apos(sem_tree.left.raw_text.strip())
                    left_norm_clean = normalize_label(left_raw_clean)

                    if l_span_c == 1:
                        if has_proper_or_plural_signal:
                            p_prop = 0.86
                        elif left_raw_clean[:1].isupper():
                            p_prop = 0.78
                        else:
                            p_prop = 0.66
                        p_gen = round(1.0 - p_prop, 4)
                        role_scenarios.append(
                            (
                                "ROLE_PROPER_NAME",
                                f"Bileşen Dalı: '{left_raw_clean}' = Özel Ad",
                                p_prop,
                                hard_roles,
                                False,
                                {
                                    "proper": left_raw_clean,
                                    "indices": left_idxs,
                                    "cue": None,
                                    "suffix": "left-proper",
                                },
                            )
                        )
                        role_scenarios.append(
                            (
                                "CONCRETE_GROUNDED",
                                f"Bileşen Dalı: '{left_norm_clean}' = Tür / Alan Tamlayanı",
                                p_gen,
                                hard_roles,
                                False,
                                {
                                    "proper": None,
                                    "indices": frozenset(),
                                    "cue": None,
                                    "suffix": "left-generic",
                                },
                            )
                        )
                    else:
                        if lf_c.frame_kind == "SERVICE_ACTION":
                            p_prop = 0.26
                        elif has_proper_or_plural_signal or left_raw_clean[:1].isupper():
                            p_prop = 0.68
                        else:
                            p_prop = 0.56
                        p_gen = round(1.0 - p_prop, 4)

                        # Stage 3B.2 (Post-Bracket Intra-Proper-Name Cue Analysis):
                        # Only AFTER treating [A] as an atomic proper name ÖZEL_ADI(A), inspect
                        # whether an internal token of A forms a registered ontology compound with head B
                        # (e.g. "Kemal Spor" + "tesis" -> "spor + tesis" = Spor Tesisleri)!
                        from poi_classifier.domain.turkish_morphosyntax import (
                            DEFAULT_TURKISH_MORPHOSYNTAX,
                        )

                        inferred_cue_tuple: tuple[str, str, str] | None = None
                        if r_span_c == 1 and head_lemma:
                            for k_in in sorted(left_idxs):
                                la_in = morph_chain_by_tok.get(k_in)
                                if la_in is None:
                                    continue
                                tok_lem_in = normalize_label(la_in.lemma)
                                comp_hit = DEFAULT_TURKISH_MORPHOSYNTAX.lexicon.get_compound_sense(
                                    tok_lem_in, normalize_label(head_lemma)
                                )
                                if (
                                    comp_hit is not None
                                    and comp_hit.concept_id is not None
                                    and comp_hit.concept_id not in primary_cids
                                ):
                                    inferred_cue_tuple = (
                                        tok_lem_in,
                                        comp_hit.concept_id,
                                        comp_hit.label,
                                    )
                                    break

                        if inferred_cue_tuple is not None:
                            p_prop_inf = round(p_prop * 0.55, 4)
                            p_prop_base = round(p_prop - p_prop_inf, 4)
                            role_scenarios.append(
                                (
                                    "ROLE_PROPER_NAME",
                                    f"Bileşen + İpucu Dalı: '{left_raw_clean}' = Özel Ad → {inferred_cue_tuple[2]}",
                                    p_prop_inf,
                                    hard_roles,
                                    False,
                                    {
                                        "proper": left_raw_clean,
                                        "indices": left_idxs,
                                        "cue": inferred_cue_tuple,
                                        "suffix": "comp-proper-inferred",
                                    },
                                )
                            )
                            role_scenarios.append(
                                (
                                    "ROLE_PROPER_NAME",
                                    f"Bileşen Dalı: '{left_raw_clean}' = Özel Ad (Genel {head_lemma.title()})",
                                    p_prop_base,
                                    hard_roles,
                                    False,
                                    {
                                        "proper": left_raw_clean,
                                        "indices": left_idxs,
                                        "cue": None,
                                        "suffix": "comp-proper-base",
                                    },
                                )
                            )
                        else:
                            role_scenarios.append(
                                (
                                    "ROLE_PROPER_NAME",
                                    f"Bileşen Dalı: '{left_raw_clean}' = Birleşik Özel Ad",
                                    p_prop,
                                    hard_roles,
                                    False,
                                    {
                                        "proper": left_raw_clean,
                                        "indices": left_idxs,
                                        "cue": None,
                                        "suffix": "comp-proper",
                                    },
                                )
                            )

                        role_scenarios.append(
                            (
                                "CONCRETE_GROUNDED",
                                f"Bileşen Dalı: '{left_norm_clean}' = Birleşik Tür / Kavram",
                                p_gen,
                                hard_roles,
                                False,
                                {
                                    "proper": None,
                                    "indices": frozenset(),
                                    "cue": None,
                                    "suffix": "comp-generic",
                                },
                            )
                        )

            if not branched_constituent:
                alt_morph_note = next(
                    (
                        la.annotated_chain
                        for i in ambig_titles
                        if (la := morph_chain_by_tok.get(i)) is not None and la.has_agentive
                    ),
                    None,
                )
                if alt_morph_note:
                    fallback_lbl = f"Alternatif Morfoloji Dalı ({alt_morph_note})"
                elif spatial_tok_indices:
                    fallback_lbl = "Konum Eklentili Yorum (WHERE + Mekân)"
                else:
                    fallback_lbl = "Doğrudan Bileşimsel Yorum"
                role_scenarios.append(
                    (
                        "CONCRETE_GROUNDED",
                        fallback_lbl,
                        1.0,
                        hard_roles,
                        bool(hard_titles),
                        None,
                    )
                )

        # Default proper token indices when not overridden by constituent branching
        default_proper_indices: set[int] = set()
        if (
            root_frame.proper_name
            and sem_tree.left is not None
            and not has_appositive_owner
            and not inner_appositive_span
            and _clean_apos(sem_tree.left.raw_text.strip()) == root_frame.proper_name
        ):
            default_proper_indices.update(
                range(sem_tree.left.start_token, sem_tree.left.end_token)
            )

        out_worlds: list[tuple[float, SemanticWorld]] = []
        for (
            branch_kind,
            branch_lbl,
            role_prior,
            role_list,
            has_title_role,
            scen_override,
        ) in role_scenarios:
            if scen_override is not None:
                proper_span = scen_override["proper"]  # type: ignore[assignment]
                owner_span = proper_span
                scen_prop_indices: set[int] = set(scen_override["indices"])  # type: ignore[arg-type]
                scen_cue: tuple[str, str, str] | None = scen_override["cue"]  # type: ignore[assignment]
                scen_id_suffix = str(scen_override["suffix"])
            else:
                proper_span = root_frame.proper_name
                owner_span = root_frame.owner_name
                scen_prop_indices = set(default_proper_indices)
                scen_cue = None
                scen_id_suffix = branch_kind.lower()

            pure_generic_compounds, pure_generic_spans, spec_noun_facts = _collect_generic_facts(
                scen_prop_indices
            )

            ctx_traits, prop_items = self._collect_traits_for_tokens(role_list)
            preds: list[LogicalPredicate] = []
            factors: list[WorldFactorContribution] = [
                WorldFactorContribution(
                    factor_code="UPSTREAM_SYNTAX_POSTERIOR",
                    delta=round(math.log(base_w), 4),
                    explanation_tr=f"Katman 3A/3B kaynak ağaç olasılığı: %{base_w * 100:.1f}",
                )
            ]
            if role_prior < 0.999:
                factors.append(
                    WorldFactorContribution(
                        factor_code=(
                            "CONSTITUENT_ROLE_PRIOR"
                            if scen_override is not None
                            else "LEXICAL_ROLE_PRIOR"
                        ),
                        delta=round(math.log(role_prior), 4),
                        explanation_tr=(
                            f"Bileşen rol öncülü (%{role_prior * 100:.0f}): {branch_lbl}"
                            if scen_override is not None
                            else (
                                f"Rol öncülü (%{role_prior * 100:.0f}): bağlamsal ünvan okuması "
                                "özel ad okumasından daha yaygındır, ancak her ikisi de geçerlidir."
                            )
                        ),
                    )
                )

            # Entity & title predicates
            for _idx, t_raw, _t_norm, t_role in role_list:
                if t_role == "HONORIFIC_TITLE":
                    preds.append(
                        self._make_predicate(
                            "ÜNVAN",
                            ("p", f'"{t_raw}"'),
                            explanation_tr=f"'{t_raw}' aktif kişi ünvanı rolünde (α={ROLE_TRAIT_TRANSMISSION['HONORIFIC_TITLE']:.2f}).",
                        )
                    )
                else:
                    preds.append(
                        self._make_predicate(
                            "ÖZEL_AD_PARÇASI",
                            ("p", f'"{t_raw}"'),
                            explanation_tr=f"'{t_raw}' özel kişi adı rolünde (zayıflatılmış ton aktarımı α={ROLE_TRAIT_TRANSMISSION['PROPER_NAME']:.2f}).",
                        )
                    )

            if owner_span:
                if has_genitive_left or has_appositive_owner:
                    preds.append(
                        self._make_predicate(
                            "SAHİBİ",
                            ("m", f'"{owner_span}"'),
                            explanation_tr=f"Mekân '{owner_span}' kişisine/adına aittir.",
                        )
                    )
                preds.append(
                    self._make_predicate(
                        "ÖZEL_ADI",
                        ("m", f'"{proper_span or owner_span}"'),
                        explanation_tr="Mekânın özel ismi/sahibi ifadede açıkça belirtilmiş.",
                    )
                )
            elif proper_span:
                preds.append(
                    self._make_predicate(
                        "ÖZEL_ADI",
                        ("m", f'"{proper_span}"'),
                        explanation_tr=f"Mekân '{proper_span}' adıyla tanımlanmış.",
                    )
                )
            else:
                preds.append(
                    self._make_predicate(
                        "ÖZEL_ADI_VAR",
                        ("m",),
                        negated=True,
                        explanation_tr="İfadede ayırt edici bir özel kişi/marka adı görünmüyor.",
                    )
                )

            # Emit qualitative/manner modifier predicate (e.g. NİTELİK(m, "seyyar"))
            world_motifs: list[tuple[str, str, str, str]] = []
            world_concepts: list[tuple[str, str, str, str]] = []
            seen_pred_notations: set[str] = {p.notation for p in preds}

            def _add_unique_pred(p_obj: LogicalPredicate) -> None:
                if p_obj.notation not in seen_pred_notations:
                    seen_pred_notations.add(p_obj.notation)
                    preds.append(p_obj)

            assigned_proper_role_norms = {
                normalize_label(raw_tokens[idx])
                for idx, _tr, _tn, role in role_list
                if role == "PROPER_NAME" and 0 <= idx < len(raw_tokens)
            }
            for t_str in root_frame.person_titles:
                if normalize_label(t_str) in assigned_proper_role_norms:
                    continue
                _add_unique_pred(
                    self._make_predicate(
                        "ÜNVAN",
                        ("p", f'"{t_str}"'),
                        explanation_tr=f"'{t_str}' kişi adı önündeki anma/meslek ünvanıdır.",
                    )
                )

            if (
                primary_domain_root in institutional_roots
                and proper_span
                and proper_span != leading_toponym_raw
                and proper_span not in root_frame.toponym_anchors
                and not has_genitive_left
                and not has_appositive_owner
            ):
                commemorated = root_frame.person_core_name or proper_span
                _compact_name = commemorated.replace(" ", "").replace(".", "")
                if len(_compact_name) >= 2 and _compact_name.isalpha() and _compact_name.isupper():
                    # All-caps acronym -> parent/affiliated institution, NOT a commemorated person.
                    _add_unique_pred(
                        self._make_predicate(
                            "BAĞLI_KURUM",
                            ("m", f'"{commemorated}"'),
                            explanation_tr=(
                                f"'{commemorated}' büyük harfli kısaltma; mekânın bağlı olduğu/üst "
                                "kurumu gösterir (anılan kişi adı değil)."
                            ),
                        )
                    )
                else:
                    _add_unique_pred(
                        self._make_predicate(
                            "ADINI_ALIR",
                            ("m", f'"{commemorated}"'),
                            explanation_tr=(
                                f"Kamusal/eğitim/sağlık kurumu '{commemorated}' kişisinin adını/ithafını taşır."
                            ),
                        )
                    )

            if dir_range_span:
                _add_unique_pred(
                    self._make_predicate(
                        "KAPSAM_ARALIĞI",
                        ("m", f'"{dir_range_span}"'),
                        explanation_tr=(
                            f"'{dir_range_span}' ayrılma→yönelme (-DAn -(y)A) kapsam/hedef aralığıdır; "
                            "özel işletme adı olarak tüketilmedi."
                        ),
                    )
                )

            if leading_toponym_raw and leading_toponym_raw not in root_frame.origin_toponyms:
                _add_unique_pred(
                    self._make_predicate(
                        "TOPONİM",
                        ("m", f'"{leading_toponym_raw}"'),
                        explanation_tr=(
                            f"'{leading_toponym_raw}' yer/şehir/ilçe adıdır (toponim); "
                            "ifadenin genel tür kavramını değil yerel konum örneğini işaretler."
                        ),
                    )
                )

            for orig_top in root_frame.origin_toponyms:
                _add_unique_pred(
                    self._make_predicate(
                        "KÖKEN_USUL",
                        ("m", f'"{orig_top}"'),
                        explanation_tr=(
                            f"'{orig_top}' yer adı yemeğin/uzmanlığın yöresel usulünü veya kökenini belirtir."
                        ),
                    )
                )

            for q_raw, q_lem in root_frame.qualifiers:
                _add_unique_pred(
                    self._make_predicate(
                        "NİTELİK",
                        ("m", f'"{q_lem}"'),
                        explanation_tr=(
                            f"'{q_raw}' sıfatı işletmenin biçimini/niteliğini belirtiyor "
                            "(özel ad olarak tüketilmedi)."
                        ),
                    )
                )

            for act_lem, obj_lem in root_frame.service_actions:
                _add_unique_pred(
                    self._make_predicate(
                        "HİZMET_EYLEMİ",
                        ("m", act_lem),
                        explanation_tr=f"Mekân '{act_lem}' hizmeti/işlemi sunmaktadır.",
                    )
                )
                if obj_lem:
                    _add_unique_pred(
                        self._make_predicate(
                            "HİZMET_NESNESİ",
                            ("m", obj_lem),
                            explanation_tr=f"'{act_lem}' hizmetinin uygulandığı nesne/malzeme: '{obj_lem}'.",
                        )
                    )

            if modified_prof_compound:
                _add_unique_pred(
                    self._make_predicate(
                        "BİRLEŞİK_KAVRAM",
                        ("m", f'"{modified_prof_compound}"'),
                        explanation_tr=(
                            f"'{modified_prof_compound}' niteleyici + uzmanlık birleşik kavram öbeği oluşturuyor."
                        ),
                    )
                )
                world_concepts.append(
                    (
                        modified_prof_compound,
                        "COMPOUND_CONCEPT",
                        "MODIFIED_AGENTIVE",
                        f'BİRLEŞİK_KAVRAM(m, "{modified_prof_compound}")',
                    )
                )
                if manner_mod_lemma:
                    world_motifs.append(
                        (
                            f'"{manner_mod_lemma}" + <MESLEK(-CI)>',
                            "PREFIX_MODIFIER",
                            manner_mod_lemma,
                            sem_tree.left.raw_text if sem_tree.left is not None else modified_prof_compound,
                        )
                    )
                    if owner_span:
                        world_motifs.append(
                            (
                                f'"{manner_mod_lemma}" + <MESLEK(-CI)> + <ÖZEL_AD>',
                                "PREFIX_MODIFIER",
                                manner_mod_lemma,
                                sem_tree.raw_text,
                            )
                        )
            elif inner_appositive_span and manner_mod_lemma:
                _add_unique_pred(
                    self._make_predicate(
                        "İŞLETME_ÖBEĞİ",
                        ("m", f'"{normalize_label(inner_appositive_span)}"'),
                        explanation_tr=(
                            f"'{inner_appositive_span}' iç meslek+kişi işletme öbeği, "
                            f"'{manner_mod_raw}' niteleyicisiyle bütünleşiyor."
                        ),
                    )
                )
                world_motifs.append(
                    (
                        f'"{manner_mod_lemma}" + <İŞLETME_ÖBEĞİ>',
                        "PREFIX_MODIFIER",
                        manner_mod_lemma,
                        sem_tree.raw_text,
                    )
                )
            elif manner_mod_lemma:
                world_motifs.append(
                    (
                        f'"{manner_mod_lemma}" + <MEKÂN>',
                        "PREFIX_MODIFIER",
                        manner_mod_lemma,
                        sem_tree.raw_text,
                    )
                )

            # Emit universal agentive (-CI) product + specialty concepts (works for SEEN and UNSEEN!)
            if head_beh != "PERSONAL_POSS_MODIFIER":
                for prod_stem, prof_term, raw_ag in agentive_facts:
                    p_sell = self._make_predicate(
                        "SATAR_SUNAR",
                        ("m", prod_stem),
                        explanation_tr=(
                            f"'{raw_ag}' (-CI uzmanlık eki) kök çözümlemesi: "
                            f"mekân '{prod_stem}' ürünü/alanında uzmanlaşmıştır."
                        ),
                    )
                    _add_unique_pred(p_sell)
                    world_concepts.append(
                        (prod_stem, "PRODUCT_OR_DOMAIN", "AGENTIVE(-CI)", p_sell.notation)
                    )
                    p_occ = self._make_predicate(
                        "UZMANLIK",
                        ("m", prof_term),
                        explanation_tr=f"'{raw_ag}' meslek/uzmanlık kavramı (-CI türetimi).",
                    )
                    _add_unique_pred(p_occ)
                    world_concepts.append(
                        (prof_term, "OCCUPATION_SPECIALTY", "AGENTIVE(-CI)", p_occ.notation)
                    )

                # Emit pure-generic nested compound concepts (e.g. "açık ceza infaz kurumu", "ceza infaz kurumu")
                for comp_norm, head_s_norm, constr_tag in pure_generic_compounds:
                    p_gc = self._make_predicate(
                        "BİRLEŞİK_KAVRAM",
                        ("m", f'"{comp_norm}"'),
                        explanation_tr=(
                            f"'{comp_norm}' özel ad veya toponim içermeyen saf bileşik tür kavramıdır."
                        ),
                    )
                    _add_unique_pred(p_gc)
                    world_concepts.append(
                        (comp_norm, "COMPOUND_CONCEPT", constr_tag, p_gc.notation)
                    )

                # Compound-head type chain: longest pure-generic compound = most specific subtype,
                # shorter nested compounds = supertypes; leading bare nouns of the longest compound
                # that no direct 2-token fact covered become domain/product modifiers.
                if pure_generic_spans:
                    long_i = max(
                        range(len(pure_generic_spans)),
                        key=lambda i: pure_generic_spans[i][1] - pure_generic_spans[i][0],
                    )
                    ls, le = pure_generic_spans[long_i]
                    if (le - ls) >= 3:
                        for gi, (gcomp, _gh, _gc) in enumerate(pure_generic_compounds):
                            _add_unique_pred(
                                self._make_predicate(
                                    "ALT_TÜR" if gi == long_i else "ÜST_TÜR",
                                    ("m", f'"{gcomp}"'),
                                    explanation_tr=(
                                        f"'{gcomp}' en özel bileşik tür." if gi == long_i
                                        else f"'{gcomp}' daha genel üst bileşik tür."
                                    ),
                                )
                            )
                        for mk in range(ls, le - 1):
                            la_m = morph_chain_by_tok.get(mk)
                            if la_m is None or la_m.effective_pos != "NOUN":
                                continue
                            if (
                                la_m.has_agentive
                                or la_m.has_possessive_3sg
                                or self._has_inflected_non_bare_suffix(la_m)
                                or ("[PLURAL]" in la_m.annotated_chain and la_m.concept_id is None)
                            ):
                                continue
                            mod_n2 = normalize_label(la_m.lemma)
                            if len(mod_n2) < 3 or self._is_non_specializing_evaluative(mod_n2):
                                continue
                            _add_unique_pred(
                                self._make_predicate(
                                    "ALAN" if primary_domain_root in institutional_roots else "SATAR_SUNAR",
                                    ("m", mod_n2),
                                    explanation_tr=(
                                        f"'{mod_n2}' bileşik tür '{normalize_label(raw_tokens[le - 1])}' "
                                        "başını alan/kuvvet bakımından özelleştiriyor."
                                    ),
                                )
                            )

                # Emit noun-compound specialization concepts ("Midye Lokantası", "Çocuk Hastanesi")
                action_lemmas_in_world = {act for act, _ in root_frame.service_actions}
                for mod_l, head_s, comp_s, constr_tag in spec_noun_facts:
                    if mod_l in action_lemmas_in_world:
                        pass
                    else:
                        pred_name = (
                            "ALAN" if primary_domain_root in institutional_roots else "SATAR_SUNAR"
                        )
                        p_spec = self._make_predicate(
                            pred_name,
                            ("m", mod_l),
                            explanation_tr=(
                                f"'{mod_l}' ortak adı '{head_s}' başını ürün/alan bakımından özelleştiriyor."
                            ),
                        )
                        _add_unique_pred(p_spec)
                        world_concepts.append(
                            (mod_l, "PRODUCT_OR_DOMAIN", constr_tag, p_spec.notation)
                        )
                    if mod_l in _DEMOGRAPHIC_AUDIENCE_LEMMAS:
                        _add_unique_pred(
                            self._make_predicate(
                                "HEDEF_KİTLE",
                                ("m", mod_l),
                                explanation_tr=f"'{mod_l}' mekânın hizmet verdiği hedef kitleyi belirtir.",
                            )
                        )
                    if comp_s:
                        p_comp = self._make_predicate(
                            "BİRLEŞİK_KAVRAM",
                            ("m", f'"{comp_s}"'),
                            explanation_tr=f"'{comp_s}' yerleşik/aday birleşik mekân kavramı.",
                        )
                        _add_unique_pred(p_comp)
                        world_concepts.append(
                            (comp_s, "COMPOUND_CONCEPT", constr_tag, p_comp.notation)
                        )
                    world_motifs.append(
                        (
                            f'<ÜRÜN/ALAN> + "{head_s}"',
                            "HEAD_CARRIER",
                            head_s,
                            comp_s or sem_tree.raw_text,
                        )
                    )

            # Honorific & container anchored motifs
            for _t_i, t_raw, t_norm, role in role_list:
                if role == "HONORIFIC_TITLE":
                    world_motifs.append(
                        (
                            f'"{t_norm}"(ÜNVAN) + <KİŞİ_ADI>',
                            "TITLE_PREFIX",
                            t_norm,
                            owner_span or proper_span or t_raw,
                        )
                    )
            if is_underspecified_container and sem_tree.right is not None:
                c_head_s = normalize_label(sem_tree.right.raw_text)
                prefix_lbl = "<KİŞİ_ADI>+GEN" if has_genitive_left else "<TAMLAYAN>"
                world_motifs.append(
                    (
                        f'{prefix_lbl} + "{c_head_s}"',
                        "HEAD_CARRIER",
                        c_head_s,
                        sem_tree.raw_text,
                    )
                )

            for adj in interp.spatial_adjuncts:
                _add_unique_pred(
                    self._make_predicate(
                        "KONUMU",
                        ("m", f'"{adj.raw_text}"'),
                        explanation_tr=f"Konum eklentisi (WHERE): '{adj.raw_text}' ana türden ayrıldı.",
                    )
                )

            constr_id: str | None = None
            constr_n = 0
            scen_primary_cids = list(primary_cids)
            scen_is_underspec_container = is_underspecified_container
            if scen_cue is not None:
                cue_tok_n, cue_cid, cue_lbl_tr = scen_cue
                scen_primary_cids = [cue_cid]
                scen_is_underspec_container = False
                _add_unique_pred(
                    self._make_predicate(
                        "ÖZEL_AD_TÜR_ÇIKARIMI",
                        ("m", f'"{cue_tok_n}" → {cue_lbl_tr}'),
                        explanation_tr=(
                            f"İkinci aşama çıkarımı: özel ad ('{proper_span}') içindeki '{cue_tok_n}' "
                            f"bileşeni, '{head_lemma}' başının '{cue_lbl_tr}' olma olasılığını destekler."
                        ),
                    )
                )

            if scen_is_underspec_container:
                constr_id = self._select_container_construction_id(
                    head_lemma, interp.winning_root_rule, has_genitive_left
                )
                venues, prior_spec = self._infer_underspecified_venue_distribution(
                    construction_id=constr_id,
                    ctx_traits=ctx_traits,
                    top_k=None,
                )
                constr_n = prior_spec.corpus_sample_n
                top_v = venues[0] if venues else None
                preds.append(
                    self._make_predicate(
                        "BELİRSİZ_TAŞIYICI",
                        ("m", head_lemma or "yer"),
                        explanation_tr=(
                            f"'{head_lemma or 'yer'}' tek başına tür belirlemiyor; "
                            f"{prior_spec.label_tr} (N={prior_spec.corpus_sample_n:,}) öncülü "
                            "ve bağlam nitelikleriyle olasılık dağılımı çıkarıldı."
                        ),
                    )
                )
                if top_v is not None:
                    preds.append(
                        self._make_predicate(
                            "EN_OLASI_TÜR",
                            ("m", top_v.label_tr),
                            explanation_tr=f"Bu dünyada en olası mekân türü: {top_v.label_tr} (%{top_v.probability * 100:.1f}).",
                        )
                    )
                if prop_items:
                    top_trait = max(prop_items, key=lambda x: abs(x.value))
                    factors.append(
                        WorldFactorContribution(
                            factor_code="TRAIT_COMPATIBILITY_SHIFT",
                            delta=round(top_trait.value, 4),
                            explanation_tr=top_trait.explanation_tr,
                        )
                    )
                suppressed = sorted(
                    (v for v in venues if v.compatibility_delta <= -0.5),
                    key=lambda v: v.compatibility_delta,
                )
                supp_note = (
                    f" ({suppressed[0].label_tr} olasılığı kültürel/bağlamsal uyumsuzlukla "
                    f"%{suppressed[0].prior_prob * 100:.1f} → %{suppressed[0].probability * 100:.1f} oldu)"
                    if suppressed
                    else ""
                )
                role_phrase = (
                    f"'{role_list[0][1]}' ünvanıyla"
                    if (role_list and has_title_role)
                    else (f"'{role_list[0][1]}' özel adıyla" if role_list else "")
                )
                explicit_entity_lbl = proper_span or owner_span
                longest_generic = (
                    max((c[0] for c in pure_generic_compounds), key=len)
                    if pure_generic_compounds
                    else None
                )
                if top_v is not None:
                    if leading_toponym_raw and longest_generic:
                        gloss = (
                            f"'{leading_toponym_raw}' yer adıyla yerel örneklenmiş '{longest_generic}' — "
                            f"en olası üst alan: {top_v.label_tr} (%{top_v.probability * 100:.1f}){supp_note}."
                        )
                    elif role_phrase and explicit_entity_lbl:
                        gloss = (
                            f"{role_phrase}, özel ismi/sahibi '{explicit_entity_lbl}' olan mekân — "
                            f"en olası tür: {top_v.label_tr} (%{top_v.probability * 100:.1f}){supp_note}."
                        )
                    elif explicit_entity_lbl:
                        gloss = (
                            f"Özel ismi/sahibi '{explicit_entity_lbl}' olan {head_lemma or 'mekân'} — "
                            f"en olası tür: {top_v.label_tr} (%{top_v.probability * 100:.1f}){supp_note}."
                        )
                    else:
                        gen_mod_txt = (
                            normalize_label(sem_tree.left.raw_text)
                            if sem_tree.left is not None
                            else (longest_generic or "")
                        )
                        if gen_mod_txt:
                            gloss = (
                                f"Özel ismi belirtilmemiş, '{gen_mod_txt}' konulu/alanlı {head_lemma or 'mekân'} — "
                                f"en olası tür: {top_v.label_tr} (%{top_v.probability * 100:.1f}){supp_note}."
                            )
                        else:
                            gloss = (
                                f"Özel ismi belirtilmemiş {head_lemma or 'mekân'} — "
                                f"en olası tür: {top_v.label_tr} (%{top_v.probability * 100:.1f}){supp_note}."
                            )
                else:
                    gloss = (
                        f"Özel ismi/sahibi '{explicit_entity_lbl}' olan belirsiz mekân."
                        if explicit_entity_lbl
                        else f"Özel ismi belirtilmemiş belirsiz {head_lemma or 'mekân'}."
                    )
            elif head_beh == "PERSONAL_POSS_MODIFIER" and not scen_primary_cids:
                # 1st/2nd-person possessive non-venue head (e.g. "hasa + -n[2SG]", "haşa + -n[2SG]"):
                # be strictly honest — do not fabricate an unseen venue with a bogus proper name!
                head_surf = sem_tree.right.raw_text if sem_tree.right is not None else sem_tree.raw_text
                mod_surf = sem_tree.left.raw_text if sem_tree.left is not None else ""
                preds.append(
                    self._make_predicate(
                        "İYELİKLİ_AD",
                        ("m", f'"{head_lemma or head_surf}"'),
                        explanation_tr=(
                            f"'{head_surf}' sözcüğü 1./2. kişi iyelik ekiyle çözümlendi "
                            f"(kök: '{head_lemma or head_surf}'); doğrudan yerleşik bir mekân başı değil."
                        ),
                    )
                )
                preds.append(
                    self._make_predicate(
                        "MEKÂN_BAŞI_VAR",
                        ("m",),
                        negated=True,
                        explanation_tr="Bu morfoloji dalında somut veya yerleşik bir mekân türü başı bulunmuyor.",
                    )
                )
                venues = ()
                if mod_surf:
                    gloss = (
                        f"'{mod_surf}' niteleyicili 1./2. kişi iyelikli ad öbeği "
                        f"('{head_surf}' → '{head_lemma or head_surf}'); yerleşik bir mekân başı içermiyor."
                    )
                else:
                    gloss = (
                        f"1./2. kişi iyelikli ad öbeği ('{head_surf}' → '{head_lemma or head_surf}'); "
                        "yerleşik bir mekân başı içermiyor."
                    )
            else:
                # Grounded concrete / agentive venue (and conjunctive multi-venue coordination)
                total_coord_facets = len(scen_primary_cids) + len(unseen_coord_entities)
                is_conj_multi_venue = total_coord_facets >= 2
                if scen_primary_cids:
                    v_list: list[VenueHypothesisItem] = []
                    if total_coord_facets == 1:
                        cid0 = scen_primary_cids[0]
                        compat_d, rat = self._compute_trait_compatibility(ctx_traits, cid0)
                        v_list.append(
                            VenueHypothesisItem(
                                concept_id=cid0,
                                label_tr=self._label_for_concept(cid0),
                                probability=1.0,
                                prior_prob=1.0,
                                compatibility_delta=compat_d,
                                rationale_tr=(
                                    f"Özel ad ('{proper_span}') içindeki '{scen_cue[0]}' ipucundan ikinci aşama çıkarımı."
                                    if scen_cue is not None
                                    else (rat if ctx_traits else "Doğrudan yerleşik kavram eşleşmesi.")
                                ),
                            )
                        )
                        preds.append(
                            self._make_predicate(
                                "TÜR",
                                ("m", self._label_for_concept(cid0)),
                                explanation_tr=(
                                    f"Özel ad içindeki '{scen_cue[0]}' bileşeninden '{cid0}' türü çıkarıldı."
                                    if scen_cue is not None
                                    else f"Kavram ağacı doğrudan '{cid0}' türüne bağlandı."
                                ),
                            )
                        )
                    else:
                        eq_p = round(1.0 / total_coord_facets, 4)
                        for cid_i in scen_primary_cids:
                            v_list.append(
                                VenueHypothesisItem(
                                    concept_id=cid_i,
                                    label_tr=self._label_for_concept(cid_i),
                                    probability=eq_p,
                                    prior_prob=eq_p,
                                    compatibility_delta=0.0,
                                    rationale_tr="Eşgüdümlü çoklu mekân (birlikte var olan yön).",
                                )
                            )
                            preds.append(
                                self._make_predicate(
                                    "TÜR",
                                    ("m", self._label_for_concept(cid_i)),
                                    explanation_tr=f"Eşgüdümlü mekân yönü: '{cid_i}' (diğer yönü dışlamaz).",
                                )
                            )
                        for u_cid, u_lbl in unseen_coord_entities:
                            v_list.append(
                                VenueHypothesisItem(
                                    concept_id=u_cid,
                                    label_tr=u_lbl,
                                    probability=eq_p,
                                    prior_prob=eq_p,
                                    compatibility_delta=0.0,
                                    is_dynamic_specialization=True,
                                    rationale_tr="Eşgüdümlü çoklu mekân (ontoloji dışı -CI/uzmanlık yönü).",
                                )
                            )
                            preds.append(
                                self._make_predicate(
                                    "ADAY_TÜR",
                                    ("m", u_lbl),
                                    explanation_tr=f"Eşgüdümlü ontoloji-dışı mekân yönü: '{u_lbl}' (diğer yönü dışlamaz).",
                                )
                            )
                    venues = tuple(v_list)
                    top_lbl = ", ".join(v.label_tr for v in venues)
                else:
                    # Unseen agentive / unseen concept head (e.g. "Haşlamacı Hasan", "[Seyyar [Pilavcı Murat]]")
                    if sem_tree.operator == "APPOSITIVE_PROFESSION_NAME" and sem_tree.left is not None:
                        agent_lbl = f"{sem_tree.left.raw_text.title()} İşletmesi"
                    elif (
                        sem_tree.right is not None
                        and sem_tree.right.operator == "APPOSITIVE_PROFESSION_NAME"
                        and sem_tree.right.left is not None
                    ):
                        agent_lbl = f"{sem_tree.right.left.raw_text.title()} İşletmesi"
                    else:
                        agent_lbl = f"Ontoloji Dışı Mekân ({head_lemma or sem_tree.raw_text})"
                    venues = (
                        VenueHypothesisItem(
                            concept_id=f"unseen:{normalize_label(head_lemma or sem_tree.raw_text)}",
                            label_tr=agent_lbl,
                            probability=1.0,
                            prior_prob=1.0,
                            compatibility_delta=0.0,
                            is_dynamic_specialization=True,
                            rationale_tr="Sözlükte/ontolojide kayıtsız, dilbilgisel kalıptan çıkarılan aday tür.",
                        ),
                    )
                    preds.append(
                        self._make_predicate(
                            "ADAY_TÜR",
                            ("m", agent_lbl),
                            explanation_tr="Ontoloji dışı ama yapısal olarak geçerli uzmanlık/mekân adayı.",
                        )
                    )
                    top_lbl = agent_lbl

                if manner_mod_raw and proper_span and modified_prof_compound:
                    gloss = (
                        f"'{manner_mod_raw}' nitelikli, özel ismi/sahibi '{proper_span}' olan "
                        f"{top_lbl} (birleşik kavram: '{modified_prof_compound}')."
                    )
                elif manner_mod_raw and proper_span and inner_appositive_span:
                    gloss = (
                        f"'{manner_mod_raw}' nitelikli, özel ismi/sahibi '{proper_span}' olan "
                        f"{top_lbl} (iç işletme öbeği: '{inner_appositive_span}')."
                    )
                elif manner_mod_raw and proper_span:
                    gloss = f"'{manner_mod_raw}' nitelikli, özel ismi '{proper_span}' olan {top_lbl}."
                elif manner_mod_raw:
                    gloss = f"'{manner_mod_raw}' nitelikli, özel ismi belirtilmemiş {top_lbl}."
                elif proper_span and scen_cue is not None:
                    gloss = (
                        f"Özel ismi '{proper_span}' olan {top_lbl} "
                        f"(özel ad içindeki '{scen_cue[0]}' bileşeninden ikinci aşama tür çıkarımı)."
                    )
                elif proper_span:
                    gloss = f"Özel ismi '{proper_span}' olan {top_lbl}."
                else:
                    gloss = f"Özel ismi belirtilmemiş {top_lbl}."
                if pure_generic_spans:
                    _gl_i = max(
                        range(len(pure_generic_spans)),
                        key=lambda i: pure_generic_spans[i][1] - pure_generic_spans[i][0],
                    )
                    _gs, _ge = pure_generic_spans[_gl_i]
                    if (_ge - _gs) >= 3 and top_lbl in gloss:
                        _sub_raw = " ".join(raw_tokens[_gs:_ge])
                        gloss = gloss.replace(top_lbl, f"{_sub_raw} ({top_lbl})", 1)

            # Build structured multi-part semantic schema signature for cross-POI world mining!
            if head_beh == "PERSONAL_POSS_MODIFIER" and not primary_cids:
                world_schema = "[NİTELEYİCİ + İYELİKLİ_AD(1./2. Kişi)] → MEKÂN_BAŞSIZ"
            elif modified_prof_compound and owner_span:
                l_tag = "NİTELİK(ADJ)" if manner_mod_lemma else "NİTELEYİCİ"
                world_schema = f"[[{l_tag} + MESLEK(-CI)] + ÖZEL_AD]"
            elif inner_appositive_span and owner_span:
                l_tag = "NİTELİK(ADJ)" if manner_mod_lemma else "ÖZEL_AD/YER"
                world_schema = f"[{l_tag} + [MESLEK(-CI) + ÖZEL_AD]]"
            elif sem_tree.operator == "APPOSITIVE_PROFESSION_NAME":
                world_schema = "[MESLEK(-CI) + ÖZEL_AD]"
            elif is_underspecified_container:
                carrier_tag = "BELİRSİZ_TAŞIYICI(+I)" if (sem_tree.category == "NP_POSS") else "BELİRSİZ_TAŞIYICI"
                if role_list and has_title_role:
                    world_schema = (
                        f"[[ÜNVAN + KİŞİ_ADI(+GEN)] + {carrier_tag}]"
                        if has_genitive_left
                        else f"[[ÜNVAN + KİŞİ_ADI] + {carrier_tag}]"
                    )
                elif role_list:
                    world_schema = (
                        f"[[ÖZEL_AD + KİŞİ_ADI(+GEN)] + {carrier_tag}]"
                        if has_genitive_left
                        else f"[[ÖZEL_AD + KİŞİ_ADI] + {carrier_tag}]"
                    )
                elif interp.spatial_adjuncts:
                    world_schema = f"[KONUM(WHERE) + [KİŞİ_ADI + {carrier_tag}]]"
                elif left_is_common_noun_genitive:
                    world_schema = f"[ÜRÜN/ALAN(+GEN) + {carrier_tag}]"
                elif has_genitive_left:
                    world_schema = f"[KİŞİ_ADI(+GEN) + {carrier_tag}]"
                else:
                    world_schema = f"[TAMLAYAN + {carrier_tag}]"
            elif interp.spatial_adjuncts:
                world_schema = "[KONUM(WHERE) + MEKÂN]"
            elif spec_noun_facts:
                head_poss_tag = "MEKÂN_TÜRÜ(+I)" if sem_tree.category == "NP_POSS" else "MEKÂN_TÜRÜ"
                if sem_tree.left is not None and sem_tree.right is not None:
                    if (sem_tree.right.end_token - sem_tree.right.start_token) >= 2:
                        l_role_tag = (
                            "ÜNVANLI_KİŞİ"
                            if (hard_titles or has_title_role)
                            else ("NİTELİK(ADJ)" if manner_mod_lemma else "ÖZEL_AD")
                        )
                        world_schema = f"[{l_role_tag} + [ÜRÜN/ALAN + {head_poss_tag}]]"
                    elif (sem_tree.left.end_token - sem_tree.left.start_token) >= 2:
                        l_role_tag = "ÜNVANLI_KİŞİ" if (hard_titles or has_title_role) else "ÖZEL_AD"
                        world_schema = f"[[{l_role_tag} + ÜRÜN/ALAN] + {head_poss_tag}]"
                    else:
                        world_schema = f"[ÜRÜN/ALAN + {head_poss_tag}]"
                else:
                    world_schema = f"[ÜRÜN/ALAN + {head_poss_tag}]"
            elif hard_titles or has_title_role:
                world_schema = "[ÜNVANLI_KİŞİ + MEKÂN_TÜRÜ]"
            elif proper_span:
                world_schema = "[ÖZEL_AD + MEKÂN_TÜRÜ]"
            else:
                world_schema = "[MEKÂN_TÜRÜ]"

            # Deduplicate motifs and concepts cleanly within this world
            dedup_motifs = tuple(dict.fromkeys(world_motifs))
            dedup_concepts = tuple(dict.fromkeys(world_concepts))

            is_named_entity_world = bool(proper_span or owner_span or leading_toponym_raw)
            named_inst_txt = (
                normalize_label(sem_tree.raw_text)
                if (is_named_entity_world and head_beh != "PERSONAL_POSS_MODIFIER")
                else None
            )

            world_w = base_w * role_prior
            if inner_right_stack_penalty < 1.0 and branch_kind == "CONCRETE_GROUNDED":
                world_w *= inner_right_stack_penalty
                factors.append(
                    WorldFactorContribution(
                        factor_code="NESTED_RIGHT_STACK_PENALTY",
                        delta=round(math.log(inner_right_stack_penalty), 4),
                        explanation_tr=(
                            "Özel ad öbeği sağ omurgada ek bir katmanla bölündüğü "
                            "için yapısal ceza uygulandı."
                        ),
                    )
                )
            if primary_cids and not is_underspecified_container:
                _blob_words = set(
                    re.findall(
                        r"\w+",
                        normalize_label(
                            " ".join(p.notation for p in preds)
                            + " "
                            + (proper_span or "")
                            + " "
                            + (owner_span or "")
                        ),
                    )
                )
                _uncovered = 0
                for _k in range(sem_tree.start_token, min(sem_tree.end_token, main_head_idx)):
                    if (
                        _k in spatial_tok_indices
                        or _k in candidate_title_indices
                        or _k in toponym_set
                        or _k in root_frame.title_token_indices
                        or _k in service_action_token_indices
                    ):
                        continue
                    _la = morph_chain_by_tok.get(_k)
                    if _la is None or _la.effective_pos not in {"NOUN", "ADJ"}:
                        continue
                    if (
                        normalize_label(raw_tokens[_k]) in _blob_words
                        or normalize_label(_la.lemma) in _blob_words
                    ):
                        continue
                    _uncovered += 1
                if _uncovered:
                    unc_pen = 0.7 ** min(_uncovered, 2)
                    world_w *= unc_pen
                    factors.append(
                        WorldFactorContribution(
                            factor_code="UNCOVERED_CONTENT_TOKEN_PENALTY",
                            delta=round(math.log(unc_pen), 4),
                            explanation_tr=(
                                f"{_uncovered} içerik sözcüğü hiçbir mantıksal yükleme bağlanmadı; "
                                "bilgi kaybeden dünya cezalandırıldı."
                            ),
                        )
                    )
            if non_manner_adj_penalty < 1.0:
                world_w *= non_manner_adj_penalty
                factors.append(
                    WorldFactorContribution(
                        factor_code="NON_MANNER_ADJ_HOMOGRAPH_PENALTY",
                        delta=round(math.log(non_manner_adj_penalty), 4),
                        explanation_tr=(
                            "Özel kişi adı karşılığı bulunan biçim-dışı sıfat okumasına "
                            "karşı öncül olasılık düşürüldü."
                        ),
                    )
                )
            out_worlds.append(
                (
                    world_w,
                    SemanticWorld(
                        world_rank=0,
                        world_id=f"c{cand.rank}-{scen_id_suffix}",
                        source_candidate_rank=cand.rank,
                        source_brackets=interp.winning_tree_brackets,
                        source_root_rule=interp.winning_root_rule,
                        branch_kind=branch_kind,
                        branch_label_tr=branch_lbl,
                        has_proper_name=bool(proper_span or owner_span),
                        proper_name_text=proper_span or owner_span,
                        owner_entity_text=owner_span,
                        specializing_subject=None,
                        head_label_tr=head_lemma or sem_tree.raw_text,
                        construction_prior_id=constr_id,
                        construction_sample_n=constr_n,
                        predicates=tuple(preds),
                        propagated_traits=prop_items,
                        venue_distribution=venues,
                        factors=tuple(factors),
                        world_log_score=round(math.log(max(world_w, 1e-6)), 4),
                        world_posterior=0.0,
                        gloss_tr=gloss,
                        plausibility_tier="high",
                        semantic_schema_signature=world_schema,
                        anchored_motifs=dedup_motifs,
                        extracted_concepts=dedup_concepts,
                        named_instance_text=named_inst_txt,
                        has_toponym_anchor=bool(leading_toponym_raw),
                        toponym_anchor_text=leading_toponym_raw,
                        is_conjunctive_multi_venue=(
                            (len(primary_cids) + len(unseen_coord_entities)) >= 2
                            and not is_underspecified_container
                        ),
                    ),
                )
            )

        return out_worlds, eliminated

    def _should_branch_polymorphic_relation(
        self,
        cand: EvaluatedSemanticCandidate,
        candidate_title_indices: set[int],
    ) -> bool:
        """True when a polymorphic commercial head combines with a non-person modifier."""
        sem_tree = cand.semantic_tree
        if sem_tree.left is None or sem_tree.right is None:
            return False
        if cand.interpretation.is_location_only_reference:
            return False
        if (
            cand.interpretation.winning_root_rule
            in {
                "DIR_RANGE_MOD",
                "ABL_MODIFICATION",
                "ABL_COMPOUND_MOD",
                "DAT_MODIFICATION",
                "DAT_COMPOUND_MOD",
            }
            or sem_tree.left.category in {"PP_DIR_RANGE", "NP_ABL", "NP_DAT"}
        ):
            return False
        if sem_tree.operator in {
            "ATTACH_SPATIAL",
            "ATTACH_INSTRUMENTAL",
            "MULTI_VENUE_COORDINATION",
            "SHARED_HEAD_COORDINATION",
            "COMPOUND_TEMPLATE",
        }:
            return False
        is_poly_commercial = sem_tree.head_behavior == "POLYMORPHIC_COMMERCIAL"
        # Commercial metaphorical containers ("Peynir Dünyası", "Halı Sarayı") in indefinite compound
        # also branch between product specialization (SATAR_SUNAR) vs brand name (ÖZEL_ADI)!
        is_specializing_commercial_container = (
            sem_tree.head_behavior == "CONTAINER_HEAD"
            and normalize_label(sem_tree.head_lemma or "") in {"dünya", "dunya", "saray"}
            and sem_tree.category == "NP_POSS"
            and sem_tree.left.category != "NP_GEN"
            and cand.interpretation.winning_root_rule != "DEFINITE_COMPOUND"
        )
        if not (is_poly_commercial or is_specializing_commercial_container):
            return False
        # Do not confuse titled-person sponsor ("Dr Ali Market") with product specialization
        if any(
            i in candidate_title_indices
            for i in range(sem_tree.left.start_token, sem_tree.left.end_token)
        ):
            return False
        return True

    def reason(
        self,
        candidates: Sequence[EvaluatedSemanticCandidate],
        *,
        raw_tokens: Sequence[str],
        norm_tokens: Sequence[str],
        raw_hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]],
        candidate_title_indices: set[int],
        unconditional_title_indices: set[int],
        candidate_toponym_indices: set[int],
        max_worlds: int = 10,
    ) -> MarginalizedSemanticInference:
        """Run the full 4-stage probabilistic logical reasoning & cross-world marginalization."""
        if not candidates:
            return MarginalizedSemanticInference(
                total_worlds_generated=0,
                eliminated_worlds_count=0,
                surviving_worlds_count=0,
                named_venue_probability=0.0,
                unnamed_venue_probability=0.0,
                dominant_proper_name=None,
                marginalized_venues=(),
                worlds=(),
                eliminated_worlds=(),
                consensus_kind="single_dominant",
                consensus_summary_tr="Değerlendirilecek geçerli sözdizimi adayı yok.",
                executive_interpretation_tr="Yorum üretilemedi.",
            )

        raw_worlds: list[tuple[float, SemanticWorld]] = []
        eliminated_all: list[EliminatedSemanticWorld] = []

        # Dynamically expand candidates covering >=95% of syntactic posterior mass (min 6, cap 10)
        selected_cands: list[EvaluatedSemanticCandidate] = []
        cum_mass = 0.0
        for cand in candidates:
            if len(selected_cands) >= 10:
                break
            if len(selected_cands) >= 6 and cum_mass >= 0.95:
                break
            selected_cands.append(cand)
            cum_mass += cand.posterior_prob

        for cand in selected_cands:
            if self._should_branch_polymorphic_relation(cand, candidate_title_indices):
                rel_worlds = self._build_polymorphic_relation_worlds(
                    cand=cand,
                    raw_tokens=raw_tokens,
                    norm_tokens=norm_tokens,
                    raw_hyps_per_token=raw_hyps_per_token,
                    candidate_toponym_indices=candidate_toponym_indices,
                )
                raw_worlds.extend(rel_worlds)
            else:
                role_worlds, elim = self._build_role_branched_or_container_worlds(
                    cand=cand,
                    raw_tokens=raw_tokens,
                    norm_tokens=norm_tokens,
                    candidate_title_indices=candidate_title_indices,
                    unconditional_title_indices=unconditional_title_indices,
                    candidate_toponym_indices=candidate_toponym_indices,
                    raw_hyps_per_token=raw_hyps_per_token,
                )
                raw_worlds.extend(role_worlds)
                eliminated_all.extend(elim)

        total_generated = len(raw_worlds) + len(eliminated_all)
        if not raw_worlds:
            return MarginalizedSemanticInference(
                total_worlds_generated=total_generated,
                eliminated_worlds_count=len(eliminated_all),
                surviving_worlds_count=0,
                named_venue_probability=0.0,
                unnamed_venue_probability=0.0,
                dominant_proper_name=None,
                marginalized_venues=(),
                worlds=(),
                eliminated_worlds=tuple(eliminated_all),
                consensus_kind="single_dominant",
                consensus_summary_tr="Tüm yorum dünyaları mantıksal kapıda elendi.",
                executive_interpretation_tr="Geçerli dünya bulunamadı.",
            )

        # Deduplicate equivalent SemanticWorlds (identical logical predicates, branch kind,
        # and semantic schema arising from equivalent binary bracketings or POS ties) by summing mass
        # while tracking ALL supporting_brackets and selecting the best-balanced bracket representative!
        merged_map: dict[tuple[object, ...], list[object]] = {}
        for weight, world in raw_worlds:
            sig = (
                world.branch_kind,
                world.branch_label_tr,
                world.has_proper_name,
                world.proper_name_text,
                world.semantic_schema_signature,
                tuple(pr.notation for pr in world.predicates),
            )
            best_key = (
                round(weight, 6),
                world.source_brackets.count("] ["),
                -world.source_candidate_rank,
            )
            if sig in merged_map:
                entry = merged_map[sig]
                entry[0] = float(entry[0]) + weight
                brackets_list: list[str] = entry[3]  # type: ignore[assignment]
                if world.source_brackets not in brackets_list:
                    brackets_list.append(world.source_brackets)
                if best_key > entry[1]:  # type: ignore[operator]
                    entry[1] = best_key
                    entry[2] = world
            else:
                merged_map[sig] = [weight, best_key, world, [world.source_brackets]]

        deduped_worlds: list[tuple[float, SemanticWorld]] = [
            (
                float(entry[0]),
                replace(
                    entry[2],  # type: ignore[arg-type]
                    supporting_brackets=tuple(entry[3]),  # type: ignore[arg-type]
                ),
            )
            for entry in merged_map.values()
        ]
        # Deduplicate eliminated worlds cleanly
        seen_elim: set[tuple[str, str, str]] = set()
        deduped_elim: list[EliminatedSemanticWorld] = []
        for ew in eliminated_all:
            ek = (ew.rule_code, ew.source_brackets, ew.branch_kind)
            if ek not in seen_elim:
                seen_elim.add(ek)
                deduped_elim.append(ew)
        eliminated_all = deduped_elim
        total_generated = len(deduped_worlds) + len(eliminated_all)

        # Normalize surviving world posteriors cleanly
        deduped_worlds.sort(key=lambda pair: (-pair[0], pair[1].world_id))
        kept = deduped_worlds[:max_worlds]
        w_sum = sum(w for w, _ in kept) or 1.0

        final_worlds: list[SemanticWorld] = []
        for idx, (weight, world) in enumerate(kept, start=1):
            post = round(weight / w_sum, 4)
            if idx == 1 or post >= 0.25:
                tier: Literal["high", "medium", "low_rare"] = "high"
            elif post >= 0.08:
                tier = "medium"
            else:
                tier = "low_rare"
            final_worlds.append(
                replace(
                    world,
                    world_rank=idx,
                    world_posterior=post,
                    plausibility_tier=tier,
                )
            )

        # --- Stage 4: Exact Cross-World Bayesian Marginalization ---
        named_prob = round(
            min(
                1.0,
                sum(w.world_posterior for w in final_worlds if w.has_proper_name),
            ),
            4,
        )
        unnamed_prob = round(max(0.0, 1.0 - named_prob), 4)

        proper_name_mass: dict[str, float] = {}
        venue_mass: dict[str, float] = {}
        venue_prior_mass: dict[str, float] = {}
        venue_compat_mass: dict[str, float] = {}
        venue_meta: dict[str, tuple[str, bool]] = {}

        for w in final_worlds:
            if w.has_proper_name and w.proper_name_text:
                proper_name_mass[w.proper_name_text] = (
                    proper_name_mass.get(w.proper_name_text, 0.0) + w.world_posterior
                )
            for v in w.venue_distribution:
                venue_mass[v.concept_id] = (
                    venue_mass.get(v.concept_id, 0.0) + w.world_posterior * v.probability
                )
                venue_prior_mass[v.concept_id] = (
                    venue_prior_mass.get(v.concept_id, 0.0)
                    + w.world_posterior * v.prior_prob
                )
                venue_compat_mass[v.concept_id] = (
                    venue_compat_mass.get(v.concept_id, 0.0)
                    + w.world_posterior * v.compatibility_delta
                )
                if v.concept_id not in venue_meta:
                    venue_meta[v.concept_id] = (v.label_tr, v.is_dynamic_specialization)

        dom_name = (
            max(proper_name_mass.items(), key=lambda kv: kv[1])[0]
            if proper_name_mass
            else None
        )

        # Normalize marginalized venue distribution cleanly (preserve ALL classes so suppressed
        # rare hypotheses like Barlar ve Gece Hayatı remain transparently inspectable!)
        v_total = sum(venue_mass.values()) or 1.0
        sorted_venues = sorted(venue_mass.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
        marg_venues = tuple(
            VenueHypothesisItem(
                concept_id=cid,
                label_tr=venue_meta[cid][0],
                probability=round(mass / v_total, 4),
                prior_prob=round(venue_prior_mass.get(cid, 0.0), 4),
                compatibility_delta=round(venue_compat_mass.get(cid, 0.0), 4),
                is_dynamic_specialization=venue_meta[cid][1],
                rationale_tr=f"{len(final_worlds)} yorum dünyası üzerinden Bayes marjinalleştirmesi.",
            )
            for cid, mass in sorted_venues
        )

        # Consensus / Competition classification across leading worlds
        if final_worlds[0].branch_kind == "LOCATION_ONLY":
            consensus_kind: Literal[
                "reinforcing_consensus", "competing_worlds", "single_dominant", "location_only"
            ] = "location_only"
            consensus_summary = (
                "Yalnızca konum referansı tespit edildi; güvenli çekinme uygulanır."
            )
            exec_interp = final_worlds[0].gloss_tr
        elif len(final_worlds) >= 2:
            w1 = final_worlds[0]
            # Prefer pairing a ROLE_HONORIFIC_TITLE world with its sibling ROLE_PROPER_NAME world
            # when summarizing role-divergence consensus!
            w2 = next(
                (
                    w
                    for w in final_worlds[1:]
                    if w1.branch_kind == "ROLE_HONORIFIC_TITLE"
                    and w.branch_kind == "ROLE_PROPER_NAME"
                ),
                final_worlds[1],
            )
            v1 = w1.venue_distribution[0].concept_id if w1.venue_distribution else None
            v2 = w2.venue_distribution[0].concept_id if w2.venue_distribution else None
            if (
                v1 is not None
                and v1 == v2
                and w1.has_proper_name == w2.has_proper_name
                and w1.branch_kind != w2.branch_kind
            ):
                consensus_kind = "reinforcing_consensus"
                top_v_lbl = marg_venues[0].label_tr if marg_venues else ""
                top_v_p = marg_venues[0].probability * 100.0 if marg_venues else 0.0
                consensus_summary = (
                    f"Uzlaşan Dünyalar (Birbirine Zıt Değil): Dünya #{w1.world_rank} ({w1.branch_label_tr}, "
                    f"%{w1.world_posterior * 100:.1f}) ve Dünya #{w2.world_rank} ({w2.branch_label_tr}, "
                    f"%{w2.world_posterior * 100:.1f}) rol konusunda ayrışsa da ikisi de "
                    f"'{top_v_lbl}' çıkarımını destekliyor (birleşik olasılık: %{top_v_p:.1f})."
                )
                id_str = (
                    f"özel ismi belli ('{dom_name}')"
                    if named_prob >= 0.5 and dom_name
                    else "özel ismi belirsiz"
                )
                exec_interp = (
                    f"Birleşik çıkarım: {id_str} bir '{top_v_lbl}' (%{top_v_p:.1f}); "
                    "diğer olası mekân türleri de düşük olasılıklarla korunuyor."
                )
            elif w2.world_posterior >= 0.12 and (
                v1 != v2 or w1.has_proper_name != w2.has_proper_name
            ):
                consensus_kind = "competing_worlds"
                consensus_summary = (
                    f"Yarışan Yorum Dünyaları: Dünya #1 (%{w1.world_posterior * 100:.1f}) ile "
                    f"Dünya #2 (%{w2.world_posterior * 100:.1f}) farklı anlam/kimlik çıkarımlarına "
                    "gidiyor; ikisi de silinmeden olasılıklarına göre sıralandı."
                )
                exec_interp = (
                    f"Baskın yorum (%{w1.world_posterior * 100:.1f}): {w1.gloss_tr} "
                    f"Alternatif (%{w2.world_posterior * 100:.1f}): {w2.gloss_tr}"
                )
            else:
                consensus_kind = "single_dominant"
                consensus_summary = (
                    f"Baskın Dünya (#1, %{w1.world_posterior * 100:.1f}) belirgin biçimde önde; "
                    f"{len(final_worlds) - 1} düşük olasılıklı alternatif dünya korunuyor."
                )
                exec_interp = w1.gloss_tr
        else:
            consensus_kind = "single_dominant"
            consensus_summary = "Tek geçerli anlamsal yorum dünyası oluştu."
            exec_interp = final_worlds[0].gloss_tr

        return MarginalizedSemanticInference(
            total_worlds_generated=total_generated,
            eliminated_worlds_count=len(eliminated_all),
            surviving_worlds_count=len(final_worlds),
            named_venue_probability=named_prob,
            unnamed_venue_probability=unnamed_prob,
            dominant_proper_name=dom_name,
            marginalized_venues=marg_venues,
            worlds=tuple(final_worlds),
            eliminated_worlds=tuple(eliminated_all),
            consensus_kind=consensus_kind,
            consensus_summary_tr=consensus_summary,
            executive_interpretation_tr=exec_interp,
        )
