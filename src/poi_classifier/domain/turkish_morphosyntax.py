"""Modular 4-layer Turkish morpho-syntactic & lexical sense analysis engine.

Architecture (see ``docs/turkish-morphosyntactic-architecture.md``):
- Layer 0 (``RootLexicon``): Modular Prefix-Trie root registry with automatic
  Turkish consonant lenition (p/ç/t/k -> b/c/d/ğ), vowel drop allomorphs,
  syntactic ``HeadRole`` tags, and lexical ``SenseHypothesis`` priors.
- Layer 1 (``RootFirstMorphemeSegmenter``): Strictly surface-only &
  phonology-only left-to-right root-prefix matching + DFS suffix covering
  (function-agnostic and POS-agnostic). Emits unique surface chains (e.g.
  ``"dondurmacı"`` -> ``don + -dur + -ma + -cı`` & ``dondurma + -cı``;
  ``"yapmamalı"`` -> ``yap + -ma + -malı`` & ``yap + -ma + -ma + -lı``) and
  prevents phantom roots (e.g. ``"sinema"`` never splits into ``"sin-e-ma"``).
- Layer 2 (``MorphotacticAndSenseScorer``): Expands each surface suffix chain
  into grammatical function hypotheses (e.g. ``-ma`` -> ``NEGATION`` vs
  ``VERBAL_NOUN``, ``-malı`` -> ``NECESSITATIVE``, ``-lı`` -> ``WITH_ATTR``),
  then scores them via root POS compatibility, morphotactic transition
  probabilities, and the lexicalization economy prior.
- Layer 3 (``CompoundNPAndContextResolver``): Resolves Turkish right-headed
  nominal compounds (peeling ``LEGAL_SHELL`` tails, distinguishing
  ``CONCRETE_HEAD`` vs ``CONTAINER_HEAD``, preserving same-branch subtype
  modifiers, discounting cross-root possessor modifiers, and updating sense
  probabilities with context).
- Layer 4 (``TypoAndLoanwordWrapper``): Fast-path direct lookup; slow-path
  Trie-guided Damerau-Levenshtein distance-1 & loanword recovery re-invoking
  the exact same Layer 1 -> Layer 2 pipeline with a typo penalty.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
import itertools
import math
from pathlib import Path
import re
import threading
from typing import Literal

from poi_classifier.concept_extraction.phrase import TOKEN_PATTERN
from poi_classifier.domain.turkish_compositional_semantics import (
    StructuredSemanticInterpretation,
    TurkishCompositionalSemanticsEngine,
)
from poi_classifier.domain.turkish_np_grammar import (
    _APOSTROPHE_INFLECTION_MAP,
    GRAMMAR_RULE_LABELS_TR,
    SyntaxTreeNode,
    TurkishNPChartParser,
    _has_apostrophe_between,
    is_spatial_relator_token,
)
from poi_classifier.domain.turkiye_ontology import (
    TURKIYE_ONTOLOGY_SPECS,
    OntologyConceptSpec,
)
from poi_classifier.text import normalize_label

_NP_CHART_PARSER = TurkishNPChartParser()

# ---------------------------------------------------------------------------
# Public Types & Data Contracts
# ---------------------------------------------------------------------------

POS = Literal["NOUN", "VERB", "ADJ", "PROPER", "CONJ", "POSTP", "UNKNOWN"]

HeadRole = Literal[
    "CONCRETE_HEAD",
    "POLYMORPHIC_COMMERCIAL",
    "CONTAINER_HEAD",
    "SPATIAL_REL_HEAD",
    "LEGAL_SHELL",
    "ADDRESS_HEAD",
    "DOMAIN_MODIFIER",
    "PROPER_OR_AMBIGUOUS",
]

SuffixFunction = Literal[
    "CAUSATIVE",
    "NEGATION",
    "VERBAL_NOUN",
    "INFINITIVE",
    "NECESSITATIVE",
    "PARTICIPLE_AN",
    "PARTICIPLE_MIS",
    "AGENTIVE",
    "NESS_ABSTRACTION",
    "WITH_ATTR",
    "WITHOUT_ATTR",
    "PLURAL",
    "POSSESSIVE_1SG",
    "POSSESSIVE_2SG",
    "POSSESSIVE_3SG",
    "POSSESSIVE_1PL",
    "POSSESSIVE_2PL",
    "ACCUSATIVE",
    "LOCATIVE",
    "ABLATIVE",
    "DATIVE",
    "GENITIVE",
    "INSTRUMENTAL",
    "RELATIONAL_KI",
]

PhraseRole = Literal[
    "PRIMARY_CONCRETE_HEAD",
    "POLYMORPHIC_COMMERCIAL_HEAD",
    "TRANSPARENT_CONTAINER_HEAD",
    "GOVERNING_DOMAIN_MODIFIER",
    "COMPOUND_CONCEPT_MODIFIER",
    "SUPPRESSED_POSSESSOR_MODIFIER",
    "SPATIAL_LANDMARK",
    "SPATIAL_RELATOR",
    "COORDINATOR_CONJ",
    "INSTRUMENTAL_ADJUNCT",
    "PEELED_LEGAL_SHELL",
    "ADDRESS_HEAD",
    "HONORIFIC_TITLE",
    "PROPER_MODIFIER",
    "LOCATION_QUALIFIER",
    "UNRESOLVED",
]

ConstituentRole = Literal[
    "CONCEPT_HEAD",
    "COMPOUND_CONCEPT_HEAD",
    "TRANSPARENT_CONTAINER_HEAD",
    "GOVERNING_DOMAIN_MODIFIER",
    "SUPPRESSED_POSSESSOR_MODIFIER",
    "SPATIAL_ADJUNCT",
    "INSTRUMENTAL_ADJUNCT",
    "COORDINATOR_CONJ",
    "PROPER_ACRONYM",
    "TITLED_PERSON",
    "PROPER_ENTITY",
    "LOCATION_QUALIFIER",
    "ADDRESS_HEAD",
    "PEELED_LEGAL_SHELL",
    "UNRESOLVED",
]

BranchKind = Literal[
    "full_compound",
    "entity_plus_compound",
    "entity_plus_compositional",
    "single_head",
]


@dataclass(frozen=True)
class SenseHypothesis:
    """One lexical sense hypothesis of a root with context boost triggers."""

    sense_id: str
    concept_id: str | None
    label: str
    prior: float
    required_pos: POS = "NOUN"
    context_boost_keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class RootEntry:
    """One entry in the modular Layer-0 Turkish root lexicon."""

    surface: str
    lemma: str
    pos: POS
    head_role: HeadRole
    bound_allomorphs: tuple[str, ...] = ()
    senses: tuple[SenseHypothesis, ...] = ()
    allow_voicing: bool | None = None
    allow_vowel_drop: bool | None = None
    allow_doubling: bool = False
    inverse_harmony: bool = False


@dataclass(frozen=True)
class SurfaceSuffix:
    """Layer-1 surface-only Turkish suffix allomorph (function- & POS-agnostic)."""

    surface: str
    canonical: str
    requires_vowel_harmony: bool = True
    harmony_type: Literal["2way", "4way", "none"] = "4way"
    buffer_consonant: str | None = None
    requires_vowel_final_stem: bool = False
    requires_preceding_possessive_surface: bool = False
    is_bound_suffix: bool = False
    subject_to_consonant_assimilation: bool = False


@dataclass(frozen=True)
class SuffixFunctionSpec:
    """Layer-2 grammatical function mapping for a surface suffix canonical."""

    function: SuffixFunction
    attaches_to_pos: frozenset[POS]
    resulting_pos: POS
    function_prior: float = 1.0


@dataclass(frozen=True)
class AppliedSuffix:
    """Layer-2 suffix step with assigned grammatical function & resulting POS."""

    surface: str
    canonical: str
    function: SuffixFunction
    resulting_pos: POS


@dataclass(frozen=True)
class MorphemeSegmentation:
    """Layer-1 output: one unique surface root + suffix-chain decomposition."""

    surface_word: str
    matched_root_surface: str
    root_entries: tuple[RootEntry, ...]
    suffixes: tuple[SurfaceSuffix, ...]
    is_typo_corrected: bool = False
    original_surface: str | None = None

    @property
    def root_entry(self) -> RootEntry:
        """Primary matched root entry (convenience alias for single-entry roots)."""
        return self.root_entries[0]

    def format_chain(self) -> str:
        lemma = self.root_entries[0].lemma
        if not self.suffixes:
            return lemma
        parts = [lemma, *(f"-{s.surface}" for s in self.suffixes)]
        return " + ".join(parts)


@dataclass(frozen=True)
class ScoredWordHypothesis:
    """Layer-2 output: function-labeled, morphotactically & lexically scored hypothesis."""

    segmentation: MorphemeSegmentation
    root_entry: RootEntry
    applied_suffixes: tuple[AppliedSuffix, ...]
    morphotactic_prob: float
    economy_prior: float
    sense: SenseHypothesis | None
    combined_word_prob: float
    has_possessive_3sg: bool
    has_agentive: bool
    effective_pos: POS
    effective_head_role: HeadRole

    def format_chain(self, *, include_functions: bool = False) -> str:
        if not include_functions:
            return self.segmentation.format_chain()
        root_tag = f"{self.root_entry.lemma}[{self.root_entry.pos}]"
        if not self.applied_suffixes:
            return root_tag
        parts = [
            root_tag,
            *(f"-{s.surface}[{s.function}]" for s in self.applied_suffixes),
        ]
        return " + ".join(parts)


@dataclass(frozen=True)
class PhraseTokenAnalysis:
    """Layer-3 output: contextual & compound-NP role assigned to one token."""

    token_index: int
    raw_token: str
    normalized_token: str
    hypotheses: tuple[ScoredWordHypothesis, ...]
    selected_hypothesis: ScoredWordHypothesis | None
    phrase_role: PhraseRole
    role_weight_multiplier: float
    role_explanation: str


@dataclass(frozen=True)
class TokenSignalAdjustment:
    """Actionable signal / role summary for downstream EvidenceClassifier."""

    token_index: int
    concept_id: str | None
    matched_text: str
    phrase_role: PhraseRole
    base_weight: float
    role_weight_multiplier: float
    adjusted_weight: float
    has_possessive_3sg: bool
    is_typo_corrected: bool
    reason: str


@dataclass(frozen=True)
class PhraseConstituent:
    """One syntactically grouped NP constituent (acronym, titled person, compound head)."""

    start_token_index: int
    end_token_index: int
    raw_text: str
    decomposition: str
    constituent_role: ConstituentRole
    role_weight_multiplier: float
    is_typo_corrected: bool = False
    explanation: str = ""


@dataclass(frozen=True)
class PhraseParseBranch:
    """Stage-1 grammatical bracketing & semantic-sense branch with candidate patterns."""

    branch_id: str
    branch_kind: BranchKind
    structural_label: str
    bracketed_formula: str
    constituents: tuple[PhraseConstituent, ...]
    candidate_patterns: tuple[str, ...]
    primary_pattern: str
    target_concept_id: str | None
    target_sense_label: str | None
    structural_prior: float
    contextual_score: float
    is_primary_branch: bool = False
    explanation: str = ""
    candidate_concept_ids: tuple[str, ...] = ()
    semantic_readings: tuple[str, ...] = ()
    tamlayan_text: str = ""
    tamlanan_text: str = ""
    tree_brackets: str = ""
    grammar_rule: str = ""


@dataclass(frozen=True)
class PhraseAnalysisResult:
    """Layer-3 full morpho-syntactic & compositional semantic analysis of a POI phrase."""

    raw_text: str
    tokens: tuple[PhraseTokenAnalysis, ...]
    effective_head_index: int | None
    clause_boundaries: tuple[tuple[int, int], ...] = ()
    candidate_signals: tuple[TokenSignalAdjustment, ...] = ()
    constituents: tuple[PhraseConstituent, ...] = ()
    parse_branches: tuple[PhraseParseBranch, ...] = ()
    semantic_interpretations: tuple[StructuredSemanticInterpretation, ...] = ()

    @property
    def primary_semantic_interpretation(self) -> StructuredSemanticInterpretation | None:
        return self.semantic_interpretations[0] if self.semantic_interpretations else None

    @property
    def is_location_only_reference(self) -> bool:
        return bool(self.semantic_interpretations) and all(
            s.is_location_only_reference for s in self.semantic_interpretations
        )


# ---------------------------------------------------------------------------
# Phonology Constants & Helpers
# ---------------------------------------------------------------------------

_VOWELS = frozenset("aeıioöuü")
_NARROW_VOWELS = frozenset("ıiuü")
_BACK_VOWELS = frozenset("aıou")
_FRONT_VOWELS = frozenset("eiöü")
_VOICELESS_CONSONANTS = frozenset("fstkçşhp")
_STOP_LENITION_MAP: dict[str, str] = {"p": "b", "ç": "c", "t": "d"}
_ASCII_FOLD_MAP = str.maketrans(
    {"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u"}
)

# Directional / deictic stems ending in r+{ı,i,a} that undergo colloquial final vowel elision
# before locative/ablative suffixes (e.g. "içerde", "dışarda", "burda", "orda").
_DIRECTIONAL_ELISION_ROOTS = frozenset(
    {"içeri", "dışarı", "ileri", "yukarı", "bura", "şura", "ora"}
)
_DIRECTIONAL_ELISION_SUFFIX_CANONICALS = frozenset({"-DA", "-DAn"})

# Abbreviations / acronyms that may only match as standalone tokens (tail == "")
_ABBREVIATION_LEMMAS = frozenset(
    {
        "atm",
        "ptt",
        "ltd",
        "şti",
        "san",
        "tic",
        "cad",
        "sk",
        "mah",
        "apt",
        "asm",
        "avm",
        "gsm",
        "qnb",
        "teb",
    }
)

# Monosyllabic roots that undergo consonant lenition (p/ç/t/k -> b/c/d/ğ)
_MONO_LENITION_ROOTS = frozenset({"yurt", "tat", "kap", "dip", "uç", "renk"})

# Multi-syllabic roots that resist consonant lenition (Arabic/Persian/French -t loanwords
# and post-consonantal -rk/-nk clusters; Turkish -ik nouns like klinik->kliniği,
# poliklinik->polikliniği, butik->butiği, müzik->müziği DO undergo regular k->ğ lenition!).
_LENITION_EXCEPTIONS = frozenset(
    {
        "market",
        "süpermarket",
        "supermarket",
        "inşaat",
        "nakliyat",
        "ticaret",
        "sanat",
        "devlet",
        "hükümet",
        "hükumet",
        "hizmet",
        "emniyet",
        "spor",
        "park",
        "bank",
        "akaryakıt",
        "anıt",
        "konut",
        "yurt",  # handled explicitly via _MONO_LENITION_ROOTS
    }
)

_INVERSE_HARMONY_FRONT_MAP: dict[str, str] = {
    "a": "e",
    "ı": "i",
    "o": "ö",
    "u": "ü",
}

_FOUR_WAY_HARMONY: dict[str, str] = {
    "a": "ı",
    "ı": "ı",
    "e": "i",
    "i": "i",
    "o": "u",
    "u": "u",
    "ö": "ü",
    "ü": "ü",
}

_TWO_WAY_HARMONY: dict[str, str] = {
    "a": "a",
    "ı": "a",
    "o": "a",
    "u": "a",
    "e": "e",
    "i": "e",
    "ö": "e",
    "ü": "e",
}

_DERIVATIONAL_FUNCTIONS: frozenset[SuffixFunction] = frozenset(
    {
        "CAUSATIVE",
        "NEGATION",
        "VERBAL_NOUN",
        "INFINITIVE",
        "PARTICIPLE_AN",
        "PARTICIPLE_MIS",
        "AGENTIVE",
        "NESS_ABSTRACTION",
        "WITH_ATTR",
        "WITHOUT_ATTR",
    }
)

_POSSESSIVE_FUNCTIONS: frozenset[SuffixFunction] = frozenset(
    {
        "POSSESSIVE_1SG",
        "POSSESSIVE_2SG",
        "POSSESSIVE_3SG",
        "POSSESSIVE_1PL",
        "POSSESSIVE_2PL",
    }
)

_INFLECTIONAL_FUNCTIONS: frozenset[SuffixFunction] = frozenset(
    {
        "NECESSITATIVE",
        "PLURAL",
        "POSSESSIVE_1SG",
        "POSSESSIVE_2SG",
        "POSSESSIVE_3SG",
        "POSSESSIVE_1PL",
        "POSSESSIVE_2PL",
        "ACCUSATIVE",
        "LOCATIVE",
        "ABLATIVE",
        "DATIVE",
        "GENITIVE",
        "INSTRUMENTAL",
    }
)

_CASE_FUNCTIONS: frozenset[SuffixFunction] = frozenset(
    {"ACCUSATIVE", "LOCATIVE", "ABLATIVE", "DATIVE", "GENITIVE", "INSTRUMENTAL"}
)

# Purely surface-level set of possessive-like endings that can precede
# Turkish pronominal-n case suffixes (-nda/-nde/-ndan/-nden/-na/-ne/-nı/-ni/-nu/-nü) in Layer 1.
# Grammatical verification (prev_func == "POSSESSIVE_3SG") happens in Layer 2.
_PRONOMINAL_N_PRECEDING_SURFACES: frozenset[str] = frozenset(
    {"ı", "i", "u", "ü", "sı", "si", "su", "sü"}
)

_PRONOMINAL_N_CANONICALS: frozenset[str] = frozenset({"-nDA", "-nDAn", "-nA", "-nI"})


def _ascii_fold(text: str) -> str:
    return text.translate(_ASCII_FOLD_MAP)


def _is_pure_ascii(text: str) -> bool:
    return all(ord(ch) < 128 for ch in text)


def _last_vowel(text: str) -> str | None:
    for ch in reversed(text):
        if ch in _VOWELS:
            return ch
    return None


def _first_vowel(text: str) -> str | None:
    for ch in text:
        if ch in _VOWELS:
            return ch
    return None


def _vowel_count(text: str) -> int:
    return sum(1 for ch in text if ch in _VOWELS)


# Closed Turkish high-vowel syncope (ünlü düşmesi) nominal class, used only as
# fallback when allow_vowel_drop is None (e.g. ontology bootstrap before Zemberek
# flags or standalone minimal lexicons). Arbitrary CVC words (tatil, deniz, sınıf,
# bakım, eğitim) do NOT undergo syncope in Turkish!
_CANONICAL_SYNCOPE_ROOTS: frozenset[str] = frozenset(
    {
        "ağız",
        "akıl",
        "alın",
        "asıl",
        "bağır",
        "beniz",
        "beyin",
        "boyun",
        "böğür",
        "burun",
        "cebir",
        "çevir",
        "devir",
        "emir",
        "fasıl",
        "fikir",
        "geniz",
        "göğüs",
        "gönül",
        "hacim",
        "hapis",
        "hatır",
        "hüküm",
        "hüzün",
        "isim",
        "kabir",
        "kahır",
        "karın",
        "kayıp",
        "kayıt",
        "keşif",
        "keyif",
        "kibir",
        "kısım",
        "koyun",
        "kutup",
        "lütuf",
        "metin",
        "meyil",
        "nakil",
        "nefis",
        "nehir",
        "nesil",
        "oğul",
        "omuz",
        "ömür",
        "resim",
        "sabır",
        "satır",
        "seyir",
        "sihir",
        "şehir",
        "şükür",
        "ufuk",
        "vakit",
        "vasıf",
        "zehir",
        "zihin",
        "zulüm",
    }
)

# Canonical Turkish irregular y-buffer prevocalic nominal bound stems:
# "su" -> "suy-" (suyu, suyun, suyum, suyunda) and "ne" -> "ney-" (neyi, neyin).
_Y_BUFFER_NOMINAL_ROOTS: dict[str, str] = {
    "su": "suy",
    "ne": "ney",
}


def _generate_bound_allomorphs(
    lemma: str,
    *,
    allow_voicing: bool | None = None,
    allow_vowel_drop: bool | None = None,
    allow_doubling: bool = False,
) -> tuple[str, ...]:
    """Algorithmically generate Turkish lenition, high-vowel syncope, doubling & elision stems."""

    norm = normalize_label(lemma)
    if len(norm) < 2:
        return ()

    variants: list[str] = []

    # 0. Canonical Turkish y-buffer prevocalic nominal stems ("su" -> "suy-", "ne" -> "ney-")
    if norm in _Y_BUFFER_NOMINAL_ROOTS:
        variants.append(_Y_BUFFER_NOMINAL_ROOTS[norm])

    # 1. Consonant doubling (ünsüz türemesi: hak -> hakk-, sır -> sırr-, af -> aff-, tıp -> tıbb-)
    if allow_doubling and norm[-1] not in _VOWELS:
        if allow_voicing is True and norm[-1] in _STOP_LENITION_MAP:
            voiced = _STOP_LENITION_MAP[norm[-1]]
            variants.append(norm[:-1] + voiced + voiced)
        else:
            variants.append(norm + norm[-1])

    if len(norm) < 3:
        return tuple(dict.fromkeys(v for v in variants if v and v != norm))

    # 2. High-vowel syncope (orta/son hece dar ünlü düşmesi): C + V_narrow + C
    #    - allow_vowel_drop=True: explicitly flagged (e.g. Zemberek [A:LastVowelDrop])
    #    - allow_vowel_drop=None: closed Turkish syncope class (never arbitrary CVC nouns like tatil/deniz)
    #    - allow_vowel_drop=False: explicitly non-syncopating lexicon entry
    should_syncope = False
    if (
        len(norm) >= 4
        and norm[-1] not in _VOWELS
        and norm[-2] in _NARROW_VOWELS
        and norm[-3] not in _VOWELS
    ):
        if allow_vowel_drop is True:
            should_syncope = True
        elif allow_vowel_drop is None:
            should_syncope = norm in _CANONICAL_SYNCOPE_ROOTS
    if should_syncope:
        dropped = norm[:-2] + norm[-1]
        if allow_voicing is not False and dropped[-1] in _STOP_LENITION_MAP:
            variants.append(dropped[:-1] + _STOP_LENITION_MAP[dropped[-1]])
        if allow_voicing is not True or dropped[-1] not in _STOP_LENITION_MAP:
            variants.append(dropped)

    # 3. Directional / deictic final-vowel elision before locative/ablative (içeri -> içer-)
    if (
        norm in _DIRECTIONAL_ELISION_ROOTS
        and len(norm) >= 4
        and norm[-2] == "r"
        and norm[-1] in "ıia"
    ):
        variants.append(norm[:-1])

    # 4. Consonant lenition (ünsüz yumuşaması: p/ç/t/k -> b/c/d/ğ, nk -> ng)
    if allow_voicing is True:
        can_lenite = True
    elif allow_voicing is False:
        can_lenite = False
    else:
        can_lenite = (
            norm in _MONO_LENITION_ROOTS
            or (_vowel_count(norm) >= 2 and norm not in _LENITION_EXCEPTIONS)
        )
    if can_lenite:
        if norm.endswith("nk"):
            variants.append(norm[:-2] + "ng")
        elif norm.endswith(("p", "ç", "t")):
            variants.append(norm[:-1] + _STOP_LENITION_MAP[norm[-1]])
        elif norm.endswith("k") and len(norm) >= 3 and norm[-2] in _VOWELS:
            variants.append(norm[:-1] + "ğ")

    return tuple(dict.fromkeys(v for v in variants if v and v != norm))


# ---------------------------------------------------------------------------
# Layer-1 Surface Suffix Inventory (Function-Agnostic, Unique Surfaces)
# ---------------------------------------------------------------------------


def _build_default_surface_suffix_inventory() -> tuple[SurfaceSuffix, ...]:
    items: list[SurfaceSuffix] = []
    seen_surfaces: set[str] = set()

    def add_group(
        surfaces: Sequence[str],
        canonical: str,
        *,
        harmony_type: Literal["2way", "4way", "none"] = "4way",
        requires_vowel_harmony: bool = True,
        buffer_consonant: str | None = None,
        requires_vowel_final_stem: bool = False,
        requires_preceding_possessive_surface: bool = False,
        is_bound_suffix: bool = False,
        subject_to_consonant_assimilation: bool = False,
    ) -> None:
        for s in surfaces:
            if s in seen_surfaces:
                raise ValueError(
                    f"Duplicate surface suffix '{s}' in Layer-1 inventory; "
                    "homonymous grammatical functions belong in Layer 2."
                )
            seen_surfaces.add(s)
            items.append(
                SurfaceSuffix(
                    surface=s,
                    canonical=canonical,
                    requires_vowel_harmony=requires_vowel_harmony,
                    harmony_type=harmony_type,
                    buffer_consonant=buffer_consonant,
                    requires_vowel_final_stem=requires_vowel_final_stem,
                    requires_preceding_possessive_surface=requires_preceding_possessive_surface,
                    is_bound_suffix=is_bound_suffix,
                    subject_to_consonant_assimilation=subject_to_consonant_assimilation,
                )
            )

    # Unique surface suffix forms (zero grammatical function duplication)
    add_group(
        ("dır", "dir", "dur", "dür", "tır", "tir", "tur", "tür"),
        "-DIr",
        harmony_type="4way",
        subject_to_consonant_assimilation=True,
    )
    add_group(("ma", "me"), "-mA", harmony_type="2way")
    add_group(("malı", "meli"), "-mAlI", harmony_type="2way")
    add_group(("ış", "iş", "uş", "üş"), "-Iş", harmony_type="4way")
    add_group(
        ("yış", "yiş", "yuş", "yüş"),
        "-yIş",
        harmony_type="4way",
        buffer_consonant="y",
    )
    add_group(("mak", "mek"), "-mAk", harmony_type="2way")
    # Turkish productive verbal participles: -(y)An (sıfat-fiil: gelen, kaybolan, parlayan)
    # and -mIş (geçmiş zaman sıfat-fiili: sıkılmış, kızarmış, pişmiş)
    add_group(("an", "en"), "-An", harmony_type="2way")
    add_group(("yan", "yen"), "-yAn", harmony_type="2way", buffer_consonant="y")
    add_group(("mış", "miş", "muş", "müş"), "-mIş", harmony_type="4way")
    add_group(
        ("cı", "ci", "cu", "cü", "çı", "çi", "çu", "çü"),
        "-CI",
        harmony_type="4way",
        subject_to_consonant_assimilation=True,
    )
    add_group(("lık", "lik", "luk", "lük"), "-lIk", harmony_type="4way")
    add_group(
        ("lığ", "liğ", "luğ", "lüğ"),
        "-lIk",
        harmony_type="4way",
        is_bound_suffix=True,
    )
    add_group(("lı", "li", "lu", "lü"), "-lI", harmony_type="4way")
    add_group(("sız", "siz", "suz", "süz"), "-sIz", harmony_type="4way")
    add_group(("lar", "ler"), "-lAr", harmony_type="2way")
    add_group(
        ("sı", "si", "su", "sü"),
        "-sI",
        harmony_type="4way",
        buffer_consonant="s",
    )
    add_group(
        ("yı", "yi", "yu", "yü"),
        "-yI",
        harmony_type="4way",
        buffer_consonant="y",
    )
    add_group(
        ("nı", "ni", "nu", "nü"),
        "-nI",
        harmony_type="4way",
        requires_preceding_possessive_surface=True,
    )
    add_group(("ı", "i", "u", "ü"), "-I", harmony_type="4way")
    # Turkish possessive paradigm (vowel-final vs. consonant-final allomorphs)
    add_group(
        ("m",),
        "-m",
        harmony_type="none",
        requires_vowel_harmony=False,
        requires_vowel_final_stem=True,
    )
    add_group(("ım", "im", "um", "üm"), "-(I)m", harmony_type="4way")
    add_group(
        ("n",),
        "-n",
        harmony_type="none",
        requires_vowel_harmony=False,
        requires_vowel_final_stem=True,
    )
    add_group(
        ("mız", "miz", "muz", "müz"),
        "-mIz",
        harmony_type="4way",
        requires_vowel_final_stem=True,
    )
    add_group(("ımız", "imiz", "umuz", "ümüz"), "-(I)mIz", harmony_type="4way")
    add_group(
        ("nız", "niz", "nuz", "nüz"),
        "-nIz",
        harmony_type="4way",
        requires_vowel_final_stem=True,
    )
    add_group(("ınız", "iniz", "unuz", "ünüz"), "-(I)nIz", harmony_type="4way")
    add_group(
        ("nın", "nin", "nun", "nün"),
        "-nIn",
        harmony_type="4way",
        buffer_consonant="n",
    )
    add_group(("ın", "in", "un", "ün"), "-(I)n", harmony_type="4way")
    add_group(
        ("da", "de", "ta", "te"),
        "-DA",
        harmony_type="2way",
        subject_to_consonant_assimilation=True,
    )
    add_group(
        ("nda", "nde"),
        "-nDA",
        harmony_type="2way",
        requires_preceding_possessive_surface=True,
    )
    add_group(
        ("dan", "den", "tan", "ten"),
        "-DAn",
        harmony_type="2way",
        subject_to_consonant_assimilation=True,
    )
    add_group(
        ("ndan", "nden"),
        "-nDAn",
        harmony_type="2way",
        requires_preceding_possessive_surface=True,
    )
    add_group(
        ("ya", "ye"),
        "-(y)A",
        harmony_type="2way",
        buffer_consonant="y",
    )
    add_group(("a", "e"), "-(y)A", harmony_type="2way")
    add_group(
        ("na", "ne"),
        "-nA",
        harmony_type="2way",
        requires_preceding_possessive_surface=True,
    )
    add_group(
        ("yla", "yle"),
        "-ylA",
        harmony_type="2way",
        buffer_consonant="y",
    )
    add_group(
        ("la", "le"),
        "-lA",
        harmony_type="2way",
    )
    add_group(
        ("ki",),
        "-ki",
        harmony_type="none",
        requires_vowel_harmony=False,
    )

    return tuple(items)


DEFAULT_SURFACE_SUFFIX_INVENTORY: tuple[SurfaceSuffix, ...] = (
    _build_default_surface_suffix_inventory()
)

# ---------------------------------------------------------------------------
# Layer-2 Grammatical Function Registry (Canonical Surface -> Functions)
# ---------------------------------------------------------------------------

SURFACE_CANONICAL_TO_FUNCTIONS: dict[str, tuple[SuffixFunctionSpec, ...]] = {
    "-DIr": (
        SuffixFunctionSpec("CAUSATIVE", frozenset({"VERB"}), "VERB"),
    ),
    "-mA": (
        SuffixFunctionSpec("NEGATION", frozenset({"VERB"}), "VERB"),
        SuffixFunctionSpec("VERBAL_NOUN", frozenset({"VERB"}), "NOUN"),
    ),
    "-mAlI": (
        SuffixFunctionSpec("NECESSITATIVE", frozenset({"VERB"}), "VERB"),
    ),
    "-Iş": (
        SuffixFunctionSpec("VERBAL_NOUN", frozenset({"VERB"}), "NOUN"),
    ),
    "-yIş": (
        SuffixFunctionSpec("VERBAL_NOUN", frozenset({"VERB"}), "NOUN"),
    ),
    "-mAk": (
        SuffixFunctionSpec("INFINITIVE", frozenset({"VERB"}), "NOUN"),
    ),
    "-An": (
        SuffixFunctionSpec("PARTICIPLE_AN", frozenset({"VERB"}), "ADJ", function_prior=0.90),
    ),
    "-yAn": (
        SuffixFunctionSpec("PARTICIPLE_AN", frozenset({"VERB"}), "ADJ", function_prior=0.90),
    ),
    "-mIş": (
        SuffixFunctionSpec("PARTICIPLE_MIS", frozenset({"VERB"}), "ADJ", function_prior=0.90),
    ),
    "-CI": (
        SuffixFunctionSpec("AGENTIVE", frozenset({"NOUN"}), "NOUN"),
    ),
    "-lIk": (
        SuffixFunctionSpec("NESS_ABSTRACTION", frozenset({"NOUN", "ADJ"}), "NOUN"),
    ),
    "-lI": (
        SuffixFunctionSpec("WITH_ATTR", frozenset({"NOUN"}), "ADJ"),
    ),
    "-sIz": (
        SuffixFunctionSpec("WITHOUT_ATTR", frozenset({"NOUN"}), "ADJ"),
    ),
    "-lAr": (
        SuffixFunctionSpec("PLURAL", frozenset({"NOUN"}), "NOUN"),
    ),
    "-sI": (
        SuffixFunctionSpec("POSSESSIVE_3SG", frozenset({"NOUN", "ADJ"}), "NOUN"),
    ),
    "-yI": (
        SuffixFunctionSpec("ACCUSATIVE", frozenset({"NOUN", "PROPER"}), "NOUN"),
    ),
    "-nI": (
        SuffixFunctionSpec("ACCUSATIVE", frozenset({"NOUN"}), "NOUN"),
    ),
    "-I": (
        SuffixFunctionSpec(
            "POSSESSIVE_3SG",
            frozenset({"NOUN", "ADJ"}),
            "NOUN",
            function_prior=0.75,
        ),
        SuffixFunctionSpec(
            "ACCUSATIVE",
            frozenset({"NOUN", "PROPER"}),
            "NOUN",
            function_prior=0.25,
        ),
    ),
    "-m": (
        SuffixFunctionSpec("POSSESSIVE_1SG", frozenset({"NOUN", "ADJ"}), "NOUN"),
    ),
    "-(I)m": (
        SuffixFunctionSpec("POSSESSIVE_1SG", frozenset({"NOUN", "ADJ"}), "NOUN"),
    ),
    "-n": (
        SuffixFunctionSpec("POSSESSIVE_2SG", frozenset({"NOUN", "ADJ"}), "NOUN"),
    ),
    "-mIz": (
        SuffixFunctionSpec("POSSESSIVE_1PL", frozenset({"NOUN", "ADJ"}), "NOUN"),
    ),
    "-(I)mIz": (
        SuffixFunctionSpec("POSSESSIVE_1PL", frozenset({"NOUN", "ADJ"}), "NOUN"),
    ),
    "-nIz": (
        SuffixFunctionSpec("POSSESSIVE_2PL", frozenset({"NOUN", "ADJ"}), "NOUN"),
    ),
    "-(I)nIz": (
        SuffixFunctionSpec("POSSESSIVE_2PL", frozenset({"NOUN", "ADJ"}), "NOUN"),
    ),
    "-nIn": (
        SuffixFunctionSpec("GENITIVE", frozenset({"NOUN", "PROPER"}), "NOUN"),
    ),
    "-(I)n": (
        SuffixFunctionSpec(
            "GENITIVE",
            frozenset({"NOUN", "PROPER"}),
            "NOUN",
            function_prior=0.65,
        ),
        SuffixFunctionSpec(
            "POSSESSIVE_2SG",
            frozenset({"NOUN", "ADJ"}),
            "NOUN",
            function_prior=0.35,
        ),
    ),
    "-DA": (
        SuffixFunctionSpec("LOCATIVE", frozenset({"NOUN", "PROPER"}), "NOUN"),
    ),
    "-nDA": (
        SuffixFunctionSpec("LOCATIVE", frozenset({"NOUN"}), "NOUN"),
    ),
    "-DAn": (
        SuffixFunctionSpec("ABLATIVE", frozenset({"NOUN", "PROPER"}), "NOUN"),
    ),
    "-nDAn": (
        SuffixFunctionSpec("ABLATIVE", frozenset({"NOUN"}), "NOUN"),
    ),
    "-(y)A": (
        SuffixFunctionSpec("DATIVE", frozenset({"NOUN", "PROPER"}), "NOUN"),
    ),
    "-nA": (
        SuffixFunctionSpec("DATIVE", frozenset({"NOUN"}), "NOUN"),
    ),
    "-ylA": (
        SuffixFunctionSpec("INSTRUMENTAL", frozenset({"NOUN", "PROPER"}), "NOUN", function_prior=0.85),
    ),
    "-lA": (
        SuffixFunctionSpec("INSTRUMENTAL", frozenset({"NOUN", "PROPER"}), "NOUN", function_prior=0.75),
    ),
    "-ki": (
        SuffixFunctionSpec("RELATIONAL_KI", frozenset({"NOUN"}), "ADJ"),
    ),
}


# ---------------------------------------------------------------------------
# Layer 0: Modular Prefix-Trie Root Lexicon
# ---------------------------------------------------------------------------


class _TrieNode:
    __slots__ = ("children", "entries")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        # tuple: (RootEntry, used_bound_allomorph)
        self.entries: list[tuple[RootEntry, bool]] = []


class RootLexicon:
    """Modular Prefix-Trie root registry supporting dynamic root registration."""

    def __init__(self) -> None:
        self._root = _TrieNode()
        self._ascii_root = _TrieNode()
        self._entries_by_surface: dict[str, list[RootEntry]] = defaultdict(list)
        self._sense_bearing_surfaces: set[str] = set()
        self._compound_senses: dict[tuple[str, str], SenseHypothesis] = {}
        self._compound_senses_fold: dict[tuple[str, str], SenseHypothesis] = {}
        self._compound_component_surfaces: set[str] = set()

    def register_compound_sense(
        self,
        modifier_lemma: str,
        head_lemma: str,
        sense: SenseHypothesis,
    ) -> None:
        """Register a multi-word compositional concept template (modifier + head -> sense)."""
        mod = normalize_label(modifier_lemma)
        head = normalize_label(head_lemma)
        if not mod or not head:
            return
        key = (mod, head)
        existing = self._compound_senses.get(key)
        if existing is not None:
            old_depth = len(existing.concept_id.split(".")) if existing.concept_id else 0
            new_depth = len(sense.concept_id.split(".")) if sense.concept_id else 0
            if new_depth <= old_depth:
                return
        self._compound_senses[key] = sense
        self._compound_senses_fold[(_ascii_fold(mod), _ascii_fold(head))] = sense
        self._compound_component_surfaces.add(mod)
        self._compound_component_surfaces.add(head)

    def get_compound_sense(
        self,
        modifier_lemma: str,
        head_lemma: str,
    ) -> SenseHypothesis | None:
        """Lookup a multi-word compound sense by (modifier_lemma, head_lemma) with ASCII fallback."""
        mod = normalize_label(modifier_lemma)
        head = normalize_label(head_lemma)
        if not mod or not head:
            return None
        hit = self._compound_senses.get((mod, head))
        if hit is not None:
            return hit
        return self._compound_senses_fold.get((_ascii_fold(mod), _ascii_fold(head)))

    def _insert(
        self,
        trie_root: _TrieNode,
        key: str,
        entry: RootEntry,
        used_bound: bool,
    ) -> None:
        node = trie_root
        for ch in key:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = _TrieNode()
                node.children[ch] = nxt
            node = nxt
        pair = (entry, used_bound)
        if pair not in node.entries:
            node.entries.append(pair)

    def _replace_in_trie(
        self,
        trie_root: _TrieNode,
        key: str,
        old_entry: RootEntry,
        new_entry: RootEntry,
        used_bound: bool,
    ) -> None:
        node = trie_root
        for ch in key:
            nxt = node.children.get(ch)
            if nxt is None:
                return
            node = nxt
        old_pair = (old_entry, used_bound)
        new_pair = (new_entry, used_bound)
        for i, pair in enumerate(node.entries):
            if pair == old_pair:
                node.entries[i] = new_pair
                return

    def register_root(
        self,
        entry: RootEntry,
        *,
        is_normalized: bool = False,
    ) -> None:
        """Register one root entry and automatically index bound allomorphs."""

        norm_surface = entry.surface if is_normalized else normalize_label(entry.surface)
        norm_lemma = entry.lemma if is_normalized else normalize_label(entry.lemma)
        if not norm_surface:
            return

        auto_bounds = _generate_bound_allomorphs(
            norm_lemma,
            allow_voicing=entry.allow_voicing,
            allow_vowel_drop=entry.allow_vowel_drop,
            allow_doubling=entry.allow_doubling,
        )
        if entry.bound_allomorphs:
            manual_bounds = (
                entry.bound_allomorphs
                if is_normalized
                else tuple(normalize_label(b) for b in entry.bound_allomorphs if b.strip())
            )
            all_bounds = tuple(dict.fromkeys((*manual_bounds, *auto_bounds)))
        else:
            all_bounds = auto_bounds

        normalized_entry = replace(
            entry,
            surface=norm_surface,
            lemma=norm_lemma,
            bound_allomorphs=all_bounds,
        )

        # Deduplicate exact same entry
        existing = self._entries_by_surface[norm_surface]
        if normalized_entry in existing:
            return
        existing.append(normalized_entry)
        if normalized_entry.senses:
            self._sense_bearing_surfaces.add(norm_surface)

        self._insert(self._root, norm_surface, normalized_entry, False)
        if len(norm_surface) >= 4:
            folded = _ascii_fold(norm_surface)
            if folded:
                self._insert(self._ascii_root, folded, normalized_entry, False)

        for bound in all_bounds:
            self._insert(self._root, bound, normalized_entry, True)
            if len(norm_surface) >= 4:
                folded_bound = _ascii_fold(bound)
                if folded_bound:
                    self._insert(self._ascii_root, folded_bound, normalized_entry, True)

    def register_dictionary_entry(self, entry: RootEntry) -> None:
        """Register a general-dictionary root, enriching existing ontology roots without duplicating them."""

        existing = self._entries_by_surface.get(entry.surface)
        if existing:
            same_pos_indices = [i for i, e in enumerate(existing) if e.pos == entry.pos]
            if same_pos_indices:
                # If a general-dictionary entry with the same (surface, pos) already exists
                # with a different inverse_harmony mode (e.g. Zemberek homonyms "hak" vs "hak [Index:1; InverseHarmony]"),
                # register the homonym alongside it so both harmony patterns are preserved.
                if any(
                    not existing[i].senses
                    and existing[i].allow_vowel_drop is not None
                    and existing[i].inverse_harmony != entry.inverse_harmony
                    for i in same_pos_indices
                ):
                    self.register_root(entry, is_normalized=True)
                    return

                # Enrich existing ontology/core entry with explicit phonological flags
                # (e.g. InverseHarmony on "petrol", Doubling, LastVowelDrop) without duplicating it.
                for idx in same_pos_indices:
                    old = existing[idx]
                    new_inv = old.inverse_harmony or entry.inverse_harmony
                    new_dbl = old.allow_doubling or entry.allow_doubling
                    new_vd = (
                        old.allow_vowel_drop
                        if old.allow_vowel_drop is not None
                        else entry.allow_vowel_drop
                    )
                    new_vo = (
                        old.allow_voicing
                        if old.allow_voicing is not None
                        else entry.allow_voicing
                    )
                    if (
                        new_inv == old.inverse_harmony
                        and new_dbl == old.allow_doubling
                        and new_vd == old.allow_vowel_drop
                        and new_vo == old.allow_voicing
                    ):
                        continue
                    extra_bounds = _generate_bound_allomorphs(
                        old.lemma,
                        allow_voicing=new_vo,
                        allow_vowel_drop=new_vd,
                        allow_doubling=new_dbl,
                    )
                    merged_bounds = tuple(
                        dict.fromkeys((*old.bound_allomorphs, *extra_bounds))
                    )
                    updated = replace(
                        old,
                        bound_allomorphs=merged_bounds,
                        allow_voicing=new_vo,
                        allow_vowel_drop=new_vd,
                        allow_doubling=new_dbl,
                        inverse_harmony=new_inv,
                    )
                    existing[idx] = updated
                    self._replace_in_trie(self._root, old.surface, old, updated, False)
                    if len(old.surface) >= 4:
                        folded = _ascii_fold(old.surface)
                        if folded:
                            self._replace_in_trie(
                                self._ascii_root, folded, old, updated, False
                            )
                    old_bound_set = set(old.bound_allomorphs)
                    for b in merged_bounds:
                        if b in old_bound_set:
                            self._replace_in_trie(self._root, b, old, updated, True)
                            if len(old.surface) >= 4:
                                self._replace_in_trie(
                                    self._ascii_root, _ascii_fold(b), old, updated, True
                                )
                        else:
                            self._insert(self._root, b, updated, True)
                            if len(old.surface) >= 4:
                                self._insert(
                                    self._ascii_root, _ascii_fold(b), updated, True
                                )
                return

        self.register_root(entry, is_normalized=True)

    def match_prefixes(
        self,
        word: str,
        *,
        allow_ascii_fallback: bool = True,
    ) -> list[tuple[RootEntry, str, bool]]:
        """Scan ``word`` left-to-right on the Prefix Trie and yield all root hits."""

        norm = normalize_label(word)
        if not norm:
            return []

        hits: list[tuple[RootEntry, str, bool]] = []
        seen: set[tuple[str, str, POS, HeadRole, bool]] = set()

        node = self._root
        for idx, ch in enumerate(norm):
            nxt = node.children.get(ch)
            if nxt is None:
                break
            node = nxt
            prefix = norm[: idx + 1]
            for entry, used_bound in node.entries:
                key = (entry.surface, prefix, entry.pos, entry.head_role, used_bound)
                if key not in seen:
                    seen.add(key)
                    hits.append((entry, prefix, used_bound))

        # For pure-ASCII Turkish text (e.g. "Bankasi", "Kuaforu", "Muzesi"), also
        # consult the folded Trie for non-ASCII Turkish roots (len >= 4) so short
        # ASCII prefixes like "muz" never hide true Turkish roots like "müze".
        if allow_ascii_fallback and _is_pure_ascii(norm):
            folded_word = _ascii_fold(norm)
            node = self._ascii_root
            for idx, ch in enumerate(folded_word):
                nxt = node.children.get(ch)
                if nxt is None:
                    break
                node = nxt
                prefix = folded_word[: idx + 1]
                for entry, used_bound in node.entries:
                    if len(entry.surface) < 4:
                        continue
                    key = (
                        entry.surface,
                        prefix,
                        entry.pos,
                        entry.head_role,
                        used_bound,
                    )
                    if key not in seen:
                        seen.add(key)
                        hits.append((entry, prefix, used_bound))

        return hits

    def all_root_surfaces(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries_by_surface.keys()))

    def typo_candidate_roots(self) -> tuple[str, ...]:
        """Return roots eligible for Layer-4 typo recovery (sense-bearing + compound roots if present)."""
        candidates = self._sense_bearing_surfaces | self._compound_component_surfaces
        if candidates:
            return tuple(sorted(candidates))
        return self.all_root_surfaces()

    def get_entries(self, surface: str) -> list[RootEntry]:
        return list(self._entries_by_surface.get(normalize_label(surface), ()))


# ---------------------------------------------------------------------------
# Layer 1: Root-First Left-to-Right Surface Morpheme Segmenter
# ---------------------------------------------------------------------------


BoundKind = Literal["free", "prevocalic", "pre_loc_abl"]


def _is_phonologically_compatible(
    stem: str,
    sfx: SurfaceSuffix,
    *,
    prev_was_possessive_surface: bool,
    prev_bound_kind: BoundKind,
    allow_standard_harmony: bool = True,
    allow_inverse_harmony: bool = False,
) -> bool:
    """Strictly phonological surface compatibility check (function- & POS-agnostic)."""

    if not stem:
        return False

    if sfx.requires_preceding_possessive_surface and not prev_was_possessive_surface:
        return False

    ends_with_vowel = stem[-1] in _VOWELS
    starts_with_vowel = sfx.surface[0] in _VOWELS

    if prev_bound_kind == "prevocalic" and not starts_with_vowel:
        return False
    if (
        prev_bound_kind == "pre_loc_abl"
        and sfx.canonical not in _DIRECTIONAL_ELISION_SUFFIX_CANONICALS
    ):
        return False

    # Buffer consonant & vowel-final stem alignment (s, y, n; vowel-dropped -m/-n/-mIz/-nIz)
    if sfx.buffer_consonant is not None:
        if not ends_with_vowel:
            return False
    elif sfx.requires_vowel_final_stem:
        if not ends_with_vowel:
            return False
    else:
        # Vowel-initial suffixes cannot directly follow a vowel-ending stem
        if starts_with_vowel and ends_with_vowel:
            return False

    # Consonant assimilation (Fıstıkçı Şahap) on true Turkish stem + surface suffix
    if sfx.subject_to_consonant_assimilation:
        first_ch = sfx.surface[0]
        stem_voiceless = stem[-1] in _VOICELESS_CONSONANTS
        if stem_voiceless and first_ch in {"c", "d"}:
            return False
        if not stem_voiceless and first_ch in {"ç", "t"}:
            return False

    # Vowel harmony check on true Turkish stem + surface suffix
    if sfx.requires_vowel_harmony and sfx.harmony_type != "none":
        lv = _last_vowel(stem)
        fv = _first_vowel(sfx.surface)
        if lv is not None and fv is not None:
            harmony_table = (
                _TWO_WAY_HARMONY if sfx.harmony_type == "2way" else _FOUR_WAY_HARMONY
            )
            allowed_vowels: set[str] = set()
            if allow_standard_harmony:
                exp = harmony_table.get(lv)
                if exp is not None:
                    allowed_vowels.add(exp)
            if allow_inverse_harmony:
                front_lv = _INVERSE_HARMONY_FRONT_MAP.get(lv, lv)
                exp_inv = harmony_table.get(front_lv)
                if exp_inv is not None:
                    allowed_vowels.add(exp_inv)
            if allowed_vowels and fv not in allowed_vowels:
                return False

    return True


@dataclass(frozen=True)
class PhonologyCheckDetail:
    """Structured phonological diagnostics for Layer-1 DFS developer debugging."""

    passed: bool
    rule_code: str
    explanation_tr: str
    stem_last_char: str
    stem_ends_with_vowel: bool
    stem_voiceless_final: bool
    stem_last_vowel: str | None
    suffix_first_char: str
    suffix_starts_with_vowel: bool
    suffix_first_vowel: str | None
    expected_harmony_vowels: tuple[str, ...]


def diagnose_suffix_phonology(
    stem: str,
    sfx: SurfaceSuffix,
    *,
    prev_was_possessive_surface: bool,
    prev_bound_kind: BoundKind,
    allow_standard_harmony: bool = True,
    allow_inverse_harmony: bool = False,
) -> PhonologyCheckDetail:
    """Return exact phonological pass/rejection details mirroring ``_is_phonologically_compatible``."""

    suffix_first_char = sfx.surface[0] if sfx.surface else ""
    suffix_starts_with_vowel = suffix_first_char in _VOWELS
    suffix_first_vowel = _first_vowel(sfx.surface)

    if not stem:
        return PhonologyCheckDetail(
            passed=False,
            rule_code="empty_stem",
            explanation_tr="Gövde boş olduğu için ek birleştirilemedi.",
            stem_last_char="",
            stem_ends_with_vowel=False,
            stem_voiceless_final=False,
            stem_last_vowel=None,
            suffix_first_char=suffix_first_char,
            suffix_starts_with_vowel=suffix_starts_with_vowel,
            suffix_first_vowel=suffix_first_vowel,
            expected_harmony_vowels=(),
        )

    stem_last_char = stem[-1]
    ends_with_vowel = stem_last_char in _VOWELS
    stem_voiceless = stem_last_char in _VOICELESS_CONSONANTS
    lv = _last_vowel(stem)

    expected_vowels: tuple[str, ...] = ()
    if sfx.requires_vowel_harmony and sfx.harmony_type != "none" and lv is not None:
        harmony_table = (
            _TWO_WAY_HARMONY if sfx.harmony_type == "2way" else _FOUR_WAY_HARMONY
        )
        allowed_list: list[str] = []
        if allow_standard_harmony:
            exp = harmony_table.get(lv)
            if exp is not None and exp not in allowed_list:
                allowed_list.append(exp)
        if allow_inverse_harmony:
            front_lv = _INVERSE_HARMONY_FRONT_MAP.get(lv, lv)
            exp_inv = harmony_table.get(front_lv)
            if exp_inv is not None and exp_inv not in allowed_list:
                allowed_list.append(exp_inv)
        expected_vowels = tuple(allowed_list)

    def _result(passed: bool, rule_code: str, explanation_tr: str) -> PhonologyCheckDetail:
        return PhonologyCheckDetail(
            passed=passed,
            rule_code=rule_code,
            explanation_tr=explanation_tr,
            stem_last_char=stem_last_char,
            stem_ends_with_vowel=ends_with_vowel,
            stem_voiceless_final=stem_voiceless,
            stem_last_vowel=lv,
            suffix_first_char=suffix_first_char,
            suffix_starts_with_vowel=suffix_starts_with_vowel,
            suffix_first_vowel=suffix_first_vowel,
            expected_harmony_vowels=expected_vowels,
        )

    if sfx.requires_preceding_possessive_surface and not prev_was_possessive_surface:
        return _result(
            False,
            "requires_possessive_surface",
            f"Adıl-n eki '-{sfx.surface}' ({sfx.canonical}) yalnızca 3. tekil iyelik yüzeyi sonrası gelebilir.",
        )

    if prev_bound_kind == "prevocalic" and not suffix_starts_with_vowel:
        return _result(
            False,
            "bound_prevocalic_mismatch",
            f"Bağlı yumuşamış/düşmüş gövde '{stem}-' yalnızca ünlüyle başlayan ek alabilir; '-{sfx.surface}' ünsüzle başlıyor.",
        )

    if (
        prev_bound_kind == "pre_loc_abl"
        and sfx.canonical not in _DIRECTIONAL_ELISION_SUFFIX_CANONICALS
    ):
        return _result(
            False,
            "bound_pre_loc_abl_mismatch",
            f"Ünlü daralmalı yön gövdesi '{stem}-' yalnızca bulunma/ayrılma (-DA/-DAn) eki alabilir; '{sfx.canonical}' uyumsuz.",
        )

    if sfx.buffer_consonant is not None:
        if not ends_with_vowel:
            return _result(
                False,
                "buffer_consonant_requires_vowel",
                f"Kaynaştırma ünsüzlü '-{sfx.surface}' (kaynaştırma '{sfx.buffer_consonant}') ünlüyle biten gövde ister; '{stem}' ünsüz ('{stem_last_char}') ile bitiyor.",
            )
    elif sfx.requires_vowel_final_stem:
        if not ends_with_vowel:
            return _result(
                False,
                "requires_vowel_final_stem",
                f"Ünlü-sonrası allomorf '-{sfx.surface}' ({sfx.canonical}) yalnızca ünlüyle biten gövdeye eklenebilir; '{stem}' ünsüz ('{stem_last_char}') ile bitiyor.",
            )
    else:
        if suffix_starts_with_vowel and ends_with_vowel:
            return _result(
                False,
                "vowel_hiatus",
                f"İki ünlü yan yana gelemez: '{stem}' ünlü ('{stem_last_char}') ile biterken '-{sfx.surface}' kaynaştırmasız ünlü ('{suffix_first_char}') ile başlıyor.",
            )

    if sfx.subject_to_consonant_assimilation:
        if stem_voiceless and suffix_first_char in {"c", "d"}:
            return _result(
                False,
                "consonant_assimilation_voiceless",
                f"Ünsüz benzeşmesi (Fıstıkçı Şahap): '{stem}' sert ünsüz ('{stem_last_char}') ile bitiyor; '-{sfx.surface}' yumuşak '{suffix_first_char}' ile başlayamaz.",
            )
        if not stem_voiceless and suffix_first_char in {"ç", "t"}:
            return _result(
                False,
                "consonant_assimilation_voiced",
                f"Ünsüz benzeşmesi ihlali: '{stem}' sert ünsüzle bitmiyor ('{stem_last_char}'); '-{sfx.surface}' sert '{suffix_first_char}' ile başlayamaz.",
            )

    if (
        sfx.requires_vowel_harmony
        and sfx.harmony_type != "none"
        and lv is not None
        and suffix_first_vowel is not None
        and expected_vowels
        and suffix_first_vowel not in expected_vowels
    ):
        exp_str = "/".join(expected_vowels)
        harmony_name = "2'li (a/e)" if sfx.harmony_type == "2way" else "4'lü (ı/i/u/ü)"
        return _result(
            False,
            "vowel_harmony_mismatch",
            f"Ünlü uyumu ({harmony_name}): '{stem}' son ünlüsü '{lv}' → beklenen '{exp_str}', ancak '-{sfx.surface}' ilk ünlüsü '{suffix_first_vowel}'.",
        )

    return _result(
        True,
        "ok",
        f"'{stem}' + '-{sfx.surface}' tüm sesbilim kontrollerinden geçti.",
    )


def _resolve_bound_harmony_stem(
    root_entry: RootEntry,
    matched_prefix: str,
    *,
    used_bound: bool,
    ascii_relaxed: bool,
) -> str:
    if not used_bound:
        return root_entry.surface
    if not ascii_relaxed:
        return matched_prefix
    for bound in root_entry.bound_allomorphs:
        if _ascii_fold(bound) == matched_prefix:
            return bound
    return root_entry.bound_allomorphs[0] if root_entry.bound_allomorphs else matched_prefix


def _classify_bound_kind(lemma: str, harmony_stem: str, used_bound: bool) -> BoundKind:
    if not used_bound:
        return "free"
    if lemma in _DIRECTIONAL_ELISION_ROOTS and harmony_stem == lemma[:-1]:
        return "pre_loc_abl"
    return "prevocalic"


class RootFirstMorphemeSegmenter:
    """Layer 1: Strictly surface-only root-prefix matcher + DFS suffix coverer.

    This layer knows ONLY roots (Layer 0) and surface suffix phonology (vowel
    harmony, consonant assimilation, buffer consonants). It does NOT assign
    grammatical functions (e.g. ``NEGATION`` vs ``VERBAL_NOUN``) and does NOT
    enforce POS compatibility — all grammatical & semantic interpretation is
    deferred to Layer 2 (``MorphotacticAndSenseScorer``).
    """

    def __init__(
        self,
        lexicon: RootLexicon,
        suffix_inventory: tuple[SurfaceSuffix, ...] = DEFAULT_SURFACE_SUFFIX_INVENTORY,
        *,
        max_suffixes: int = 5,
    ) -> None:
        self.lexicon = lexicon
        self.suffix_inventory = suffix_inventory
        self.max_suffixes = max_suffixes
        # Index ASCII-folded surfaces too for pure-ASCII POI names (e.g. "Bankasi")
        self._ascii_suffix_surfaces: tuple[tuple[str, SurfaceSuffix], ...] = tuple(
            (_ascii_fold(s.surface), s) for s in suffix_inventory
        )

    def segment_word(self, word: str) -> list[MorphemeSegmentation]:
        """Return all unique surface root + suffix-chain segmentations covering ``word``."""

        norm = normalize_label(word)
        if not norm:
            return []

        ascii_relaxed = _is_pure_ascii(norm)

        # Group Layer-0 hits by identical surface root so homonymous roots
        # (e.g. NOUN vs VERB sharing a surface) do not duplicate Layer-1 chains.
        grouped_hits: dict[tuple[str, str, str, bool], list[RootEntry]] = {}
        for root_entry, matched_prefix, used_bound in self.lexicon.match_prefixes(norm):
            harmony_stem = _resolve_bound_harmony_stem(
                root_entry,
                matched_prefix,
                used_bound=used_bound,
                ascii_relaxed=ascii_relaxed,
            )
            group_key = (root_entry.lemma, matched_prefix, harmony_stem, used_bound)
            bucket = grouped_hits.setdefault(group_key, [])
            if root_entry not in bucket:
                bucket.append(root_entry)

        results: list[MorphemeSegmentation] = []
        index_by_surface_key: dict[tuple[str, tuple[str, ...]], int] = {}

        def record_segmentation(
            lemma: str,
            matched_prefix: str,
            entries: list[RootEntry],
            suffixes: tuple[SurfaceSuffix, ...],
        ) -> None:
            surface_key = (lemma, tuple(s.surface for s in suffixes))
            existing_idx = index_by_surface_key.get(surface_key)
            if existing_idx is not None:
                prev = results[existing_idx]
                merged_entries = tuple(dict.fromkeys((*prev.root_entries, *entries)))
                if merged_entries != prev.root_entries:
                    results[existing_idx] = replace(prev, root_entries=merged_entries)
                return
            index_by_surface_key[surface_key] = len(results)
            results.append(
                MorphemeSegmentation(
                    surface_word=word,
                    matched_root_surface=matched_prefix,
                    root_entries=tuple(entries),
                    suffixes=suffixes,
                )
            )

        for (lemma, matched_prefix, harmony_stem, used_bound), entries in grouped_hits.items():
            tail = norm[len(matched_prefix) :]
            if used_bound and not tail:
                continue
            if lemma in _ABBREVIATION_LEMMAS and tail:
                continue

            if not tail:
                record_segmentation(lemma, matched_prefix, entries, ())
                continue

            initial_bound_kind = _classify_bound_kind(lemma, harmony_stem, used_bound)
            allow_inv = any(e.inverse_harmony for e in entries)
            allow_std = any(not e.inverse_harmony for e in entries)
            for chain in self._cover_tail_dfs(
                stem=harmony_stem,
                tail=tail,
                prev_bound_kind=initial_bound_kind,
                prev_was_possessive_surface=False,
                depth=0,
                ascii_relaxed=ascii_relaxed,
                allow_standard_harmony=allow_std,
                allow_inverse_harmony=allow_inv,
            ):
                record_segmentation(lemma, matched_prefix, entries, tuple(chain))

        results.sort(
            key=lambda seg: (
                len(seg.root_entry.lemma),
                len(seg.suffixes),
                seg.format_chain(),
            )
        )
        return results

    def _cover_tail_dfs(
        self,
        *,
        stem: str,
        tail: str,
        prev_bound_kind: BoundKind,
        prev_was_possessive_surface: bool,
        depth: int,
        ascii_relaxed: bool,
        allow_standard_harmony: bool = True,
        allow_inverse_harmony: bool = False,
    ) -> list[list[SurfaceSuffix]]:
        if not tail:
            if prev_bound_kind != "free":
                return []
            return [[]]
        if depth >= self.max_suffixes:
            return []

        chains: list[list[SurfaceSuffix]] = []
        candidates = (
            self._ascii_suffix_surfaces
            if ascii_relaxed
            else ((s.surface, s) for s in self.suffix_inventory)
        )

        for match_surface, sfx in candidates:
            if not tail.startswith(match_surface):
                continue
            if not _is_phonologically_compatible(
                stem,
                sfx,
                prev_was_possessive_surface=prev_was_possessive_surface,
                prev_bound_kind=prev_bound_kind,
                allow_standard_harmony=(allow_standard_harmony if depth == 0 else True),
                allow_inverse_harmony=(allow_inverse_harmony if depth == 0 else False),
            ):
                continue

            next_tail = tail[len(match_surface) :]
            next_stem = stem + sfx.surface
            next_bound_kind: BoundKind = "prevocalic" if sfx.is_bound_suffix else "free"
            sub_chains = self._cover_tail_dfs(
                stem=next_stem,
                tail=next_tail,
                prev_bound_kind=next_bound_kind,
                prev_was_possessive_surface=(
                    sfx.surface in _PRONOMINAL_N_PRECEDING_SURFACES
                ),
                depth=depth + 1,
                ascii_relaxed=ascii_relaxed,
                allow_standard_harmony=True,
                allow_inverse_harmony=False,
            )
            for sub in sub_chains:
                chains.append([sfx, *sub])

        return chains


# ---------------------------------------------------------------------------
# Layer 2: Grammatical Function Expansion, Morphotactics & Lexical Economy Scorer
# ---------------------------------------------------------------------------

_TRANSITION_PROBS: dict[tuple[SuffixFunction, SuffixFunction], float] = {
    # Forbidden / near-impossible transitions
    ("NEGATION", "NEGATION"): 0.001,
    ("NEGATION", "AGENTIVE"): 0.005,
    ("NEGATION", "POSSESSIVE_1SG"): 0.005,
    ("NEGATION", "POSSESSIVE_2SG"): 0.005,
    ("NEGATION", "POSSESSIVE_3SG"): 0.005,
    ("NEGATION", "POSSESSIVE_1PL"): 0.005,
    ("NEGATION", "POSSESSIVE_2PL"): 0.005,
    ("NEGATION", "ACCUSATIVE"): 0.005,
    ("NEGATION", "PLURAL"): 0.005,
    ("NEGATION", "LOCATIVE"): 0.005,
    ("NEGATION", "ABLATIVE"): 0.005,
    ("NEGATION", "DATIVE"): 0.005,
    ("NEGATION", "GENITIVE"): 0.005,
    ("NEGATION", "NESS_ABSTRACTION"): 0.005,
    ("NEGATION", "WITH_ATTR"): 0.005,
    ("NEGATION", "WITHOUT_ATTR"): 0.005,
    ("VERBAL_NOUN", "NECESSITATIVE"): 0.005,
    ("VERBAL_NOUN", "NEGATION"): 0.005,
    ("VERBAL_NOUN", "VERBAL_NOUN"): 0.001,
    ("INFINITIVE", "AGENTIVE"): 0.010,
    ("INFINITIVE", "PLURAL"): 0.010,
    ("POSSESSIVE_2SG", "POSSESSIVE_3SG"): 0.005,
    ("POSSESSIVE_3SG", "POSSESSIVE_2SG"): 0.005,
    ("POSSESSIVE_2SG", "PLURAL"): 0.01,
    ("ACCUSATIVE", "RELATIONAL_KI"): 0.005,
    ("DATIVE", "RELATIONAL_KI"): 0.005,
    ("ABLATIVE", "RELATIONAL_KI"): 0.005,
    ("INSTRUMENTAL", "RELATIONAL_KI"): 0.005,
    # Marginal / rare but syntactically conceivable derivations
    ("NEGATION", "VERBAL_NOUN"): 0.55,
    ("VERBAL_NOUN", "WITH_ATTR"): 0.15,
    ("VERBAL_NOUN", "WITHOUT_ATTR"): 0.15,
    # Valid productive derivational & verbal mood transitions
    ("CAUSATIVE", "VERBAL_NOUN"): 0.90,
    ("CAUSATIVE", "NEGATION"): 0.88,
    ("CAUSATIVE", "INFINITIVE"): 0.95,
    ("CAUSATIVE", "NECESSITATIVE"): 0.92,
    ("CAUSATIVE", "PARTICIPLE_AN"): 0.94,
    ("CAUSATIVE", "PARTICIPLE_MIS"): 0.94,
    ("NEGATION", "NECESSITATIVE"): 0.95,
    ("NEGATION", "PARTICIPLE_AN"): 0.94,
    ("NEGATION", "PARTICIPLE_MIS"): 0.94,
    ("PARTICIPLE_AN", "PLURAL"): 0.95,
    ("PARTICIPLE_AN", "POSSESSIVE_3SG"): 0.90,
    ("PARTICIPLE_AN", "ACCUSATIVE"): 0.88,
    ("PARTICIPLE_AN", "DATIVE"): 0.88,
    ("PARTICIPLE_AN", "LOCATIVE"): 0.88,
    ("PARTICIPLE_AN", "ABLATIVE"): 0.88,
    ("PARTICIPLE_AN", "GENITIVE"): 0.88,
    ("PARTICIPLE_MIS", "PLURAL"): 0.95,
    ("PARTICIPLE_MIS", "POSSESSIVE_3SG"): 0.90,
    ("PARTICIPLE_MIS", "ACCUSATIVE"): 0.88,
    ("PARTICIPLE_MIS", "DATIVE"): 0.88,
    ("PARTICIPLE_MIS", "LOCATIVE"): 0.88,
    ("PARTICIPLE_MIS", "ABLATIVE"): 0.88,
    ("PARTICIPLE_MIS", "GENITIVE"): 0.88,
    ("VERBAL_NOUN", "AGENTIVE"): 0.85,
    ("VERBAL_NOUN", "POSSESSIVE_1SG"): 0.90,
    ("VERBAL_NOUN", "POSSESSIVE_2SG"): 0.90,
    ("VERBAL_NOUN", "POSSESSIVE_3SG"): 0.92,
    ("VERBAL_NOUN", "POSSESSIVE_1PL"): 0.90,
    ("VERBAL_NOUN", "POSSESSIVE_2PL"): 0.90,
    ("VERBAL_NOUN", "ACCUSATIVE"): 0.90,
    ("VERBAL_NOUN", "PLURAL"): 0.90,
    ("VERBAL_NOUN", "LOCATIVE"): 0.90,
    ("VERBAL_NOUN", "DATIVE"): 0.90,
    ("VERBAL_NOUN", "GENITIVE"): 0.90,
    ("AGENTIVE", "PLURAL"): 0.98,
    ("AGENTIVE", "POSSESSIVE_1SG"): 0.95,
    ("AGENTIVE", "POSSESSIVE_2SG"): 0.95,
    ("AGENTIVE", "POSSESSIVE_3SG"): 0.98,
    ("AGENTIVE", "POSSESSIVE_1PL"): 0.95,
    ("AGENTIVE", "POSSESSIVE_2PL"): 0.95,
    ("AGENTIVE", "NESS_ABSTRACTION"): 0.96,
    ("AGENTIVE", "ACCUSATIVE"): 0.95,
    ("AGENTIVE", "GENITIVE"): 0.95,
    ("AGENTIVE", "LOCATIVE"): 0.95,
    ("AGENTIVE", "ABLATIVE"): 0.95,
    ("AGENTIVE", "DATIVE"): 0.95,
    ("NESS_ABSTRACTION", "POSSESSIVE_1SG"): 0.95,
    ("NESS_ABSTRACTION", "POSSESSIVE_2SG"): 0.95,
    ("NESS_ABSTRACTION", "POSSESSIVE_3SG"): 0.98,
    ("NESS_ABSTRACTION", "POSSESSIVE_1PL"): 0.95,
    ("NESS_ABSTRACTION", "POSSESSIVE_2PL"): 0.95,
    ("NESS_ABSTRACTION", "ACCUSATIVE"): 0.95,
    ("NESS_ABSTRACTION", "PLURAL"): 0.96,
    ("NESS_ABSTRACTION", "LOCATIVE"): 0.95,
    ("NESS_ABSTRACTION", "ABLATIVE"): 0.95,
    ("NESS_ABSTRACTION", "DATIVE"): 0.95,
    ("NESS_ABSTRACTION", "GENITIVE"): 0.95,
    ("WITH_ATTR", "NESS_ABSTRACTION"): 0.92,
    ("WITH_ATTR", "POSSESSIVE_1SG"): 0.86,
    ("WITH_ATTR", "POSSESSIVE_2SG"): 0.86,
    ("WITH_ATTR", "POSSESSIVE_3SG"): 0.88,
    ("WITH_ATTR", "POSSESSIVE_1PL"): 0.86,
    ("WITH_ATTR", "POSSESSIVE_2PL"): 0.86,
    ("WITHOUT_ATTR", "NESS_ABSTRACTION"): 0.92,
    # Inflectional ordering: PLURAL -> POSSESSIVE_{1SG,2SG,3SG,1PL,2PL} -> CASE -> RELATIONAL_KI
    ("PLURAL", "POSSESSIVE_1SG"): 0.96,
    ("PLURAL", "POSSESSIVE_2SG"): 0.96,
    ("PLURAL", "POSSESSIVE_3SG"): 0.98,
    ("PLURAL", "POSSESSIVE_1PL"): 0.96,
    ("PLURAL", "POSSESSIVE_2PL"): 0.96,
    ("PLURAL", "ACCUSATIVE"): 0.96,
    ("PLURAL", "LOCATIVE"): 0.96,
    ("PLURAL", "ABLATIVE"): 0.96,
    ("PLURAL", "DATIVE"): 0.96,
    ("PLURAL", "GENITIVE"): 0.96,
    ("POSSESSIVE_1SG", "LOCATIVE"): 0.96,
    ("POSSESSIVE_1SG", "ABLATIVE"): 0.96,
    ("POSSESSIVE_1SG", "DATIVE"): 0.96,
    ("POSSESSIVE_1SG", "GENITIVE"): 0.96,
    ("POSSESSIVE_1SG", "ACCUSATIVE"): 0.96,
    ("POSSESSIVE_1SG", "INSTRUMENTAL"): 0.94,
    ("POSSESSIVE_2SG", "LOCATIVE"): 0.96,
    ("POSSESSIVE_2SG", "ABLATIVE"): 0.96,
    ("POSSESSIVE_2SG", "DATIVE"): 0.96,
    ("POSSESSIVE_2SG", "GENITIVE"): 0.96,
    ("POSSESSIVE_2SG", "ACCUSATIVE"): 0.96,
    ("POSSESSIVE_3SG", "LOCATIVE"): 0.98,
    ("POSSESSIVE_3SG", "ABLATIVE"): 0.98,
    ("POSSESSIVE_3SG", "DATIVE"): 0.98,
    ("POSSESSIVE_3SG", "GENITIVE"): 0.98,
    ("POSSESSIVE_3SG", "ACCUSATIVE"): 0.98,
    ("POSSESSIVE_3SG", "INSTRUMENTAL"): 0.96,
    ("POSSESSIVE_2SG", "INSTRUMENTAL"): 0.94,
    ("POSSESSIVE_1PL", "LOCATIVE"): 0.96,
    ("POSSESSIVE_1PL", "ABLATIVE"): 0.96,
    ("POSSESSIVE_1PL", "DATIVE"): 0.96,
    ("POSSESSIVE_1PL", "GENITIVE"): 0.96,
    ("POSSESSIVE_1PL", "ACCUSATIVE"): 0.96,
    ("POSSESSIVE_1PL", "INSTRUMENTAL"): 0.94,
    ("POSSESSIVE_2PL", "LOCATIVE"): 0.96,
    ("POSSESSIVE_2PL", "ABLATIVE"): 0.96,
    ("POSSESSIVE_2PL", "DATIVE"): 0.96,
    ("POSSESSIVE_2PL", "GENITIVE"): 0.96,
    ("POSSESSIVE_2PL", "ACCUSATIVE"): 0.96,
    ("POSSESSIVE_2PL", "INSTRUMENTAL"): 0.94,
    ("PLURAL", "INSTRUMENTAL"): 0.94,
    ("VERBAL_NOUN", "INSTRUMENTAL"): 0.90,
    ("NESS_ABSTRACTION", "INSTRUMENTAL"): 0.92,
    ("AGENTIVE", "INSTRUMENTAL"): 0.92,
    ("LOCATIVE", "RELATIONAL_KI"): 0.90,
    ("GENITIVE", "RELATIONAL_KI"): 0.90,
}


def _suffix_transition_prob(prev: SuffixFunction, nxt: SuffixFunction) -> float:
    if (prev, nxt) in _TRANSITION_PROBS:
        return _TRANSITION_PROBS[(prev, nxt)]
    # Same inflectional category cannot repeat
    if prev == nxt and prev in _INFLECTIONAL_FUNCTIONS:
        return 0.001
    # Two possessive suffixes cannot stack on the same noun in Turkish
    if prev in _POSSESSIVE_FUNCTIONS and nxt in _POSSESSIVE_FUNCTIONS:
        return 0.005
    # Inflectional -> Derivational is forbidden in Turkish
    if prev in _INFLECTIONAL_FUNCTIONS and nxt in _DERIVATIONAL_FUNCTIONS:
        return 0.005
    # Case is outermost inflection (only -ki can follow)
    if prev in _CASE_FUNCTIONS and nxt != "RELATIONAL_KI":
        return 0.005
    # Possessive cannot be followed by plural in standard Turkish order
    if prev in _POSSESSIVE_FUNCTIONS and nxt == "PLURAL":
        return 0.01
    return 0.70


def _diacritic_mismatch_count(matched_prefix: str, root: RootEntry) -> int:
    """Count Turkish diacritic mismatches when an ASCII-folded root matched ``matched_prefix``."""
    if matched_prefix == root.surface or matched_prefix in root.bound_allomorphs:
        return 0
    if _ascii_fold(root.surface) == matched_prefix:
        return sum(1 for a, b in zip(matched_prefix, root.surface) if a != b)
    for b in root.bound_allomorphs:
        if _ascii_fold(b) == matched_prefix:
            return sum(1 for a, b_ch in zip(matched_prefix, b) if a != b_ch)
    return 0


# Productive -CI forms that derive operational status/manner adjectives ("nöbetçi" on-duty,
# "gezici" mobile, "geçici" temporary, "kalıcı" permanent) rather than commercial trades.
_STATUS_ADJECTIVAL_AGENTIVE_ROOTS: frozenset[str] = frozenset(
    {"nöbet", "gezi", "geç", "kal"}
)


def compute_lexicalization_economy_prior(
    *,
    economy_lambda: float,
    n_deriv: int,
    n_suffixes: int,
    root_lemma: str,
    has_grounded_sense: bool,
    has_exact_whole_word: bool,
    has_longer_stem: bool = False,
    root_head_role: str = "DOMAIN_MODIFIER",
    applied_functions: Sequence[str] = (),
) -> float:
    """Universal Turkish morphological lexicalization economy prior (Zipf / MDL principle).

    1. Penalizes derivational suffix depth via ``exp(-economy_lambda * n_deriv)``.
    2. Downweights re-segmentations built on ungrounded ultra-short 2-char non-head
       stubs (``se + -si`` vs ``ses + -i``, ``ha + -cı`` vs ``hacı``, ``us + -ta`` vs
       ``usta``) whenever an exact whole word OR a strictly longer valid stem exists —
       and gently downweights 3-char stubs / accidental 1st/2nd-person possessive splits
       (``doğa + -n``, ``bakı + -m``) when an exact whole word exists — while keeping
       genuine core lexical roots (``ev + -den``, ``su + -cu``, ``et + -çi``) untouched.
    """
    if economy_lambda == 0.0:
        return 1.0
    econ = math.exp(-economy_lambda * n_deriv)
    is_core_lexical = has_grounded_sense or root_head_role in {
        "CONCRETE_HEAD",
        "POLYMORPHIC_COMMERCIAL",
        "CONTAINER_HEAD",
        "ADDRESS_HEAD",
    }
    if n_suffixes > 0 and not is_core_lexical:
        stem_len = len(root_lemma)
        if stem_len <= 2 and (has_exact_whole_word or has_longer_stem):
            econ *= 0.18
        elif has_exact_whole_word:
            if stem_len == 3:
                econ *= 0.35
            elif any(
                fn in {"POSSESSIVE_1SG", "POSSESSIVE_2SG"} for fn in applied_functions
            ):
                econ *= 0.45
    return econ


class MorphotacticAndSenseScorer:
    """Layer 2: Grammatical function assignment + morphotactic & economy scorer."""

    def __init__(
        self,
        economy_lambda: float = 0.35,
        function_map: Mapping[str, tuple[SuffixFunctionSpec, ...]] = SURFACE_CANONICAL_TO_FUNCTIONS,
    ) -> None:
        if economy_lambda < 0.0:
            raise ValueError("economy_lambda must be non-negative.")
        self.economy_lambda = economy_lambda
        self.function_map = function_map

    def score_segmentations(
        self,
        segmentations: Sequence[MorphemeSegmentation],
    ) -> list[ScoredWordHypothesis]:
        if not segmentations:
            return []

        has_exact_whole_word = any(
            len(seg.suffixes) == 0
            and any(
                _diacritic_mismatch_count(seg.matched_root_surface, r) == 0
                for r in seg.root_entries
            )
            for seg in segmentations
        )
        max_stem_len = max(
            (
                len(r.lemma)
                for seg in segmentations
                for r in seg.root_entries
                if _diacritic_mismatch_count(seg.matched_root_surface, r) == 0
            ),
            default=0,
        )
        raw_scored: list[tuple[ScoredWordHypothesis, float]] = []

        for seg in segmentations:
            surface_suffixes = seg.suffixes
            per_pos_specs: list[tuple[SuffixFunctionSpec, ...]] = []
            missing_spec = False
            for sfx in surface_suffixes:
                specs = self.function_map.get(sfx.canonical)
                if not specs:
                    missing_spec = True
                    break
                per_pos_specs.append(specs)
            if missing_spec:
                continue

            for root in seg.root_entries:
                # Irregular y-buffer nouns ("su" -> "suy-", "ne" -> "ney-") already
                # cover -yI/-yA via their bound stem + -I/-(y)A; skip duplicate free
                # root + buffer-y -yI so ACCUSATIVE is not double-counted against POSS3!
                if (
                    root.lemma in _Y_BUFFER_NOMINAL_ROOTS
                    and seg.matched_root_surface == root.surface
                    and surface_suffixes
                    and surface_suffixes[0].canonical == "-yI"
                ):
                    continue
                diacritic_mismatches = _diacritic_mismatch_count(
                    seg.matched_root_surface, root
                )
                diacritic_prior = (
                    0.30 ** diacritic_mismatches if diacritic_mismatches > 0 else 1.0
                )
                for spec_combo in itertools.product(*per_pos_specs):
                    applied = tuple(
                        AppliedSuffix(
                            surface=sfx.surface,
                            canonical=sfx.canonical,
                            function=spec.function,
                            resulting_pos=spec.resulting_pos,
                        )
                        for sfx, spec in zip(surface_suffixes, spec_combo)
                    )

                    # 1. Stepwise POS compatibility + morphotactic transitions
                    curr_pos: POS = root.pos
                    morph_prob = 1.0
                    func_prior_prod = 1.0
                    for idx, (app, spec) in enumerate(zip(applied, spec_combo)):
                        func_prior_prod *= spec.function_prior
                        if curr_pos not in spec.attaches_to_pos:
                            morph_prob *= 0.001
                        if app.canonical in _PRONOMINAL_N_CANONICALS:
                            if idx == 0 or applied[idx - 1].function != "POSSESSIVE_3SG":
                                morph_prob *= 0.001
                        if idx > 0:
                            morph_prob *= _suffix_transition_prob(
                                applied[idx - 1].function, app.function
                            )
                        curr_pos = app.resulting_pos

                    # 2. Lexicalization Economy Prior (derivational depth + whole-word / longest-stem law)
                    n_deriv = sum(
                        1 for a in applied if a.function in _DERIVATIONAL_FUNCTIONS
                    )

                    has_poss = any(a.function == "POSSESSIVE_3SG" for a in applied)
                    has_agent = any(a.function == "AGENTIVE" for a in applied)

                    # Agentive suffix turns a domain modifier (e.g. "dondurma", "hamsi", "kebap")
                    # into a concrete venue head ("dondurmacı", "hamsici", "kebapçı"), EXCEPT on
                    # operational status/manner stems ("nöbetçi", "gezici", "geçici", "kalıcı").
                    eff_role: HeadRole = root.head_role
                    if has_agent and root.lemma in _STATUS_ADJECTIVAL_AGENTIVE_ROOTS:
                        has_agent = False
                        curr_pos = "ADJ"
                    elif has_agent and eff_role == "DOMAIN_MODIFIER":
                        eff_role = "CONCRETE_HEAD"

                    senses: tuple[SenseHypothesis | None, ...] = (
                        root.senses if root.senses else (None,)
                    )
                    for sense in senses:
                        has_grounded = (
                            sense is not None
                            and sense.concept_id is not None
                            and not sense.sense_id.startswith("PROPER")
                        )
                        econ_prior = compute_lexicalization_economy_prior(
                            economy_lambda=self.economy_lambda,
                            n_deriv=n_deriv,
                            n_suffixes=len(applied),
                            root_lemma=root.lemma,
                            has_grounded_sense=has_grounded,
                            has_exact_whole_word=has_exact_whole_word,
                            has_longer_stem=(
                                len(root.lemma) <= 2 and max_stem_len >= 3
                            ),
                            root_head_role=root.head_role,
                            applied_functions=tuple(a.function for a in applied),
                        )
                        if sense is None:
                            sense_prior = 1.0
                        else:
                            sense_prior = sense.prior
                            if sense.required_pos != root.pos:
                                sense_prior *= 0.05

                        head_role_prior = (
                            1.45
                            if (
                                len(root.surface) >= 4
                                and root.head_role
                                in {
                                    "CONCRETE_HEAD",
                                    "POLYMORPHIC_COMMERCIAL",
                                    "CONTAINER_HEAD",
                                    "ADDRESS_HEAD",
                                    "LEGAL_SHELL",
                                }
                            )
                            else 1.0
                        )
                        raw_score = (
                            morph_prob
                            * econ_prior
                            * sense_prior
                            * func_prior_prod
                            * head_role_prior
                            * diacritic_prior
                        )
                        hyp = ScoredWordHypothesis(
                            segmentation=seg,
                            root_entry=root,
                            applied_suffixes=applied,
                            morphotactic_prob=round(morph_prob, 5),
                            economy_prior=round(econ_prior, 4),
                            sense=sense,
                            combined_word_prob=raw_score,
                            has_possessive_3sg=has_poss,
                            has_agentive=has_agent,
                            effective_pos=curr_pos,
                            effective_head_role=eff_role,
                        )
                        raw_scored.append((hyp, raw_score))

        total = sum(score for _, score in raw_scored)
        if total <= 0.0:
            return []

        has_any_morph_valid = any(h.morphotactic_prob >= 0.05 for h, _ in raw_scored)
        normalized: list[ScoredWordHypothesis] = []
        for hyp, raw_score in raw_scored:
            # Never normalize morphotactically impossible chains (e.g. VERB + DATIVE/2SG
            # with morphotactic_prob=0.001) into a fake 1.00 winner when ZERO valid parses exist!
            prob = (raw_score / total) if has_any_morph_valid else min(raw_score, 0.01)
            normalized.append(replace(hyp, combined_word_prob=round(prob, 4)))

        normalized.sort(
            key=lambda h: (
                -h.combined_word_prob,
                -h.morphotactic_prob,
                0 if (h.sense is not None and h.sense.concept_id is not None) else 1,
                len(h.applied_suffixes),
                h.root_entry.lemma,
            )
        )
        return normalized

    def score_word_lattice(
        self,
        word: str,
        segmenter: RootFirstMorphemeSegmenter,
    ) -> list[ScoredWordHypothesis]:
        return self.score_segmentations(segmenter.segment_word(word))


# ---------------------------------------------------------------------------
# Layer 4: Trie-Guided Typo & Loanword Wrapper
# ---------------------------------------------------------------------------

LOANWORD_NORMALIZATION_MAP: dict[str, str] = {
    "restorant": "restoran",
    "restaurant": "restoran",
    "restaurants": "restoran",
    "cafee": "kafe",
    "caffe": "kafe",
    "coffee": "kahve",
    "coiffeur": "kuaför",
    "pharmacy": "eczane",
    "hospital": "hastane",
    "university": "üniversite",
    "museum": "müze",
    "museums": "müze",
    "hotel": "otel",
    "hotels": "otel",
    "bakery": "fırın",
    "butcher": "kasap",
    "mosque": "cami",
    "castle": "kale",
    "palace": "saray",
    "clinic": "klinik",
}


# Turkish Q-keyboard adjacency graph for high-precision short-word typo recovery
_TR_QWERTY_NEIGHBORS: dict[str, frozenset[str]] = {
    "q": frozenset("wa"),
    "w": frozenset("qeas"),
    "e": frozenset("wrds"),
    "r": frozenset("etfd"),
    "t": frozenset("rygf"),
    "y": frozenset("tuhg"),
    "u": frozenset("yıjh"),
    "ı": frozenset("uokj"),
    "i": frozenset("uokjş"),
    "o": frozenset("ıpko"),
    "p": frozenset("oğlş"),
    "ğ": frozenset("püiş"),
    "ü": frozenset("ği"),
    "a": frozenset("qwsz"),
    "s": frozenset("awedxz"),
    "d": frozenset("serfcx"),
    "f": frozenset("drtgvc"),
    "g": frozenset("ftyhbv"),
    "h": frozenset("gyujnb"),
    "j": frozenset("huıkmn"),
    "k": frozenset("jıolöm"),
    "l": frozenset("kopşçö"),
    "ş": frozenset("lpğiç"),
    "z": frozenset("asx"),
    "x": frozenset("zsdc"),
    "c": frozenset("xdfv"),
    "v": frozenset("cfgb"),
    "b": frozenset("vghn"),
    "n": frozenset("bhjm"),
    "m": frozenset("njkö"),
    "ö": frozenset("mklç"),
    "ç": frozenset("ölş"),
}


# Phonetic & Turkish diacritic confusion pairs eligible for Layer-4 substitution recovery
_TR_PHONETIC_TYPO_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset(("ı", "i")),
        frozenset(("o", "ö")),
        frozenset(("u", "ü")),
        frozenset(("c", "ç")),
        frozenset(("s", "ş")),
        frozenset(("g", "ğ")),
        frozenset(("d", "t")),
        frozenset(("b", "p")),
        frozenset(("k", "g")),
        frozenset(("f", "v")),
        frozenset(("m", "n")),
    }
)


def _is_plausible_typo_match(a: str, b: str, *, root_len: int) -> bool:
    """High-precision Damerau-Levenshtein=1 check with keyboard-neighbor & phonetic guard.

    Prevents unrelated Turkish toponyms/names (e.g. ``"Kanlıca"`` vs ``"kaplıca"``,
    where ``n`` and ``p`` are neither keyboard neighbors nor phonetically confusable)
    from being erroneously rewritten into ontology roots.
    """

    la, lb = len(a), len(b)
    if abs(la - lb) > 1 or a == b:
        return False

    # Substitution or adjacent transposition
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            pos = diffs[0]
            if pos == 0:
                return False
            c1, c2 = a[pos], b[pos]
            if c2 in _TR_QWERTY_NEIGHBORS.get(c1, frozenset()):
                return True
            if root_len > 5 and frozenset((c1, c2)) in _TR_PHONETIC_TYPO_PAIRS:
                return True
            return False
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            i, j = diffs
            return a[i] == b[j] and a[j] == b[i]
        return False

    # Single insertion or deletion (only for roots >= 6 chars with matching first char)
    if root_len < 6 or a[0] != b[0]:
        return False
    short, long_ = (a, b) if la < lb else (b, a)
    i = j = 0
    skipped = False
    while i < len(short) and j < len(long_):
        if short[i] == long_[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


def classify_typo_match_kind(a: str, b: str, *, root_len: int) -> str | None:
    """Return exact typo match category mirroring ``_is_plausible_typo_match`` (or ``None``)."""

    la, lb = len(a), len(b)
    if abs(la - lb) > 1 or a == b:
        return None

    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            pos = diffs[0]
            if pos == 0:
                return None
            c1, c2 = a[pos], b[pos]
            if c2 in _TR_QWERTY_NEIGHBORS.get(c1, frozenset()):
                return "keyboard_neighbor"
            if root_len > 5 and frozenset((c1, c2)) in _TR_PHONETIC_TYPO_PAIRS:
                return "phonetic_pair"
            return None
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            i, j = diffs
            if a[i] == b[j] and a[j] == b[i]:
                return "adjacent_transposition"
        return None

    if root_len < 6 or a[0] != b[0]:
        return None
    short, long_ = (a, b) if la < lb else (b, a)
    i = j = 0
    skipped = False
    while i < len(short) and j < len(long_):
        if short[i] == long_[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return None
    return "insertion_or_deletion"


class TypoAndLoanwordWrapper:
    """Layer 4: Fast-path direct analysis + slow-path Trie distance-1 fallback."""

    def __init__(
        self,
        lexicon: RootLexicon,
        segmenter: RootFirstMorphemeSegmenter,
        scorer: MorphotacticAndSenseScorer,
        *,
        typo_penalty: float = 0.80,
        max_candidates: int = 5,
    ) -> None:
        self.lexicon = lexicon
        self.segmenter = segmenter
        self.scorer = scorer
        self.typo_penalty = typo_penalty
        self.max_candidates = max_candidates

    def _find_distance1_modifications(self, norm_word: str) -> list[str]:
        candidates: list[str] = []
        seen: set[str] = set()

        # A. Loanword exact normalization
        if norm_word in LOANWORD_NORMALIZATION_MAP:
            mapped = LOANWORD_NORMALIZATION_MAP[norm_word]
            candidates.append(mapped)
            seen.add(mapped)

        if len(norm_word) < 5:
            return candidates

        folded_word = _ascii_fold(norm_word)
        all_roots = self.lexicon.typo_candidate_roots()
        max_prefix = min(len(norm_word), 14)

        scored_mods: list[tuple[int, str]] = []
        for k in range(4, max_prefix + 1):
            prefix = norm_word[:k]
            folded_prefix = folded_word[:k]
            tail = norm_word[k:]
            for root_surface in all_roots:
                if len(root_surface) < 5:
                    continue
                if abs(len(root_surface) - k) > 1:
                    continue
                # Never fuzzy-correct into polysemous proper names or legal shells
                entries = self.lexicon.get_entries(root_surface)
                if not entries or all(
                    e.head_role in {"PROPER_OR_AMBIGUOUS", "LEGAL_SHELL", "CONTAINER_HEAD"}
                    for e in entries
                ):
                    continue
                folded_root = _ascii_fold(root_surface)
                if folded_prefix[0] != folded_root[0]:
                    continue
                if _is_plausible_typo_match(
                    folded_prefix, folded_root, root_len=len(root_surface)
                ) or (prefix != root_surface and folded_prefix == folded_root):
                    modified = root_surface + tail
                    if modified not in seen:
                        seen.add(modified)
                        same_last = folded_prefix[-1] == folded_root[-1]
                        priority = (2 if same_last else 1) * 100 + len(root_surface)
                        scored_mods.append((priority, modified))

        scored_mods.sort(key=lambda item: (-item[0], item[1]))
        for _, mod in scored_mods[: self.max_candidates]:
            candidates.append(mod)
        return candidates[: self.max_candidates]

    def process_word_with_fallback(self, word: str) -> list[ScoredWordHypothesis]:
        """Run Layer 1->2 directly; invoke typo/loanword recovery only if empty."""

        direct = self.scorer.score_word_lattice(word, self.segmenter)
        valid_mass = sum(
            h.combined_word_prob for h in direct if h.morphotactic_prob >= 0.40
        )
        if direct and valid_mass >= 0.50:
            return direct

        norm = normalize_label(word)
        if not norm or norm.isdigit():
            return direct

        recovered: list[ScoredWordHypothesis] = []
        for modified in self._find_distance1_modifications(norm):
            hyps = self.scorer.score_word_lattice(modified, self.segmenter)
            for h in hyps:
                if h.morphotactic_prob < 0.40:
                    continue
                fixed_seg = replace(
                    h.segmentation,
                    is_typo_corrected=True,
                    original_surface=word,
                )
                recovered.append(
                    replace(
                        h,
                        segmentation=fixed_seg,
                        combined_word_prob=round(
                            h.combined_word_prob * self.typo_penalty, 4
                        ),
                    )
                )

        if not recovered:
            if not direct:
                oov_agentive = self._try_productive_oov_agentive(word, norm)
                if oov_agentive:
                    return oov_agentive
            return direct

        recovered.sort(
            key=lambda h: (
                -h.combined_word_prob,
                -h.morphotactic_prob,
                len(h.segmentation.suffixes),
            )
        )
        return recovered

    @staticmethod
    def _try_productive_oov_agentive(
        original_word: str,
        norm: str,
    ) -> list[ScoredWordHypothesis]:
        """General Turkish productive -CI agentive (+ optional -sI POSS3) analysis for OOV compound/loanword stems.

        Fires ONLY when BOTH direct dictionary lookup AND distance-1 typo recovery return empty,
        and strictly enforces Turkish 4-way vowel harmony, fıstıkçı şahap consonant voicing harmony,
        and minimum stem length (>= 5 chars, >= 2 vowels) — e.g. 'Çiğköfteci', 'Tantunici', 'Kumpirci'.
        """
        if len(norm) < 7 or not norm.isalpha():
            return []

        poss3_surf: str | None = None
        base = norm
        for psuf in ("sı", "si", "su", "sü"):
            if base.endswith(psuf) and len(base) - len(psuf) >= 7:
                # Only peel -sI if immediately preceded by a -CI agentive allomorph
                cand_base = base[: -len(psuf)]
                if cand_base.endswith(("cı", "ci", "cu", "cü", "çı", "çi", "çu", "çü")):
                    poss3_surf = psuf
                    base = cand_base
                    break

        ag_surf: str | None = None
        stem = ""
        for asuf in ("cı", "ci", "cu", "cü", "çı", "çi", "çu", "çü"):
            if base.endswith(asuf):
                ag_surf = asuf
                stem = base[: -len(asuf)]
                break

        if ag_surf is None or len(stem) < 5 or _vowel_count(stem) < 2:
            return []

        # Strict Turkish consonant voicing harmony (fıstıkçı şahap -> ç, else c)
        voiceless = stem[-1] in {"f", "s", "t", "k", "ç", "ş", "h", "p"}
        if voiceless and not ag_surf.startswith("ç"):
            return []
        if not voiceless and not ag_surf.startswith("c"):
            return []

        # Strict Turkish 4-way vowel harmony on stem's last vowel
        lv = _last_vowel(stem)
        expected_v = {
            "a": "ı",
            "ı": "ı",
            "e": "i",
            "i": "i",
            "o": "u",
            "u": "u",
            "ö": "ü",
            "ü": "ü",
        }.get(lv or "")
        if expected_v is None or ag_surf[1] != expected_v:
            return []
        if poss3_surf is not None and poss3_surf[1] != expected_v:
            return []

        root = RootEntry(
            surface=stem,
            lemma=stem,
            pos="NOUN",
            head_role="DOMAIN_MODIFIER",
            senses=(),
        )
        raw_sufs: list[SurfaceSuffix] = [
            SurfaceSuffix(surface=ag_surf, canonical="-CI")
        ]
        app_sufs: list[AppliedSuffix] = [
            AppliedSuffix(
                surface=ag_surf,
                canonical="-CI",
                function="AGENTIVE",
                resulting_pos="NOUN",
            )
        ]
        if poss3_surf is not None:
            raw_sufs.append(
                SurfaceSuffix(surface=poss3_surf, canonical="-(s)I")
            )
            app_sufs.append(
                AppliedSuffix(
                    surface=poss3_surf,
                    canonical="-(s)I",
                    function="POSSESSIVE_3SG",
                    resulting_pos="NOUN",
                )
            )
        seg = MorphemeSegmentation(
            surface_word=norm,
            matched_root_surface=stem,
            root_entries=(root,),
            suffixes=tuple(raw_sufs),
            is_typo_corrected=False,
            original_surface=original_word,
        )
        return [
            ScoredWordHypothesis(
                segmentation=seg,
                root_entry=root,
                applied_suffixes=tuple(app_sufs),
                morphotactic_prob=0.92,
                economy_prior=0.70,
                sense=None,
                combined_word_prob=0.85,
                effective_pos="NOUN",
                effective_head_role="CONCRETE_HEAD",
                has_possessive_3sg=(poss3_surf is not None),
                has_agentive=True,
            )
        ]


# ---------------------------------------------------------------------------
# Layer 3: Turkish Compound NP & Contextual Disambiguator
# ---------------------------------------------------------------------------

# Split only on hard punctuation delimiters ('&', '/', '+', '|', spaced ' - ').
# Turkish linguistic conjunctions ('ve', 'veya', 'ile') remain INSIDE the clause so
# Layer 3A CYK grammar & Layer 3B compositional semantics disambiguate shared-head
# modifier coordination ('Döner ve İskender Salonu', 'Kültür ile Sanat Merkezi') vs.
# multi-venue coordination ('Kafe ve Oyun Salonu') and instrumental adjuncts ('Lazer ile ...')!
_COORDINATION_SPLIT_RE = re.compile(r"(?:\s*(?:&|/|\+|\|)\s*|\s+[-–—]\s+)", re.IGNORECASE | re.UNICODE)
_TRAILING_ADDR_MARKERS = frozenset({"no", "kat", "blok", "daire"})

_UNCONDITIONAL_SHORT_TITLES: frozenset[str] = frozenset(
    {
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
        "müh",
        "muh",
        "mim",
        "psk",
        "fzt",
        "dyt",
        "şht",
        "sht",
        "hz",
        "alb",
        "org",
        "bnb",
        "yzb",
        "tğm",
    }
)
_CONTEXTUAL_TITLES: frozenset[str] = frozenset(
    {
        "doktor",
        "profesör",
        "profesor",
        "doçent",
        "docent",
        "uzman",
        "operatör",
        "operator",
        "av",
        "avukat",
        "vet",
        "mimar",
        "şehit",
        "sehit",
        "gazi",
        "hazreti",
        "hacı",
        "haci",
        "usta",
        "hoca",
        "şef",
        "sef",
        "paşa",
        "pasa",
        "sultan",
        "fatih",
        "yavuz",
        "kanuni",
    }
)
_HONORIFIC_TITLE_LEMMAS: frozenset[str] = (
    _UNCONDITIONAL_SHORT_TITLES | _CONTEXTUAL_TITLES
)


def is_unconditional_honorific_title(norm_token: str) -> bool:
    """True strictly for abbreviated/pure honorific titles (Dr, Prof, Av, Uzm, Hz)
    that cannot serve as standalone Turkish proper names or common nouns."""
    nt = normalize_label(norm_token)
    ft = _ascii_fold(nt)
    return nt in _UNCONDITIONAL_SHORT_TITLES or ft in _UNCONDITIONAL_SHORT_TITLES

# 81 provinces of Türkiye + major metropolitan districts & tourist towns.
# Intentionally excludes polysemous concept tokens (anadolu, konak, saray, hisar, moda,
# deniz, yıldız, merkez, kale, pazar, kartal, fatih).
_TURKIYE_TOPONYM_LEMMAS: frozenset[str] = frozenset(
    {
        # 81 Provinces (+ alternate names)
        "adana",
        "adıyaman",
        "afyon",
        "afyonkarahisar",
        "ağrı",
        "aksaray",
        "amasya",
        "ankara",
        "antalya",
        "ardahan",
        "artvin",
        "aydın",
        "balıkesir",
        "bartın",
        "batman",
        "bayburt",
        "bilecik",
        "bingöl",
        "bitlis",
        "bolu",
        "burdur",
        "bursa",
        "çanakkale",
        "çankırı",
        "çorum",
        "denizli",
        "diyarbakır",
        "düzce",
        "edirne",
        "elazığ",
        "erzincan",
        "erzurum",
        "eskişehir",
        "gaziantep",
        "giresun",
        "gümüşhane",
        "hakkari",
        "hakkâri",
        "hatay",
        "ığdır",
        "ısparta",
        "istanbul",
        "izmir",
        "kahramanmaraş",
        "maraş",
        "karabük",
        "karaman",
        "kars",
        "kastamonu",
        "kayseri",
        "kırıkkale",
        "kırklareli",
        "kırşehir",
        "kilis",
        "kocaeli",
        "izmit",
        "konya",
        "kütahya",
        "malatya",
        "manisa",
        "mardin",
        "mersin",
        "içel",
        "muğla",
        "muş",
        "nevşehir",
        "niğde",
        "ordu",
        "osmaniye",
        "rize",
        "sakarya",
        "adapazarı",
        "samsun",
        "siirt",
        "sinop",
        "sivas",
        "şanlıurfa",
        "urfa",
        "şırnak",
        "tekirdağ",
        "tokat",
        "trabzon",
        "tunceli",
        "uşak",
        "van",
        "yalova",
        "yozgat",
        "zonguldak",
        # Major districts, quarters & tourist towns
        "çankaya",
        "yenimahalle",
        "keçiören",
        "mamak",
        "etimesgut",
        "sincan",
        "altındağ",
        "pursaklar",
        "gölbaşı",
        "polatlı",
        "kızılcahamam",
        "beypazarı",
        "çubuk",
        "kızılay",
        "tunalı",
        "bahçelievler",
        "ulus",
        "batıkent",
        "ümitköy",
        "çayyolu",
        "eryaman",
        "kadıköy",
        "beşiktaş",
        "şişli",
        "beyoğlu",
        "üsküdar",
        "bakırköy",
        "ataşehir",
        "maltepe",
        "pendik",
        "tuzla",
        "ümraniye",
        "beykoz",
        "sarıyer",
        "kağıthane",
        "eyüpsultan",
        "eyüp",
        "zeytinburnu",
        "güngören",
        "bağcılar",
        "esenler",
        "esenyurt",
        "beylikdüzü",
        "avcılar",
        "küçükçekmece",
        "büyükçekmece",
        "başakşehir",
        "arnavutköy",
        "sultangazi",
        "gaziosmanpaşa",
        "bayrampaşa",
        "çekmeköy",
        "sancaktepe",
        "sultanbeyli",
        "şile",
        "çatalca",
        "silivri",
        "adalar",
        "taksim",
        "levent",
        "maslak",
        "mecidiyeköy",
        "nişantaşı",
        "bebek",
        "ortaköy",
        "bostancı",
        "suadiye",
        "caddebostan",
        "karaköy",
        "eminönü",
        "sirkeci",
        "florya",
        "yeşilköy",
        "ataköy",
        "bornova",
        "karşıyaka",
        "buca",
        "bayraklı",
        "çiğli",
        "gaziemir",
        "balçova",
        "narlıdere",
        "güzelbahçe",
        "urla",
        "çeşme",
        "alaçatı",
        "foça",
        "menemen",
        "aliağa",
        "bergama",
        "torbalı",
        "ödemiş",
        "tire",
        "seferihisar",
        "selçuk",
        "alsancak",
        "bostanlı",
        "kaymaklı",
        "ürgüp",
        "göreme",
        "avanos",
        "uçhisar",
        "kapadokya",
        "bodrum",
        "marmaris",
        "fethiye",
        "alanya",
        "manavgat",
        "kaş",
        "kalkan",
        "kemer",
        "kuşadası",
        "didim",
        "ayvalık",
        "mudanya",
        "gemlik",
        "inegöl",
        "gebze",
        "darıca",
        "körfez",
        "çorlu",
        "çerkezköy",
        "iskenderun",
        "antakya",
        "tarsus",
        "serik",
        "muratpaşa",
        "konyaaltı",
        "kepez",
        "nilüfer",
        "osmangazi",
        "yıldırım",
        "tepebaşı",
        "odunpazarı",
        "selçuklu",
        "meram",
        "karatay",
        "seyhan",
        "çukurova",
        "yüreğir",
        "şahinbey",
        "şehitkamil",
        "ilkadım",
        "atakum",
        "ortahisar",
        "pamukkale",
        "merkezefendi",
        "efeler",
        "battalgazi",
        "yeşilyurt",
        "ipekyolu",
        "kayapınar",
        "bağlar",
        "palandöken",
        "yakutiye",
        "haliliye",
        "karaköprü",
        "talas",
        "melikgazi",
        "kocasinan",
        "yunusemre",
        "şehzadeler",
        "akhisar",
        "turgutlu",
        "salihli",
        "bandırma",
        "edremit",
        "lüleburgaz",
        "türkiye",
        "karadeniz",
        "ege",
        "akdeniz",
        "marmara",
        "trakya",
    }
)
_TURKIYE_TOPONYM_FOLD_LEMMAS: frozenset[str] = frozenset(
    _ascii_fold(t) for t in _TURKIYE_TOPONYM_LEMMAS
)

_COMPOUND_CONCEPT_MODIFIER_LEMMAS: frozenset[str] = frozenset(
    {
        "çocuk",
        "gençlik",
        "halk",
        "kadın",
        "kadınlar",
        "erkek",
        "kız",
        "aile",
        "yaşlı",
        "engelli",
        "öğrenci",
        "öğretmen",
        "esnaf",
        "sanatkarlar",
        "şoförler",
        "üretim",
        "yetiştirme",
        "araştırma",
        "uygulama",
        "eğitim",
        "öğretim",
        "kültür",
        "sanat",
        "kongre",
        "sosyal",
        "yardımlaşma",
        "dayanışma",
        "koruma",
        "yaşatma",
        "kalkınma",
        "tanıtma",
        "çevre",
        "doğa",
        "bilim",
        "teknoloji",
        "sağlık",
        "hastalık",
        "hastalıkları",
        "doğum",
        "ağız",
        "diş",
        "göz",
        "kalp",
        "göğüs",
        "fizik",
        "tedavi",
        "rehabilitasyon",
        "ruh",
        "sinir",
        "onkoloji",
        "ortopedi",
        "diyaliz",
        "acil",
        "tıp",
        "ilköğretim",
        "ortaöğretim",
        "yükseköğretim",
        "meslek",
        "mesleki",
        "teknik",
        "endüstri",
        "fen",
        "bilimler",
        "güzel",
        "sanatlar",
        "imam",
        "hatip",
        "otelcilik",
        "denizcilik",
        "havacılık",
        "hukuk",
        "iktisat",
        "işletme",
        "ilahiyat",
        "ziraat",
        "edebiyat",
        "iletişim",
        "eczacılık",
        "hemşirelik",
        "devlet",
        "özel",
        "milli",
        "aracılık",
        "danışmanlık",
        "denetim",
        "güvenlik",
        "temizlik",
        "organizasyon",
        "taşımacılık",
        "nakliye",
        "bakım",
        "onarım",
        "yedek",
        "parça",
        "oto",
        "soğuk",
        "hava",
        "entegre",
        "ürünleri",
        "gıda",
        "tavuk",
        "tavukçuluk",
        "hayvancılık",
        "tarım",
        "çay",
        "şeker",
        "un",
        "yem",
        "kağıt",
        "kâğıt",
        "çimento",
        "cam",
        "seramik",
        "metal",
        "çelik",
        "demir",
        "plastik",
        "ambalaj",
        "kimya",
        "kereste",
        "iplik",
        "dokuma",
        "halı",
        "futbol",
        "basketbol",
        "voleybol",
        "tenis",
        "yüzme",
        "pilates",
        "yoga",
        "spor",
        "botanik",
        "millet",
        "mesire",
        "piknik",
        "düğün",
        "konferans",
        "balo",
        "kahve",
        "kır",
    }
)
_COMPOUND_CONCEPT_MODIFIER_FOLD_LEMMAS: frozenset[str] = frozenset(
    _ascii_fold(m) for m in _COMPOUND_CONCEPT_MODIFIER_LEMMAS
)

_MODIFIER_SEMANTIC_ROLES: dict[str, str] = {
    "çay": "içecek/ikram servisi",
    "kahve": "kahve/içecek servisi",
    "hamsi": "deniz ürünü/yiyecek",
    "balık": "deniz ürünleri/mutfak",
    "midye": "deniz ürünü/yiyecek",
    "kebap": "ızgara/et mutfağı",
    "döner": "döner/et mutfağı",
    "köfte": "ızgara/et mutfağı",
    "pide": "taş fırın/hamur işi",
    "lahmacun": "taş fırın/hamur işi",
    "börek": "fırın/hamur işi",
    "tatlı": "tatlı/pastane servisi",
    "baklava": "tatlı/pastane servisi",
    "künefe": "tatlı/pastane servisi",
    "dondurma": "soğuk tatlı/servis",
    "halı": "zemin/saha türü (ev eşyası anlamı elendi)",
    "futbol": "spor branşı",
    "basketbol": "spor branşı",
    "voleybol": "spor branşı",
    "tenis": "spor branşı",
    "yüzme": "su sporu branşı",
    "pilates": "egzersiz/spor branşı",
    "yoga": "egzersiz/spor branşı",
    "spor": "spor/egzersiz alanı",
    "çocuk": "hedef kitle/yaş grubu",
    "gençlik": "hedef kitle/yaş grubu",
    "halk": "kamusal hizmet/kitle",
    "tavuk": "kümes hayvancılığı",
    "sigorta": "finans/güvence alanı",
    "anadolu": "öğretim programı türü",
    "eğitim": "eğitim/öğretim faaliyeti",
    "araştırma": "araştırma/bilim faaliyeti",
    "üretim": "üretim/imalat faaliyeti",
    "botanik": "bitki/doğa teması",
    "millet": "kamusal park/rekreasyon türü",
    "mesire": "açık hava/piknik alanı",
    "piknik": "açık hava/piknik alanı",
    "düğün": "davet/kutlama etkinliği",
    "konferans": "toplantı/kongre etkinliği",
}

_HEAD_SEMANTIC_ROLES: dict[str, str] = {
    "bahçe": "açık servis/dinlenme mekânı",
    "saha": "spor/oyun alanı",
    "kort": "raket sporları alanı",
    "pist": "yarış/egzersiz parkuru",
    "lokanta": "yemek/servis mekânı",
    "restoran": "yemek/servis mekânı",
    "kafe": "içecek/oturma mekânı",
    "pastane": "unlu mamul/tatlı mekânı",
    "fırın": "unlu mamul/üretim mekânı",
    "müze": "kültürel sergileme mekânı",
    "vakıf": "sivil toplum/yardım kurumu",
    "dernek": "sivil toplum/örgütlenme kurumu",
    "fabrika": "sanayi üretim tesisi",
    "imalathane": "üretim/imalat atölyesi",
    "atölye": "üretim/uygulama atölyesi",
    "çiftlik": "tarımsal/hayvansal üretim tesisi",
    "kolej": "özel eğitim kurumu",
    "lise": "ortaöğretim kurumu",
    "okul": "eğitim kurumu",
    "hastane": "sağlık/tedavi kurumu",
    "klinik": "sağlık/muayene kurumu",
    "otel": "konaklama tesisi",
    "hotel": "konaklama tesisi",
    "salon": "kapalı etkinlik/hizmet salonu",
    "merkez": "faaliyet/hizmet merkezi",
    "tesis": "hizmet/üretim tesisi",
    "stüdyo": "çalışma/egzersiz stüdyosu",
    "ocak": "servis/pişirim mekânı",
    "sofra": "yemek/ziyafet mekânı",
    "mutfak": "yemek hazırlık/servis mekânı",
    "ev": "özelleşmiş hizmet/kültür mekânı",
}


PHRASE_ROLE_LABELS_TR: dict[str, str] = {
    "CONCEPT_HEAD": "Kavram Başı (Mekân)",
    "COMPOUND_CONCEPT_HEAD": "Bileşik Kavram Başı",
    "COMPOUND_CONCEPT_MODIFIER": "Tür / Kavram Tamlayanı",
    "PRIMARY_CONCRETE_HEAD": "Somut Mekân Başı",
    "POLYMORPHIC_COMMERCIAL_HEAD": "Çok-Biçimli Ticari Baş",
    "TRANSPARENT_CONTAINER_HEAD": "Saydam / Taşıyıcı Baş",
    "GOVERNING_DOMAIN_MODIFIER": "Alan Tamlayanı",
    "SUPPRESSED_POSSESSOR_MODIFIER": "Bastırılan Tamlayan",
    "SPATIAL_ADJUNCT": "Konum / Referans Eklentisi (WHERE)",
    "SPATIAL_LANDMARK": "Konum Referansı (Landmark)",
    "SPATIAL_RELATOR": "Konum İlişki Başı",
    "COORDINATOR_CONJ": "Eşgüdüm Bağlacı (ve / veya / ile)",
    "INSTRUMENTAL_ADJUNCT": "Araç / Birliktelik Eklentisi (ile / -(y)lA)",
    "PROPER_ACRONYM": "Özel Ad (Kısaltma)",
    "TITLED_PERSON": "Ünvanlı Kişi / Özel Ad",
    "PROPER_ENTITY": "Özel Ad / Marka",
    "PROPER_MODIFIER": "Özel Ad",
    "HONORIFIC_TITLE": "Ünvan",
    "LOCATION_QUALIFIER": "Yer Belirteci",
    "ADDRESS_HEAD": "Adres / Konum Başı",
    "PEELED_LEGAL_SHELL": "Soyulan Hukuki Kabuk",
    "UNRESOLVED": "Sözlük Dışı / Belirsiz",
}


def canonical_token_surface(
    raw_tok: str,
    sel: ScoredWordHypothesis | None,
) -> tuple[str, bool]:
    """Return canonical Turkish surface form and whether typo/ASCII repair occurred."""
    raw_norm = normalize_label(raw_tok)
    if sel is None:
        return raw_norm, False
    seg = sel.segmentation
    root_str = seg.matched_root_surface
    if _is_pure_ascii(root_str):
        if (
            not _is_pure_ascii(seg.root_entry.surface)
            and _ascii_fold(seg.root_entry.surface) == root_str
        ):
            root_str = seg.root_entry.surface
        else:
            for bound in seg.root_entry.bound_allomorphs:
                if not _is_pure_ascii(bound) and _ascii_fold(bound) == root_str:
                    root_str = bound
                    break
    canonical = root_str + "".join(s.surface for s in seg.suffixes)
    if not canonical:
        canonical = raw_norm
    repaired = bool(
        seg.is_typo_corrected
        or (
            raw_norm
            and _is_pure_ascii(raw_norm)
            and not _is_pure_ascii(canonical)
            and _ascii_fold(canonical) == raw_norm
        )
    )
    return canonical, repaired


def describe_compositional_semantics(
    modifier_lemmas: Sequence[str],
    head_lemma: str,
    *,
    has_possessive_3sg: bool = False,
    has_agentive: bool = False,
) -> str:
    """Build a human-readable compositional Turkish morpho-syntactic explanation."""

    norm_head = normalize_label(head_lemma)
    if has_agentive:
        mod_role = _MODIFIER_SEMANTIC_ROLES.get(norm_head, "uzmanlık konusu")
        return (
            f"Uzmanlık türetimi: kök '{norm_head}' ({mod_role}) + '-ci/-cı' "
            f"(uzmanlık/servis mekânı yapım eki)"
        )
    if modifier_lemmas:
        mod_key = normalize_label(modifier_lemmas[-1])
        full_mod = " ".join(normalize_label(m) for m in modifier_lemmas)
        mod_role = _MODIFIER_SEMANTIC_ROLES.get(mod_key, "tür/konu tamlayanı")
        head_role = _HEAD_SEMANTIC_ROLES.get(norm_head, "mekân/hizmet başı")
        grammar = (
            "Belirtisiz isim tamlaması"
            if has_possessive_3sg
            else "Kalıplaşmış bileşik mekân tamlaması"
        )
        return (
            f"{grammar}: '{full_mod}' ({mod_role}) + '{norm_head}' ({head_role})"
        )
    head_role = _HEAD_SEMANTIC_ROLES.get(norm_head, "somut mekân başı")
    return f"Somut mekân başı '{norm_head}' ({head_role})"


def _token_lemma_or_norm(norm_tok: str, sel: ScoredWordHypothesis | None) -> str:
    return sel.root_entry.lemma if sel is not None else norm_tok


def _is_toponym_token(norm_tok: str, sel: ScoredWordHypothesis | None) -> bool:
    if sel is not None:
        if sel.effective_head_role in {
            "CONCRETE_HEAD",
            "POLYMORPHIC_COMMERCIAL",
            "CONTAINER_HEAD",
            "ADDRESS_HEAD",
            "LEGAL_SHELL",
        }:
            return False
        if (
            sel.sense is not None
            and sel.sense.concept_id is not None
            and not sel.sense.sense_id.startswith("PROPER")
        ):
            return False
    folded = _ascii_fold(norm_tok)
    if norm_tok in _TURKIYE_TOPONYM_LEMMAS or folded in _TURKIYE_TOPONYM_FOLD_LEMMAS:
        return True
    if sel is not None and not sel.segmentation.suffixes:
        lemma = sel.root_entry.lemma
        return (
            lemma in _TURKIYE_TOPONYM_LEMMAS
            or _ascii_fold(lemma) in _TURKIYE_TOPONYM_FOLD_LEMMAS
        )
    return False


def _is_structural_head_token(norm_tok: str, sel: ScoredWordHypothesis | None) -> bool:
    if sel is None or _is_toponym_token(norm_tok, sel):
        return False
    return sel.effective_head_role in {
        "CONCRETE_HEAD",
        "POLYMORPHIC_COMMERCIAL",
        "CONTAINER_HEAD",
        "ADDRESS_HEAD",
    }


def _has_possessive_common_noun(norm_tok: str, sel: ScoredWordHypothesis | None) -> bool:
    """Return True if a non-toponym noun carries 3sg possessive '-(s)I' (Turkish tamlanan)."""
    return (
        sel is not None
        and sel.has_possessive_3sg
        and sel.root_entry.pos == "NOUN"
        and not _is_toponym_token(norm_tok, sel)
    )


def _is_venue_or_concept_head(norm_tok: str, sel: ScoredWordHypothesis | None) -> bool:
    if _is_structural_head_token(norm_tok, sel):
        return True
    if sel is None or _is_toponym_token(norm_tok, sel):
        return False
    return bool(
        sel.sense is not None
        and sel.sense.concept_id is not None
        and not sel.sense.sense_id.startswith("PROPER")
    )


class CompoundNPAndContextResolver:
    """Layer 3: Right-headed Turkish NP role resolution & contextual WSD."""

    def __init__(
        self,
        lexicon: RootLexicon,
        wrapper: TypoAndLoanwordWrapper,
        *,
        ontology_root_by_id: Mapping[str, str] | None = None,
        ontology_ancestors_by_id: Mapping[str, frozenset[str]] | None = None,
    ) -> None:
        self.lexicon = lexicon
        self.wrapper = wrapper
        self.ontology_root_by_id = dict(ontology_root_by_id or {})
        self.ontology_ancestors_by_id = dict(ontology_ancestors_by_id or {})
        self.semantics_engine = TurkishCompositionalSemanticsEngine(
            lexicon,
            ontology_root_by_id=self.ontology_root_by_id,
            ontology_ancestors_by_id=self.ontology_ancestors_by_id,
            compound_modifier_lemmas=_COMPOUND_CONCEPT_MODIFIER_LEMMAS,
        )
        self._phrase_cache: dict[str, PhraseAnalysisResult] = {}
        self._phrase_cache_lock = threading.Lock()

    def _detect_clause_spans(self, text: str, tokens: Sequence[str]) -> list[tuple[int, int]]:
        """Split coordinated multi-venue names ('Market & Cafe', 'İnşaat ve Emlak')."""

        if not tokens:
            return []
        raw_clauses = [part.strip() for part in _COORDINATION_SPLIT_RE.split(text) if part.strip()]
        if len(raw_clauses) <= 1:
            return [(0, len(tokens))]

        spans: list[tuple[int, int]] = []
        cursor = 0
        for clause in raw_clauses:
            c_toks = TOKEN_PATTERN.findall(clause)
            if not c_toks:
                continue
            start = cursor
            # Advance past any "ve" connector token if present in tokens
            while start < len(tokens) and normalize_label(tokens[start]) == "ve":
                start += 1
            end = min(len(tokens), start + len(c_toks))
            if end > start:
                spans.append((start, end))
                cursor = end
        return spans if spans else [(0, len(tokens))]

    def _apply_context_conditioning(
        self,
        hypotheses_per_token: list[list[ScoredWordHypothesis]],
        norm_tokens: Sequence[str],
        effective_head_idx: int | None,
        head_is_concrete: bool,
    ) -> list[list[ScoredWordHypothesis]]:
        """Re-score polysemous tokens using neighboring context keywords & position."""

        all_context_stems: set[str] = set()
        for idx, hyps in enumerate(hypotheses_per_token):
            all_context_stems.add(norm_tokens[idx])
            all_context_stems.add(_ascii_fold(norm_tokens[idx]))
            if hyps:
                lemma = hyps[0].root_entry.lemma
                all_context_stems.add(lemma)
                all_context_stems.add(_ascii_fold(lemma))

        updated: list[list[ScoredWordHypothesis]] = []
        for idx, hyps in enumerate(hypotheses_per_token):
            if len(hyps) <= 1:
                updated.append(hyps)
                continue

            other_stems = all_context_stems - {
                norm_tokens[idx],
                _ascii_fold(norm_tokens[idx]),
            }
            is_pre_head = (
                effective_head_idx is not None
                and idx < effective_head_idx
                and head_is_concrete
            )

            rescored: list[tuple[ScoredWordHypothesis, float]] = []
            for h in hyps:
                mult = 1.0
                if h.sense is not None:
                    # Context boost keywords (e.g. "soğuk", "hava", "tesis" -> industrial freezing)
                    if h.sense.context_boost_keywords:
                        hits = sum(
                            1
                            for kw in h.sense.context_boost_keywords
                            if normalize_label(kw) in other_stems
                            or _ascii_fold(normalize_label(kw)) in other_stems
                        )
                        if hits > 0:
                            mult *= 2.5 ** min(hits, 2)
                    # Pre-head PROPER_NAME boost before a concrete venue head
                    if is_pre_head and h.sense.sense_id.startswith("PROPER"):
                        mult *= 2.2
                rescored.append((h, h.combined_word_prob * mult))

            total = sum(s for _, s in rescored)
            if total > 0.0:
                re_hyps = [
                    replace(h, combined_word_prob=round(s / total, 4))
                    for h, s in rescored
                ]
                re_hyps.sort(
                    key=lambda h: (-h.combined_word_prob, -h.morphotactic_prob)
                )
                updated.append(re_hyps)
            else:
                updated.append(hyps)

        return updated

    @staticmethod
    def _is_compound_modifier_token(
        norm_tok: str,
        sel: ScoredWordHypothesis | None,
    ) -> bool:
        lemma = _token_lemma_or_norm(norm_tok, sel)
        return (
            norm_tok in _COMPOUND_CONCEPT_MODIFIER_LEMMAS
            or _ascii_fold(norm_tok) in _COMPOUND_CONCEPT_MODIFIER_FOLD_LEMMAS
            or lemma in _COMPOUND_CONCEPT_MODIFIER_LEMMAS
            or _ascii_fold(lemma) in _COMPOUND_CONCEPT_MODIFIER_FOLD_LEMMAS
        )

    def _identify_honorific_and_person_indices(
        self,
        c_start: int,
        eff_idx: int,
        c_end: int,
        norm_tokens: Sequence[str],
        selected_per_token: Sequence[ScoredWordHypothesis | None],
        *,
        include_head_as_person: bool = False,
        raw_text: str = "",
        raw_tokens: Sequence[str] = (),
    ) -> tuple[set[int], set[int]]:
        """Detect pre-nominal & post-nominal honorific titles and the person tokens they govern."""

        end_limit = c_end if include_head_as_person else eff_idx
        title_indices: set[int] = set()
        person_indices: set[int] = set()

        _post_nominal_honorifics = {
            "usta",
            "efendi",
            "bey",
            "hanım",
            "hanim",
            "ağa",
            "aga",
            "baba",
            "dede",
            "hoca",
            "paşa",
            "pasa",
            "abi",
            "abla",
            "amca",
            "dayı",
            "dayi",
            "teyze",
        }

        def _is_apostrophe_suffix(pos: int) -> bool:
            if pos <= c_start or not raw_text or not raw_tokens or pos >= len(raw_tokens):
                return False
            return norm_tokens[pos] in _APOSTROPHE_INFLECTION_MAP and _has_apostrophe_between(
                raw_text, raw_tokens[pos - 1], raw_tokens[pos]
            )

        def _is_title_at(pos: int) -> bool:
            if pos >= end_limit:
                return False
            if _is_apostrophe_suffix(pos):
                return False
            nt = norm_tokens[pos]
            ft = _ascii_fold(nt)
            if nt in _UNCONDITIONAL_SHORT_TITLES or ft in _UNCONDITIONAL_SHORT_TITLES:
                # In fallback without a venue head, still require at least one following non-suffix token
                nxt = pos + 1
                if nxt >= end_limit or _is_apostrophe_suffix(nxt):
                    return False
                return pos < end_limit - 1 if include_head_as_person else pos < eff_idx
            if nt in _CONTEXTUAL_TITLES or ft in _CONTEXTUAL_TITLES:
                nxt = pos + 1
                if nxt >= end_limit or _is_apostrophe_suffix(nxt):
                    return False
                nxt_nt = norm_tokens[nxt]
                nxt_ft = _ascii_fold(nxt_nt)
                nxt_sel = selected_per_token[nxt]
                if nxt_nt in _HONORIFIC_TITLE_LEMMAS or nxt_ft in _HONORIFIC_TITLE_LEMMAS:
                    return True
                if _is_toponym_token(nxt_nt, nxt_sel) or _is_venue_or_concept_head(
                    nxt_nt, nxt_sel
                ):
                    return False
                if self._is_compound_modifier_token(nxt_nt, nxt_sel) and nxt == end_limit - 1:
                    return False
                return True
            return False

        i = c_start
        while i < end_limit:
            if not _is_title_at(i):
                i += 1
                continue
            t_start = i
            t_end = i + 1
            while t_end < end_limit and _is_title_at(t_end):
                t_end += 1
            for k in range(t_start, t_end):
                title_indices.add(k)

            claimed = 0
            k = t_end
            while k < end_limit and claimed < 2:
                if _is_apostrophe_suffix(k):
                    # Apostrophe-attached inflectional suffix (e.g. "Hüseyin'in")
                    # belongs to its host token's span without consuming a name slot!
                    if (k - 1) in person_indices:
                        person_indices.add(k)
                        k += 1
                        continue
                    break
                nt = norm_tokens[k]
                ft = _ascii_fold(nt)
                sel_k = selected_per_token[k]
                if nt in _HONORIFIC_TITLE_LEMMAS or ft in _HONORIFIC_TITLE_LEMMAS:
                    break
                if _is_toponym_token(nt, sel_k) or _is_structural_head_token(nt, sel_k):
                    break
                has_domain_concept = (
                    sel_k is not None
                    and sel_k.sense is not None
                    and sel_k.sense.concept_id is not None
                    and not sel_k.sense.sense_id.startswith("PROPER")
                )
                if has_domain_concept and claimed >= 1:
                    break
                if self._is_compound_modifier_token(nt, sel_k) and (
                    claimed >= 1 or k == end_limit - 1
                ):
                    break
                person_indices.add(k)
                claimed += 1
                k += 1
                if k < end_limit and _is_apostrophe_suffix(k):
                    person_indices.add(k)
                    k += 1

            i = max(t_end, k)

        # Post-nominal Turkish honorific titles ("Ali Usta'nın Yeri", "Mehmet Efendi",
        # "Ömer Usta"): a post-nominal title not already paired forward governs the
        # immediately preceding non-head personal name token!
        post_limit = c_end if include_head_as_person else max(eff_idx, min(c_end, eff_idx + 1))
        for pos in range(c_start + 1, post_limit):
            if pos in title_indices or _is_apostrophe_suffix(pos):
                continue
            nt = norm_tokens[pos]
            ft = _ascii_fold(nt)
            if nt not in _post_nominal_honorifics and ft not in _post_nominal_honorifics:
                continue
            # Do not reclassify a concrete/container venue head at eff_idx unless it's
            # a pure honorific (not a venue head itself)
            if pos == eff_idx and not include_head_as_person:
                sel_pos = selected_per_token[pos]
                if _is_venue_or_concept_head(nt, sel_pos):
                    continue
            prev = pos - 1
            if prev in title_indices or _is_apostrophe_suffix(prev):
                continue
            prev_nt = norm_tokens[prev]
            prev_sel = selected_per_token[prev]
            if _is_toponym_token(prev_nt, prev_sel) or _is_venue_or_concept_head(
                prev_nt, prev_sel
            ):
                continue
            prev_has_domain = (
                prev_sel is not None
                and prev_sel.sense is not None
                and prev_sel.sense.concept_id is not None
                and not prev_sel.sense.sense_id.startswith("PROPER")
            )
            if prev_has_domain:
                continue
            title_indices.add(pos)
            if pos + 1 < post_limit and _is_apostrophe_suffix(pos + 1):
                title_indices.add(pos + 1)
            person_indices.add(prev)

        return title_indices, person_indices

    def _identify_compound_concept_indices(
        self,
        c_start: int,
        eff_idx: int,
        norm_tokens: Sequence[str],
        selected_per_token: Sequence[ScoredWordHypothesis | None],
        excluded_indices: set[int],
    ) -> set[int]:
        """Find contiguous institutional/type modifiers immediately left of a venue head."""

        compound_indices: set[int] = set()
        head_lemma = (
            _token_lemma_or_norm(norm_tokens[eff_idx], selected_per_token[eff_idx])
            if eff_idx >= c_start
            else ""
        )
        k = eff_idx - 1
        while k >= c_start:
            if k in excluded_indices:
                break
            nt = norm_tokens[k]
            sel_k = selected_per_token[k]
            if _is_toponym_token(nt, sel_k):
                break
            mod_lemma = _token_lemma_or_norm(nt, sel_k)
            is_lexicon_compound = (
                k == eff_idx - 1
                and self.lexicon.get_compound_sense(mod_lemma, head_lemma) is not None
            )
            if (
                not is_lexicon_compound
                and sel_k is not None
                and sel_k.sense is not None
                and sel_k.sense.concept_id is not None
            ):
                break
            if self._is_compound_modifier_token(nt, sel_k) or is_lexicon_compound:
                compound_indices.add(k)
                k -= 1
            else:
                break
        return compound_indices

    def _assign_generic_pre_head_role(
        self,
        idx: int,
        *,
        raw_tokens: Sequence[str],
        norm_tokens: Sequence[str],
        selected_per_token: Sequence[ScoredWordHypothesis | None],
        title_indices: set[int],
        person_indices: set[int],
        compound_indices: set[int],
        eff_idx: int,
        token_roles: list[PhraseRole],
        token_mults: list[float],
        token_reasons: list[str],
    ) -> None:
        if idx in title_indices:
            token_roles[idx] = "HONORIFIC_TITLE"
            token_mults[idx] = 0.0
            token_reasons[idx] = f"Kişi özel adı önündeki ünvan '{raw_tokens[idx]}'"
        elif idx in person_indices:
            token_roles[idx] = "PROPER_MODIFIER"
            token_mults[idx] = 0.25
            token_reasons[idx] = f"Ünvanlı kişi/özel ad bileşeni '{raw_tokens[idx]}'"
        elif _is_toponym_token(norm_tokens[idx], selected_per_token[idx]):
            token_roles[idx] = "LOCATION_QUALIFIER"
            token_mults[idx] = 0.25
            token_reasons[idx] = f"Coğrafi yer/konum belirteci '{raw_tokens[idx]}'"
        elif idx in compound_indices:
            token_roles[idx] = "COMPOUND_CONCEPT_MODIFIER"
            token_mults[idx] = 1.0
            token_reasons[idx] = (
                f"Bileşik kavram başı ('{raw_tokens[eff_idx]}') tür tamlayanı"
            )
        else:
            sel_i = selected_per_token[idx]
            is_poly_proper = (
                sel_i is not None
                and sel_i.sense is not None
                and sel_i.sense.sense_id.startswith("PROPER")
            )
            token_roles[idx] = "PROPER_MODIFIER"
            token_mults[idx] = 0.25 if is_poly_proper else 1.0
            token_reasons[idx] = (
                f"Somut baş '{raw_tokens[eff_idx]}' önünde özel ad rolünde"
                if is_poly_proper
                else "Özel ad / marka tamlayanı"
            )

    @staticmethod
    def _build_constituents(
        *,
        raw_tokens: Sequence[str],
        norm_tokens: Sequence[str],
        selected_per_token: Sequence[ScoredWordHypothesis | None],
        token_roles: Sequence[PhraseRole],
        token_mults: Sequence[float],
        token_reasons: Sequence[str],
        clause_spans: Sequence[tuple[int, int]],
        titled_person_indices: set[int],
        clause_concept_head_indices: set[int],
    ) -> tuple[PhraseConstituent, ...]:
        """Group clause tokens into syntactic constituents (acronyms, titled persons, compound heads)."""

        def _tok_decomp(pos: int, *, preserve_surface: bool = False) -> str:
            sel = selected_per_token[pos]
            if not preserve_surface and sel is not None:
                return sel.segmentation.format_chain()
            return raw_tokens[pos]

        def _is_acronym_end(pos: int, limit: int) -> int:
            """Return exclusive end index if pos starts a >=2 single-letter acronym run."""
            if not (len(raw_tokens[pos]) == 1 and raw_tokens[pos].isalpha()):
                return pos
            base_role = token_roles[pos]
            j = pos + 1
            while j < limit and len(raw_tokens[j]) == 1 and raw_tokens[j].isalpha():
                if (
                    token_roles[j] == base_role
                    or (
                        base_role in {"PROPER_MODIFIER", "UNRESOLVED"}
                        and token_roles[j] in {"PROPER_MODIFIER", "UNRESOLVED"}
                    )
                ):
                    j += 1
                else:
                    break
            return j if (j - pos) >= 2 else pos

        def _span_typo(start: int, end: int) -> bool:
            return any(
                selected_per_token[k] is not None
                and selected_per_token[k].segmentation.is_typo_corrected  # type: ignore[union-attr]
                for k in range(start, end)
            )

        constituents: list[PhraseConstituent] = []
        covered_cursor = 0

        for c_start, c_end in clause_spans:
            # Preserve any skipped inter-clause connector tokens (e.g. "ve")
            while covered_cursor < c_start:
                constituents.append(
                    PhraseConstituent(
                        start_token_index=covered_cursor,
                        end_token_index=covered_cursor + 1,
                        raw_text=raw_tokens[covered_cursor],
                        decomposition=raw_tokens[covered_cursor],
                        constituent_role="PROPER_ENTITY",
                        role_weight_multiplier=1.0,
                        is_typo_corrected=False,
                        explanation="Bağlaç / sözdizimsel ayraç",
                    )
                )
                covered_cursor += 1

            i = c_start
            while i < c_end:
                role = token_roles[i]

                # 0. Spatial Adjunct span (SPATIAL_LANDMARK + SPATIAL_RELATOR -> SPATIAL_ADJUNCT)
                if role in {"SPATIAL_LANDMARK", "SPATIAL_RELATOR"}:
                    j = i + 1
                    while j < c_end and token_roles[j] in {"SPATIAL_LANDMARK", "SPATIAL_RELATOR"}:
                        j += 1
                    constituents.append(
                        PhraseConstituent(
                            start_token_index=i,
                            end_token_index=j,
                            raw_text=" ".join(raw_tokens[i:j]),
                            decomposition=" + ".join(_tok_decomp(k) for k in range(i, j)),
                            constituent_role="SPATIAL_ADJUNCT",
                            role_weight_multiplier=0.0,
                            is_typo_corrected=_span_typo(i, j),
                            explanation=token_reasons[j - 1] or "Konum / referans eklentisi (WHERE)",
                        )
                    )
                    i = j
                    continue

                if role == "INSTRUMENTAL_ADJUNCT":
                    j = i + 1
                    while j < c_end and token_roles[j] == "INSTRUMENTAL_ADJUNCT":
                        j += 1
                    constituents.append(
                        PhraseConstituent(
                            start_token_index=i,
                            end_token_index=j,
                            raw_text=" ".join(raw_tokens[i:j]),
                            decomposition=" + ".join(_tok_decomp(k) for k in range(i, j)),
                            constituent_role="INSTRUMENTAL_ADJUNCT",
                            role_weight_multiplier=round(token_mults[i], 3),
                            is_typo_corrected=_span_typo(i, j),
                            explanation=token_reasons[i] or "Araç / birliktelik eklentisi",
                        )
                    )
                    i = j
                    continue

                if role == "COORDINATOR_CONJ":
                    constituents.append(
                        PhraseConstituent(
                            start_token_index=i,
                            end_token_index=i + 1,
                            raw_text=raw_tokens[i],
                            decomposition=raw_tokens[i],
                            constituent_role="COORDINATOR_CONJ",
                            role_weight_multiplier=0.0,
                            is_typo_corrected=False,
                            explanation=token_reasons[i] or "Eşgüdüm bağlacı",
                        )
                    )
                    i += 1
                    continue

                # 1. Multi-letter acronym / dotted legal shell ("E.M.L.", "A.Ş.", "T.A.Ş.")
                acr_end = _is_acronym_end(i, c_end)
                if acr_end > i:
                    dotted = ".".join(raw_tokens[k].upper() for k in range(i, acr_end)) + "."
                    c_role: ConstituentRole = (
                        "PEELED_LEGAL_SHELL"
                        if role == "PEELED_LEGAL_SHELL"
                        else "PROPER_ACRONYM"
                    )
                    constituents.append(
                        PhraseConstituent(
                            start_token_index=i,
                            end_token_index=acr_end,
                            raw_text=dotted,
                            decomposition=dotted,
                            constituent_role=c_role,
                            role_weight_multiplier=round(token_mults[i], 3),
                            is_typo_corrected=_span_typo(i, acr_end),
                            explanation=(
                                "Kısaltılmış hukuki kabuk"
                                if c_role == "PEELED_LEGAL_SHELL"
                                else f"Kısaltma özel ad öbeği ({dotted})"
                            ),
                        )
                    )
                    i = acr_end
                    continue

                # 2. Honorific title + governed person name ("Dr Behcet uz")
                if role == "HONORIFIC_TITLE":
                    t_end = i + 1
                    while t_end < c_end and token_roles[t_end] == "HONORIFIC_TITLE":
                        t_end += 1
                    p_start = t_end
                    p_end = p_start
                    while p_end < c_end and p_end in titled_person_indices:
                        p_end += 1
                    title_text = " ".join(raw_tokens[i:t_end])
                    if p_end > p_start:
                        person_text = " ".join(raw_tokens[p_start:p_end])
                        constituents.append(
                            PhraseConstituent(
                                start_token_index=i,
                                end_token_index=p_end,
                                raw_text=f"{title_text} {person_text}",
                                decomposition=f"{title_text} [Ünvan] · {person_text}",
                                constituent_role="TITLED_PERSON",
                                role_weight_multiplier=round(token_mults[p_start], 3),
                                is_typo_corrected=_span_typo(i, p_end),
                                explanation=(
                                    f"Ünvanlı kişi adı: '{title_text}' + '{person_text}'"
                                ),
                            )
                        )
                    else:
                        constituents.append(
                            PhraseConstituent(
                                start_token_index=i,
                                end_token_index=t_end,
                                raw_text=title_text,
                                decomposition=f"{title_text} [Ünvan]",
                                constituent_role="TITLED_PERSON",
                                role_weight_multiplier=0.0,
                                is_typo_corrected=_span_typo(i, t_end),
                                explanation=token_reasons[i],
                            )
                        )
                    i = p_end
                    continue

                # 3. Compound concept modifier(s) (or same-branch / governing modifier on possessive head) + head
                if role == "COMPOUND_CONCEPT_MODIFIER" or (
                    role == "GOVERNING_DOMAIN_MODIFIER"
                    and i + 1 < c_end
                    and token_roles[i + 1]
                    in {
                        "COMPOUND_CONCEPT_MODIFIER",
                        "GOVERNING_DOMAIN_MODIFIER",
                        "PRIMARY_CONCRETE_HEAD",
                        "TRANSPARENT_CONTAINER_HEAD",
                    }
                ):
                    j = i + 1
                    while j < c_end and token_roles[j] in {
                        "COMPOUND_CONCEPT_MODIFIER",
                        "GOVERNING_DOMAIN_MODIFIER",
                    }:
                        if j in clause_concept_head_indices:
                            break
                        j += 1
                    should_merge_head = j < c_end and (
                        (
                            role == "COMPOUND_CONCEPT_MODIFIER"
                            and (
                                token_roles[j]
                                in {"PRIMARY_CONCRETE_HEAD", "TRANSPARENT_CONTAINER_HEAD"}
                                or j in clause_concept_head_indices
                            )
                        )
                        or (
                            role == "GOVERNING_DOMAIN_MODIFIER"
                            and token_roles[j]
                            in {"PRIMARY_CONCRETE_HEAD", "TRANSPARENT_CONTAINER_HEAD"}
                            and j in clause_concept_head_indices
                            and selected_per_token[j] is not None
                            and selected_per_token[j].has_possessive_3sg  # type: ignore[union-attr]
                        )
                    )
                    if should_merge_head:
                        span_end = j + 1
                        decomp_parts = [_tok_decomp(k) for k in range(i, span_end)]
                        raw_span = " ".join(raw_tokens[i:span_end])
                        mod_lemmas = [
                            _token_lemma_or_norm(norm_tokens[k], selected_per_token[k])
                            for k in range(i, j)
                        ]
                        head_sel = selected_per_token[j]
                        head_lemma = _token_lemma_or_norm(norm_tokens[j], head_sel)
                        comp_desc = describe_compositional_semantics(
                            mod_lemmas,
                            head_lemma,
                            has_possessive_3sg=bool(
                                head_sel is not None and head_sel.has_possessive_3sg
                            ),
                            has_agentive=bool(
                                head_sel is not None and head_sel.has_agentive
                            ),
                        )
                        constituents.append(
                            PhraseConstituent(
                                start_token_index=i,
                                end_token_index=span_end,
                                raw_text=raw_span,
                                decomposition=" + ".join(decomp_parts),
                                constituent_role="COMPOUND_CONCEPT_HEAD",
                                role_weight_multiplier=round(token_mults[j], 3),
                                is_typo_corrected=_span_typo(i, span_end),
                                explanation=comp_desc,
                            )
                        )
                        i = span_end
                        continue
                    if role == "COMPOUND_CONCEPT_MODIFIER":
                        constituents.append(
                            PhraseConstituent(
                                start_token_index=i,
                                end_token_index=j,
                                raw_text=" ".join(raw_tokens[i:j]),
                                decomposition=" + ".join(_tok_decomp(k) for k in range(i, j)),
                                constituent_role="GOVERNING_DOMAIN_MODIFIER",
                                role_weight_multiplier=round(token_mults[i], 3),
                                is_typo_corrected=_span_typo(i, j),
                                explanation=token_reasons[i],
                            )
                        )
                        i = j
                        continue

                # 4. Head tokens
                if role in {"PRIMARY_CONCRETE_HEAD", "POLYMORPHIC_COMMERCIAL_HEAD"} or (
                    role == "GOVERNING_DOMAIN_MODIFIER" and i in clause_concept_head_indices
                ):
                    head_sel = selected_per_token[i]
                    head_expl = token_reasons[i]
                    if head_sel is not None and head_sel.has_agentive:
                        head_expl = describe_compositional_semantics(
                            (),
                            head_sel.root_entry.lemma,
                            has_possessive_3sg=head_sel.has_possessive_3sg,
                            has_agentive=True,
                        )
                    constituents.append(
                        PhraseConstituent(
                            start_token_index=i,
                            end_token_index=i + 1,
                            raw_text=raw_tokens[i],
                            decomposition=_tok_decomp(i),
                            constituent_role="CONCEPT_HEAD",
                            role_weight_multiplier=round(token_mults[i], 3),
                            is_typo_corrected=_span_typo(i, i + 1),
                            explanation=head_expl,
                        )
                    )
                    i += 1
                    continue

                if role == "TRANSPARENT_CONTAINER_HEAD":
                    constituents.append(
                        PhraseConstituent(
                            start_token_index=i,
                            end_token_index=i + 1,
                            raw_text=raw_tokens[i],
                            decomposition=_tok_decomp(i),
                            constituent_role="TRANSPARENT_CONTAINER_HEAD",
                            role_weight_multiplier=round(token_mults[i], 3),
                            is_typo_corrected=_span_typo(i, i + 1),
                            explanation=token_reasons[i],
                        )
                    )
                    i += 1
                    continue

                if role == "ADDRESS_HEAD":
                    constituents.append(
                        PhraseConstituent(
                            start_token_index=i,
                            end_token_index=i + 1,
                            raw_text=raw_tokens[i],
                            decomposition=_tok_decomp(i),
                            constituent_role="ADDRESS_HEAD",
                            role_weight_multiplier=round(token_mults[i], 3),
                            is_typo_corrected=_span_typo(i, i + 1),
                            explanation=token_reasons[i],
                        )
                    )
                    i += 1
                    continue

                if role == "GOVERNING_DOMAIN_MODIFIER":
                    constituents.append(
                        PhraseConstituent(
                            start_token_index=i,
                            end_token_index=i + 1,
                            raw_text=raw_tokens[i],
                            decomposition=_tok_decomp(i),
                            constituent_role="GOVERNING_DOMAIN_MODIFIER",
                            role_weight_multiplier=round(token_mults[i], 3),
                            is_typo_corrected=_span_typo(i, i + 1),
                            explanation=token_reasons[i],
                        )
                    )
                    i += 1
                    continue

                # 5. Contiguous modifier / qualifier / shell / unresolved runs
                j = i + 1
                while j < c_end and token_roles[j] == role:
                    if _is_acronym_end(j, c_end) > j:
                        break
                    if role == "PROPER_MODIFIER" and (j in titled_person_indices):
                        break
                    j += 1

                span_raw = " ".join(raw_tokens[i:j])
                if role == "LOCATION_QUALIFIER":
                    constituents.append(
                        PhraseConstituent(
                            start_token_index=i,
                            end_token_index=j,
                            raw_text=span_raw,
                            decomposition=span_raw,
                            constituent_role="LOCATION_QUALIFIER",
                            role_weight_multiplier=round(min(token_mults[i:j]), 3),
                            is_typo_corrected=_span_typo(i, j),
                            explanation=f"Coğrafi yer/bölge belirteci: '{span_raw}'",
                        )
                    )
                elif role == "PROPER_MODIFIER":
                    constituents.append(
                        PhraseConstituent(
                            start_token_index=i,
                            end_token_index=j,
                            raw_text=span_raw,
                            decomposition=span_raw,
                            constituent_role="PROPER_ENTITY",
                            role_weight_multiplier=round(min(token_mults[i:j]), 3),
                            is_typo_corrected=_span_typo(i, j),
                            explanation=token_reasons[i],
                        )
                    )
                elif role == "SUPPRESSED_POSSESSOR_MODIFIER":
                    constituents.append(
                        PhraseConstituent(
                            start_token_index=i,
                            end_token_index=j,
                            raw_text=span_raw,
                            decomposition=" + ".join(_tok_decomp(k) for k in range(i, j)),
                            constituent_role="SUPPRESSED_POSSESSOR_MODIFIER",
                            role_weight_multiplier=round(min(token_mults[i:j]), 3),
                            is_typo_corrected=_span_typo(i, j),
                            explanation=token_reasons[j - 1],
                        )
                    )
                elif role == "PEELED_LEGAL_SHELL":
                    constituents.append(
                        PhraseConstituent(
                            start_token_index=i,
                            end_token_index=j,
                            raw_text=span_raw,
                            decomposition=span_raw,
                            constituent_role="PEELED_LEGAL_SHELL",
                            role_weight_multiplier=0.0,
                            is_typo_corrected=_span_typo(i, j),
                            explanation=token_reasons[i],
                        )
                    )
                else:
                    constituents.append(
                        PhraseConstituent(
                            start_token_index=i,
                            end_token_index=j,
                            raw_text=span_raw,
                            decomposition=span_raw,
                            constituent_role="UNRESOLVED",
                            role_weight_multiplier=1.0,
                            is_typo_corrected=_span_typo(i, j),
                            explanation=token_reasons[i],
                        )
                    )
                i = j

            covered_cursor = max(covered_cursor, c_end)

        return tuple(constituents)

    def _is_compatible_same_branch_modifier(
        self,
        left_cid: str,
        head_cid: str | None,
        left_head_role: HeadRole | None,
    ) -> bool:
        """Return True only when a pre-head concept specializes the concrete head rather than competing."""
        if head_cid is None:
            return False
        if (
            left_cid == head_cid
            or head_cid in self.ontology_ancestors_by_id.get(left_cid, ())
            or left_cid in self.ontology_ancestors_by_id.get(head_cid, ())
        ):
            return True
        if left_head_role == "CONCRETE_HEAD":
            return False
        left_root = self.ontology_root_by_id.get(left_cid)
        head_root = self.ontology_root_by_id.get(head_cid)
        if head_root is None or left_root != head_root:
            return False
        if head_root == "services":
            return left_cid.split(".")[:2] == head_cid.split(".")[:2]
        return True

    @staticmethod
    def _collect_distinct_concept_hypotheses(
        k: int,
        raw_hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]],
        hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]],
    ) -> list[ScoredWordHypothesis]:
        """Collect deduped non-PROPER lexical hypotheses for token k across pre/post-context."""
        best_by_cid: dict[str, tuple[float, ScoredWordHypothesis]] = {}
        for source_weight, src in (
            (1.2, hyps_per_token[k]),
            (1.0, raw_hyps_per_token[k]),
        ):
            for h in src:
                if (
                    h.morphotactic_prob < 0.25
                    or h.sense is None
                    or h.sense.concept_id is None
                    or h.sense.sense_id.startswith("PROPER")
                ):
                    continue
                cid = h.sense.concept_id
                rank_score = (
                    h.combined_word_prob * source_weight + h.sense.prior * 0.25
                )
                prev = best_by_cid.get(cid)
                if prev is None or rank_score > prev[0]:
                    best_by_cid[cid] = (rank_score, h)
        ordered = sorted(
            best_by_cid.values(),
            key=lambda item: (-item[0], item[1].segmentation.format_chain()),
        )
        return [h for _, h in ordered]

    @staticmethod
    def _context_keyword_hits(
        hyp: ScoredWordHypothesis,
        start_idx: int,
        end_idx: int,
        skip_idx: int,
        norm_tokens: Sequence[str],
        selected_per_token: Sequence[ScoredWordHypothesis | None],
    ) -> int:
        if hyp.sense is None or not hyp.sense.context_boost_keywords:
            return 0
        boost_folded = {
            _ascii_fold(normalize_label(kw))
            for kw in hyp.sense.context_boost_keywords
        }
        hits = 0
        for idx in range(start_idx, end_idx):
            if idx == skip_idx:
                continue
            cand = {_ascii_fold(norm_tokens[idx])}
            sel_i = selected_per_token[idx]
            if sel_i is not None:
                cand.add(_ascii_fold(sel_i.root_entry.lemma))
            if cand & boost_folded:
                hits += 1
        return hits

    @staticmethod
    def _format_branch_formula(constituents: Sequence[PhraseConstituent]) -> str:
        return " + ".join(
            f"[{c.raw_text} ({PHRASE_ROLE_LABELS_TR.get(c.constituent_role, c.constituent_role)})]"
            for c in constituents
        )

    @staticmethod
    def _build_branch_prefix_constituents(
        prefix_start: int,
        prefix_end: int,
        *,
        raw_tokens: Sequence[str],
        primary_constituents: Sequence[PhraseConstituent],
    ) -> list[PhraseConstituent]:
        """Build prefix constituents, preserving titled/location/suppressed spans and bracketing entity text."""
        if prefix_end <= prefix_start:
            return []
        preserved_roles = {
            "TITLED_PERSON",
            "PROPER_ACRONYM",
            "LOCATION_QUALIFIER",
            "SUPPRESSED_POSSESSOR_MODIFIER",
        }
        result: list[PhraseConstituent] = []
        cursor = prefix_start
        for const in primary_constituents:
            if const.end_token_index <= cursor or const.start_token_index >= prefix_end:
                continue
            if (
                const.constituent_role in preserved_roles
                and const.start_token_index >= cursor
                and const.end_token_index <= prefix_end
            ):
                if const.start_token_index > cursor:
                    span_txt = " ".join(
                        raw_tokens[cursor : const.start_token_index]
                    )
                    result.append(
                        PhraseConstituent(
                            start_token_index=cursor,
                            end_token_index=const.start_token_index,
                            raw_text=span_txt,
                            decomposition=span_txt,
                            constituent_role="PROPER_ENTITY",
                            role_weight_multiplier=0.95,
                            explanation=f"Özel ad / marka öbeği adayı: '{span_txt}'",
                        )
                    )
                result.append(const)
                cursor = const.end_token_index
        if cursor < prefix_end:
            span_txt = " ".join(raw_tokens[cursor:prefix_end])
            result.append(
                PhraseConstituent(
                    start_token_index=cursor,
                    end_token_index=prefix_end,
                    raw_text=span_txt,
                    decomposition=span_txt,
                    constituent_role="PROPER_ENTITY",
                    role_weight_multiplier=0.95,
                    explanation=f"Özel ad / marka öbeği adayı: '{span_txt}'",
                )
            )
        return result

    def _score_and_materialize_syntax_tree(
        self,
        tree: SyntaxTreeNode,
        *,
        branch_index: int,
        c_start: int,
        eff_idx: int,
        raw_tokens: Sequence[str],
        norm_tokens: Sequence[str],
        raw_hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]],
        hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]],
        selected_per_token: Sequence[ScoredWordHypothesis | None],
        token_roles: Sequence[PhraseRole],
        title_indices: set[int],
        titled_person_indices: set[int],
        primary_constituents: Sequence[PhraseConstituent],
        outer_prefix: Sequence[PhraseConstituent],
        trailing_after_head: Sequence[PhraseConstituent],
        lexicon_compound_spans: set[tuple[int, int]],
    ) -> PhraseParseBranch:
        """Stage-2 Semantic & Contextual evaluation of a Stage-1 CYK SyntaxTreeNode."""

        def _assemble(core: Sequence[PhraseConstituent]) -> tuple[PhraseConstituent, ...]:
            return tuple([*outer_prefix, *core, *trailing_after_head])

        head_sel = selected_per_token[eff_idx]
        head_role = head_sel.effective_head_role if head_sel is not None else None
        head_lemma = _token_lemma_or_norm(norm_tokens[eff_idx], head_sel)
        head_canon, _ = canonical_token_surface(raw_tokens[eff_idx], head_sel)
        head_chain = (
            head_sel.segmentation.format_chain()
            if head_sel is not None
            else raw_tokens[eff_idx]
        )
        head_direct_hyps = self._collect_distinct_concept_hypotheses(
            eff_idx, raw_hyps_per_token, hyps_per_token
        )
        raw_head_standalone = next(
            (
                h
                for h in raw_hyps_per_token[eff_idx]
                if h.morphotactic_prob >= 0.25
                and h.sense is not None
                and h.sense.concept_id is not None
                and not h.sense.sense_id.startswith("PROPER")
            ),
            None,
        )
        span_len = eff_idx - c_start + 1
        head_mod_hyp_list = (
            self._collect_distinct_concept_hypotheses(
                eff_idx - 1, raw_hyps_per_token, hyps_per_token
            )
            if span_len >= 2
            else []
        )
        comp_sense = (
            self.lexicon.get_compound_sense(
                _token_lemma_or_norm(
                    norm_tokens[eff_idx - 1], selected_per_token[eff_idx - 1]
                ),
                head_lemma,
            )
            if span_len >= 2
            else None
        )

        brackets = tree.format_brackets()
        rule_label = GRAMMAR_RULE_LABELS_TR.get(tree.rule, tree.rule)
        all_nodes = tree.collect_all_nodes()
        node_spans = {(n.start_token, n.end_token): n for n in all_nodes}

        # --- Case 1: Single-unit leaf phrase (e.g. "Dondurmacı", "Tesisi") ---
        if tree.is_leaf:
            top_hh = head_direct_hyps[0] if head_direct_hyps else head_sel
            tok_canon, _ = canonical_token_surface(raw_tokens[eff_idx], top_hh)
            s_const = PhraseConstituent(
                start_token_index=tree.start_token,
                end_token_index=tree.end_token,
                raw_text=tree.raw_text,
                decomposition=(
                    top_hh.segmentation.format_chain()
                    if top_hh is not None
                    else tree.raw_text
                ),
                constituent_role=(
                    "TRANSPARENT_CONTAINER_HEAD"
                    if head_role == "CONTAINER_HEAD"
                    else (
                        "ADDRESS_HEAD"
                        if head_role == "ADDRESS_HEAD"
                        else "CONCEPT_HEAD"
                    )
                ),
                role_weight_multiplier=1.0,
                explanation=(
                    f"Katman 2 birincil hipotezi: {top_hh.format_chain(include_functions=True)}"
                    if top_hh is not None
                    else f"Tekil sözcük '{tree.raw_text}'"
                ),
            )
            assembled_s1 = _assemble([s_const])
            s1_cids = tuple(
                dict.fromkeys(
                    h.sense.concept_id
                    for h in head_direct_hyps
                    if h.sense is not None and h.sense.concept_id is not None
                )
            )
            s1_readings = tuple(
                f"{h.sense.label} ({h.segmentation.format_chain()})"
                for h in head_direct_hyps
                if h.sense is not None
            )
            return PhraseParseBranch(
                branch_id=f"c{c_start}:tree_{branch_index}",
                branch_kind="single_head",
                structural_label=rule_label,
                bracketed_formula=self._format_branch_formula(assembled_s1),
                constituents=assembled_s1,
                candidate_patterns=(tok_canon,),
                primary_pattern=tok_canon,
                target_concept_id=s1_cids[0] if s1_cids else None,
                target_sense_label=(
                    top_hh.sense.label
                    if top_hh is not None and top_hh.sense is not None
                    else None
                ),
                structural_prior=round(tree.structural_prior, 3),
                contextual_score=round(
                    top_hh.combined_word_prob if top_hh is not None else 0.5, 3
                ),
                explanation=(
                    f"'{tree.raw_text}' tekil kavram başı olarak okunur; "
                    f"sonraki aşamada morfolojik/anlam hipotezleri değerlendirilir."
                ),
                candidate_concept_ids=s1_cids,
                semantic_readings=s1_readings,
                tamlayan_text="",
                tamlanan_text=tree.raw_text,
                tree_brackets=brackets,
                grammar_rule=rule_label,
            )

        # --- Case 2: Recursive Binary Tree (tree.left = Tamlayan, tree.right = Tamlanan) ---
        assert tree.left is not None and tree.right is not None
        left_node = tree.left
        right_node = tree.right
        tamlayan_text = left_node.raw_text
        tamlanan_text = right_node.raw_text

        # Check whether the 2-token head compound (eff_idx-1, eff_idx+1) is intact in this tree
        tail_two_span = (eff_idx - 1, eff_idx + 1)
        has_intact_tail_compound = tail_two_span in node_spans and not node_spans[tail_two_span].is_leaf

        # Check if all pre-head tokens are common modifiers (for unified full compound on CONTAINER_HEAD)
        all_pre_head_common = (
            span_len >= 3
            and head_role == "CONTAINER_HEAD"
            and all(
                t not in title_indices
                and t not in titled_person_indices
                and not _is_toponym_token(norm_tokens[t], selected_per_token[t])
                and selected_per_token[t] is not None
                and token_roles[t] != "SUPPRESSED_POSSESSOR_MODIFIER"
                and selected_per_token[t].effective_head_role != "CONCRETE_HEAD"  # type: ignore[union-attr]
                and (
                    self._is_compound_modifier_token(
                        norm_tokens[t], selected_per_token[t]
                    )
                    or (
                        selected_per_token[t].sense is not None  # type: ignore[union-attr]
                        and selected_per_token[t].sense.concept_id is not None  # type: ignore[union-attr]
                        and not selected_per_token[t].sense.sense_id.startswith("PROPER")  # type: ignore[union-attr]
                    )
                )
                for t in range(c_start, eff_idx)
            )
        )
        is_unified_full_compound = (
            all_pre_head_common and right_node.is_leaf and right_node.start_token == eff_idx
        )

        # --- Bottom-up Stage-2 Semantic Cohesion Scoring (no hardcoded phrase checks) ---
        # Start from a normalized base around 0.72 so bonuses/penalties rank cleanly in [0.35, 0.96]
        sem_score = 0.68 + (tree.structural_prior - 0.75) * 0.25
        if tree.is_colloquial_fallback:
            sem_score -= 0.14

        # S1: Registered lexicon compound preservation (+0.18) vs breaking (-0.14)
        for comp_span in lexicon_compound_spans:
            if comp_span in node_spans and not node_spans[comp_span].is_leaf:
                sem_score += 0.18
            else:
                sem_score -= 0.14

        # S1B: Multi-word titled-person span cohesion evaluated HERE in Layer 3B
        # (Layer 3A CYK stays pure syntax and enumerates both intact & split person spans;
        # Layer 3B rewards intact [Dr Behçet Uz] and penalizes shattering surname onto head.)
        for c in primary_constituents:
            if (
                c.constituent_role == "TITLED_PERSON"
                and c.end_token_index - c.start_token_index >= 2
                and c.start_token_index >= c_start
                and c.end_token_index <= eff_idx
            ):
                p_span = (c.start_token_index, c.end_token_index)
                if p_span in node_spans:
                    sem_score += 0.14
                else:
                    # Penalize any node straddling the person-span right boundary (e.g. [Uz [Çocuk Hastanesi]])
                    straddles = any(
                        c.start_token_index < n.start_token < c.end_token_index < n.end_token
                        for n in all_nodes
                    )
                    if straddles:
                        sem_score -= 0.14

        # S2: Cohesive 2-token place/entity/genitive modifier subtree inside Tamlayan (e.g. [Akköy Park], [Çaykur Çiftlik], [Ali Usta'nın])
        for n in all_nodes:
            if (
                not n.is_leaf
                and n.end_token <= eff_idx
                and n.left is not None
                and n.right is not None
                and n.left.is_leaf
                and n.right.is_leaf
            ):
                l_idx = n.left.start_token
                r_idx = n.right.start_token
                l_sel = selected_per_token[l_idx]
                r_sel = selected_per_token[r_idx]
                l_is_entity_or_mod = (
                    l_sel is None
                    or _is_toponym_token(norm_tokens[l_idx], l_sel)
                    or token_roles[l_idx] in {"PROPER_MODIFIER", "LOCATION_QUALIFIER", "UNRESOLVED"}
                    or l_sel.effective_pos == "ADJ"
                    or self._is_compound_modifier_token(norm_tokens[l_idx], l_sel)
                )
                r_is_place_or_poss = (
                    n.category in {"NP_POSS", "NP_GEN"}
                    or (
                        r_sel is not None
                        and (
                            r_sel.effective_head_role in {"CONCRETE_HEAD", "CONTAINER_HEAD"}
                            or self._is_compound_modifier_token(norm_tokens[r_idx], r_sel)
                        )
                    )
                )
                if l_is_entity_or_mod and r_is_place_or_poss:
                    sem_score += 0.09
                elif (
                    l_sel is not None
                    and l_sel.effective_head_role == "CONCRETE_HEAD"
                    and r_idx == eff_idx - 1
                    and self._is_compound_modifier_token(norm_tokens[r_idx], r_sel)
                ):
                    # Penalize awkward grouping like [Park Çay] when Çay belongs to Bahçesi
                    sem_score -= 0.08

        # S3: Modifier–head compatibility inside subtrees containing the final head eff_idx
        if has_intact_tail_compound and span_len >= 2:
            if token_roles[eff_idx - 1] in {
                "COMPOUND_CONCEPT_MODIFIER",
                "GOVERNING_DOMAIN_MODIFIER",
            }:
                sem_score += 0.10
            elif token_roles[eff_idx - 1] == "SUPPRESSED_POSSESSOR_MODIFIER":
                sem_score -= 0.09

        # Penalize binding a cross-sector concrete head directly onto the compound head inside tree.right
        # (e.g. [Akköy [Park [Çay Bahçesi]]] where Park competes with Çay Bahçesi inside Tamlanan)
        if not right_node.is_leaf and right_node.left is not None:
            rl = right_node.left
            if rl.is_leaf and token_roles[rl.start_token] == "SUPPRESSED_POSSESSOR_MODIFIER":
                sem_score -= 0.09

        # S4: Transparent container head left-branching evaluation
        best_full_ctx_hits = 0
        best_mod_hyp_full: ScoredWordHypothesis | None = selected_per_token[eff_idx - 1]
        if head_role == "CONTAINER_HEAD" and right_node.is_leaf:
            if is_unified_full_compound and head_mod_hyp_list:
                scored_mods = []
                for mh in head_mod_hyp_list:
                    hits = self._context_keyword_hits(
                        mh,
                        c_start,
                        eff_idx + 1,
                        eff_idx - 1,
                        norm_tokens,
                        selected_per_token,
                    )
                    scored_mods.append((mh.combined_word_prob * (2.5 ** min(hits, 2)), hits, mh))
                scored_mods.sort(key=lambda it: -it[0])
                best_full_ctx_hits, best_mod_hyp_full = scored_mods[0][1], scored_mods[0][2]
                sem_score += 0.12 + 0.05 * best_full_ctx_hits
            else:
                sem_score -= 0.14
        elif (
            right_node.is_leaf
            and span_len >= 2
            and comp_sense is None
            and token_roles[eff_idx - 1]
            in {
                "PROPER_MODIFIER",
                "SUPPRESSED_POSSESSOR_MODIFIER",
                "LOCATION_QUALIFIER",
                "HONORIFIC_TITLE",
                "UNRESOLVED",
            }
        ):
            sem_score += 0.12

        # --- S5: Determine Stage-2 semantic readings & concept IDs for this tree ---
        branch_cids: list[str] = []
        branch_readings: list[str] = []
        mod_chosen_for_tail: ScoredWordHypothesis | None = selected_per_token[eff_idx - 1]
        target_cid: str | None = None
        target_lbl: str | None = None

        if is_unified_full_compound:
            if comp_sense is not None and comp_sense.concept_id is not None:
                target_cid = comp_sense.concept_id
                target_lbl = comp_sense.label
            elif best_mod_hyp_full is not None and best_mod_hyp_full.sense is not None:
                target_cid = best_mod_hyp_full.sense.concept_id
                target_lbl = best_mod_hyp_full.sense.label
            mod_chosen_for_tail = best_mod_hyp_full
            if target_cid is not None:
                branch_cids = [target_cid]
            if target_lbl:
                branch_readings = [f"{target_lbl}: '{normalize_label(tree.raw_text)}' (bütünleşik tamlama)"]
        elif has_intact_tail_compound and comp_sense is not None and comp_sense.concept_id is not None:
            target_cid = comp_sense.concept_id
            target_lbl = comp_sense.label
            mod_ch = (
                mod_chosen_for_tail.segmentation.format_chain()
                if mod_chosen_for_tail is not None
                else raw_tokens[eff_idx - 1]
            )
            branch_cids = [target_cid]
            branch_readings = [f"{target_lbl} ({mod_ch} + {head_chain})"]
        elif head_role == "CONTAINER_HEAD" and not right_node.is_leaf and head_mod_hyp_list:
            # Evaluate all distinct Layer-2 senses of the modifier inside right_node
            scored_2w = []
            for mh in head_mod_hyp_list:
                hits_2w = self._context_keyword_hits(
                    mh,
                    right_node.start_token,
                    eff_idx + 1,
                    eff_idx - 1,
                    norm_tokens,
                    selected_per_token,
                )
                scored_2w.append((mh.combined_word_prob * (2.5 ** min(hits_2w, 2)), mh))
            scored_2w.sort(key=lambda it: -it[0])
            mod_chosen_for_tail = scored_2w[0][1]
            target_cid = mod_chosen_for_tail.sense.concept_id if mod_chosen_for_tail.sense else None
            for _, mh in scored_2w:
                if mh.sense is None or mh.sense.concept_id is None:
                    continue
                if mh.sense.concept_id not in branch_cids:
                    branch_cids.append(mh.sense.concept_id)
                    branch_readings.append(
                        f"{mh.sense.label} ({mh.segmentation.format_chain()} + {head_chain})"
                    )
            other_labels = [
                mh.sense.label
                for _, mh in scored_2w
                if mh.sense is not None and mh.sense.concept_id != target_cid
            ]
            target_lbl = mod_chosen_for_tail.sense.label if mod_chosen_for_tail.sense else None
            if other_labels:
                target_lbl = f"{target_lbl} / {other_labels[0]}"
        elif (
            head_sel is not None
            and head_sel.sense is not None
            and head_sel.sense.concept_id is not None
            and not head_sel.sense.sense_id.startswith("PROPER")
        ):
            # Do not project a broken lexicon compound's sense onto a tree that tore it apart
            if comp_sense is not None and not has_intact_tail_compound:
                eff_sense = raw_head_standalone.sense if raw_head_standalone is not None else None
            else:
                eff_sense = head_sel.sense
            if eff_sense is not None and eff_sense.concept_id is not None:
                target_cid = eff_sense.concept_id
                target_lbl = eff_sense.label
                branch_cids = [target_cid]
                decomp_tail = " + ".join(
                    selected_per_token[idx].segmentation.format_chain()
                    if selected_per_token[idx] is not None
                    else raw_tokens[idx]
                    for idx in range(right_node.start_token, eff_idx + 1)
                )
                branch_readings = [f"{target_lbl} ({decomp_tail})"]

        # --- Materialize unshattered constituents & candidate patterns ---
        if is_unified_full_compound:
            decomp_all = []
            canon_all = []
            for idx in range(c_start, eff_idx + 1):
                h_u = (
                    mod_chosen_for_tail
                    if idx == eff_idx - 1 and mod_chosen_for_tail is not None
                    else selected_per_token[idx]
                )
                decomp_all.append(
                    h_u.segmentation.format_chain() if h_u is not None else raw_tokens[idx]
                )
                c_part, _ = canonical_token_surface(raw_tokens[idx], h_u)
                canon_all.append(c_part)
            full_pat = " ".join(canon_all)
            tail_pat = " ".join(canon_all[-2:])
            full_const = PhraseConstituent(
                start_token_index=c_start,
                end_token_index=eff_idx + 1,
                raw_text=tree.raw_text,
                decomposition=" + ".join(decomp_all),
                constituent_role="COMPOUND_CONCEPT_HEAD",
                role_weight_multiplier=1.0,
                explanation=(
                    f"Bütünleşik zincirleme tamlama ({brackets}): sol niteleyiciler "
                    f"'{raw_tokens[eff_idx]}' başıyla tek kavram oluşturur"
                ),
            )
            assembled = _assemble([full_const])
            return PhraseParseBranch(
                branch_id=f"c{c_start}:full_compound_{branch_index}",
                branch_kind="full_compound",
                structural_label=f"{rule_label} (Bütünleşik Tamlama)",
                bracketed_formula=self._format_branch_formula(assembled),
                constituents=assembled,
                candidate_patterns=(full_pat, tail_pat),
                primary_pattern=full_pat,
                target_concept_id=target_cid,
                target_sense_label=target_lbl,
                structural_prior=round(tree.structural_prior, 3),
                contextual_score=round(max(0.35, min(0.96, sem_score)), 3),
                explanation=(
                    f"Sözdizim ağacı {brackets}: '{tamlayan_text}' tamlayanı ile "
                    f"'{tamlanan_text}' taşıyıcı başı tek bileşik kavram oluşturur. "
                    f"Aday örüntüler: '{full_pat}', '{tail_pat}'."
                ),
                candidate_concept_ids=tuple(branch_cids),
                semantic_readings=tuple(branch_readings),
                tamlayan_text=tamlayan_text,
                tamlanan_text=tamlanan_text,
                tree_brackets=brackets,
                grammar_rule=rule_label,
            )

        # Build ONE cohesive Tamlayan constituent for left_node (never shattering [Akköy Park]!)
        exact_left_primary = next(
            (
                c
                for c in primary_constituents
                if c.start_token_index == left_node.start_token
                and c.end_token_index == left_node.end_token
                and c.constituent_role
                in {
                    "TITLED_PERSON",
                    "PROPER_ACRONYM",
                    "LOCATION_QUALIFIER",
                    "SUPPRESSED_POSSESSOR_MODIFIER",
                }
            ),
            None,
        )
        if exact_left_primary is not None:
            left_const = exact_left_primary
        else:
            all_left_toponyms = all(
                _is_toponym_token(norm_tokens[idx], selected_per_token[idx])
                for idx in range(left_node.start_token, left_node.end_token)
            )
            left_role: ConstituentRole = (
                "LOCATION_QUALIFIER" if all_left_toponyms else "PROPER_ENTITY"
            )
            left_decomp = (
                " + ".join(
                    selected_per_token[idx].segmentation.format_chain()
                    if selected_per_token[idx] is not None
                    else raw_tokens[idx]
                    for idx in range(left_node.start_token, left_node.end_token)
                )
                if left_node.category == "NP_POSS"
                else tamlayan_text
            )
            left_const = PhraseConstituent(
                start_token_index=left_node.start_token,
                end_token_index=left_node.end_token,
                raw_text=tamlayan_text,
                decomposition=left_decomp,
                constituent_role=left_role,
                role_weight_multiplier=0.95,
                explanation=f"Tamlayan öbeği: {left_node.format_brackets()}",
            )

        # Build ONE cohesive Tamlanan constituent for right_node
        if right_node.token_length >= 2:
            r_canon_parts: list[str] = []
            r_decomp_parts: list[str] = []
            for idx in range(right_node.start_token, eff_idx + 1):
                h_u = (
                    mod_chosen_for_tail
                    if idx == eff_idx - 1 and mod_chosen_for_tail is not None
                    else selected_per_token[idx]
                )
                c_part, _ = canonical_token_surface(raw_tokens[idx], h_u)
                r_canon_parts.append(c_part)
                r_decomp_parts.append(
                    h_u.segmentation.format_chain() if h_u is not None else raw_tokens[idx]
                )
            right_pat = " ".join(r_canon_parts)
            cand_pats: list[str] = [right_pat]
            # If right_node contains an intact nested 2-word NP_POSS head (e.g. [Park [Çay Bahçesi]]),
            # also emit the inner core compound pattern ("çay bahçesi").
            if (
                right_node.token_length >= 3
                and right_node.right is not None
                and right_node.right.category == "NP_POSS"
                and right_node.right.token_length == 2
            ):
                inner_pat = " ".join(r_canon_parts[-2:])
                if inner_pat not in cand_pats:
                    cand_pats.append(inner_pat)

            mod_lemmas_r = tuple(
                _token_lemma_or_norm(
                    norm_tokens[idx],
                    mod_chosen_for_tail if idx == eff_idx - 1 else selected_per_token[idx],
                )
                for idx in range(right_node.start_token, eff_idx)
            )
            right_const = PhraseConstituent(
                start_token_index=right_node.start_token,
                end_token_index=eff_idx + 1,
                raw_text=tamlanan_text,
                decomposition=" + ".join(r_decomp_parts),
                constituent_role="COMPOUND_CONCEPT_HEAD",
                role_weight_multiplier=1.0,
                explanation=describe_compositional_semantics(
                    mod_lemmas_r,
                    head_lemma,
                    has_possessive_3sg=bool(head_sel and head_sel.has_possessive_3sg),
                ),
            )
            b_kind: BranchKind = "entity_plus_compound"
            b_id = (
                f"c{c_start}:entity_plus_compound_{branch_index}"
                if right_node.token_length == 2
                else f"c{c_start}:chained_{branch_index}"
            )
        else:
            right_pat = head_canon
            cand_pats = [head_canon]
            right_const = PhraseConstituent(
                start_token_index=eff_idx,
                end_token_index=eff_idx + 1,
                raw_text=tamlanan_text,
                decomposition=head_chain,
                constituent_role=(
                    "TRANSPARENT_CONTAINER_HEAD"
                    if head_role == "CONTAINER_HEAD"
                    else (
                        "ADDRESS_HEAD" if head_role == "ADDRESS_HEAD" else "CONCEPT_HEAD"
                    )
                ),
                role_weight_multiplier=round(
                    1.04 if (head_sel is not None and head_sel.has_possessive_3sg) else 1.0,
                    3,
                ),
                explanation=(
                    f"Tamlanan baş '{tamlanan_text}'"
                    + (f" ({target_lbl})" if target_lbl else "")
                ),
            )
            b_kind = "single_head"
            b_id = f"c{c_start}:single_head_{branch_index}"

        assembled_bin = _assemble([left_const, right_const])
        stage2_note = (
            f" Sonraki aşamada {len(branch_readings)} olası anlam adayı değerlendirilir."
            if len(branch_readings) > 1
            else ""
        )
        return PhraseParseBranch(
            branch_id=b_id,
            branch_kind=b_kind,
            structural_label=rule_label,
            bracketed_formula=self._format_branch_formula(assembled_bin),
            constituents=assembled_bin,
            candidate_patterns=tuple(cand_pats),
            primary_pattern=right_pat,
            target_concept_id=target_cid,
            target_sense_label=target_lbl,
            structural_prior=round(tree.structural_prior, 3),
            contextual_score=round(max(0.35, min(0.96, sem_score)), 3),
            explanation=(
                f"Sözdizim ağacı {brackets}: '{tamlayan_text}' tamlayan, "
                f"'{tamlanan_text}' tamlanan olarak öbeklenir.{stage2_note} "
                f"Çıkarılan örüntü: '{right_pat}'."
            ),
            candidate_concept_ids=tuple(branch_cids),
            semantic_readings=tuple(branch_readings),
            tamlayan_text=tamlayan_text,
            tamlanan_text=tamlanan_text,
            tree_brackets=brackets,
            grammar_rule=rule_label,
        )

    def _generate_parse_branches(
        self,
        *,
        raw_text: str,
        raw_tokens: Sequence[str],
        norm_tokens: Sequence[str],
        raw_hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]],
        hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]],
        selected_per_token: Sequence[ScoredWordHypothesis | None],
        token_roles: Sequence[PhraseRole],
        title_indices: set[int],
        titled_person_indices: set[int],
        clause_head_records: Sequence[tuple[int, int, int]],
        primary_constituents: Sequence[PhraseConstituent],
    ) -> tuple[PhraseParseBranch, ...]:
        """Stage-1 CYK Turkish NP Parse Forest -> Stage-2 Semantic Tree Scoring."""

        if not clause_head_records:
            return ()

        # Focus bracketing variants on the primary/final headed clause while preserving outer qualifiers.
        c_start, eff_idx, _c_end = clause_head_records[-1]
        for cs, ei, ce in reversed(clause_head_records):
            if ei >= cs and selected_per_token[ei] is not None:
                c_start, eff_idx, _c_end = cs, ei, ce
                break

        if eff_idx < c_start:
            return ()

        outer_prefix = [
            c for c in primary_constituents if c.end_token_index <= c_start
        ]
        trailing_after_head = [
            c for c in primary_constituents if c.start_token_index > eff_idx
        ]

        # Stage 1: Pure formal Turkish NP CFG / CYK chart parse (sense- & ontology-agnostic)
        units = _NP_CHART_PARSER.build_atomic_units(
            raw_text=raw_text,
            raw_tokens=raw_tokens,
            raw_hyps_per_token=raw_hyps_per_token,
            hyps_per_token=hyps_per_token,
            primary_constituents=primary_constituents,
            c_start=c_start,
            eff_idx=eff_idx,
        )
        syntax_trees = _NP_CHART_PARSER.parse(units, max_trees_per_cell=20, max_total_trees=12)
        if not syntax_trees:
            return ()

        # Precompute adjacent 2-token lexicon compound spans inside [c_start..eff_idx] for Stage-2 scoring
        lexicon_compound_spans: set[tuple[int, int]] = set()
        for k in range(c_start, eff_idx):
            l_lem = _token_lemma_or_norm(norm_tokens[k], selected_per_token[k])
            r_lem = _token_lemma_or_norm(norm_tokens[k + 1], selected_per_token[k + 1])
            if self.lexicon.get_compound_sense(l_lem, r_lem) is not None:
                lexicon_compound_spans.add((k, k + 2))

        branches: list[PhraseParseBranch] = []
        seen_brackets: set[str] = set()
        for b_idx, tree in enumerate(syntax_trees):
            br = tree.format_brackets()
            if br in seen_brackets:
                continue
            seen_brackets.add(br)
            branches.append(
                self._score_and_materialize_syntax_tree(
                    tree,
                    branch_index=b_idx,
                    c_start=c_start,
                    eff_idx=eff_idx,
                    raw_tokens=raw_tokens,
                    norm_tokens=norm_tokens,
                    raw_hyps_per_token=raw_hyps_per_token,
                    hyps_per_token=hyps_per_token,
                    selected_per_token=selected_per_token,
                    token_roles=token_roles,
                    title_indices=title_indices,
                    titled_person_indices=titled_person_indices,
                    primary_constituents=primary_constituents,
                    outer_prefix=outer_prefix,
                    trailing_after_head=trailing_after_head,
                    lexicon_compound_spans=lexicon_compound_spans,
                )
            )

        branches.sort(
            key=lambda b: (-b.contextual_score, -b.structural_prior, b.tree_brackets)
        )
        return tuple(
            replace(b, is_primary_branch=(idx == 0))
            for idx, b in enumerate(branches)
        )

    def analyze_phrase(self, text: str) -> PhraseAnalysisResult:
        """Analyze a full POI name or short phrase across Layers 1 -> 4 -> 3."""

        cached = self._phrase_cache.get(text)
        if cached is not None:
            return cached

        raw_tokens = TOKEN_PATTERN.findall(text)
        if not raw_tokens:
            return PhraseAnalysisResult(raw_text=text, tokens=(), effective_head_index=None)

        norm_tokens = [normalize_label(t) for t in raw_tokens]
        clause_spans = self._detect_clause_spans(text, raw_tokens)

        # Run Layer 1 -> 2 (-> 4 if needed) per token
        hyps_per_token: list[list[ScoredWordHypothesis]] = [
            self.wrapper.process_word_with_fallback(tok) for tok in raw_tokens
        ]
        raw_hyps_per_token: list[tuple[ScoredWordHypothesis, ...]] = [
            tuple(hyps) for hyps in hyps_per_token
        ]

        # Prepare mutable analysis slots
        token_roles: list[PhraseRole] = ["UNRESOLVED"] * len(raw_tokens)
        token_mults: list[float] = [1.0] * len(raw_tokens)
        token_reasons: list[str] = [""] * len(raw_tokens)
        selected_per_token: list[ScoredWordHypothesis | None] = [
            hyps[0] if hyps else None for hyps in hyps_per_token
        ]

        global_effective_head: int | None = None
        all_title_indices: set[int] = set()
        all_titled_person_indices: set[int] = set()
        clause_concept_head_indices: set[int] = set()
        clause_head_records: list[tuple[int, int, int]] = []

        for c_start, c_end in clause_spans:
            # --- Step 1A: Peel trailing legal shells, numeric markers & A.Ş./T.A.Ş. ---
            eff_idx = c_end - 1
            while eff_idx >= c_start:
                tok_norm = norm_tokens[eff_idx]
                sel = selected_per_token[eff_idx]
                is_legal = (
                    sel is not None
                    and sel.effective_head_role == "LEGAL_SHELL"
                )
                is_num_marker = tok_norm.isdigit() or tok_norm in _TRAILING_ADDR_MARKERS
                if is_legal or is_num_marker:
                    token_roles[eff_idx] = "PEELED_LEGAL_SHELL"
                    token_mults[eff_idx] = 0.0
                    token_reasons[eff_idx] = (
                        f"Sağ uçtaki hukuki/numaralı kabuk '{raw_tokens[eff_idx]}' soyuldu"
                    )
                    eff_idx -= 1
                    continue
                folded_tail3 = (
                    tuple(_ascii_fold(norm_tokens[k]) for k in range(eff_idx - 2, eff_idx + 1))
                    if eff_idx - 2 >= c_start
                    else ()
                )
                folded_tail2 = (
                    tuple(_ascii_fold(norm_tokens[k]) for k in range(eff_idx - 1, eff_idx + 1))
                    if eff_idx - 1 >= c_start
                    else ()
                )
                if folded_tail3 == ("t", "a", "s") and all(
                    len(norm_tokens[k]) == 1 for k in range(eff_idx - 2, eff_idx + 1)
                ):
                    for k in range(eff_idx - 2, eff_idx + 1):
                        token_roles[k] = "PEELED_LEGAL_SHELL"
                        token_mults[k] = 0.0
                        token_reasons[k] = "Sağ uçtaki 'T.A.Ş.' hukuki kabuğu soyuldu"
                    eff_idx -= 3
                    continue
                if folded_tail2 == ("a", "s") and all(
                    len(norm_tokens[k]) == 1 for k in range(eff_idx - 1, eff_idx + 1)
                ):
                    for k in range(eff_idx - 1, eff_idx + 1):
                        token_roles[k] = "PEELED_LEGAL_SHELL"
                        token_mults[k] = 0.0
                        token_reasons[k] = "Sağ uçtaki 'A.Ş.' hukuki kabuğu soyuldu"
                    eff_idx -= 2
                    continue
                break

            if eff_idx < c_start:
                continue

            # --- Step 0: Compositional 2-word compound template binding ---
            for k in range(c_start + 1, eff_idx + 1):
                sel_mod = selected_per_token[k - 1]
                sel_head = selected_per_token[k]
                mod_lemma = _token_lemma_or_norm(norm_tokens[k - 1], sel_mod)
                head_lemma = _token_lemma_or_norm(norm_tokens[k], sel_head)
                comp_sense = self.lexicon.get_compound_sense(mod_lemma, head_lemma)
                if (
                    comp_sense is not None
                    and sel_head is not None
                    and sel_head.effective_head_role not in {"ADDRESS_HEAD", "LEGAL_SHELL"}
                ):
                    new_role: HeadRole = sel_head.effective_head_role
                    if new_role != "CONTAINER_HEAD" and (
                        head_lemma in _EXPLICIT_CONCRETE_HEAD_LEMMAS or k == eff_idx
                    ):
                        new_role = "CONCRETE_HEAD"
                    updated_sel = replace(
                        sel_head,
                        sense=comp_sense,
                        effective_head_role=new_role,
                    )
                    selected_per_token[k] = updated_sel
                    if hyps_per_token[k]:
                        hyps_per_token[k] = [updated_sel, *hyps_per_token[k][1:]]
                    else:
                        hyps_per_token[k] = [updated_sel]

            # --- Step 1B: Resolve effective head past trailing location / branch qualifiers ---
            if (
                not _is_venue_or_concept_head(
                    norm_tokens[eff_idx], selected_per_token[eff_idx]
                )
                and not _has_possessive_common_noun(
                    norm_tokens[eff_idx], selected_per_token[eff_idx]
                )
                and not is_spatial_relator_token(
                    raw_tokens[eff_idx], hyps_per_token[eff_idx]
                )
            ):
                candidate_head_idx = next(
                    (
                        idx
                        for idx in range(eff_idx - 1, c_start - 1, -1)
                        if _is_structural_head_token(
                            norm_tokens[idx], selected_per_token[idx]
                        )
                    ),
                    None,
                )
                if candidate_head_idx is None:
                    candidate_head_idx = next(
                        (
                            idx
                            for idx in range(eff_idx - 1, c_start - 1, -1)
                            if _is_venue_or_concept_head(
                                norm_tokens[idx], selected_per_token[idx]
                            )
                        ),
                        None,
                    )
                if candidate_head_idx is not None and not any(
                    _has_possessive_common_noun(norm_tokens[j], selected_per_token[j])
                    or is_spatial_relator_token(raw_tokens[j], hyps_per_token[j])
                    for j in range(candidate_head_idx + 1, eff_idx + 1)
                ):
                    for j in range(candidate_head_idx + 1, eff_idx + 1):
                        if _is_toponym_token(norm_tokens[j], selected_per_token[j]):
                            token_roles[j] = "LOCATION_QUALIFIER"
                            token_mults[j] = 0.25
                            token_reasons[j] = (
                                f"Sağ uçtaki coğrafi yer/konum belirteci '{raw_tokens[j]}'"
                            )
                        else:
                            token_roles[j] = "PROPER_MODIFIER"
                            token_mults[j] = 0.25
                            token_reasons[j] = (
                                f"Baş sonrası özel ad / şube belirteci '{raw_tokens[j]}'"
                            )
                    eff_idx = candidate_head_idx

            global_effective_head = eff_idx
            clause_head_records.append((c_start, eff_idx, c_end))

            # Run Step 4 contextual sense conditioning inside this clause
            head_sel_pre = selected_per_token[eff_idx]
            head_is_concrete = (
                head_sel_pre is not None
                and head_sel_pre.effective_head_role
                in {"CONCRETE_HEAD", "POLYMORPHIC_COMMERCIAL"}
            )
            sub_hyps = self._apply_context_conditioning(
                hyps_per_token[c_start:c_end],
                norm_tokens[c_start:c_end],
                eff_idx - c_start,
                head_is_concrete,
            )
            for offset, updated_hyps in enumerate(sub_hyps):
                hyps_per_token[c_start + offset] = updated_hyps
                selected_per_token[c_start + offset] = (
                    updated_hyps[0] if updated_hyps else None
                )

            head_sel = selected_per_token[eff_idx]
            head_role: HeadRole | None = (
                head_sel.effective_head_role if head_sel is not None else None
            )
            head_cid: str | None = (
                head_sel.sense.concept_id
                if head_sel is not None and head_sel.sense is not None
                else None
            )
            head_root_id = (
                self.ontology_root_by_id.get(head_cid) if head_cid is not None else None
            )

            # --- Step 2: Right-headed Address Guard ---
            if head_role == "ADDRESS_HEAD" and eff_idx > c_start:
                token_roles[eff_idx] = "ADDRESS_HEAD"
                token_mults[eff_idx] = 1.0
                token_reasons[eff_idx] = (
                    f"Sağ-baş adres/konum türü '{raw_tokens[eff_idx]}'"
                )
                for i in range(c_start, eff_idx):
                    token_roles[i] = "SUPPRESSED_POSSESSOR_MODIFIER"
                    token_mults[i] = 0.0
                    token_reasons[i] = (
                        f"Adres başı '{raw_tokens[eff_idx]}' solundaki niteleyici bastırıldı"
                    )
                continue

            has_clause_concept_head = _is_venue_or_concept_head(
                norm_tokens[eff_idx], head_sel
            )
            title_indices, person_indices = self._identify_honorific_and_person_indices(
                c_start,
                eff_idx,
                eff_idx + 1,
                norm_tokens,
                selected_per_token,
                include_head_as_person=not has_clause_concept_head,
                raw_text=text,
                raw_tokens=raw_tokens,
            )
            all_title_indices.update(title_indices)
            all_titled_person_indices.update(person_indices)
            compound_indices = (
                self._identify_compound_concept_indices(
                    c_start,
                    eff_idx,
                    norm_tokens,
                    selected_per_token,
                    title_indices | person_indices,
                )
                if has_clause_concept_head
                else set()
            )

            # --- Step 3A: Concrete Venue Head ---
            if head_role in {"CONCRETE_HEAD", "POLYMORPHIC_COMMERCIAL"}:
                clause_concept_head_indices.add(eff_idx)
                token_roles[eff_idx] = (
                    "POLYMORPHIC_COMMERCIAL_HEAD"
                    if head_role == "POLYMORPHIC_COMMERCIAL"
                    else "PRIMARY_CONCRETE_HEAD"
                )
                token_mults[eff_idx] = 1.04 if (head_sel and head_sel.has_possessive_3sg) else 1.0
                poss_note = " (iyelik/tamlanan eki teyitli)" if (head_sel and head_sel.has_possessive_3sg) else ""
                token_reasons[eff_idx] = (
                    f"Baskın somut mekân başı '{raw_tokens[eff_idx]}'{poss_note}"
                )
                for i in range(c_start, eff_idx):
                    if (
                        i in title_indices
                        or i in person_indices
                        or _is_toponym_token(norm_tokens[i], selected_per_token[i])
                    ):
                        self._assign_generic_pre_head_role(
                            i,
                            raw_tokens=raw_tokens,
                            norm_tokens=norm_tokens,
                            selected_per_token=selected_per_token,
                            title_indices=title_indices,
                            person_indices=person_indices,
                            compound_indices=compound_indices,
                            eff_idx=eff_idx,
                            token_roles=token_roles,
                            token_mults=token_mults,
                            token_reasons=token_reasons,
                        )
                        continue

                    sel_i = selected_per_token[i]
                    if i == eff_idx - 1 and self.lexicon.get_compound_sense(
                        _token_lemma_or_norm(norm_tokens[i], sel_i),
                        _token_lemma_or_norm(norm_tokens[eff_idx], head_sel),
                    ) is not None:
                        token_roles[i] = "COMPOUND_CONCEPT_MODIFIER"
                        token_mults[i] = 1.0
                        token_reasons[i] = (
                            f"Bileşik kavram başı ('{raw_tokens[eff_idx]}') tür tamlayanı"
                        )
                        continue

                    left_cid = sel_i.sense.concept_id if (sel_i and sel_i.sense) else None
                    if (
                        sel_i is not None
                        and sel_i.sense is not None
                        and sel_i.sense.sense_id.startswith("PROPER")
                    ) or left_cid is None:
                        self._assign_generic_pre_head_role(
                            i,
                            raw_tokens=raw_tokens,
                            norm_tokens=norm_tokens,
                            selected_per_token=selected_per_token,
                            title_indices=title_indices,
                            person_indices=person_indices,
                            compound_indices=compound_indices,
                            eff_idx=eff_idx,
                            token_roles=token_roles,
                            token_mults=token_mults,
                            token_reasons=token_reasons,
                        )
                        continue

                    if self._is_compatible_same_branch_modifier(
                        left_cid, head_cid, sel_i.effective_head_role  # type: ignore[union-attr]
                    ):
                        token_roles[i] = "GOVERNING_DOMAIN_MODIFIER"
                        token_mults[i] = 1.0
                        token_reasons[i] = (
                            f"Aynı daldaki uzmanlaştırıcı alt-tür tamlayanı ('{raw_tokens[eff_idx]}' başını özelleştirir)"
                        )
                    else:
                        token_roles[i] = "SUPPRESSED_POSSESSOR_MODIFIER"
                        token_mults[i] = 0.30
                        token_reasons[i] = (
                            f"Farklı kökteki tamlayan; somut baş '{raw_tokens[eff_idx]}' önünde baskılandı (×0.30)"
                        )
                # Bind immediate non-proper modifier onto a possessive suppressed possessor (e.g. "İş Bankası")
                for i in range(c_start + 1, eff_idx):
                    if (
                        token_roles[i] == "SUPPRESSED_POSSESSOR_MODIFIER"
                        and selected_per_token[i] is not None
                        and selected_per_token[i].has_possessive_3sg  # type: ignore[union-attr]
                        and token_roles[i - 1] == "PROPER_MODIFIER"
                        and (i - 1) not in title_indices
                        and (i - 1) not in person_indices
                        and not (
                            len(raw_tokens[i - 1]) == 1 and raw_tokens[i - 1].isalpha()
                        )
                    ):
                        token_roles[i - 1] = "SUPPRESSED_POSSESSOR_MODIFIER"
                        token_mults[i - 1] = 0.30
                        token_reasons[i - 1] = token_reasons[i]
                continue

            # --- Step 3B: Transparent Container Head ---
            if head_role == "CONTAINER_HEAD":
                clause_concept_head_indices.add(eff_idx)
                left_domain_indices = [
                    i
                    for i in range(c_start, eff_idx)
                    if i not in title_indices
                    and i not in person_indices
                    and not _is_toponym_token(norm_tokens[i], selected_per_token[i])
                    and selected_per_token[i] is not None
                    and selected_per_token[i].sense is not None  # type: ignore[union-attr]
                    and selected_per_token[i].sense.concept_id is not None  # type: ignore[union-attr]
                    and not selected_per_token[i].sense.sense_id.startswith("PROPER")  # type: ignore[union-attr]
                    and selected_per_token[i].effective_head_role  # type: ignore[union-attr]
                    in {"DOMAIN_MODIFIER", "CONCRETE_HEAD"}
                ]
                token_roles[eff_idx] = "TRANSPARENT_CONTAINER_HEAD"
                if left_domain_indices:
                    dom_roots = {
                        self.ontology_root_by_id.get(
                            selected_per_token[i].sense.concept_id  # type: ignore[union-attr,arg-type]
                        )
                        for i in left_domain_indices
                    }
                    token_mults[eff_idx] = (
                        1.0
                        if (head_root_id is not None and head_root_id in dom_roots)
                        else 0.40
                    )
                    token_reasons[eff_idx] = (
                        f"Saydam/taşıyıcı baş '{raw_tokens[eff_idx]}'; tür yetkisini sol alan tamlayanına devretti"
                    )
                else:
                    token_mults[eff_idx] = 1.0
                    token_reasons[eff_idx] = (
                        f"Saydam baş '{raw_tokens[eff_idx]}' (solunda alan tamlayanı yok; deyim/öncül geçerli)"
                    )

                for i in range(c_start, eff_idx):
                    if i in left_domain_indices:
                        token_roles[i] = "GOVERNING_DOMAIN_MODIFIER"
                        token_mults[i] = 1.05
                        token_reasons[i] = (
                            f"Saydam baş '{raw_tokens[eff_idx]}' önündeki belirleyici alan tamlayanı (×1.05)"
                        )
                    else:
                        self._assign_generic_pre_head_role(
                            i,
                            raw_tokens=raw_tokens,
                            norm_tokens=norm_tokens,
                            selected_per_token=selected_per_token,
                            title_indices=title_indices,
                            person_indices=person_indices,
                            compound_indices=compound_indices,
                            eff_idx=eff_idx,
                            token_roles=token_roles,
                            token_mults=token_mults,
                            token_reasons=token_reasons,
                        )
                continue

            # --- Step 3C: Fallback when head is DOMAIN_MODIFIER with concept_id vs UNKNOWN ---
            if has_clause_concept_head:
                clause_concept_head_indices.add(eff_idx)
                token_roles[eff_idx] = "GOVERNING_DOMAIN_MODIFIER"
                token_mults[eff_idx] = 1.0
                token_reasons[eff_idx] = (
                    f"Kök '{head_sel.root_entry.lemma}' kavram başı"  # type: ignore[union-attr]
                )
                for i in range(c_start, eff_idx):
                    if (
                        i in title_indices
                        or i in person_indices
                        or _is_toponym_token(norm_tokens[i], selected_per_token[i])
                    ):
                        self._assign_generic_pre_head_role(
                            i,
                            raw_tokens=raw_tokens,
                            norm_tokens=norm_tokens,
                            selected_per_token=selected_per_token,
                            title_indices=title_indices,
                            person_indices=person_indices,
                            compound_indices=compound_indices,
                            eff_idx=eff_idx,
                            token_roles=token_roles,
                            token_mults=token_mults,
                            token_reasons=token_reasons,
                        )
                        continue
                    sel_i = selected_per_token[i]
                    if (
                        sel_i is not None
                        and sel_i.sense is not None
                        and sel_i.sense.concept_id is not None
                        and not sel_i.sense.sense_id.startswith("PROPER")
                    ):
                        token_roles[i] = "GOVERNING_DOMAIN_MODIFIER"
                        token_mults[i] = 1.0
                        token_reasons[i] = (
                            f"Kök '{sel_i.root_entry.lemma}' kavram adayı"
                        )
                    else:
                        self._assign_generic_pre_head_role(
                            i,
                            raw_tokens=raw_tokens,
                            norm_tokens=norm_tokens,
                            selected_per_token=selected_per_token,
                            title_indices=title_indices,
                            person_indices=person_indices,
                            compound_indices=compound_indices,
                            eff_idx=eff_idx,
                            token_roles=token_roles,
                            token_mults=token_mults,
                            token_reasons=token_reasons,
                        )
            else:
                for i in range(c_start, eff_idx + 1):
                    if i in title_indices:
                        token_roles[i] = "HONORIFIC_TITLE"
                        token_mults[i] = 0.0
                        token_reasons[i] = (
                            f"Kişi özel adı önündeki ünvan '{raw_tokens[i]}'"
                        )
                    elif i in person_indices:
                        token_roles[i] = "PROPER_MODIFIER"
                        token_mults[i] = 0.25
                        token_reasons[i] = (
                            f"Ünvanlı kişi/özel ad bileşeni '{raw_tokens[i]}'"
                        )
                    elif _is_toponym_token(norm_tokens[i], selected_per_token[i]):
                        token_roles[i] = "LOCATION_QUALIFIER"
                        token_mults[i] = 0.25
                        token_reasons[i] = (
                            f"Coğrafi yer/konum belirteci '{raw_tokens[i]}'"
                        )
                    else:
                        sel_i = selected_per_token[i]
                        if sel_i is not None and sel_i.sense and sel_i.sense.concept_id:
                            token_roles[i] = "GOVERNING_DOMAIN_MODIFIER"
                            token_mults[i] = 1.0
                            token_reasons[i] = (
                                f"Kök '{sel_i.root_entry.lemma}' kavram adayı"
                            )
                        else:
                            token_roles[i] = "UNRESOLVED"
                            token_mults[i] = 1.0
                            token_reasons[i] = "Sözlük dışı / özel ad"

        # --- Step 5: Syntax-Directed Bottom-Up Compositional Semantics (Layer 3A CYK -> Layer 3B) ---
        # Run the extended Turkish CFG + bottom-up semantic composer over every clause so that
        # spatial adjuncts (PP_SPATIAL), polymorphic commercial specialization (Medikal Market),
        # shared-head vs multi-venue coordination (ve/ile), and instrumental adjuncts (ile/-(y)lA)
        # govern token roles, multipliers, constituents, and downstream classification uniformly!
        prelim_constituents = self._build_constituents(
            raw_tokens=raw_tokens,
            norm_tokens=norm_tokens,
            selected_per_token=selected_per_token,
            token_roles=token_roles,
            token_mults=token_mults,
            token_reasons=token_reasons,
            clause_spans=clause_spans,
            titled_person_indices=all_titled_person_indices,
            clause_concept_head_indices=clause_concept_head_indices,
        )
        toponym_indices = {
            idx
            for idx in range(len(raw_tokens))
            if _is_toponym_token(norm_tokens[idx], selected_per_token[idx])
        }
        semantic_interps: list[StructuredSemanticInterpretation] = []
        for c_start, eff_idx, c_end in clause_head_records:
            if eff_idx < c_start:
                continue
            units = _NP_CHART_PARSER.build_atomic_units(
                raw_text=text,
                raw_tokens=raw_tokens,
                raw_hyps_per_token=raw_hyps_per_token,
                hyps_per_token=hyps_per_token,
                primary_constituents=prelim_constituents,
                c_start=c_start,
                eff_idx=eff_idx,
            )
            unconditional_titles = {
                idx
                for idx in all_title_indices
                if is_unconditional_honorific_title(norm_tokens[idx])
            }
            cyk_trees = _NP_CHART_PARSER.parse(units, max_trees_per_cell=16, max_total_trees=12)
            interp = self.semantics_engine.evaluate_trees(
                cyk_trees,
                clause_start=c_start,
                clause_end=c_end,
                raw_tokens=raw_tokens,
                norm_tokens=norm_tokens,
                selected_per_token=selected_per_token,
                title_indices=all_title_indices,
                titled_person_indices=all_titled_person_indices,
                toponym_indices=toponym_indices,
                hyps_per_token=hyps_per_token,
                unconditional_title_indices=unconditional_titles,
            )
            if interp is None:
                continue
            semantic_interps.append(interp)

            # Apply tree-derived semantic role overrides directly onto token_roles & multipliers
            for ov in interp.token_role_overrides:
                if c_start <= ov.token_index <= eff_idx:
                    token_roles[ov.token_index] = ov.phrase_role
                    token_mults[ov.token_index] = ov.role_weight_multiplier
                    token_reasons[ov.token_index] = ov.role_explanation

            # For multi-venue coordination ("Kafe ve Oyun Salonu", "Kuaför ve Güzellik Salonu"),
            # restore non-final subject heads that the initial single-head pass discounted!
            if len(interp.subject_entities) >= 2:
                for subj in interp.subject_entities:
                    h_i = subj.head_token_index
                    if h_i is not None and c_start <= h_i <= eff_idx:
                        if token_roles[h_i] in {"SUPPRESSED_POSSESSOR_MODIFIER", "PROPER_MODIFIER", "UNRESOLVED"}:
                            if subj.head_behavior == "CONCRETE_HEAD":
                                token_roles[h_i] = "PRIMARY_CONCRETE_HEAD"
                                token_mults[h_i] = 1.0
                                token_reasons[h_i] = f"Çoklu mekân eşgüdümü başı '{raw_tokens[h_i]}'"
                                clause_concept_head_indices.add(h_i)
                            elif subj.head_behavior == "POLYMORPHIC_COMMERCIAL":
                                token_roles[h_i] = "POLYMORPHIC_COMMERCIAL_HEAD"
                                token_mults[h_i] = 1.0 if subj.specializing_modifier_index is None else 0.35
                                token_reasons[h_i] = f"Çoklu mekân ticari başı '{raw_tokens[h_i]}'"
                                clause_concept_head_indices.add(h_i)
                            elif subj.head_behavior == "CONTAINER_HEAD":
                                token_roles[h_i] = "TRANSPARENT_CONTAINER_HEAD"
                                token_mults[h_i] = 0.40
                                clause_concept_head_indices.add(h_i)
                    if subj.specializing_modifier_index is not None:
                        m_i = subj.specializing_modifier_index
                        if c_start <= m_i <= eff_idx:
                            token_roles[m_i] = "GOVERNING_DOMAIN_MODIFIER"
                            token_mults[m_i] = 1.08
                    # Also un-suppress local domain modifiers inside an earlier coordinated subject
                    for k in range(subj.start_token, subj.end_token):
                        if (
                            k != h_i
                            and token_roles[k] == "SUPPRESSED_POSSESSOR_MODIFIER"
                            and selected_per_token[k] is not None
                            and selected_per_token[k].sense is not None  # type: ignore[union-attr]
                            and selected_per_token[k].sense.concept_id is not None  # type: ignore[union-attr]
                            and subj.head_behavior in {"CONTAINER_HEAD", "POLYMORPHIC_COMMERCIAL"}
                        ):
                            token_roles[k] = "GOVERNING_DOMAIN_MODIFIER"
                            token_mults[k] = 1.05
                            token_reasons[k] = f"Çoklu mekân dalı ('{subj.raw_text}') alan tamlayanı"

            # When a single-subject polymorphic head was NOT specialized ("Yıldız Market", "Şok Market"),
            # keep standard concrete head behavior so default "Süpermarketler" stays intact!
            if (
                not interp.is_location_only_reference
                and len(interp.subject_entities) == 1
                and interp.subject_entities[0].head_behavior == "POLYMORPHIC_COMMERCIAL"
                and interp.subject_entities[0].specializing_modifier_index is None
                and interp.subject_entities[0].head_token_index is not None
            ):
                ph_i = interp.subject_entities[0].head_token_index
                if token_roles[ph_i] == "POLYMORPHIC_COMMERCIAL_HEAD":
                    token_roles[ph_i] = "PRIMARY_CONCRETE_HEAD"
                    token_mults[ph_i] = 1.0

        # Assemble immutable PhraseTokenAnalysis, TokenSignalAdjustment & PhraseConstituent lists
        analyses: list[PhraseTokenAnalysis] = []
        adjustments: list[TokenSignalAdjustment] = []

        for idx, raw_tok in enumerate(raw_tokens):
            sel = selected_per_token[idx]
            analyses.append(
                PhraseTokenAnalysis(
                    token_index=idx,
                    raw_token=raw_tok,
                    normalized_token=norm_tokens[idx],
                    hypotheses=tuple(hyps_per_token[idx]),
                    selected_hypothesis=sel,
                    phrase_role=token_roles[idx],
                    role_weight_multiplier=round(token_mults[idx], 3),
                    role_explanation=token_reasons[idx],
                )
            )
            if sel is not None and sel.sense is not None and sel.sense.concept_id:
                base_w = 0.88 if not sel.segmentation.is_typo_corrected else 0.72
                adj_w = round(min(0.95, base_w * token_mults[idx]), 4)
                adjustments.append(
                    TokenSignalAdjustment(
                        token_index=idx,
                        concept_id=sel.sense.concept_id,
                        matched_text=raw_tok,
                        phrase_role=token_roles[idx],
                        base_weight=base_w,
                        role_weight_multiplier=round(token_mults[idx], 3),
                        adjusted_weight=adj_w,
                        has_possessive_3sg=sel.has_possessive_3sg,
                        is_typo_corrected=sel.segmentation.is_typo_corrected,
                        reason=(
                            f"{token_reasons[idx]} "
                            f"[{sel.segmentation.format_chain()}]"
                        ),
                    )
                )

        constituents = self._build_constituents(
            raw_tokens=raw_tokens,
            norm_tokens=norm_tokens,
            selected_per_token=selected_per_token,
            token_roles=token_roles,
            token_mults=token_mults,
            token_reasons=token_reasons,
            clause_spans=clause_spans,
            titled_person_indices=all_titled_person_indices,
            clause_concept_head_indices=clause_concept_head_indices,
        )

        parse_branches = self._generate_parse_branches(
            raw_text=text,
            raw_tokens=raw_tokens,
            norm_tokens=norm_tokens,
            raw_hyps_per_token=raw_hyps_per_token,
            hyps_per_token=hyps_per_token,
            selected_per_token=selected_per_token,
            token_roles=token_roles,
            title_indices=all_title_indices,
            titled_person_indices=all_titled_person_indices,
            clause_head_records=clause_head_records,
            primary_constituents=constituents,
        )

        result = PhraseAnalysisResult(
            raw_text=text,
            tokens=tuple(analyses),
            effective_head_index=global_effective_head,
            clause_boundaries=tuple(clause_spans),
            candidate_signals=tuple(adjustments),
            constituents=constituents,
            parse_branches=parse_branches,
            semantic_interpretations=tuple(semantic_interps),
        )
        with self._phrase_cache_lock:
            if len(self._phrase_cache) >= 16384:
                self._phrase_cache.pop(next(iter(self._phrase_cache)))
            self._phrase_cache[text] = result
        return result


# ---------------------------------------------------------------------------
# Lexicon Bootstrapping from TURKIYE_ONTOLOGY_SPECS + Core Polysemous Entries
# ---------------------------------------------------------------------------

_LEGAL_SHELL_LEMMAS: frozenset[str] = frozenset(
    {
        "limited",
        "şirket",
        "anonim",
        "sanayi",
        "ticaret",
        "holding",
        "grup",
        "şube",
        "ltd",
        "şti",
        "san",
        "tic",
        "temsilcilik",
        "müdürlük",
        "başkanlık",
    }
)

_POLYMORPHIC_COMMERCIAL_HEAD_LEMMAS: frozenset[str] = frozenset(
    {
        "market",
        "mağaza",
        "dükkan",
        "dükkân",
        "store",
        "shop",
        "galeri",
        "depo",
        "pazar",
        "satış",
    }
)

_CONJUNCTION_LEMMAS: frozenset[str] = frozenset({"ve", "veya"})
_POSTPOSITION_LEMMAS: frozenset[str] = frozenset(
    {"ile", "için", "gibi", "kadar", "göre", "üzere"}
)

_CONTAINER_HEAD_LEMMAS: frozenset[str] = frozenset(
    {
        "hizmet",
        "servis",
        "merkez",
        "salon",
        "tesis",
        "kurum",
        "müdürlük",
        "başkanlık",
        "ev",
        "yer",
        "mekan",
        "mekân",
        "dünya",
        "dunya",
        "saray",
        "ocak",
        "han",
        "köşk",
        "konak",
        "ofis",
        "büro",
        "atölye",
        "kulüp",
        "stüdyo",
        "studio",
        "center",
        "işletme",
        "kompleks",
        "alan",
        "bölge",
        "birim",
    }
)

_ADDRESS_HEAD_LEMMAS: frozenset[str] = frozenset(
    {
        "cadde",
        "sokak",
        "bulvar",
        "mahalle",
        "apartman",
        "site",
        "blok",
        "cad",
        "sk",
        "mah",
        "apt",
    }
)

_EXPLICIT_CONCRETE_HEAD_LEMMAS: frozenset[str] = frozenset(
    {
        "müze",
        "cami",
        "mescit",
        "türbe",
        "kilise",
        "sinagog",
        "cemevi",
        "okul",
        "ilkokul",
        "ortaokul",
        "lise",
        "anaokul",
        "kreş",
        "üniversite",
        "fakülte",
        "yurt",
        "hastane",
        "poliklinik",
        "klinik",
        "eczane",
        "muayenehane",
        "restoran",
        "lokanta",
        "kafe",
        "cafe",
        "pastane",
        "fırın",
        "kıraathane",
        "kahvehane",
        "otel",
        "hotel",
        "pansiyon",
        "misafirhane",
        "konukevi",
        "hostel",
        "banka",
        "atm",
        "bankamatik",
        "noter",
        "belediye",
        "kaymakamlık",
        "valilik",
        "muhtarlık",
        "karakol",
        "postane",
        "ptt",
        "park",
        "stadyum",
        "havuz",
        "plaj",
        "kale",
        "kule",
        "hisar",
        "saray",
        "tiyatro",
        "sinema",
        "kütüphane",
        "kuaför",
        "berber",
        "hamam",
        "spa",
        "süpermarket",
        "bakkal",
        "kasap",
        "manav",
        "büfe",
        "taksi",
        "otopark",
        "durak",
        "istasyon",
        "gar",
        "otogar",
        "terminal",
        "iskele",
        "liman",
        "havalimanı",
        "havaalanı",
        "mezarlık",
        "meydan",
        "köy",
        "çiftlik",
        "tepe",
        "yayla",
        "vadi",
        "kanyon",
        "şelale",
        "göl",
        "dernek",
        "vakıf",
        "federasyon",
        "sendika",
        "fabrika",
        "imalathane",
        "matbaa",
        "kooperatif",
        "laboratuvar",
        "bahçe",
        "saha",
        "kort",
        "pist",
        "ocak",
        "sofra",
        "mutfak",
        "han",
        "köşk",
        "yalı",
        "oda",
        "borsa",
        "birlik",
        "enstitü",
        "akademi",
        "dershane",
        "kampüs",
        "yerleşke",
        "bakımevi",
        "huzurevi",
        "orduevi",
        "polisevi",
        "kitabevi",
        "yayınevi",
        "aşevi",
        "şarküteri",
        "mandıra",
        "aktar",
        "sahaf",
        "kuyumcu",
        "sarraf",
        "fidanlık",
        "sera",
        "depo",
        "antrepo",
        "dökümhane",
        "marina",
        "lunapark",
        "aquapark",
    }
)

_DOMAIN_MODIFIER_LEMMAS: frozenset[str] = frozenset(
    {
        "sigorta",
        "emlak",
        "gayrimenkul",
        "inşaat",
        "yapı",
        "lojistik",
        "nakliyat",
        "turizm",
        "muhasebe",
        "mimarlık",
        "mühendislik",
        "mobilya",
        "halı",
        "perde",
        "züccaciye",
        "tekstil",
        "giyim",
        "ayakkabı",
        "konfeksiyon",
        "altın",
        "mücevher",
        "kuruyemiş",
        "baharat",
        "şekerleme",
        "elektronik",
        "bilgisayar",
        "telefon",
        "bilişim",
        "teknoloji",
        "iletişim",
        "kırtasiye",
        "optik",
        "medikal",
        "veteriner",
        "diş",
        "sağlık",
        "balık",
        "hamsi",
        "midye",
        "kebap",
        "döner",
        "köfte",
        "kokoreç",
        "tantuni",
        "pide",
        "lahmacun",
        "börek",
        "çorba",
        "baklava",
        "künefe",
        "simit",
        "pasta",
        "gözleme",
        "mantı",
        "kumpir",
        "waffle",
        "çiğköfte",
        "işkembe",
        "kahvaltı",
        "çay",
        "kahve",
        "anadolu",
        "meslek",
        "sürücü",
        "spor",
        "fitness",
        "pilates",
        "yoga",
        "jimnastik",
        "futbol",
        "basketbol",
        "voleybol",
        "tenis",
        "yüzme",
        "boks",
        "okçuluk",
        "binicilik",
        "güzellik",
        "düğün",
        "konferans",
        "kültür",
        "sanat",
        "otomotiv",
        "petrol",
        "kargo",
        "tarım",
        "makina",
        "makine",
        "alüminyum",
        "mermer",
        "ambalaj",
    }
)


_UNSTRIPPABLE_BOOTSTRAP_LEMMAS: frozenset[str] = frozenset(
    {
        "tantuni",
        "tatlı",
        "akademi",
        "galeri",
        "terzi",
        "ayakkabı",
        "teknoloji",
        "enstitü",
        "şarküteri",
        "ortopedi",
        "ocakbaşı",
        "ocakbasi",
        "örenyeri",
        "öğretmenevi",
        "kitabevi",
        "karayolu",
        "tarihi",
    }
)

_BOOTSTRAP_VOWEL_DROP_LEMMAS: dict[str, str] = {
    "vakfı": "vakıf",
    "şehri": "şehir",
    "nehri": "nehir",
    "ağzı": "ağız",
    "burnu": "burun",
    "oğl": "oğul",
}

_UNLENITE_TAIL_MAP: dict[str, str] = {"b": "p", "c": "ç", "d": "t"}


@lru_cache(maxsize=1)
def _zemberek_base_lemmas() -> tuple[frozenset[str], frozenset[str]]:
    """Return ``(exact_lemmas, ascii_folded_lemmas)`` of valid Turkish NOUN/ADJ roots from Zemberek."""
    entries = _parse_zemberek_dictionary_cached(str(DEFAULT_ZEMBEREK_DICT_PATH.resolve()))
    exact = frozenset(e.lemma for e in entries if e.pos in {"NOUN", "ADJ"})
    folded = frozenset(_ascii_fold(lem) for lem in exact if len(lem) >= 4)
    return exact, folded


def _strip_inflectional_for_bootstrap(token: str) -> str:
    """Dictionary- & phonology-grounded Turkish possessive/plural stripper for ontology bootstrap.

    Enforces three formal Turkish linguistic invariants:
      1. Dictionary Root Protection: never mutilate words that are already valid Turkish
         NOUN/ADJ lemmas in Zemberek or ontology modifier lists (e.g. ``anadolu``, ``parti``,
         ``endüstri``, ``tedavi``, ``gösteri``, ``türkü``, ``vergi``, ``garanti``, ``kredi``).
      2. Buffer-``s`` Phonological Law: ``-sı/-si/-su/-sü`` is ONLY valid after a vowel-final
         stem (``lise+si``, ``hastane+si``). Consonant-final stems (``servis+i``, ``tesis+i``,
         ``kompleks+i``, ``kurs+u``) fall through cleanly to ``-I``.
      3. Final-Stop Unlenition (``b/c/d/ğ -> p/ç/t/k``) verified against known roots
         (e.g. ``kulübü -> kulüp``, ``mescidi -> mescit``, ``durağı -> durak``).
    """

    norm = normalize_label(token)
    if not norm:
        return norm
    if (
        norm in _EXPLICIT_CONCRETE_HEAD_LEMMAS
        or norm in _LEGAL_SHELL_LEMMAS
        or norm in _DOMAIN_MODIFIER_LEMMAS
        or norm in _UNSTRIPPABLE_BOOTSTRAP_LEMMAS
    ):
        return norm
    if norm in _BOOTSTRAP_VOWEL_DROP_LEMMAS:
        return _BOOTSTRAP_VOWEL_DROP_LEMMAS[norm]
    if norm == "garı":
        return "gar"

    z_exact, z_folded = _zemberek_base_lemmas()
    # 1. Never strip words that are ALREADY standalone Turkish dictionary NOUN/ADJ lemmas
    #    (protects parti, vergi, garanti, ekonomi, kredi, endüstri, tedavi, gösteri, türkü, yeminli, etc.)
    if norm in z_exact:
        return norm

    # Protect derived agentive nouns ("dondurmacı", "kebapçı", "hamsici", "sürücü")
    if len(norm) >= 5 and norm.endswith(("cı", "ci", "cu", "cü", "çı", "çi", "çu", "çü")):
        return norm

    def _is_valid_stem(cand: str) -> bool:
        return (
            cand in z_exact
            or cand in _EXPLICIT_CONCRETE_HEAD_LEMMAS
            or cand in _CONTAINER_HEAD_LEMMAS
            or cand in _ADDRESS_HEAD_LEMMAS
            or cand in _DOMAIN_MODIFIER_LEMMAS
            or cand.endswith(("lık", "lik", "luk", "lük", "hane", "okul"))
            or (len(cand) >= 4 and _ascii_fold(cand) in z_folded)
        )

    # 2. Plural + 3sg possessive (-ları / -leri): strip when stem length >= 4
    #    (keeps plural housing-estate sense "evleri" intact while stripping "tesisleri -> tesis", "sinemaları -> sinema")
    for plur_suf in ("ları", "leri"):
        if norm.endswith(plur_suf):
            stem = norm[: -len(plur_suf)]
            if len(stem) >= 4:
                return stem
            return norm

    # 3. Buffer-s 3sg possessive (-sı / -si / -su / -sü): ONLY phonologically valid after a VOWEL,
    #    AND yield to a longer valid consonant-final root under Turkish root-economy!
    #    (e.g. "servis" + "-i" beats "servi" + "-si"; "tesis" + "-i" beats "tesi" + "-si";
    #    "kompleks" + "-i" & "kurs" + "-u" have consonant stems so fall through to -I cleanly!)
    for buf_suf in ("sı", "si", "su", "sü"):
        if norm.endswith(buf_suf):
            longer_stem = norm[:-1]
            if _is_valid_stem(longer_stem):
                return longer_stem
            stem = norm[: -len(buf_suf)]
            if stem and stem[-1] in _VOWELS:
                if len(stem) >= 4:
                    return stem
                # Keep "odası" (chamber/guild) intact rather than collapsing to bare "oda"
                return norm

    # 4. Consonant-stem 3sg possessive: k-lenition (-ğı/-ği/-ğu/-ğü) and bare -ı/-i/-u/-ü
    for suf in ("ğı", "ği", "ğu", "ğü"):
        if norm.endswith(suf) and len(norm) - len(suf) >= 3:
            cand = norm[: -len(suf)] + "k"
            if len(norm) - len(suf) >= 4 or _is_valid_stem(cand):
                return cand

    for suf in ("ı", "i", "u", "ü"):
        if norm.endswith(suf) and len(norm) >= 3:
            stem = norm[:-1]
            # Final-stop unlenition: b/c/d -> p/ç/t (kulüb -> kulüp, mescid -> mescit, yurd -> yurt)
            if stem and stem[-1] in _UNLENITE_TAIL_MAP:
                unlenited = stem[:-1] + _UNLENITE_TAIL_MAP[stem[-1]]
                if _is_valid_stem(unlenited):
                    return unlenited
            # Direct stem verification (handles kurs+u, tesis+i, servis+i, kompleks+i, okul+u, ev+i, yer+i, göl+ü, cami+i)
            if _is_valid_stem(stem) and (
                len(stem) >= 4
                or stem in _EXPLICIT_CONCRETE_HEAD_LEMMAS
                or stem in _CONTAINER_HEAD_LEMMAS
                or stem in _ADDRESS_HEAD_LEMMAS
                or stem == "cami"
            ):
                return stem
            # Fallback for longer OOV Turkish compounds ending in vowel-harmonized -I
            if len(stem) >= 5 and stem[-1] not in _VOWELS and stem[-1] not in _UNLENITE_TAIL_MAP:
                lv = _last_vowel(stem)
                if lv is not None and _FOUR_WAY_HARMONY.get(lv) == suf:
                    return stem

    return norm


def _register_core_linguistic_entries(lexicon: RootLexicon) -> None:
    """Register canonical Turkish linguistic, polysemous, and shell roots."""

    # 1. Core verbal / polysemous roots for morphotactic & WSD reasoning
    lexicon.register_root(
        RootEntry(
            surface="don",
            lemma="don",
            pos="VERB",
            head_role="DOMAIN_MODIFIER",
            senses=(
                SenseHypothesis(
                    sense_id="VERB_FREEZE",
                    concept_id="services.business.industrial",
                    label="Dondurma / Şoklama İşlemi",
                    prior=0.70,
                    required_pos="VERB",
                    context_boost_keywords=(
                        "soğuk",
                        "hava",
                        "depo",
                        "tesis",
                        "gıda",
                        "şoklama",
                        "sanayi",
                        "lojistik",
                    ),
                ),
            ),
        )
    )
    lexicon.register_root(
        RootEntry(
            surface="dondurma",
            lemma="dondurma",
            pos="NOUN",
            head_role="DOMAIN_MODIFIER",
            senses=(
                SenseHypothesis(
                    sense_id="SENSE_ICE_CREAM",
                    concept_id="food.bakery_dessert.patisserie",
                    label="Dondurma (Tatlı / Yiyecek)",
                    prior=0.85,
                    required_pos="NOUN",
                    context_boost_keywords=(
                        "maraş",
                        "külah",
                        "tatlı",
                        "pastane",
                        "kafe",
                        "waffle",
                        "süt",
                    ),
                ),
                SenseHypothesis(
                    sense_id="SENSE_INDUSTRIAL_FREEZING",
                    concept_id="services.business.industrial",
                    label="Endüstriyel Dondurma / Şoklama",
                    prior=0.15,
                    required_pos="NOUN",
                    context_boost_keywords=(
                        "soğuk",
                        "hava",
                        "depo",
                        "tesis",
                        "gıda",
                        "şoklama",
                        "sanayi",
                        "lojistik",
                    ),
                ),
            ),
        )
    )
    core_verbal_roots = (
        "yap",
        "at",
        "al",
        "ver",
        "gel",
        "git",
        "kal",
        "ol",
        "gör",
        "bil",
        "bul",
        "aç",
        "kapat",
        "yaz",
        "çiz",
        "kes",
    )
    for verb in core_verbal_roots:
        lexicon.register_root(
            RootEntry(
                surface=verb,
                lemma=verb,
                pos="VERB",
                head_role="DOMAIN_MODIFIER",
            )
        )

    core_neutral_noun_roots = (
        # Vowel-drop (ünlü düşmesi) core Turkish nouns
        "şehir",
        "ağız",
        "burun",
        "nehir",
        "kayıp",
        "kısım",
        "şekil",
        "isim",
        "oğul",
        "karın",
        "akıl",
        "fikir",
        "ömür",
        "ufuk",
        "zihin",
        "metin",
        "resim",
        "beyin",
        "boyun",
        "alın",
        "göğüs",
        # Core Turkish nouns & directional stems for general morphological analysis
        "su",
        "sumak",
        "araba",
        "kelebek",
        "içeri",
        "dışarı",
        "ileri",
        "yukarı",
    )
    for noun in core_neutral_noun_roots:
        lexicon.register_root(
            RootEntry(
                surface=noun,
                lemma=noun,
                pos="NOUN",
                head_role="DOMAIN_MODIFIER",
            )
        )

    # 2. Polysemous Turkish proper names / districts / nouns
    polysemous_proper: tuple[tuple[str, str, str, float, float], ...] = (
        ("savaş", "PROPER_PERSON_SAVAS", "Özel İsim (Savaş)", 0.55, 0.45),
        ("konak", "PROPER_DISTRICT_KONAK", "Semt / Özel Ad (Konak)", 0.45, 0.55),
        ("moda", "PROPER_DISTRICT_MODA", "Semt / Özel Ad (Moda)", 0.45, 0.55),
        ("saray", "PROPER_TOPONYM_SARAY", "İlçe / Özel Ad (Saray)", 0.45, 0.55),
        ("hisar", "PROPER_TOPONYM_HISAR", "Semt / Özel Ad (Hisar)", 0.45, 0.55),
        ("deniz", "PROPER_NAME_DENIZ", "Özel İsim (Deniz)", 0.55, 0.45),
        ("yıldız", "PROPER_NAME_YILDIZ", "Özel İsim / Semt (Yıldız)", 0.55, 0.45),
    )
    poly_concept_map: dict[str, str | None] = {
        "savaş": None,
        "konak": "culture.heritage",
        "moda": "retail.stores.clothing",
        "saray": "culture.heritage.castles",
        "hisar": "culture.heritage.castles",
        "deniz": None,
        "yıldız": None,
    }
    for surf, proper_sid, proper_lbl, p_prop, p_dom in polysemous_proper:
        cid = poly_concept_map.get(surf)
        senses: list[SenseHypothesis] = [
            SenseHypothesis(
                sense_id=proper_sid,
                concept_id=None,
                label=proper_lbl,
                prior=p_prop,
                required_pos="NOUN",
            )
        ]
        if cid is not None:
            senses.append(
                SenseHypothesis(
                    sense_id=f"DOMAIN_{surf.upper()}",
                    concept_id=cid,
                    label=f"Mekân Kavramı ({surf})",
                    prior=p_dom,
                    required_pos="NOUN",
                )
            )
        lexicon.register_root(
            RootEntry(
                surface=surf,
                lemma=surf,
                pos="NOUN",
                head_role="PROPER_OR_AMBIGUOUS",
                senses=tuple(senses),
            )
        )

    # 3. Legal shells
    for shell in _LEGAL_SHELL_LEMMAS:
        lexicon.register_root(
            RootEntry(
                surface=shell,
                lemma=shell,
                pos="NOUN",
                head_role="LEGAL_SHELL",
            )
        )

    # 4. Transparent container heads
    for cont in _CONTAINER_HEAD_LEMMAS:
        lexicon.register_root(
            RootEntry(
                surface=cont,
                lemma=cont,
                pos="NOUN",
                head_role="CONTAINER_HEAD",
            )
        )

    # 4B. Polymorphic commercial heads ("market", "mağaza", "dükkan", "store", "shop", "galeri", "depo", "pazar")
    for poly_c in _POLYMORPHIC_COMMERCIAL_HEAD_LEMMAS:
        if poly_c != "market":  # "market" gets its default supermarkets sense from ontology Pass 1
            lexicon.register_root(
                RootEntry(
                    surface=poly_c,
                    lemma=poly_c,
                    pos="NOUN",
                    head_role="POLYMORPHIC_COMMERCIAL",
                )
            )

    # 4C. Turkish closed-class conjunctions & postpositions ("ve", "veya", "ile", "için", ...)
    for conj in _CONJUNCTION_LEMMAS:
        lexicon.register_root(
            RootEntry(
                surface=conj,
                lemma=conj,
                pos="CONJ",
                head_role="PROPER_OR_AMBIGUOUS",
            )
        )
    for postp in _POSTPOSITION_LEMMAS:
        lexicon.register_root(
            RootEntry(
                surface=postp,
                lemma=postp,
                pos="POSTP",
                head_role="PROPER_OR_AMBIGUOUS",
            )
        )

    # 4D. Bound relational base stem "üzer" (Zemberek indexes only "üzeri [Roots:üzer]").
    # Note: Inflected spatial surfaces ("karşısında", "arkasında", "bitişiğinde", ...)
    # are NEVER registered as roots in Layer 0; Layer 1-2 analyze them compositionally
    # from pure Turkish roots, and Layer 3A (turkish_np_grammar.is_spatial_relator_token)
    # handles syntactic N_SPATIAL_REL classification.
    lexicon.register_root(
        RootEntry(
            surface="üzer",
            lemma="üzer",
            pos="NOUN",
            head_role="DOMAIN_MODIFIER",
        )
    )

    # 5. Address heads
    for addr in _ADDRESS_HEAD_LEMMAS:
        cid = (
            "lodging.residential"
            if addr in {"apartman", "apt", "site", "blok"}
            else (
                "public.settlements.villages"
                if addr in {"mahalle", "mah"}
                else "transport.roads"
            )
        )
        lexicon.register_root(
            RootEntry(
                surface=addr,
                lemma=addr,
                pos="NOUN",
                head_role="ADDRESS_HEAD",
                senses=(
                    SenseHypothesis(
                        sense_id=f"ADDR_{addr.upper()}",
                        concept_id=cid,
                        label=f"Adres/Konum Başı ({addr})",
                        prior=1.0,
                        required_pos="NOUN",
                    ),
                ),
            )
        )


def _compute_ontology_maps(
    specs: Sequence[OntologyConceptSpec],
) -> tuple[dict[str, str], dict[str, frozenset[str]]]:
    by_id = {s.id: s for s in specs}
    root_by_id: dict[str, str] = {}
    ancestors_by_id: dict[str, frozenset[str]] = {}
    for spec in specs:
        ancs: set[str] = set()
        curr = spec.parent_id
        root = spec.id
        while curr is not None:
            ancs.add(curr)
            root = curr
            curr = by_id[curr].parent_id if curr in by_id else None
        root_by_id[spec.id] = root
        ancestors_by_id[spec.id] = frozenset(ancs)
    return root_by_id, ancestors_by_id


DEFAULT_ZEMBEREK_DICT_PATH: Path = (
    Path(__file__).resolve().parents[3]
    / "resources"
    / "lexicon"
    / "zemberek-master-dictionary.dict"
)
DEFAULT_ZEMBEREK_PERSON_NAMES_PATH: Path = (
    Path(__file__).resolve().parents[3]
    / "resources"
    / "lexicon"
    / "zemberek-person-names.dict"
)

_PROTECTED_NON_PROPER_HEAD_ROLES: frozenset[str] = frozenset(
    {
        "CONCRETE_HEAD",
        "POLYMORPHIC_COMMERCIAL",
        "CONTAINER_HEAD",
        "SPATIAL_REL_HEAD",
        "LEGAL_SHELL",
        "ADDRESS_HEAD",
    }
)

_ZEMBEREK_LINE_RE = re.compile(r"^([^\[]+?)(?:\s*\[(.*)\])?$")
_ZEMBEREK_SKIP_POS = frozenset({"Punc", "Dup"})


def _parse_zemberek_file_entries(
    path_str: str,
    *,
    force_proper: bool = False,
) -> tuple[RootEntry, ...]:
    """Parse a Zemberek `.dict` file into normalized ``RootEntry`` records."""

    path = Path(path_str)
    if not path.is_file():
        return ()

    entries: list[RootEntry] = []
    seen_specs: set[tuple[str, POS, bool | None, bool | None, bool, bool]] = set()

    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            match = _ZEMBEREK_LINE_RE.match(line)
            if match is None:
                continue

            raw_word = match.group(1).strip()
            meta = match.group(2) or ""
            pos_tags: list[str] = []
            attrs: set[str] = set()
            if meta:
                for part in meta.split(";"):
                    part = part.strip()
                    if ":" not in part:
                        continue
                    k, v = part.split(":", 1)
                    k = k.strip()
                    if k == "P":
                        pos_tags.extend(p.strip() for p in v.split(","))
                    elif k == "A":
                        attrs.update(a.strip() for a in v.split(","))

            if any(p in _ZEMBEREK_SKIP_POS for p in pos_tags):
                continue
            if "NoSuffix" in attrs or "ImplicitPlural" in attrs:
                continue

            norm = normalize_label(raw_word)
            if not norm or not norm.isalpha():
                continue

            if force_proper:
                stem = norm
                pos: POS = "PROPER"
                head_role: HeadRole = "PROPER_OR_AMBIGUOUS"
            else:
                # Zemberek convention: unannotated -mak/-mek entries are VERB infinitives;
                # nouns/adjectives ending in -mak/-mek (ekmek, parmak, sumak) carry explicit P:Noun/P:Adj.
                if not pos_tags and norm.endswith(("mak", "mek")) and len(norm) >= 5:
                    stem = norm[:-3]
                    pos = "VERB"
                elif "Verb" in pos_tags:
                    stem = norm
                    pos = "VERB"
                elif "Adj" in pos_tags and "Noun" not in pos_tags:
                    stem = norm
                    pos = "ADJ"
                else:
                    stem = norm
                    pos = "NOUN"
                head_role = "DOMAIN_MODIFIER"

            min_len = 3 if force_proper else 2
            if len(stem) < min_len:
                continue

            allow_voicing: bool | None = (
                True
                if "Voicing" in attrs
                else (False if "NoVoicing" in attrs else None)
            )
            allow_vowel_drop: bool = "LastVowelDrop" in attrs
            allow_doubling: bool = "Doubling" in attrs
            inverse_harmony: bool = "InverseHarmony" in attrs

            spec_key = (
                stem,
                pos,
                allow_voicing,
                allow_vowel_drop,
                allow_doubling,
                inverse_harmony,
            )
            if spec_key in seen_specs:
                continue
            seen_specs.add(spec_key)

            entries.append(
                RootEntry(
                    surface=stem,
                    lemma=stem,
                    pos=pos,
                    head_role=head_role,
                    allow_voicing=allow_voicing,
                    allow_vowel_drop=allow_vowel_drop,
                    allow_doubling=allow_doubling,
                    inverse_harmony=inverse_harmony,
                )
            )

    return tuple(entries)


@lru_cache(maxsize=4)
def _parse_zemberek_dictionary_cached(path_str: str) -> tuple[RootEntry, ...]:
    """Parse Zemberek master-dictionary.dict once into pre-normalized RootEntry records."""
    return _parse_zemberek_file_entries(path_str, force_proper=False)


@lru_cache(maxsize=8)
def _parse_zemberek_proper_dictionary_cached(path_str: str) -> tuple[RootEntry, ...]:
    """Parse a Zemberek proper-noun / person-name dictionary once into PROPER RootEntry records."""
    return _parse_zemberek_file_entries(path_str, force_proper=True)


def load_turkish_proper_dictionaries(
    lexicon: RootLexicon,
    *,
    person_names_path: Path | str = DEFAULT_ZEMBEREK_PERSON_NAMES_PATH,
) -> int:
    """Load Zemberek person-names dictionary into ``lexicon`` as ``PROPER`` entries."""

    added = 0
    parsed = _parse_zemberek_proper_dictionary_cached(
        str(Path(person_names_path).resolve())
    )
    for entry in parsed:
        existing = lexicon._entries_by_surface.get(entry.surface)
        if existing and any(
            e.head_role in _PROTECTED_NON_PROPER_HEAD_ROLES
            or e.pos in {"CONJ", "POSTP"}
            for e in existing
        ):
            continue
        lexicon.register_dictionary_entry(entry)
        added += 1

    return added


def load_turkish_root_dictionary(
    lexicon: RootLexicon,
    dictionary_path: Path | str = DEFAULT_ZEMBEREK_DICT_PATH,
) -> int:
    """Load the open-source Zemberek Turkish root dictionary into ``lexicon``.

    Existing ontology/core roots with the same ``(surface, pos)`` are preserved
    and enriched with Zemberek's phonological flags rather than duplicated.
    Returns the number of dictionary entries processed.
    """

    parsed = _parse_zemberek_dictionary_cached(str(Path(dictionary_path).resolve()))
    for entry in parsed:
        lexicon.register_dictionary_entry(entry)
    return len(parsed)


def bootstrap_lexicon_from_ontology(
    specs: Sequence[OntologyConceptSpec] = TURKIYE_ONTOLOGY_SPECS,
    *,
    include_turkish_dictionary: bool = True,
    dictionary_path: Path | str | None = DEFAULT_ZEMBEREK_DICT_PATH,
) -> RootLexicon:
    """Populate a modular RootLexicon from ontology specs + core Turkish entries (+ Zemberek dict)."""

    lexicon = RootLexicon()
    _register_core_linguistic_entries(lexicon)

    poly_protected = frozenset(
        {"savaş", "konak", "moda", "saray", "hisar", "deniz", "yıldız", "dondurma"}
    )

    # Pass 1: Register all single-token keywords and agentive stems first so
    # sense-bearing single roots are never shadowed by 2-word compound stubs.
    two_word_keywords: list[tuple[OntologyConceptSpec, str, str]] = []
    for spec in specs:
        agentive_set = {normalize_label(s) for s in spec.agentive_stems if s.strip()}
        for kw in spec.keywords:
            toks = TOKEN_PATTERN.findall(kw)
            if len(toks) == 2:
                two_word_keywords.append((spec, toks[0], toks[1]))
                continue
            if len(toks) != 1:
                continue
            lemma = _strip_inflectional_for_bootstrap(toks[0])
            if len(lemma) < 2 or lemma in poly_protected:
                continue
            if lemma in _LEGAL_SHELL_LEMMAS or lemma in _ADDRESS_HEAD_LEMMAS:
                continue
            # Do not register derived -ci/-cı forms as primitive roots if base stem exists
            if (
                len(lemma) >= 5
                and lemma.endswith(("cı", "ci", "cu", "cü", "çı", "çi", "çu", "çü"))
                and (lemma[:-2] in agentive_set or lemma[:-2] in poly_protected)
            ):
                continue

            if lemma in _POLYMORPHIC_COMMERCIAL_HEAD_LEMMAS:
                role: HeadRole = "POLYMORPHIC_COMMERCIAL"
            elif lemma in _CONTAINER_HEAD_LEMMAS:
                role = "CONTAINER_HEAD"
            elif lemma in _EXPLICIT_CONCRETE_HEAD_LEMMAS:
                role = "CONCRETE_HEAD"
            elif lemma in _DOMAIN_MODIFIER_LEMMAS:
                role = "DOMAIN_MODIFIER"
            else:
                role = "CONCRETE_HEAD"

            lexicon.register_root(
                RootEntry(
                    surface=lemma,
                    lemma=lemma,
                    pos="NOUN",
                    head_role=role,
                    senses=(
                        SenseHypothesis(
                            sense_id=f"ONT:{spec.id}:{lemma}",
                            concept_id=spec.id,
                            label=spec.label,
                            prior=1.0,
                            required_pos="NOUN",
                        ),
                    ),
                )
            )

        for stem in spec.agentive_stems:
            lemma = normalize_label(stem)
            if len(lemma) < 3 or lemma in poly_protected:
                continue
            lexicon.register_root(
                RootEntry(
                    surface=lemma,
                    lemma=lemma,
                    pos="NOUN",
                    head_role="DOMAIN_MODIFIER",
                    senses=(
                        SenseHypothesis(
                            sense_id=f"AGT:{spec.id}:{lemma}",
                            concept_id=spec.id,
                            label=spec.label,
                            prior=1.0,
                            required_pos="NOUN",
                        ),
                    ),
                )
            )

    # Pass 2: Register compositional 2-word compound templates and missing head/modifier roots.
    for spec, raw_mod, raw_head in two_word_keywords:
        mod_lemma = _strip_inflectional_for_bootstrap(raw_mod)
        head_lemma = _strip_inflectional_for_bootstrap(raw_head)
        if len(mod_lemma) < 2 or len(head_lemma) < 2:
            continue
        lexicon.register_compound_sense(
            mod_lemma,
            head_lemma,
            SenseHypothesis(
                sense_id=f"CMP:{spec.id}:{mod_lemma}_{head_lemma}",
                concept_id=spec.id,
                label=spec.label,
                prior=1.0,
                required_pos="NOUN",
            ),
        )
        for part in (mod_lemma, head_lemma):
            if part not in poly_protected and not lexicon.get_entries(part):
                part_role: HeadRole = (
                    "CONTAINER_HEAD"
                    if part in _CONTAINER_HEAD_LEMMAS
                    else (
                        "CONCRETE_HEAD"
                        if part in _EXPLICIT_CONCRETE_HEAD_LEMMAS
                        else (
                            "ADDRESS_HEAD"
                            if part in _ADDRESS_HEAD_LEMMAS
                            else "DOMAIN_MODIFIER"
                        )
                    )
                )
                lexicon.register_root(
                    RootEntry(
                        surface=part,
                        lemma=part,
                        pos="NOUN",
                        head_role=part_role,
                    )
                )

    if include_turkish_dictionary and dictionary_path is not None:
        load_turkish_root_dictionary(lexicon, dictionary_path)
        load_turkish_proper_dictionaries(lexicon)

    return lexicon


def build_default_morphosyntax_resolver(
    specs: Sequence[OntologyConceptSpec] = TURKIYE_ONTOLOGY_SPECS,
    *,
    include_turkish_dictionary: bool = True,
    dictionary_path: Path | str | None = DEFAULT_ZEMBEREK_DICT_PATH,
) -> CompoundNPAndContextResolver:
    """Build a ready-to-use 4-layer Turkish morpho-syntactic resolver."""

    lexicon = bootstrap_lexicon_from_ontology(
        specs,
        include_turkish_dictionary=include_turkish_dictionary,
        dictionary_path=dictionary_path,
    )
    segmenter = RootFirstMorphemeSegmenter(lexicon)
    scorer = MorphotacticAndSenseScorer()
    wrapper = TypoAndLoanwordWrapper(lexicon, segmenter, scorer)
    root_by_id, ancestors_by_id = _compute_ontology_maps(specs)
    return CompoundNPAndContextResolver(
        lexicon=lexicon,
        wrapper=wrapper,
        ontology_root_by_id=root_by_id,
        ontology_ancestors_by_id=ancestors_by_id,
    )


DEFAULT_TURKISH_MORPHOSYNTAX: CompoundNPAndContextResolver = (
    build_default_morphosyntax_resolver()
)
