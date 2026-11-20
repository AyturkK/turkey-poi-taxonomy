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
from typing import Literal

from poi_classifier.concept_extraction.phrase import TOKEN_PATTERN
from poi_classifier.domain.turkiye_ontology import (
    TURKIYE_ONTOLOGY_SPECS,
    OntologyConceptSpec,
)
from poi_classifier.text import normalize_label

# ---------------------------------------------------------------------------
# Public Types & Data Contracts
# ---------------------------------------------------------------------------

POS = Literal["NOUN", "VERB", "ADJ", "PROPER", "UNKNOWN"]

HeadRole = Literal[
    "CONCRETE_HEAD",
    "CONTAINER_HEAD",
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
    "AGENTIVE",
    "NESS_ABSTRACTION",
    "WITH_ATTR",
    "WITHOUT_ATTR",
    "PLURAL",
    "POSSESSIVE_2SG",
    "POSSESSIVE_3SG",
    "ACCUSATIVE",
    "LOCATIVE",
    "ABLATIVE",
    "DATIVE",
    "GENITIVE",
    "RELATIONAL_KI",
]

PhraseRole = Literal[
    "PRIMARY_CONCRETE_HEAD",
    "TRANSPARENT_CONTAINER_HEAD",
    "GOVERNING_DOMAIN_MODIFIER",
    "SUPPRESSED_POSSESSOR_MODIFIER",
    "PEELED_LEGAL_SHELL",
    "ADDRESS_HEAD",
    "PROPER_MODIFIER",
    "UNRESOLVED",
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
class PhraseAnalysisResult:
    """Layer-3 full morpho-syntactic analysis of a POI name or short phrase."""

    raw_text: str
    tokens: tuple[PhraseTokenAnalysis, ...]
    effective_head_index: int | None
    clause_boundaries: tuple[tuple[int, int], ...] = ()
    candidate_signals: tuple[TokenSignalAdjustment, ...] = ()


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

# Multi-syllabic roots that resist consonant lenition (loanwords / exceptions)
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
        "klinik",
        "poliklinik",
        "optik",
        "estetik",
        "butik",
        "piknik",
        "elektrik",
        "elektronik",
        "lojistik",
        "teknik",
        "müzik",
        "trafik",
        "turistik",
        "otomatik",
        "mekanik",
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
        "AGENTIVE",
        "NESS_ABSTRACTION",
        "WITH_ATTR",
        "WITHOUT_ATTR",
    }
)

_INFLECTIONAL_FUNCTIONS: frozenset[SuffixFunction] = frozenset(
    {
        "NECESSITATIVE",
        "PLURAL",
        "POSSESSIVE_2SG",
        "POSSESSIVE_3SG",
        "ACCUSATIVE",
        "LOCATIVE",
        "ABLATIVE",
        "DATIVE",
        "GENITIVE",
    }
)

_CASE_FUNCTIONS: frozenset[SuffixFunction] = frozenset(
    {"ACCUSATIVE", "LOCATIVE", "ABLATIVE", "DATIVE", "GENITIVE"}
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
    #    - allow_vowel_drop=None: algorithmic rule for dynamically registered roots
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
            should_syncope = (
                _vowel_count(norm) >= 2
                and norm not in _LENITION_EXCEPTIONS
                and not norm.endswith(("lık", "lik", "luk", "lük"))
            )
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
    "-nIn": (
        SuffixFunctionSpec("GENITIVE", frozenset({"NOUN", "PROPER"}), "NOUN"),
    ),
    "-(I)n": (
        SuffixFunctionSpec("POSSESSIVE_2SG", frozenset({"NOUN", "ADJ"}), "NOUN"),
        SuffixFunctionSpec("GENITIVE", frozenset({"NOUN", "PROPER"}), "NOUN"),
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
        """Return roots eligible for Layer-4 typo recovery (sense-bearing domain roots if present)."""
        if self._sense_bearing_surfaces:
            return tuple(sorted(self._sense_bearing_surfaces))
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

    # Buffer consonant alignment (s, y, n)
    if sfx.buffer_consonant is not None:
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
    ("NEGATION", "POSSESSIVE_2SG"): 0.005,
    ("NEGATION", "POSSESSIVE_3SG"): 0.005,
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
    # Marginal / rare but syntactically conceivable derivations
    ("NEGATION", "VERBAL_NOUN"): 0.55,
    ("VERBAL_NOUN", "WITH_ATTR"): 0.15,
    ("VERBAL_NOUN", "WITHOUT_ATTR"): 0.15,
    # Valid productive derivational & verbal mood transitions
    ("CAUSATIVE", "VERBAL_NOUN"): 0.90,
    ("CAUSATIVE", "NEGATION"): 0.88,
    ("CAUSATIVE", "INFINITIVE"): 0.95,
    ("CAUSATIVE", "NECESSITATIVE"): 0.92,
    ("NEGATION", "NECESSITATIVE"): 0.95,
    ("VERBAL_NOUN", "AGENTIVE"): 0.85,
    ("VERBAL_NOUN", "POSSESSIVE_2SG"): 0.90,
    ("VERBAL_NOUN", "POSSESSIVE_3SG"): 0.92,
    ("VERBAL_NOUN", "ACCUSATIVE"): 0.90,
    ("VERBAL_NOUN", "PLURAL"): 0.90,
    ("VERBAL_NOUN", "LOCATIVE"): 0.90,
    ("VERBAL_NOUN", "DATIVE"): 0.90,
    ("VERBAL_NOUN", "GENITIVE"): 0.90,
    ("AGENTIVE", "PLURAL"): 0.98,
    ("AGENTIVE", "POSSESSIVE_2SG"): 0.95,
    ("AGENTIVE", "POSSESSIVE_3SG"): 0.98,
    ("AGENTIVE", "NESS_ABSTRACTION"): 0.96,
    ("AGENTIVE", "ACCUSATIVE"): 0.95,
    ("AGENTIVE", "GENITIVE"): 0.95,
    ("AGENTIVE", "LOCATIVE"): 0.95,
    ("AGENTIVE", "ABLATIVE"): 0.95,
    ("AGENTIVE", "DATIVE"): 0.95,
    ("NESS_ABSTRACTION", "POSSESSIVE_2SG"): 0.95,
    ("NESS_ABSTRACTION", "POSSESSIVE_3SG"): 0.98,
    ("NESS_ABSTRACTION", "ACCUSATIVE"): 0.95,
    ("NESS_ABSTRACTION", "PLURAL"): 0.96,
    ("NESS_ABSTRACTION", "LOCATIVE"): 0.95,
    ("NESS_ABSTRACTION", "ABLATIVE"): 0.95,
    ("NESS_ABSTRACTION", "DATIVE"): 0.95,
    ("NESS_ABSTRACTION", "GENITIVE"): 0.95,
    ("WITH_ATTR", "NESS_ABSTRACTION"): 0.92,
    ("WITH_ATTR", "POSSESSIVE_3SG"): 0.88,
    ("WITHOUT_ATTR", "NESS_ABSTRACTION"): 0.92,
    # Inflectional ordering: PLURAL -> POSSESSIVE_{2SG,3SG} -> CASE -> RELATIONAL_KI
    ("PLURAL", "POSSESSIVE_2SG"): 0.96,
    ("PLURAL", "POSSESSIVE_3SG"): 0.98,
    ("PLURAL", "ACCUSATIVE"): 0.96,
    ("PLURAL", "LOCATIVE"): 0.96,
    ("PLURAL", "ABLATIVE"): 0.96,
    ("PLURAL", "DATIVE"): 0.96,
    ("PLURAL", "GENITIVE"): 0.96,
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
    ("LOCATIVE", "RELATIONAL_KI"): 0.90,
    ("GENITIVE", "RELATIONAL_KI"): 0.90,
}


def _suffix_transition_prob(prev: SuffixFunction, nxt: SuffixFunction) -> float:
    if (prev, nxt) in _TRANSITION_PROBS:
        return _TRANSITION_PROBS[(prev, nxt)]
    # Same inflectional category cannot repeat
    if prev == nxt and prev in _INFLECTIONAL_FUNCTIONS:
        return 0.001
    # Inflectional -> Derivational is forbidden in Turkish
    if prev in _INFLECTIONAL_FUNCTIONS and nxt in _DERIVATIONAL_FUNCTIONS:
        return 0.005
    # Case is outermost inflection (only -ki can follow)
    if prev in _CASE_FUNCTIONS and nxt != "RELATIONAL_KI":
        return 0.005
    # Possessive cannot be followed by plural in standard Turkish order
    if prev == "POSSESSIVE_3SG" and nxt == "PLURAL":
        return 0.01
    return 0.70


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

                    # 2. Lexicalization Economy Prior (penalize only derivational depth)
                    n_deriv = sum(
                        1 for a in applied if a.function in _DERIVATIONAL_FUNCTIONS
                    )
                    econ_prior = math.exp(-self.economy_lambda * n_deriv)

                    has_poss = any(a.function == "POSSESSIVE_3SG" for a in applied)
                    has_agent = any(a.function == "AGENTIVE" for a in applied)

                    # Agentive suffix turns a domain modifier (e.g. "dondurma", "hamsi", "kebap")
                    # into a concrete venue head ("dondurmacı", "hamsici", "kebapçı").
                    eff_role: HeadRole = root.head_role
                    if has_agent and eff_role == "DOMAIN_MODIFIER":
                        eff_role = "CONCRETE_HEAD"

                    senses: tuple[SenseHypothesis | None, ...] = (
                        root.senses if root.senses else (None,)
                    )
                    for sense in senses:
                        if sense is None:
                            sense_prior = 1.0
                        else:
                            sense_prior = sense.prior
                            if sense.required_pos != root.pos:
                                sense_prior *= 0.05

                        raw_score = morph_prob * econ_prior * sense_prior * func_prior_prod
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

        normalized: list[ScoredWordHypothesis] = []
        for hyp, raw_score in raw_scored:
            prob = raw_score / total
            normalized.append(replace(hyp, combined_word_prob=round(prob, 4)))

        normalized.sort(
            key=lambda h: (
                -h.combined_word_prob,
                -h.morphotactic_prob,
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


def _is_plausible_typo_match(a: str, b: str, *, root_len: int) -> bool:
    """High-precision Damerau-Levenshtein=1 check with keyboard-neighbor guard for short roots."""

    la, lb = len(a), len(b)
    if abs(la - lb) > 1 or a == b:
        return False

    # Substitution or adjacent transposition
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            pos = diffs[0]
            # For short roots (<=5 chars), require first-char match and keyboard adjacency
            # so distinct Turkish words like "Saraç"/"Saray" or "Çayla"/"Yayla" never collide.
            if root_len <= 5:
                if pos == 0:
                    return False
                c1, c2 = a[pos], b[pos]
                return c2 in _TR_QWERTY_NEIGHBORS.get(c1, frozenset())
            return pos > 0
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
                ):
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
            return direct

        recovered.sort(
            key=lambda h: (
                -h.combined_word_prob,
                -h.morphotactic_prob,
                len(h.segmentation.suffixes),
            )
        )
        return recovered


# ---------------------------------------------------------------------------
# Layer 3: Turkish Compound NP & Contextual Disambiguator
# ---------------------------------------------------------------------------

_COORDINATION_SPLIT_RE = re.compile(r"\s*(?:&|/|\+|\bve\b)\s*", re.IGNORECASE | re.UNICODE)
_TRAILING_ADDR_MARKERS = frozenset({"no", "kat", "blok", "daire", "apt"})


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

    def analyze_phrase(self, text: str) -> PhraseAnalysisResult:
        """Analyze a full POI name or short phrase across Layers 1 -> 4 -> 3."""

        raw_tokens = TOKEN_PATTERN.findall(text)
        if not raw_tokens:
            return PhraseAnalysisResult(raw_text=text, tokens=(), effective_head_index=None)

        norm_tokens = [normalize_label(t) for t in raw_tokens]
        clause_spans = self._detect_clause_spans(text, raw_tokens)

        # Run Layer 1 -> 2 (-> 4 if needed) per token
        hyps_per_token: list[list[ScoredWordHypothesis]] = [
            self.wrapper.process_word_with_fallback(tok) for tok in raw_tokens
        ]

        # Prepare mutable analysis slots
        token_roles: list[PhraseRole] = ["UNRESOLVED"] * len(raw_tokens)
        token_mults: list[float] = [1.0] * len(raw_tokens)
        token_reasons: list[str] = [""] * len(raw_tokens)
        selected_per_token: list[ScoredWordHypothesis | None] = [
            hyps[0] if hyps else None for hyps in hyps_per_token
        ]

        global_effective_head: int | None = None

        for c_start, c_end in clause_spans:
            # --- Step 1: Peel trailing legal shells & numeric address markers ---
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
                else:
                    break

            if eff_idx < c_start:
                continue
            global_effective_head = eff_idx

            # Run Step 4 contextual sense conditioning inside this clause
            head_sel_pre = selected_per_token[eff_idx]
            head_is_concrete = (
                head_sel_pre is not None
                and head_sel_pre.effective_head_role == "CONCRETE_HEAD"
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

            # --- Step 3A: Concrete Venue Head ---
            if head_role == "CONCRETE_HEAD":
                token_roles[eff_idx] = "PRIMARY_CONCRETE_HEAD"
                token_mults[eff_idx] = 1.04 if (head_sel and head_sel.has_possessive_3sg) else 1.0
                poss_note = " (iyelik/tamlanan eki teyitli)" if (head_sel and head_sel.has_possessive_3sg) else ""
                token_reasons[eff_idx] = (
                    f"Baskın somut mekân başı '{raw_tokens[eff_idx]}'{poss_note}"
                )
                for i in range(c_start, eff_idx):
                    sel_i = selected_per_token[i]
                    if sel_i is None:
                        token_roles[i] = "PROPER_MODIFIER"
                        token_mults[i] = 1.0
                        token_reasons[i] = "Özel ad / bilinmeyen tamlayan"
                        continue

                    if sel_i.sense is not None and sel_i.sense.sense_id.startswith("PROPER"):
                        token_roles[i] = "PROPER_MODIFIER"
                        token_mults[i] = 0.25
                        token_reasons[i] = (
                            f"Somut baş '{raw_tokens[eff_idx]}' önünde özel ad rolünde"
                        )
                        continue

                    left_cid = sel_i.sense.concept_id if sel_i.sense else None
                    if left_cid is None:
                        token_roles[i] = "PROPER_MODIFIER"
                        token_mults[i] = 1.0
                        token_reasons[i] = "Bağlamsal niteleyici"
                        continue

                    left_root_id = self.ontology_root_by_id.get(left_cid)
                    is_same_or_descendant = (
                        head_cid is not None
                        and (
                            left_cid == head_cid
                            or head_cid in self.ontology_ancestors_by_id.get(left_cid, ())
                            or left_cid in self.ontology_ancestors_by_id.get(head_cid, ())
                        )
                    )
                    if is_same_or_descendant or (
                        head_root_id is not None and left_root_id == head_root_id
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
                continue

            # --- Step 3B: Transparent Container Head ---
            if head_role == "CONTAINER_HEAD":
                left_domain_indices = [
                    i
                    for i in range(c_start, eff_idx)
                    if selected_per_token[i] is not None
                    and selected_per_token[i].sense is not None  # type: ignore[union-attr]
                    and selected_per_token[i].sense.concept_id is not None  # type: ignore[union-attr]
                    and not selected_per_token[i].sense.sense_id.startswith("PROPER")  # type: ignore[union-attr]
                    and selected_per_token[i].effective_head_role  # type: ignore[union-attr]
                    in {"DOMAIN_MODIFIER", "CONCRETE_HEAD"}
                ]
                if left_domain_indices:
                    dom_roots = {
                        self.ontology_root_by_id.get(
                            selected_per_token[i].sense.concept_id  # type: ignore[union-attr,arg-type]
                        )
                        for i in left_domain_indices
                    }
                    token_roles[eff_idx] = "TRANSPARENT_CONTAINER_HEAD"
                    if head_root_id is not None and head_root_id in dom_roots:
                        token_mults[eff_idx] = 1.0
                    else:
                        token_mults[eff_idx] = 0.40
                    token_reasons[eff_idx] = (
                        f"Saydam/taşıyıcı baş '{raw_tokens[eff_idx]}'; tür yetkisini sol alan tamlayanına devretti"
                    )
                    for i in range(c_start, eff_idx):
                        if i in left_domain_indices:
                            token_roles[i] = "GOVERNING_DOMAIN_MODIFIER"
                            token_mults[i] = 1.05
                            token_reasons[i] = (
                                f"Saydam baş '{raw_tokens[eff_idx]}' önündeki belirleyici alan tamlayanı (×1.05)"
                            )
                        else:
                            token_roles[i] = "PROPER_MODIFIER"
                            token_mults[i] = 1.0
                            token_reasons[i] = "Özel ad / yardımcı niteleyici"
                else:
                    token_roles[eff_idx] = "TRANSPARENT_CONTAINER_HEAD"
                    token_mults[eff_idx] = 1.0
                    token_reasons[eff_idx] = (
                        f"Saydam baş '{raw_tokens[eff_idx]}' (solunda alan tamlayanı yok; deyim/öncül geçerli)"
                    )
                    for i in range(c_start, eff_idx):
                        token_roles[i] = "PROPER_MODIFIER"
                        token_mults[i] = 1.0
                        token_reasons[i] = "Özel ad tamlayanı"
                continue

            # Fallback: head is DOMAIN_MODIFIER / UNKNOWN / PROPER
            for i in range(c_start, eff_idx + 1):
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

        # Assemble immutable PhraseTokenAnalysis & TokenSignalAdjustment lists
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

        return PhraseAnalysisResult(
            raw_text=text,
            tokens=tuple(analyses),
            effective_head_index=global_effective_head,
            clause_boundaries=tuple(clause_spans),
            candidate_signals=tuple(adjustments),
        )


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

_CONTAINER_HEAD_LEMMAS: frozenset[str] = frozenset(
    {
        "hizmet",
        "merkez",
        "salon",
        "tesis",
        "kurum",
        "ev",
        "yer",
        "ofis",
        "büro",
        "mağaza",
        "dükkan",
        "dükkân",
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
        "market",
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
        "tekstil",
        "giyim",
        "elektronik",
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
        "anadolu",
        "meslek",
        "sürücü",
        "spor",
        "fitness",
        "güzellik",
        "düğün",
        "konferans",
        "kültür",
        "sanat",
        "otomotiv",
        "petrol",
        "kargo",
        "tarım",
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


def _strip_inflectional_for_bootstrap(token: str) -> str:
    """Strip common Turkish possessive/plural endings when bootstrapping roots."""

    norm = normalize_label(token)
    if (
        norm in _EXPLICIT_CONCRETE_HEAD_LEMMAS
        or norm in _LEGAL_SHELL_LEMMAS
        or norm in _UNSTRIPPABLE_BOOTSTRAP_LEMMAS
    ):
        return norm
    if norm in _BOOTSTRAP_VOWEL_DROP_LEMMAS:
        return _BOOTSTRAP_VOWEL_DROP_LEMMAS[norm]
    if norm == "garı":
        return "gar"
    # Do not strip the final vowel of agentive nouns like "dondurmacı", "kebapçı", "hamsici"
    if len(norm) >= 5 and norm.endswith(("cı", "ci", "cu", "cü", "çı", "çi", "çu", "çü")):
        return norm
    # Guard compound plural/possessive endings so "evleri" / "odası" do not fall through to bare -ı/-i
    for long_suf in ("ları", "leri", "sı", "si", "su", "sü"):
        if norm.endswith(long_suf):
            if len(norm) - len(long_suf) >= 4:
                return norm[: -len(long_suf)]
            return norm
    for suf in ("ğı", "ği", "ğu", "ğü", "ı", "i", "u", "ü"):
        if norm.endswith(suf) and len(norm) - len(suf) >= 4:
            stem = norm[: -len(suf)]
            if suf in ("ğı", "ği", "ğu", "ğü"):
                return stem + "k"
            if stem[-1] in _UNLENITE_TAIL_MAP:
                unlenited = stem[:-1] + _UNLENITE_TAIL_MAP[stem[-1]]
                if (
                    unlenited in _EXPLICIT_CONCRETE_HEAD_LEMMAS
                    or unlenited in _DOMAIN_MODIFIER_LEMMAS
                ):
                    return unlenited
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

_ZEMBEREK_LINE_RE = re.compile(r"^([^\[]+?)(?:\s*\[(.*)\])?$")
_ZEMBEREK_SKIP_POS = frozenset({"Punc", "Dup"})


@lru_cache(maxsize=4)
def _parse_zemberek_dictionary_cached(path_str: str) -> tuple[RootEntry, ...]:
    """Parse Zemberek master-dictionary.dict once into pre-normalized RootEntry records."""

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

            # Zemberek convention: unannotated -mak/-mek entries are VERB infinitives;
            # nouns/adjectives ending in -mak/-mek (ekmek, parmak, sumak) carry explicit P:Noun/P:Adj.
            if not pos_tags and norm.endswith(("mak", "mek")) and len(norm) >= 5:
                stem = norm[:-3]
                pos: POS = "VERB"
            elif "Verb" in pos_tags:
                stem = norm
                pos = "VERB"
            elif "Adj" in pos_tags and "Noun" not in pos_tags:
                stem = norm
                pos = "ADJ"
            else:
                stem = norm
                pos = "NOUN"

            if len(stem) < 2:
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
                    head_role="DOMAIN_MODIFIER",
                    allow_voicing=allow_voicing,
                    allow_vowel_drop=allow_vowel_drop,
                    allow_doubling=allow_doubling,
                    inverse_harmony=inverse_harmony,
                )
            )

    return tuple(entries)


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

    for spec in specs:
        agentive_set = {normalize_label(s) for s in spec.agentive_stems if s.strip()}
        for kw in spec.keywords:
            toks = TOKEN_PATTERN.findall(kw)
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

            if lemma in _CONTAINER_HEAD_LEMMAS:
                role: HeadRole = "CONTAINER_HEAD"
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

    if include_turkish_dictionary and dictionary_path is not None:
        load_turkish_root_dictionary(lexicon, dictionary_path)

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
