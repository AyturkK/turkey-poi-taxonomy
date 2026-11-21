"""Morphosyntactic Paradigm Aggregation & Taxonomy Category Induction for Turkish POIs.

Unifies scattered morphological and syntactic realizations of the same underlying
domain concept across a POI corpus — e.g.:
  - Agentive possessive head: ``Antik Yalıkatı Dönercisi`` (``döner + -ci + -si``)
  - Agentive prefix title:    ``Dönerci Ahmet`` (``döner + -ci`` + Person)
  - Agentive bare head:       ``Meşhur Dönerci`` (Entity + ``döner + -ci``)
  - Venue-head compound:      ``Çarşı Döner Restoran`` (``döner`` + ``restoran``)
  - Shared-head coordination: ``Gündoğdu Döner ve İskender Salonu`` (``[döner ve iskender]`` + ``salon``)
  - Bare reinforcing head:    ``Gündoğdu Döner`` (only when backed by productive frames)

Instead of emitting over-specific instance names (``Dönerci Ahmet``, ``Antik Yalıkatı Dönercisi``)
or over-broad container/venue heads (``Restoran``, ``Salonu``, ``Evi``), the engine selects
the basic-level canonical concept (``Döner``, ``Kumpir``, ``Söğüş``, ``Seramik``, ``Perde``, ...)
and synthesizes a ready-for-expert-review taxonomy proposal (e.g. ``Restoranlar > Kumpirciler``,
``Kebap ve Et Restoranları > Söğüşçüler``, ``Mağazalar > Perdeciler``) using:
  1. Multi-frame morphosyntactic paradigm richness,
  2. Proper-entity instance diversity (proving category generality),
  3. Ontology-derived head-to-parent and agentive-to-parent distributions,
  4. Coordinated sibling parent transfer (``X ve Y + Head``),
  5. Pure Turkish morphophonological category-name generation (``-CI + -lAr`` or ``X + Head + -lAr + -(s)I``).
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from poi_classifier.concept_extraction.phrase import TOKEN_PATTERN
from poi_classifier.domain.turkish_morphosyntax import (
    _MODIFIER_SEMANTIC_ROLES,
    CompoundNPAndContextResolver,
    PhraseAnalysisResult,
    PhraseTokenAnalysis,
    ScoredWordHypothesis,
    _ascii_fold,
    _is_toponym_token,
    _strip_inflectional_for_bootstrap,
)
from poi_classifier.domain.turkiye_ontology import OntologyConceptSpec
from poi_classifier.models import POI
from poi_classifier.text import normalize_label

ConceptFrameType = Literal[
    "AGENTIVE_POSSESSIVE_HEAD",
    "AGENTIVE_PREFIX_TITLE",
    "AGENTIVE_BARE_HEAD",
    "COMPOUND_MODIFIER_HEAD",
    "COORDINATED_MODIFIER_HEAD",
    "BARE_SPECIALTY_HEAD",
]

FRAME_LABELS_TR: dict[ConceptFrameType, str] = {
    "AGENTIVE_POSSESSIVE_HEAD": "Uzmanlık + İyelik Başı (X + -CI + -(s)I)",
    "AGENTIVE_PREFIX_TITLE": "Uzmanlık Ön-Ünvanı (X + -CI + Kişi/Ad)",
    "AGENTIVE_BARE_HEAD": "Yalın Uzmanlık Başı (Özel Ad + X + -CI)",
    "COMPOUND_MODIFIER_HEAD": "Odaklı Mekân Tamlaması (X + Mekân Başı)",
    "COORDINATED_MODIFIER_HEAD": "Eşgüdümlü Tamlama (X ve Y + Mekân Başı)",
    "BARE_SPECIALTY_HEAD": "Yalın Kavram Başı (Özel Ad + X)",
}

TaxonomyAction = Literal[
    "create_new_subcategory",
    "reinforce_existing_category",
    "review_domain_concept",
]

TAXONOMY_ACTION_LABELS_TR: dict[TaxonomyAction, str] = {
    "create_new_subcategory": "Yeni Alt Kategori Oluştur",
    "reinforce_existing_category": "Mevcut Kategoriyi Zenginleştir",
    "review_domain_concept": "Alan Kavramı Olarak İncele",
}

_BACK_VOWELS = frozenset("aıou")
_FRONT_VOWELS = frozenset("eiöü")
_ALL_VOWELS = _BACK_VOWELS | _FRONT_VOWELS
_VOICELESS_CONSONANTS = frozenset("fstkçşhp")

# Generic evaluative/positional adjectives & non-domain modifiers that should never
# become standalone POI subcategories on their own.
_NON_CONCEPT_GENERIC_MODIFIERS: frozenset[str] = frozenset(
    {
        "meşhur",
        "tarihi",
        "antik",
        "yeni",
        "eski",
        "büyük",
        "küçük",
        "özel",
        "genel",
        "merkez",
        "merkezi",
        "ana",
        "ilk",
        "son",
        "modern",
        "klasik",
        "lüks",
        "has",
        "öz",
        "gerçek",
        "doğal",
        "taze",
        "sıcak",
        "soğuk",
        "lezzet",
        "lezzetli",
        "ucuz",
        "ekonomik",
        "aile",
        "halk",
        "şehir",
        "çarşı",
        "sahil",
        "cadde",
        "köşe",
        "meydan",
        "mahalle",
        "köy",
        "ilçe",
        "il",
        "belediye",
        "devlet",
        "milli",
        "ulusal",
        "yerel",
        "bölge",
        "bölgesel",
        "kardeş",
        "kardeşler",
        "usta",
        "efendi",
        "hanım",
        "bey",
        "baba",
        "anne",
        "dede",
        "dayı",
        "amca",
        "abla",
        "abi",
        "oğlu",
        "oğulları",
        "sultan",
        "paşa",
        "pasa",
        "hacı",
        "haci",
        "gazi",
        "şehit",
        "sehit",
        "hazreti",
        "hatun",
        "ağa",
        "aga",
        "ticari",
        "ticaret",
        "sanayi",
        "hizmet",
        "işletme",
        "bakım",
        "onarım",
        "destek",
        "kontrol",
        "yönetim",
        "danışma",
        "grup",
        "şube",
        "numara",
    }
)

# Venue/container head lemmas whose presence on the right edge signals a POI venue
# even when not explicitly marked CONCRETE_HEAD in the seed ontology.
_PRODUCTIVE_VENUE_HEAD_FALLBACKS: dict[str, str] = {
    "restoran": "food.restaurants",
    "lokanta": "food.restaurants",
    "sofra": "food.restaurants",
    "mutfak": "food.restaurants",
    "kafe": "food.cafe",
    "kahvehane": "food.cafe",
    "kıraathane": "food.cafe",
    "pastane": "food.bakery_dessert",
    "fırın": "food.bakery_dessert",
    "atölye": "services.business",
    "fabrika": "services.business",
    "imalathane": "services.business",
    "tesis": "services.business",
    "mağaza": "retail.stores",
    "dükkan": "retail.stores",
    "dükkân": "retail.stores",
    "market": "retail.grocery",
    "pazar": "retail.grocery",
    "servis": "services.automotive",
    "tamirhane": "services.automotive",
    "stüdyo": "sports_outdoors.facilities",
    "saha": "sports_outdoors.facilities",
    "kort": "sports_outdoors.facilities",
    "klinik": "health.clinics",
    "poliklinik": "health.clinics",
    "hastane": "health.hospitals",
    "galeri": "culture.arts",
    "müze": "culture.heritage",
    "okul": "education.schools",
    "kurs": "education.courses",
    "otel": "lodging.hotels",
    "pansiyon": "lodging.pensions",
}

# Broad container heads that signal a venue frame ("X Evi", "X Salonu", "X Merkezi")
# while remaining domain-ambiguous on their own (lower parent-vote weight than specific heads).
_AMBIGUOUS_CONTAINER_HEADS: frozenset[str] = frozenset(
    {
        "ev",
        "salon",
        "yer",
        "merkez",
        "hizmet",
        "dünya",
        "bahçe",
        "ocak",
        "saray",
        "konak",
        "köşk",
        "han",
        "galeri",
        "ofis",
        "büro",
        "acente",
        "acentelik",
        "bina",
        "kompleks",
    }
)

# Closed-class Turkish & international function words + apostrophe-split genitive clitics
# (never standalone concepts, modifiers, or proper entities).
CLOSED_CLASS_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "ve",
        "ile",
        "veya",
        "ya",
        "da",
        "de",
        "ki",
        "bu",
        "şu",
        "bir",
        "bi",
        "en",
        "için",
        "icin",
        "gibi",
        "nın",
        "nin",
        "nun",
        "nün",
        "ın",
        "in",
        "un",
        "ün",
        "the",
        "and",
        "of",
        "by",
        "la",
        "le",
        "el",
        "al",
        "di",
        "on",
        "at",
        "to",
        "for",
        "an",
        "a",
        "no",
    }
)
_CLOSED_CLASS_FOLD: frozenset[str] = frozenset(
    _ascii_fold(w) for w in CLOSED_CLASS_FUNCTION_WORDS
)
_NON_CONCEPT_GENERIC_MODIFIERS_FOLD: frozenset[str] = frozenset(
    _ascii_fold(w) for w in _NON_CONCEPT_GENERIC_MODIFIERS
)
_AMBIGUOUS_CONTAINER_HEADS_FOLD: frozenset[str] = frozenset(
    _ascii_fold(w) for w in _AMBIGUOUS_CONTAINER_HEADS
)

# Unadapted foreign English head spellings that should NOT take Turkish '-lAr + -(s)I' suffixes
# (e.g. keep "Hair Design" / "Pilates Studio" instead of awkward "Hair Designleri").
_UNADAPTED_FOREIGN_HEADS: frozenset[str] = frozenset(
    {
        "design",
        "studio",
        "restaurant",
        "shop",
        "center",
        "centre",
        "club",
        "lounge",
        "house",
        "barber",
        "beauty",
        "care",
        "car",
        "store",
        "clinic",
        "coffee",
        "cafe",
        "hotel",
        "plaza",
        "mall",
    }
)

_LATIN_TURKISH_RE = re.compile(r"^[A-Za-zÇĞİÖŞÜçğıöşüÂÎÛâîû0-9\-'\s\.]+$")
_AGENTIVE_SURFACE_ENDINGS = ("ci", "cı", "cu", "cü", "çi", "çı", "çu", "çü")
_LIK_LENITION_FIX = {"liğ": "lik", "lığ": "lık", "luğ": "luk", "lüğ": "lük"}


def is_latin_turkish_text(text: str) -> bool:
    """Return True if text uses only Turkish/Latin characters (filters OSM non-Latin noise)."""
    return bool(text) and bool(_LATIN_TURKISH_RE.match(text))


def _preserve_derived_concept_lemma(sel: ScoredWordHypothesis) -> str:
    """Preserve Turkish derived nominal concept stems:
      - ``VERB + -mA`` verbal nouns / gerunds (e.g. ``dinlen + -me -> dinlenme``,
        ``konakla + -ma -> konaklama``, ``kapla + -ma -> kaplama``)
      - ``NOUN/ADJ + -lIk`` (e.g. ``temiz + -lik -> temizlik``, ``acente + -lik -> acentelik``)
      - ``NOUN + -CI + -lIk`` (e.g. ``ara + -cı + -lık -> aracılık``, ``sigorta + -cı + -lık -> sigortacılık``)
    """
    base = sel.root_entry.lemma
    if not sel.applied_suffixes:
        return base
    first_suf = sel.applied_suffixes[0]
    # 1a. VERB + -mA verbal noun (never strip to imperative verb stem like "Dinlen Tesisleri")
    if sel.root_entry.pos == "VERB" and first_suf.surface in {"ma", "me"}:
        return f"{base}{first_suf.surface}"
    # 1b. NOUN/ADJ + -lIk (temiz + -lik -> temizlik; acente + -lik -> acentelik; mimar + -lık -> mimarlık)
    if first_suf.function == "NESS_ABSTRACTION":
        surf = _LIK_LENITION_FIX.get(first_suf.surface, first_suf.surface)
        return f"{base}{surf}"
    # 2-step: NOUN + -CI + -lIk (ara + -cı + -lık -> aracılık; sigorta + -cı + -lık -> sigortacılık;
    # otel + -ci + -lik -> otelcilik; hayvancılık; bankacılık)
    if (
        len(sel.applied_suffixes) >= 2
        and first_suf.function == "AGENTIVE"
        and sel.applied_suffixes[1].function == "NESS_ABSTRACTION"
    ):
        surf2 = _LIK_LENITION_FIX.get(
            sel.applied_suffixes[1].surface, sel.applied_suffixes[1].surface
        )
        return f"{base}{first_suf.surface}{surf2}"
    return base


def _turkish_capitalize(word: str) -> str:
    if not word:
        return word
    first = "İ" if word[0] == "i" else ("I" if word[0] == "ı" else word[0].upper())
    return first + word[1:]


def _turkish_title(phrase: str) -> str:
    return " ".join(_turkish_capitalize(w) for w in phrase.split() if w)


def _last_vowel(word: str) -> str:
    for ch in reversed(word):
        if ch in _ALL_VOWELS:
            return ch
    return "e"


def _inflect_turkish_agentive_singular(lemma: str) -> str:
    """Generate regular Turkish agentive noun ``lemma + -CI`` (e.g. döner->dönerci, söğüş->söğüşçü)."""
    norm = normalize_label(lemma)
    if not norm:
        return lemma
    if any(norm.endswith(end) for end in _AGENTIVE_SURFACE_ENDINGS) and len(norm) >= 5:
        return norm
    lv = _last_vowel(norm)
    vowel_map = {
        "a": "ı",
        "ı": "ı",
        "e": "i",
        "i": "i",
        "o": "u",
        "u": "u",
        "ö": "ü",
        "ü": "ü",
    }
    init_c = "ç" if norm[-1] in _VOICELESS_CONSONANTS else "c"
    return f"{norm}{init_c}{vowel_map.get(lv, 'i')}"


def _inflect_turkish_agentive_plural(lemma: str) -> str:
    """Generate plural specialist category label ``lemma + -CI + -lAr`` (e.g. Dönerciler, Söğüşçüler)."""
    sing = _inflect_turkish_agentive_singular(lemma)
    lv = _last_vowel(sing)
    plural = "lar" if lv in _BACK_VOWELS else "ler"
    return _turkish_capitalize(f"{sing}{plural}")


_TURKISH_ACRONYM_HEADS: frozenset[str] = frozenset({"atm", "avm", "asm", "ptt", "sgk", "kyk"})
# Unadapted foreign concrete head nouns that should NOT be extracted as standalone concept modifiers
# (e.g. prevent "Car -> Car Care" from "Rent A Car" + "Car Rentals", while keeping "Hair Design", "Beauty").
_FOREIGN_NON_MODIFIER_HEADS: frozenset[str] = frozenset(
    {
        "car",
        "center",
        "centre",
        "studio",
        "club",
        "hotel",
        "shop",
        "store",
        "clinic",
        "cafe",
        "restaurant",
        "mall",
        "plaza",
        "house",
        "lounge",
    }
)
_OBLIQUE_CASE_FUNCTIONS: frozenset[str] = frozenset(
    {"DATIVE", "ABLATIVE", "LOCATIVE", "GENITIVE", "ACCUSATIVE"}
)


def _inflect_turkish_head_plural_possessive(
    head_lemma: str,
    *,
    inverse_harmony: bool = False,
) -> str:
    """Generate ``head + -lAr + -(s)I`` (e.g. restoran->Restoranları, atölye->Atölyeleri).

    Applies TDK orthography & letter-reading vowel harmony for Turkish acronyms (e.g.
    ``atm`` -> ``ATM'leri``, ``avm`` -> ``AVM'leri``), respects Turkish inverse vowel harmony
    (palatalized final /l/ loanwords such as ``mamul`` -> ``Mamulleri``, ``saat`` -> ``Saatleri``,
    ``alkol`` -> ``Alkolleri``), keeps unadapted foreign English head spellings uninflected
    (e.g. 'Design', 'Studio', 'Restaurant'), and avoids double-inflecting already plural-possessive
    forms (e.g. 'Evleri').
    """
    norm = normalize_label(head_lemma)
    if not norm:
        return head_lemma
    if norm in _TURKISH_ACRONYM_HEADS:
        return f"{norm.upper()}'leri"
    if norm in _UNADAPTED_FOREIGN_HEADS or any(ch in "wxq" for ch in norm):
        return _turkish_capitalize(norm)
    if len(norm) >= 6 and norm.endswith(("ları", "leri")):
        return _turkish_capitalize(norm)
    if inverse_harmony:
        return _turkish_capitalize(f"{norm}leri")
    lv = _last_vowel(norm)
    if lv in _BACK_VOWELS:
        return _turkish_capitalize(f"{norm}ları")
    return _turkish_capitalize(f"{norm}leri")


def _slugify_concept_id_segment(lemma: str) -> str:
    folded = _ascii_fold(normalize_label(lemma))
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in folded).strip("_")
    return cleaned or "concept"


@dataclass(frozen=True)
class ConceptFrameOccurrence:
    """One morphosyntactic realization of a concept lemma inside a single POI."""

    poi_id: str
    poi_name: str
    concept_lemma: str
    frame_type: ConceptFrameType
    surface_form: str
    venue_head_lemma: str | None = None
    coordinated_sibling: str | None = None
    instance_context: str | None = None
    idiomatic_concept_id: str | None = None
    immediate_left_token: str | None = None
    immediate_left_is_noun: bool = False


@dataclass(frozen=True)
class InducedConceptCategoryProposal:
    """Unified semantic concept & taxonomy-category proposal induced from a POI corpus."""

    concept_lemma: str
    canonical_concept_label: str
    support: int
    paradigm_richness: int
    observed_frames: tuple[ConceptFrameType, ...]
    observed_frame_labels_tr: tuple[str, ...]
    has_agentive_specialization: bool
    agentive_surfaces: tuple[str, ...]
    focused_venue_heads: tuple[str, ...]
    compound_surfaces: tuple[str, ...]
    coordinated_siblings: tuple[str, ...]
    distinct_instance_count: int
    instance_contexts: tuple[str, ...]
    sample_pois: tuple[str, ...]
    taxonomy_action: TaxonomyAction
    taxonomy_action_label_tr: str
    proposed_concept_id: str
    proposed_category_label: str
    suggested_parent_id: str | None
    suggested_parent_label: str | None
    alternative_parent_labels: tuple[str, ...]
    existing_concept_id: str | None
    existing_category_label: str | None
    suggested_keywords: tuple[str, ...]
    suggested_agentive_stems: tuple[str, ...]
    confidence: float
    knowledge_summary: str
    granularity_rationale: str
    parent_induction_evidence: tuple[str, ...]
    expert_review_note: str


class TurkishConceptInductionEngine:
    """Mine unified basic-level Turkish concepts across morphosyntactic frames and induce categories."""

    def __init__(
        self,
        *,
        specs: Sequence[OntologyConceptSpec],
        resolver: CompoundNPAndContextResolver,
    ) -> None:
        self.specs = tuple(specs)
        self.specs_by_id: dict[str, OntologyConceptSpec] = {s.id: s for s in self.specs}
        self.resolver = resolver
        self._build_ontology_priors()

    def _level2_parent(self, cid: str) -> str:
        parts = cid.split(".")
        if len(parts) >= 2 and ".".join(parts[:2]) in self.specs_by_id:
            return ".".join(parts[:2])
        return cid

    @staticmethod
    def _root_domain(cid: str) -> str:
        return cid.split(".")[0] if cid else ""

    def _build_ontology_priors(self) -> None:
        """Derive head->parent, entropy, compound-pair & modifier->spec indices directly from specs."""
        self._head_parent_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._head_root_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._head_domain_entropy: dict[str, float] = {}
        self._agentive_parent_counts: Counter[str] = Counter()
        self._lemma_to_specs: dict[str, list[OntologyConceptSpec]] = defaultdict(list)
        self._attr_lemma_to_specs: dict[str, list[OntologyConceptSpec]] = defaultdict(list)
        self._label_lemma_to_specs: dict[str, list[OntologyConceptSpec]] = defaultdict(list)
        self._compound_mod_to_specs: dict[str, list[OntologyConceptSpec]] = defaultdict(list)
        self._compound_pair_to_specs: dict[tuple[str, str], list[OntologyConceptSpec]] = defaultdict(list)
        self._compound_pair_fold_to_specs: dict[tuple[str, str], list[OntologyConceptSpec]] = defaultdict(list)
        self._multiword_phrase_to_specs: dict[tuple[str, ...], list[OntologyConceptSpec]] = defaultdict(list)
        self._multiword_phrase_fold_to_specs: dict[tuple[str, ...], list[OntologyConceptSpec]] = defaultdict(list)
        self._agentive_stem_to_specs: dict[str, list[OntologyConceptSpec]] = defaultdict(list)
        self._agentive_stem_folded_to_specs: dict[str, list[OntologyConceptSpec]] = defaultdict(list)

        for spec in self.specs:
            p2 = self._level2_parent(spec.id)
            r_dom = self._root_domain(spec.id)
            # Index ontology category label words (e.g. "Eğitim" -> education, "Sağlık" -> health)
            for lbl_tok in TOKEN_PATTERN.findall(spec.label):
                norm_l = normalize_label(lbl_tok)
                if norm_l and len(norm_l) >= 4 and norm_l not in CLOSED_CLASS_FUNCTION_WORDS:
                    self._label_lemma_to_specs[norm_l].append(spec)
                    stripped_l = _strip_inflectional_for_bootstrap(lbl_tok)
                    if stripped_l and len(stripped_l) >= 4 and stripped_l != norm_l:
                        self._label_lemma_to_specs[stripped_l].append(spec)

            for stem in spec.agentive_stems:
                norm_s = normalize_label(stem)
                if norm_s:
                    self._agentive_stem_to_specs[norm_s].append(spec)
                    self._agentive_stem_folded_to_specs[_ascii_fold(norm_s)].append(spec)
                    self._agentive_parent_counts[p2] += 1
            for attr_kw in spec.attribute_keywords:
                toks = TOKEN_PATTERN.findall(attr_kw)
                if len(toks) == 1:
                    norm_a = normalize_label(toks[0])
                    if norm_a:
                        self._attr_lemma_to_specs[norm_a].append(spec)
            for kw in spec.keywords:
                toks = TOKEN_PATTERN.findall(kw)
                if not toks:
                    continue
                if len(toks) == 1:
                    single = _strip_inflectional_for_bootstrap(toks[0])
                    if single:
                        self._lemma_to_specs[single].append(spec)
                    norm_kw = normalize_label(toks[0])
                    if norm_kw and norm_kw != single:
                        self._lemma_to_specs[norm_kw].append(spec)
                else:
                    stripped_seq = tuple(_strip_inflectional_for_bootstrap(t) for t in toks)
                    head_h = stripped_seq[-1]
                    # Do NOT learn generic venue-head priors from depth-4 corporate brand leaves
                    # (e.g. "yapı kredi" -> banks.yapikredi must not turn "kredi" into a venue head!).
                    is_depth4_brand = spec.id.count(".") >= 3 and spec.id.startswith(
                        "services.finance_legal.banks."
                    )
                    if head_h and not is_depth4_brand:
                        self._head_parent_counts[head_h][p2] += 1
                        if r_dom:
                            self._head_root_counts[head_h][r_dom] += 1
                    # Index full multi-word ontology phrase & (modifier, head) pair
                    if all(stripped_seq):
                        self._multiword_phrase_to_specs[stripped_seq].append(spec)
                        self._multiword_phrase_fold_to_specs[
                            tuple(_ascii_fold(t) for t in stripped_seq)
                        ].append(spec)
                        if len(stripped_seq) == 2:
                            pair_key = (stripped_seq[0], stripped_seq[1])
                            self._compound_pair_to_specs[pair_key].append(spec)
                            self._compound_pair_fold_to_specs[
                                (_ascii_fold(pair_key[0]), _ascii_fold(pair_key[1]))
                            ].append(spec)
                    # Also index modifier before transparent container heads
                    if head_h in _AMBIGUOUS_CONTAINER_HEADS:
                        mod_m = stripped_seq[-2]
                        if mod_m and len(mod_m) >= 3 and mod_m not in CLOSED_CLASS_FUNCTION_WORDS:
                            self._compound_mod_to_specs[mod_m].append(spec)

        # Incorporate lexicon senses for single-word venue heads (e.g. "atölye", "stüdyo")
        for head_h, fallback_parent in _PRODUCTIVE_VENUE_HEAD_FALLBACKS.items():
            if not self._head_parent_counts[head_h] and fallback_parent in self.specs_by_id:
                self._head_parent_counts[head_h][fallback_parent] += 1
                self._head_root_counts[head_h][self._root_domain(fallback_parent)] += 1

        # Compute information-theoretic Shannon Entropy H(root_domain | head) in bits:
        # heads distributed across >= 3 disjoint root domains (H >= 1.15 bits) are automatically
        # recognized as transparent containers even if not listed statically!
        for head_h, r_counts in self._head_root_counts.items():
            total_r = sum(r_counts.values())
            if total_r <= 0:
                continue
            entropy = -sum(
                (cnt / total_r) * math.log2(cnt / total_r)
                for cnt in r_counts.values()
                if cnt > 0
            )
            self._head_domain_entropy[head_h] = entropy

    def _is_transparent_container_head(self, head_lemma: str) -> bool:
        """Return True if head is either a static container head or empirically high-entropy (H >= 1.15 bits)."""
        if head_lemma in _AMBIGUOUS_CONTAINER_HEADS or _ascii_fold(head_lemma) in _AMBIGUOUS_CONTAINER_HEADS_FOLD:
            return True
        r_counts = self._head_root_counts.get(head_lemma)
        if r_counts and len(r_counts) >= 3 and self._head_domain_entropy.get(head_lemma, 0.0) >= 1.15:
            return True
        return False

    def _lookup_compound_specs(
        self,
        lemma: str,
        head_lemma: str | None = None,
    ) -> list[OntologyConceptSpec]:
        """Lookup ontology specs matching a multi-word ``(lemma, head_lemma)`` or phrase directly."""
        parts = tuple(_strip_inflectional_for_bootstrap(w) for w in lemma.split() if w)
        hits: list[OntologyConceptSpec] = []
        if head_lemma:
            h_clean = _strip_inflectional_for_bootstrap(head_lemma)
            if len(parts) == 1:
                p0 = parts[0]
                hits.extend(self._compound_pair_to_specs.get((p0, h_clean), ()))
                if not hits:
                    hits.extend(
                        self._compound_pair_fold_to_specs.get(
                            (_ascii_fold(p0), _ascii_fold(h_clean)), ()
                        )
                    )
            if parts:
                full_seq = parts if parts[-1] == h_clean else (*parts, h_clean)
                hits.extend(self._multiword_phrase_to_specs.get(full_seq, ()))
                if not hits:
                    hits.extend(
                        self._multiword_phrase_fold_to_specs.get(
                            tuple(_ascii_fold(x) for x in full_seq), ()
                        )
                    )
        if len(parts) >= 2:
            hits.extend(self._multiword_phrase_to_specs.get(parts, ()))
            if not hits:
                hits.extend(
                    self._multiword_phrase_fold_to_specs.get(
                        tuple(_ascii_fold(x) for x in parts), ()
                    )
                )
        # Deduplicate preserving order
        seen_ids: set[str] = set()
        unique: list[OntologyConceptSpec] = []
        for s in hits:
            if s.id not in seen_ids:
                seen_ids.add(s.id)
                unique.append(s)
        return unique

    # ------------------------------------------------------------------
    # Step 1: Morphosyntactic Frame Extraction per POI
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_agentive_hypothesis(
        token: PhraseTokenAnalysis,
    ) -> ScoredWordHypothesis | None:
        """Return a non-plural, non-abstract agentive ``-CI`` hypothesis.

        Excludes plural family/place names (``-CI + -lAr`` like ``Saççılar``),
        abstract activity/industry nouns (``-CI + -lIk`` like ``Binicilik``,
        ``Okçuluk``, ``Bankacılık``), and lexicalized adjectives (``Yabancı``).
        """
        if not is_latin_turkish_text(token.raw_token):
            return None

        def _is_disqualified(h: ScoredWordHypothesis) -> bool:
            return any(
                a.function
                in {
                    "PLURAL",
                    "NESS_ABSTRACTION",
                    "GENITIVE",
                    "LOCATIVE",
                    "ABLATIVE",
                    "DATIVE",
                    "ACCUSATIVE",
                }
                for a in h.applied_suffixes
            )

        sel = token.selected_hypothesis
        if sel is not None:
            # Lexicalized adjectives (e.g. "yabancı") are NOT agentive specialists
            if sel.effective_pos == "ADJ" and not sel.has_agentive:
                return None
            if (
                sel.has_agentive
                and sel.morphotactic_prob >= 0.60
                and not _is_disqualified(sel)
            ):
                return sel
        # Handle lexicalized entries like "künefeci" / "tatlıcı" whose 2nd hypothesis is "künefe + -ci"
        if sel is not None and any(
            sel.root_entry.lemma.endswith(end) for end in _AGENTIVE_SURFACE_ENDINGS
        ):
            for h in token.hypotheses:
                if (
                    h.has_agentive
                    and not _is_disqualified(h)
                    and h.morphotactic_prob >= 0.75
                    and len(h.root_entry.lemma) >= 3
                    and h.root_entry.pos == "NOUN"
                    and not h.segmentation.is_typo_corrected
                ):
                    return h
        return None

    def _is_product_specialty_lemma(self, lemma: str) -> bool:
        """Return True if ``lemma`` (or its ASCII-folded variant) is an agentive product/food stem."""
        norm = normalize_label(lemma)
        folded = _ascii_fold(norm)
        return (
            (norm in self._agentive_stem_to_specs or folded in self._agentive_stem_folded_to_specs)
            and norm not in _PRODUCTIVE_VENUE_HEAD_FALLBACKS
            and folded not in _AMBIGUOUS_CONTAINER_HEADS_FOLD
        )

    def _is_venue_head_token(self, token: PhraseTokenAnalysis) -> tuple[bool, str | None]:
        """Return (is_venue_head, head_lemma) for a genuine right-edge establishment head token.

        Excludes bare product/food specialties (e.g. 'köfte'/'kofte', 'dürüm', 'lahmacun') that take
        ``-CI`` to form a venue, preventing product+product pairs like 'Kokoreç Köfte' or
        'Döner Dürüm' from misclassifying one dish as a venue head.
        """
        if not is_latin_turkish_text(token.raw_token):
            return False, None
        sel = token.selected_hypothesis
        # Prefer an explicit venue-head hypothesis among high-probability morphosyntactic
        # candidates (e.g. "Servisi" -> "servis + -i" over tree homograph "servi + -si").
        for h in token.hypotheses:
            if h.morphotactic_prob < 0.70 or h.combined_word_prob < 0.10:
                continue
            if h.effective_head_role in {"ADDRESS_HEAD", "LEGAL_SHELL"}:
                continue
            # Oblique case-inflected forms without 3sg possessive ("eve" = ev + -e [DATIVE],
            # "evden" = ev + -den [ABLATIVE]) are adverbials, NEVER right-edge POI venue heads!
            if not h.has_possessive_3sg and any(
                a.function in _OBLIQUE_CASE_FUNCTIONS for a in h.applied_suffixes
            ):
                continue
            h_lem = _preserve_derived_concept_lemma(h)
            if _is_toponym_token(token.normalized_token, h):
                continue
            if not h.has_agentive and self._is_product_specialty_lemma(h_lem):
                continue
            if (
                h.effective_head_role in {"CONCRETE_HEAD", "POLYMORPHIC_COMMERCIAL", "CONTAINER_HEAD"}
                or h_lem in _PRODUCTIVE_VENUE_HEAD_FALLBACKS
                or _ascii_fold(h_lem) in _AMBIGUOUS_CONTAINER_HEADS_FOLD
            ):
                return True, h_lem

        if sel is not None:
            if sel.effective_head_role in {"ADDRESS_HEAD", "LEGAL_SHELL"}:
                return False, None
            if not sel.has_possessive_3sg and any(
                a.function in _OBLIQUE_CASE_FUNCTIONS for a in sel.applied_suffixes
            ):
                return False, None
            lemma = _preserve_derived_concept_lemma(sel)
            if _is_toponym_token(token.normalized_token, sel):
                return False, None
            if not sel.has_agentive and self._is_product_specialty_lemma(lemma):
                return False, None
            if sel.has_possessive_3sg and sel.root_entry.pos == "NOUN":
                if (
                    lemma in self._head_parent_counts
                    or (
                        sel.sense is not None
                        and sel.sense.concept_id is not None
                        and not sel.sense.sense_id.startswith("PROPER")
                    )
                ):
                    return True, lemma
        norm = token.normalized_token
        if self._is_product_specialty_lemma(norm):
            return False, None
        if norm in _PRODUCTIVE_VENUE_HEAD_FALLBACKS:
            return True, norm
        return False, None

    def _is_valid_concept_candidate_token(
        self,
        token: PhraseTokenAnalysis,
        *,
        allow_oov_modifier: bool = True,
        min_lemma_len: int = 3,
        venue_head_lemma: str | None = None,
    ) -> tuple[bool, str]:
        """Filter out non-Latin tokens, function words, apostrophe clitics, surnames, toponyms & container heads."""
        if not is_latin_turkish_text(token.raw_token):
            return False, ""
        norm = token.normalized_token
        folded_norm = _ascii_fold(norm)
        if (
            not norm
            or len(norm) < min_lemma_len
            or norm.isdigit()
            or norm in CLOSED_CLASS_FUNCTION_WORDS
            or folded_norm in _CLOSED_CLASS_FOLD
        ):
            return False, ""
        sel = token.selected_hypothesis
        if token.phrase_role in {
            "HONORIFIC_TITLE",
            "LOCATION_QUALIFIER",
            "PEELED_LEGAL_SHELL",
            "ADDRESS_HEAD",
            "SPATIAL_LANDMARK",
            "SPATIAL_RELATOR",
            "COORDINATOR_CONJ",
            "INSTRUMENTAL_ADJUNCT",
        }:
            return False, ""
        if _is_toponym_token(norm, sel):
            return False, ""

        if sel is not None:
            # Plural agentive surname guard ("Saççılar Yaylası", "Demirciler Mobilya"):
            # a plural -CI + -lAr token modifying another head is a family/place name, not a concept stem.
            if sel.has_agentive and any(
                a.function == "PLURAL" for a in sel.applied_suffixes
            ):
                return False, ""
            # Oblique case-inflected or pure adverbial tokens ("evden", "eve", "kapıdan", "burada")
            # are NEVER standalone POI domain concept stems!
            if sel.effective_pos == "ADV" or (
                not sel.has_possessive_3sg
                and any(a.function in _OBLIQUE_CASE_FUNCTIONS for a in sel.applied_suffixes)
            ):
                return False, ""
            lemma = _preserve_derived_concept_lemma(sel)
            folded_lem = _ascii_fold(lemma)
            if len(lemma) < min_lemma_len or lemma in CLOSED_CLASS_FUNCTION_WORDS or folded_lem in _CLOSED_CLASS_FOLD:
                return False, ""
            if (
                lemma in _NON_CONCEPT_GENERIC_MODIFIERS
                or norm in _NON_CONCEPT_GENERIC_MODIFIERS
                or folded_lem in _NON_CONCEPT_GENERIC_MODIFIERS_FOLD
                or folded_norm in _NON_CONCEPT_GENERIC_MODIFIERS_FOLD
                or lemma in _FOREIGN_NON_MODIFIER_HEADS
                or norm in _FOREIGN_NON_MODIFIER_HEADS
            ):
                return False, ""
            if sel.effective_head_role in {"CONTAINER_HEAD", "ADDRESS_HEAD", "LEGAL_SHELL"}:
                return False, ""
            if (
                lemma in _AMBIGUOUS_CONTAINER_HEADS
                or folded_lem in _AMBIGUOUS_CONTAINER_HEADS_FOLD
                or lemma in _PRODUCTIVE_VENUE_HEAD_FALLBACKS
            ):
                # Venue heads define parent categories, not specialized modifiers
                return False, ""
            # Reject descriptive/color adjectives (Zemberek primary POS = ADJ, e.g. 'mavi', 'kırmızı',
            # 'serbest', 'pratik') unless they carry an explicit ontology sense or form a registered
            # ontology compound with the venue head (e.g. 'erkek kuaför', 'kuru temizleme').
            if sel.effective_pos == "ADJ" and lemma == sel.root_entry.lemma:
                has_ont_sense = bool(
                    sel.sense is not None and sel.sense.concept_id is not None
                )
                forms_known_comp = bool(
                    venue_head_lemma and self._lookup_compound_specs(lemma, venue_head_lemma)
                )
                if not has_ont_sense and not forms_known_comp:
                    return False, ""
            if sel.sense is not None and sel.sense.sense_id.startswith("PROPER"):
                return False, ""
            return True, lemma

        if not allow_oov_modifier:
            return False, ""
        if norm in _NON_CONCEPT_GENERIC_MODIFIERS or folded_norm in _NON_CONCEPT_GENERIC_MODIFIERS_FOLD:
            return False, ""
        return True, norm

    @staticmethod
    def _format_instance_span(tokens: Sequence[PhraseTokenAnalysis], start: int, end: int) -> str | None:
        if end <= start:
            return None
        parts = [
            tokens[k].raw_token
            for k in range(start, end)
            if tokens[k].normalized_token not in {"ve", "&"}
            and tokens[k].phrase_role != "PEELED_LEGAL_SHELL"
        ]
        return " ".join(parts) if parts else None

    def _extract_poi_frames(
        self,
        poi: POI,
        analysis: PhraseAnalysisResult,
    ) -> list[ConceptFrameOccurrence]:
        """Extract all morphosyntactic concept frames present in a single analyzed POI."""
        raw_name = poi.name.strip()
        # Reject full-POI non-Latin / mixed-script bilingual noise (e.g. Armenian/Arabic + English)
        # while allowing Turkish/Latin names with standard punctuation (&, /, ', -, .)
        if not raw_name or any(
            ch.isalpha() and not is_latin_turkish_text(ch) for ch in raw_name
        ):
            return []

        tokens = analysis.tokens
        if not tokens:
            return []

        # Skip pure location-only spatial references ("Adalet Sarayı Karşısı", "Belediye Yanı",
        # "Green Beach Otel Karşısı") — they specify WHERE a point is, not a venue category!
        if analysis.is_location_only_reference:
            return []

        # Use tree-derived SubjectEntityFrame spans from Layer 3B compositional semantics so
        # spatial adjuncts (PP_SPATIAL) are cleanly excluded and multi-venue coordinations
        # ("Kafe ve Oyun Salonu", "Anka Saç Tasarım ve Güzellik Salonu") each keep their own head!
        subject_clauses: list[tuple[int, int]] = []
        if analysis.semantic_interpretations:
            for interp in analysis.semantic_interpretations:
                if interp.is_location_only_reference:
                    continue
                for s_i, subj in enumerate(interp.subject_entities):
                    s_start = subj.start_token
                    s_end = subj.end_token
                    # Preserve trailing person/branch proper modifiers after the effective head
                    # (e.g. "Perdeci Hasan", "Dönerci Ahmet") so AGENTIVE_PREFIX_TITLE retains
                    # its instance context while excluding any trailing spatial adjuncts!
                    if s_i == len(interp.subject_entities) - 1 and s_end < interp.clause_end:
                        while s_end < interp.clause_end and tokens[s_end].phrase_role in {
                            "PROPER_MODIFIER",
                            "LOCATION_QUALIFIER",
                        }:
                            s_end += 1
                    if s_end > s_start:
                        subject_clauses.append((s_start, s_end))
        clauses = tuple(subject_clauses) if subject_clauses else (analysis.clause_boundaries or ((0, len(tokens)),))
        occurrences: list[ConceptFrameOccurrence] = []

        # Collect token indices belonging to TITLED_PERSON constituents (e.g. "Prof Dr Fulya Akın")
        # and SPATIAL_ADJUNCT / COORDINATOR_CONJ spans so they are never mined as concepts!
        titled_person_indices: set[int] = set()
        for c in analysis.constituents:
            if c.constituent_role in {"TITLED_PERSON", "SPATIAL_ADJUNCT", "COORDINATOR_CONJ"}:
                titled_person_indices.update(range(c.start_token_index, c.end_token_index))

        def _has_hard_separator_between(idx_a: int, idx_b: int) -> bool:
            """Return True if raw_name separates token idx_a and idx_b with ' - ' or ' | '."""
            if idx_a < 0 or idx_b >= len(tokens) or idx_a >= idx_b:
                return False
            pat = re.escape(tokens[idx_a].raw_token) + r"\s*(?:\||—|–|\s-\s)\s*" + re.escape(tokens[idx_b].raw_token)
            return bool(re.search(pat, raw_name))

        # Helper to capture the immediate left token for Left Accessor Variety boundary expansion
        def _left_token_info(pos_idx: int, clause_start: int) -> tuple[str | None, bool]:
            if pos_idx <= clause_start:
                return None, False
            if (pos_idx - 1) in titled_person_indices or _has_hard_separator_between(pos_idx - 1, pos_idx):
                return None, False
            lt = tokens[pos_idx - 1]
            lnorm = lt.normalized_token
            if (
                not lnorm
                or len(lnorm) < 3
                or lnorm.isdigit()
                or lnorm in CLOSED_CLASS_FUNCTION_WORDS
                or lnorm in _NON_CONCEPT_GENERIC_MODIFIERS
                or lnorm in _UNADAPTED_FOREIGN_HEADS
                or _is_toponym_token(lnorm, lt.selected_hypothesis)
            ):
                return None, False
            lsel = lt.selected_hypothesis
            if lsel is not None:
                l_lem = _preserve_derived_concept_lemma(lsel)
                is_noun = bool(
                    lsel.effective_pos == "NOUN"
                    and not lsel.has_possessive_3sg
                    and not lsel.has_agentive
                    and l_lem not in _NON_CONCEPT_GENERIC_MODIFIERS
                    and l_lem not in _UNADAPTED_FOREIGN_HEADS
                    and (lsel.sense is None or not lsel.sense.sense_id.startswith("PROPER"))
                )
                return l_lem, is_noun
            return lnorm, False

        # Helper to find effective non-legal end index inside a clause
        def _clause_eff_end(cs: int, ce: int) -> int:
            idx = ce - 1
            while idx >= cs and tokens[idx].phrase_role == "PEELED_LEGAL_SHELL":
                idx -= 1
            return idx

        # --- Pass 1: Per-clause Venue Head Detection, Agentive (-CI), & Compound Modifiers ---
        clause_heads: dict[int, tuple[int, str | None]] = {}
        for c_idx, (cs, ce) in enumerate(clauses):
            eff_end = _clause_eff_end(cs, ce)
            if eff_end < cs:
                clause_heads[c_idx] = (eff_end, None)
                continue

            # Address / Residential Building Clause Guard ("Niyazi Yapıcı Apt", "Demirci Caddesi"):
            # A clause ending in an ADDRESS_HEAD (apt, apartmanı, sitesi, caddesi, sokağı) is a
            # street/apartment address, NEVER an agentive specialist shop or commercial venue concept!
            end_sel = tokens[eff_end].selected_hypothesis
            if tokens[eff_end].phrase_role == "ADDRESS_HEAD" or (
                end_sel is not None and end_sel.effective_head_role == "ADDRESS_HEAD"
            ):
                clause_heads[c_idx] = (eff_end, None)
                continue

            # 1A. Detect right-edge genuine establishment head FIRST so we can distinguish
            #     true specialist heads ("Dönerci Ahmet", "Antik Yalıkatı Dönercisi") from
            #     Turkish surname tamlayans preceding a concrete shop ("Akıncı Market", "Demirci Eczanesi").
            head_pos = eff_end
            is_vhead, head_lemma = self._is_venue_head_token(tokens[head_pos])
            if not is_vhead:
                for back in range(eff_end - 1, cs - 1, -1):
                    if self._extract_agentive_hypothesis(tokens[back]) is not None:
                        break
                    ok_h, h_lem = self._is_venue_head_token(tokens[back])
                    if ok_h:
                        head_pos = back
                        is_vhead = True
                        head_lemma = h_lem
                        break

            clause_heads[c_idx] = (head_pos, head_lemma if is_vhead else None)

            # 1B. Scan for genuine agentive (-CI) tokens
            found_agentive_at: set[int] = set()
            for pos in range(cs, eff_end + 1):
                if pos in titled_person_indices:
                    continue
                # Pre-Concrete-Head Surname Guard: "Akıncı Market", "Demirci Eczanesi", "Avcı Otel"
                # -> A -CI word sitting strictly left of a concrete establishment head is a
                #    family/brand name tamlayan, NOT a specialist shop head!
                if is_vhead and pos < head_pos:
                    continue
                tok = tokens[pos]
                ag_hyp = self._extract_agentive_hypothesis(tok)
                if ag_hyp is None:
                    continue
                # Pre-Possessive-Head / Pre-Organization Guard for prefix -CI tokens:
                # In genuine specialist titles ("Kumpirci Mehmet Usta", "Dönerci Ahmet"),
                # tokens following pos are person/brand names — NOT possessive heads like
                # "Akıncı Hava Üssü", "Sporcu Sağlığı Merkezi", or "Eğitimci Profesyonel Şefler Federasyonu"!
                if not ag_hyp.has_possessive_3sg and pos < eff_end:
                    following = tokens[pos + 1 : eff_end + 1]
                    if any(
                        (
                            t.selected_hypothesis is not None
                            and (
                                t.selected_hypothesis.has_possessive_3sg
                                or t.selected_hypothesis.effective_head_role
                                in {"CONCRETE_HEAD", "CONTAINER_HEAD", "ADDRESS_HEAD"}
                            )
                        )
                        for t in following
                    ):
                        continue
                lemma = ag_hyp.root_entry.lemma
                if (
                    len(lemma) < 3
                    or lemma in CLOSED_CLASS_FUNCTION_WORDS
                    or lemma in _NON_CONCEPT_GENERIC_MODIFIERS
                    or _is_toponym_token(lemma, None)
                    or lemma in _AMBIGUOUS_CONTAINER_HEADS
                    or lemma in _PRODUCTIVE_VENUE_HEAD_FALLBACKS
                ):
                    continue
                found_agentive_at.add(pos)

                if ag_hyp.has_possessive_3sg:
                    frame: ConceptFrameType = "AGENTIVE_POSSESSIVE_HEAD"
                    inst = self._format_instance_span(tokens, cs, pos)
                elif pos < eff_end:
                    frame = "AGENTIVE_PREFIX_TITLE"
                    inst = self._format_instance_span(tokens, pos + 1, eff_end + 1) or self._format_instance_span(tokens, cs, pos)
                else:
                    frame = "AGENTIVE_BARE_HEAD"
                    inst = self._format_instance_span(tokens, cs, pos)

                occurrences.append(
                    ConceptFrameOccurrence(
                        poi_id=poi.id,
                        poi_name=raw_name,
                        concept_lemma=lemma,
                        frame_type=frame,
                        surface_form=tok.raw_token,
                        venue_head_lemma=None,
                        coordinated_sibling=None,
                        instance_context=inst or "<STANDALONE>",
                    )
                )

            # 1C. Compound Modifier (X + VenueHead), Non-Compositional Idiom Check & Asyndetic Siblings
            if is_vhead and head_lemma is not None and head_pos > cs:
                mod_pos = head_pos - 1
                if (
                    mod_pos not in found_agentive_at
                    and mod_pos not in titled_person_indices
                    and not _has_hard_separator_between(mod_pos, head_pos)
                ):
                    is_building_or_container_head = (
                        head_lemma in _PRODUCTIVE_VENUE_HEAD_FALLBACKS
                        or head_lemma in _AMBIGUOUS_CONTAINER_HEADS
                        or _ascii_fold(head_lemma) in _AMBIGUOUS_CONTAINER_HEADS_FOLD
                        or head_lemma in self._head_parent_counts
                    )
                    ok_mod, mod_lemma = self._is_valid_concept_candidate_token(
                        tokens[mod_pos],
                        allow_oov_modifier=is_building_or_container_head,
                        min_lemma_len=(3 if is_building_or_container_head else 2),
                        venue_head_lemma=head_lemma,
                    )
                    # Depth-4 Corporate Brand Leaf Guard ("Yapı Kredi", "İş Bankası", "Ziraat Bankası"):
                    # Do not decompose indivisible corporate bank brands into [Modifier + VenueHead]!
                    brand_matches = self._lookup_compound_specs(mod_lemma, head_lemma) if ok_mod else []
                    is_corporate_brand_pair = bool(
                        brand_matches
                        and any(
                            s.id.count(".") >= 3 and s.id.startswith("services.finance_legal.banks.")
                            for s in brand_matches
                        )
                    )
                    if ok_mod and mod_lemma != head_lemma and not is_corporate_brand_pair:
                        inst = self._format_instance_span(tokens, cs, mod_pos)
                        trailing_inst = self._format_instance_span(tokens, head_pos + 1, eff_end + 1)
                        spatial_inst = next(
                            (
                                adj.raw_text
                                for interp in analysis.semantic_interpretations
                                if interp.clause_start <= cs and eff_end < interp.clause_end
                                for adj in interp.spatial_adjuncts
                            ),
                            None,
                        )
                        full_inst = inst or trailing_inst or spatial_inst or "<STANDALONE>"
                        left_tok_lem, left_tok_is_noun = _left_token_info(mod_pos, cs)

                        # Non-Compositional Idiom Protection ("Halı Saha", "Çay Bahçesi")
                        # OR Bound Possessive Commodity/Equipment Compound ("İş Makineleri", "Su Ürünleri"):
                        # When head_lemma is a domain commodity/equipment noun rather than a generic
                        # building/container word (e.g. "makine" in "Cenk İş Makineleri"), keep the
                        # closed CYK compound [Mod + Head-(lAr)I] intact as the canonical concept!
                        comp_sense = self.resolver.lexicon.get_compound_sense(mod_lemma, head_lemma)
                        idiomatic_cid: str | None = None
                        emitted_lemma = mod_lemma
                        emitted_head: str | None = head_lemma
                        if not is_building_or_container_head:
                            head_surf_norm = normalize_label(tokens[head_pos].raw_token)
                            emitted_lemma = f"{mod_lemma} {head_surf_norm}"
                            emitted_head = head_lemma
                        elif (
                            comp_sense is not None
                            and comp_sense.concept_id is not None
                            and comp_sense.concept_id in self.specs_by_id
                        ):
                            mod_spec, _ = self._find_direct_existing_spec(mod_lemma)
                            if (
                                mod_spec is not None
                                and self._root_domain(mod_spec.id)
                                != self._root_domain(comp_sense.concept_id)
                            ):
                                idiomatic_cid = comp_sense.concept_id
                                emitted_lemma = f"{mod_lemma} {head_lemma}"
                                emitted_head = head_lemma

                        # Check for asyndetic sibling modifier immediately before mod_pos
                        # (e.g. "Pide Lahmacun Salonu" -> Pide <-> Lahmacun + Salon)
                        asyndetic_sib: str | None = None
                        if mod_pos - 1 >= cs and idiomatic_cid is None:
                            ok_prev, prev_lemma = self._is_valid_concept_candidate_token(
                                tokens[mod_pos - 1],
                                allow_oov_modifier=False,
                                venue_head_lemma=head_lemma,
                            )
                            if (
                                ok_prev
                                and prev_lemma != mod_lemma
                                and prev_lemma != head_lemma
                                and self._is_product_specialty_lemma(prev_lemma)
                                and self._is_product_specialty_lemma(mod_lemma)
                            ):
                                asyndetic_sib = prev_lemma
                                prev_inst = self._format_instance_span(tokens, cs, mod_pos - 1) or "<STANDALONE>"
                                surf_pair = f"{tokens[mod_pos - 1].raw_token} {tokens[mod_pos].raw_token} {tokens[head_pos].raw_token}"
                                occurrences.append(
                                    ConceptFrameOccurrence(
                                        poi_id=poi.id,
                                        poi_name=raw_name,
                                        concept_lemma=prev_lemma,
                                        frame_type="COORDINATED_MODIFIER_HEAD",
                                        surface_form=surf_pair,
                                        venue_head_lemma=head_lemma,
                                        coordinated_sibling=mod_lemma,
                                        instance_context=prev_inst,
                                    )
                                )
                                full_inst = prev_inst

                        occurrences.append(
                            ConceptFrameOccurrence(
                                poi_id=poi.id,
                                poi_name=raw_name,
                                concept_lemma=emitted_lemma,
                                frame_type=(
                                    "COORDINATED_MODIFIER_HEAD"
                                    if asyndetic_sib is not None
                                    else "COMPOUND_MODIFIER_HEAD"
                                ),
                                surface_form=f"{tokens[mod_pos].raw_token} {tokens[head_pos].raw_token}",
                                venue_head_lemma=emitted_head,
                                coordinated_sibling=asyndetic_sib,
                                instance_context=full_inst,
                                idiomatic_concept_id=idiomatic_cid,
                                immediate_left_token=left_tok_lem,
                                immediate_left_is_noun=left_tok_is_noun,
                            )
                        )
            elif not is_vhead and eff_end not in found_agentive_at and eff_end > cs:
                # 1D. Closed Possessive Nominal Compound ("[Tamlayan_Cins_Ad + Tamlanan_İyelikli_Ad-(lAr)I]",
                #     e.g. "Cenk [İş Makineleri]", "Hızlı [İş Makineleri]"), Asyndetic bare product pair
                #     ("X Kokoreç Köfte"), OR Bare Specialty Head ("Gündoğdu Döner").
                head_tok = tokens[eff_end]
                head_sel = head_tok.selected_hypothesis
                if (
                    eff_end - 1 > cs
                    and head_sel is not None
                    and head_sel.has_possessive_3sg
                    and head_sel.root_entry.pos == "NOUN"
                ):
                    mod_tok = tokens[eff_end - 1]
                    mod_sel = mod_tok.selected_hypothesis
                    ok_mod, mod_lemma = self._is_valid_concept_candidate_token(
                        mod_tok,
                        allow_oov_modifier=False,
                        min_lemma_len=2,
                        venue_head_lemma=head_sel.root_entry.lemma,
                    )
                    ok_head_noun, head_noun_lemma = self._is_valid_concept_candidate_token(
                        head_tok,
                        allow_oov_modifier=False,
                    )
                    if (
                        ok_mod
                        and ok_head_noun
                        and mod_lemma != head_noun_lemma
                        and mod_sel is not None
                        and mod_sel.root_entry.pos == "NOUN"
                        and not mod_sel.has_possessive_3sg
                        and not mod_sel.has_agentive
                    ):
                        comp_inst = (
                            self._format_instance_span(tokens, cs, eff_end - 1)
                            or "<STANDALONE>"
                        )
                        comp_left_lem, comp_left_is_noun = _left_token_info(eff_end - 1, cs)
                        head_surf_norm = normalize_label(head_tok.raw_token)
                        comp_lemma = f"{mod_lemma} {head_surf_norm}"
                        comp_surf = f"{mod_tok.raw_token} {head_tok.raw_token}"
                        occurrences.append(
                            ConceptFrameOccurrence(
                                poi_id=poi.id,
                                poi_name=raw_name,
                                concept_lemma=comp_lemma,
                                frame_type="COMPOUND_MODIFIER_HEAD",
                                surface_form=comp_surf,
                                venue_head_lemma=head_noun_lemma,
                                coordinated_sibling=None,
                                instance_context=comp_inst,
                                immediate_left_token=comp_left_lem,
                                immediate_left_is_noun=comp_left_is_noun,
                            )
                        )

                ok_bare, bare_lemma = self._is_valid_concept_candidate_token(
                    tokens[eff_end],
                    allow_oov_modifier=False,
                )
                if ok_bare:
                    ok_prev, prev_lemma = self._is_valid_concept_candidate_token(
                        tokens[eff_end - 1],
                        allow_oov_modifier=False,
                    )
                    if (
                        ok_prev
                        and prev_lemma != bare_lemma
                        and self._is_product_specialty_lemma(prev_lemma)
                        and self._is_product_specialty_lemma(bare_lemma)
                    ):
                        pair_inst = self._format_instance_span(tokens, cs, eff_end - 1) or "<STANDALONE>"
                        pair_surf = f"{tokens[eff_end - 1].raw_token} {tokens[eff_end].raw_token}"
                        occurrences.append(
                            ConceptFrameOccurrence(
                                poi_id=poi.id,
                                poi_name=raw_name,
                                concept_lemma=prev_lemma,
                                frame_type="COORDINATED_MODIFIER_HEAD",
                                surface_form=pair_surf,
                                venue_head_lemma=None,
                                coordinated_sibling=bare_lemma,
                                instance_context=pair_inst,
                            )
                        )
                        occurrences.append(
                            ConceptFrameOccurrence(
                                poi_id=poi.id,
                                poi_name=raw_name,
                                concept_lemma=bare_lemma,
                                frame_type="COORDINATED_MODIFIER_HEAD",
                                surface_form=pair_surf,
                                venue_head_lemma=None,
                                coordinated_sibling=prev_lemma,
                                instance_context=pair_inst,
                            )
                        )
                    else:
                        inst = self._format_instance_span(tokens, cs, eff_end)
                        occurrences.append(
                            ConceptFrameOccurrence(
                                poi_id=poi.id,
                                poi_name=raw_name,
                                concept_lemma=bare_lemma,
                                frame_type="BARE_SPECIALTY_HEAD",
                                surface_form=tokens[eff_end].raw_token,
                                venue_head_lemma=None,
                                coordinated_sibling=None,
                                instance_context=inst or "<STANDALONE>",
                            )
                        )

        # --- Pass 2A: Tree-Derived Shared-Head Coordination from Layer 3B Compositional Semantics ---
        # Reads [[A ve/ile B] Head] directly from the CYK + Compositional Semantics tree!
        seen_coord_pairs: set[tuple[str, str, str]] = set()
        for interp in analysis.semantic_interpretations:
            for pair in interp.coordinated_modifier_pairs:
                if (
                    pair.left_token_index in titled_person_indices
                    or pair.right_token_index in titled_person_indices
                ):
                    continue
                is_vh_p, head_lem_p = self._is_venue_head_token(tokens[pair.head_token_index])
                if not is_vh_p or head_lem_p is None:
                    continue
                ok_l, l_lemma = self._is_valid_concept_candidate_token(
                    tokens[pair.left_token_index],
                    allow_oov_modifier=True,
                    venue_head_lemma=head_lem_p,
                )
                ok_r, r_lemma = self._is_valid_concept_candidate_token(
                    tokens[pair.right_token_index],
                    allow_oov_modifier=True,
                    venue_head_lemma=head_lem_p,
                )
                if not (ok_l and ok_r) or l_lemma == r_lemma or l_lemma == head_lem_p or r_lemma == head_lem_p:
                    continue
                key_p = (l_lemma, r_lemma, head_lem_p)
                if key_p in seen_coord_pairs:
                    continue
                seen_coord_pairs.add(key_p)
                shared_inst = (
                    self._format_instance_span(tokens, interp.clause_start, pair.left_token_index)
                    or "<STANDALONE>"
                )
                coord_surface = (
                    f"{tokens[pair.left_token_index].raw_token} {pair.connector_surface} "
                    f"{tokens[pair.right_token_index].raw_token} {tokens[pair.head_token_index].raw_token}"
                )
                occurrences.append(
                    ConceptFrameOccurrence(
                        poi_id=poi.id,
                        poi_name=raw_name,
                        concept_lemma=l_lemma,
                        frame_type="COORDINATED_MODIFIER_HEAD",
                        surface_form=coord_surface,
                        venue_head_lemma=head_lem_p,
                        coordinated_sibling=r_lemma,
                        instance_context=shared_inst,
                    )
                )
                occurrences.append(
                    ConceptFrameOccurrence(
                        poi_id=poi.id,
                        poi_name=raw_name,
                        concept_lemma=r_lemma,
                        frame_type="COORDINATED_MODIFIER_HEAD",
                        surface_form=coord_surface,
                        venue_head_lemma=head_lem_p,
                        coordinated_sibling=l_lemma,
                        instance_context=shared_inst,
                    )
                )

        # --- Pass 2B: Punctuation-Split Shared-Head Coordination ("Pide & Lahmacun Salonu") ---
        if len(clauses) >= 2:
            for c_idx in range(len(clauses) - 1):
                c0_start, c0_end = clauses[c_idx]
                c1_start, _c1_end = clauses[c_idx + 1]
                _c0_head_pos, c0_head_lemma = clause_heads.get(c_idx, (c0_end - 1, None))
                c1_head_pos, c1_head_lemma = clause_heads.get(c_idx + 1, (c1_start, None))

                if c1_head_lemma is None or c1_head_pos <= c1_start:
                    continue

                left_mod_pos = _clause_eff_end(c0_start, c0_end)
                right_mod_pos = c1_head_pos - 1
                if left_mod_pos < c0_start or right_mod_pos < c1_start:
                    continue

                # Shared-head coordination holds when:
                # (a) left clause has NO venue head of its own ("Gündoğdu Döner ve İskender Salonu"), OR
                # (b) right head carries 3sg possessive '-(s)I' ("Otoyol Lastik ve Jant Servisi") while
                #     left clause's final token is a bare non-possessive, non-container modifier!
                c1_head_sel = tokens[c1_head_pos].selected_hypothesis
                c0_last_sel = tokens[left_mod_pos].selected_hypothesis
                c1_has_poss3 = bool(c1_head_sel is not None and c1_head_sel.has_possessive_3sg)
                c0_is_bare_modifier = (
                    c0_last_sel is None
                    or (
                        not c0_last_sel.has_possessive_3sg
                        and not c0_last_sel.has_agentive
                        and c0_last_sel.root_entry.lemma not in _PRODUCTIVE_VENUE_HEAD_FALLBACKS
                        and c0_last_sel.root_entry.lemma not in _AMBIGUOUS_CONTAINER_HEADS
                    )
                )
                if c0_head_lemma is not None and not (c1_has_poss3 and c0_is_bare_modifier):
                    continue

                # Guard nested possessive coordination & spaced pipe/hyphen clause boundaries:
                # 1. In "Ağız ve Diş Sağlığı Polikliniği", "Sağlığı" carries poss3, so skip.
                # 2. In "Ağız ve Diş Sağlığı Polikliniği | Aksaray Diş Kliniği", a ' | ' or ' - '
                #    separator sits inside c1 before right_mod_pos, so c0 does NOT share c1's head!
                right_mod_sel = tokens[right_mod_pos].selected_hypothesis
                if (
                    right_mod_pos > c1_start
                    and right_mod_sel is not None
                    and right_mod_sel.has_possessive_3sg
                ):
                    continue
                if any(
                    _has_hard_separator_between(k, k + 1)
                    for k in range(c1_start, c1_head_pos)
                ):
                    continue
                if left_mod_pos in titled_person_indices or right_mod_pos in titled_person_indices:
                    continue

                ok_l, l_lemma = self._is_valid_concept_candidate_token(
                    tokens[left_mod_pos],
                    allow_oov_modifier=True,
                    venue_head_lemma=c1_head_lemma,
                )
                ok_r, r_lemma = self._is_valid_concept_candidate_token(
                    tokens[right_mod_pos],
                    allow_oov_modifier=True,
                    venue_head_lemma=c1_head_lemma,
                )
                if not (ok_l and ok_r) or l_lemma == r_lemma:
                    continue
                if l_lemma == c1_head_lemma or r_lemma == c1_head_lemma:
                    continue

                shared_inst = (
                    self._format_instance_span(tokens, c0_start, left_mod_pos)
                    or "<STANDALONE>"
                )
                coord_surface = (
                    f"{tokens[left_mod_pos].raw_token} ve "
                    f"{tokens[right_mod_pos].raw_token} {tokens[c1_head_pos].raw_token}"
                )

                occurrences.append(
                    ConceptFrameOccurrence(
                        poi_id=poi.id,
                        poi_name=raw_name,
                        concept_lemma=l_lemma,
                        frame_type="COORDINATED_MODIFIER_HEAD",
                        surface_form=coord_surface,
                        venue_head_lemma=c1_head_lemma,
                        coordinated_sibling=r_lemma,
                        instance_context=shared_inst,
                    )
                )
                occurrences.append(
                    ConceptFrameOccurrence(
                        poi_id=poi.id,
                        poi_name=raw_name,
                        concept_lemma=r_lemma,
                        frame_type="COORDINATED_MODIFIER_HEAD",
                        surface_form=coord_surface,
                        venue_head_lemma=c1_head_lemma,
                        coordinated_sibling=l_lemma,
                        instance_context=shared_inst,
                    )
                )

        return occurrences

    # ------------------------------------------------------------------
    # Step 2: Parent Taxonomy Induction (4 Independent Evidence Channels)
    # ------------------------------------------------------------------

    def _find_direct_existing_spec(
        self,
        lemma: str,
        *,
        include_attributes: bool = False,
        include_labels_and_mods: bool = False,
    ) -> tuple[OntologyConceptSpec | None, bool]:
        """Return ``(spec, is_dedicated_leaf)`` for ``lemma`` in the ontology."""
        norm = normalize_label(lemma)
        agentive_sing = _inflect_turkish_agentive_singular(norm)

        def _is_dedicated(spec: OntologyConceptSpec) -> bool:
            if norm in {normalize_label(s) for s in spec.agentive_stems}:
                return True
            lbl_norm = normalize_label(spec.label)
            return norm in lbl_norm or agentive_sing in lbl_norm

        agentive_specs = self._agentive_stem_to_specs.get(norm, [])
        if agentive_specs:
            best = max(agentive_specs, key=lambda s: (s.id.count("."), -len(s.id)))
            return best, True
        direct_specs = self._lemma_to_specs.get(norm, [])
        if direct_specs:
            best = max(
                direct_specs,
                key=lambda s: (1 if _is_dedicated(s) else 0, s.id.count("."), -len(s.id)),
            )
            return best, _is_dedicated(best)
        if include_labels_and_mods:
            # Modifier before transparent container head (e.g. "eğitim merkezi" -> education.courses)
            mod_specs = self._compound_mod_to_specs.get(norm, [])
            if mod_specs:
                best = max(mod_specs, key=lambda s: (s.id.count("."), -len(s.id)))
                return best, False
            # Ontology category label match (e.g. "eğitim" -> education, "sağlık" -> health)
            lbl_specs = self._label_lemma_to_specs.get(norm, [])
            if lbl_specs:
                # Prefer the highest (most general) category whose label matches (e.g. "Eğitim" -> education)
                best = min(lbl_specs, key=lambda s: (s.id.count("."), len(s.id)))
                return best, False
        if include_attributes:
            attr_specs = self._attr_lemma_to_specs.get(norm, [])
            if attr_specs:
                best = max(attr_specs, key=lambda s: (s.id.count("."), -len(s.id)))
                return best, False
        return None, False

    def _infer_parent_and_action(
        self,
        *,
        lemma: str,
        has_agentive: bool,
        is_dominant_agentive: bool = False,
        total_concept_pois: int = 0,
        venue_heads: Counter[str],
        siblings: Counter[str],
        idiomatic_concept_id: str | None = None,
    ) -> tuple[
        TaxonomyAction,
        str | None,  # existing_cid
        str | None,  # existing_label
        str | None,  # suggested_parent_id
        str | None,  # suggested_parent_label
        tuple[str, ...],  # alternative_parent_labels
        tuple[str, ...],  # parent_evidence
        float,  # parent_confidence_factor
    ]:
        parent_scores: dict[str, float] = defaultdict(float)
        evidence: list[str] = []

        # Fast-path: Registered non-compositional idiom (e.g. "halı saha" -> sports_outdoors.facilities.turf)
        if idiomatic_concept_id and idiomatic_concept_id in self.specs_by_id:
            idiom_spec = self.specs_by_id[idiomatic_concept_id]
            p_id = idiom_spec.parent_id if (idiom_spec.parent_id in self.specs_by_id) else self._level2_parent(idiom_spec.id)
            p_label = self.specs_by_id[p_id].label if p_id and p_id in self.specs_by_id else None
            return (
                "reinforce_existing_category",
                idiom_spec.id,
                idiom_spec.label,
                p_id,
                p_label,
                (),
                (
                    f"Deyimleşmiş bileşik koruması: '{_turkish_title(lemma)}' bölünmez bileşik olarak "
                    f"'{p_label} > {idiom_spec.label}' dalına bağlandı",
                ),
                0.96,
            )

        # Channel 0: Multi-Word Compound Ontology Match BEFORE standalone lemma!
        # Checks observed (lemma, venue_head) pairs (and multi-word lemmas) directly against
        # ontology multi-word keywords so:
        #   - "Halı Yıkama" / "Koltuk Yıkama" -> services.cleaning (suppressing halı -> retail!)
        #   - "Sürücü Kursu", "Erkek Kuaförü", "Bayan Kuaförü", "Otobüs Durağı", "Anadolu Lisesi",
        #     "İmam Hatip Lisesi", "Meslek Lisesi", "Çay Evi/Bahçesi/Ocağı", "Spor Salonu/Kulübü"
        #     -> reinforce_existing_category on the exact existing leaf instead of creating duplicates!
        compound_spec_hits: Counter[str] = Counter()
        total_vh = sum(venue_heads.values())
        if venue_heads:
            for h_lem, h_cnt in venue_heads.items():
                matched_list = self._lookup_compound_specs(lemma, h_lem)
                if matched_list:
                    best_c = max(matched_list, key=lambda s: (s.id.count("."), -len(s.id)))
                    compound_spec_hits[best_c.id] += h_cnt
        elif " " in lemma:
            matched_list = self._lookup_compound_specs(lemma, None)
            if matched_list:
                best_c = max(matched_list, key=lambda s: (s.id.count("."), -len(s.id)))
                compound_spec_hits[best_c.id] += 1

        compound_matched_root: str | None = None
        if compound_spec_hits:
            # Hierarchical rollup: when compound hits split across a level-3 leaf and its direct
            # level-2 parent (e.g. Spor Salonu/Kulübü -> gyms + Spor Tesisleri -> facilities),
            # combine ancestor-family coverage so we reinforce the existing category instead of
            # spawning a redundant "Spor Hizmetleri" under "Spor Salonları ve Kulüpleri"!
            top_comp_cid, top_comp_cnt = compound_spec_hits.most_common(1)[0]
            family_cnt = sum(
                cnt
                for cid_k, cnt in compound_spec_hits.items()
                if cid_k == top_comp_cid
                or cid_k.startswith(f"{top_comp_cid}.")
                or top_comp_cid.startswith(f"{cid_k}.")
            )
            comp_share = (family_cnt / total_vh) if total_vh > 0 else 1.0
            # Prefer the deepest matched leaf in the family if it has >= 50% of family hits
            deep_family = [
                (cid_k, cnt)
                for cid_k, cnt in compound_spec_hits.items()
                if cid_k.count(".") >= 2
                and (
                    cid_k == top_comp_cid
                    or cid_k.startswith(f"{top_comp_cid}.")
                    or top_comp_cid.startswith(f"{cid_k}.")
                )
            ]
            if deep_family:
                deep_best_cid, deep_best_cnt = max(
                    deep_family, key=lambda kv: (kv[1], kv[0].count("."))
                )
                if deep_best_cnt >= 0.45 * family_cnt:
                    top_comp_cid = deep_best_cid
            comp_spec = self.specs_by_id[top_comp_cid]
            compound_matched_root = self._root_domain(comp_spec.id)
            if comp_share >= 0.60 and comp_spec.id.count(".") >= 2 and not is_dominant_agentive:
                # Existing depth >= 3 leaf category directly covers this compound!
                p_id = (
                    comp_spec.parent_id
                    if (comp_spec.parent_id and comp_spec.parent_id in self.specs_by_id)
                    else self._level2_parent(comp_spec.id)
                )
                p_label = self.specs_by_id[p_id].label if p_id and p_id in self.specs_by_id else None
                return (
                    "reinforce_existing_category",
                    comp_spec.id,
                    comp_spec.label,
                    p_id,
                    p_label,
                    (),
                    (
                        f"Bileşik ontoloji eşleşmesi (%{comp_share * 100:.0f} kapsama): "
                        f"'{_turkish_title(lemma)}' + baş birleşimi mevcut '{p_label} > {comp_spec.label}' "
                        f"kategorisiyle birebir örtüştü (yinelenen alt kategori açılmadı)",
                    ),
                    0.95,
                )
            elif comp_share >= 0.50:
                # Existing depth-2 parent category (e.g. services.cleaning, culture.arts,
                # sports_outdoors.facilities, services.agriculture, health.clinics) owns this compound!
                target_comp_parent = (
                    comp_spec.id
                    if comp_spec.id.count(".") <= 1
                    else (
                        comp_spec.parent_id
                        if (comp_spec.parent_id and comp_spec.parent_id in self.specs_by_id)
                        else self._level2_parent(comp_spec.id)
                    )
                )
                parent_scores[target_comp_parent] += 1.65 * comp_share
                evidence.append(
                    f"Bileşik ontoloji eşleşmesi: '{_turkish_title(lemma)}' bileşiği doğrudan "
                    f"'{self.specs_by_id[target_comp_parent].label}' üst dalıyla eşleşti"
                )

        # Pre-check high-purity concrete heads (Right-Headed Domain Dominance Law):
        # Only suppress lemma's standalone sense when concrete heads of another root domain
        # account for the MAJORITY (>= 50%) of this concept's occurrences (e.g. 'Halı Saha':
        # saha=100% sports suppresses halı=retail; 'Balık': 1×'Balık Market' among 6 POIs does NOT).
        total_head_and_agentive = sum(venue_heads.values()) + (2 if has_agentive else 0)
        dominant_concrete_roots: set[str] = set()
        if compound_matched_root is not None:
            dominant_concrete_roots.add(compound_matched_root)
        concrete_root_counts: Counter[str] = Counter()
        for head_lemma, h_cnt in venue_heads.items():
            if self._is_transparent_container_head(head_lemma):
                continue
            dist = self._head_parent_counts.get(head_lemma)
            if dist:
                total_d = sum(dist.values())
                top_p, top_cnt = dist.most_common(1)[0]
                # Laplace-smoothed purity: a 1-count synthetic fallback (e.g. 'atölye' -> 1/2 = 0.50)
                # cannot override an explicit ontology domain like 'Sanat' -> culture.arts, whereas
                # well-evidenced heads ('saha', 'lise', 'yıkama') retain right-headed dominance!
                smoothed_purity = top_cnt / (total_d + 1.0)
                if total_d >= 2 and smoothed_purity >= 0.65:
                    concrete_root_counts[self._root_domain(top_p)] += h_cnt
        for r_dom, r_cnt in concrete_root_counts.items():
            if total_head_and_agentive > 0 and (r_cnt / total_head_and_agentive) >= 0.50:
                dominant_concrete_roots.add(r_dom)

        # Channel 1: Direct ontology membership check for the concept itself
        existing_spec, is_dedicated_leaf = self._find_direct_existing_spec(
            lemma, include_labels_and_mods=True
        )
        existing_cid: str | None = None
        existing_label: str | None = None
        if existing_spec is not None:
            mod_root = self._root_domain(existing_spec.id)
            suppressed_by_concrete_head = bool(
                dominant_concrete_roots and mod_root not in dominant_concrete_roots
            )
            if suppressed_by_concrete_head:
                evidence.append(
                    f"Sağ-baş / bileşik alan önceliği: '{lemma}' tekil anlamı ({existing_spec.label}) "
                    f"farklı sektördeki somut mekân başı / bileşik nedeniyle bastırıldı"
                )
                existing_spec = None
                is_dedicated_leaf = False
            elif is_dedicated_leaf:
                existing_cid = existing_spec.id
                existing_label = existing_spec.label
                if existing_spec.parent_id and existing_spec.parent_id in self.specs_by_id:
                    p_spec = self.specs_by_id[existing_spec.parent_id]
                    parent_scores[p_spec.id] += 1.40
                    evidence.append(
                        f"Ontoloji eşleşmesi: '{lemma}' mevcut '{existing_spec.label}' alt kategorisinin kökü "
                        f"(üst kategori: {p_spec.label})"
                    )
            else:
                # Broader parent or label/domain match (e.g. "eğitim" -> Eğitim, "perde" -> Mobilya ve Halı).
                # When the match came ONLY from a compound-modifier/label cue (not a direct single-word
                # keyword in _lemma_to_specs, e.g. "sağlık" matching "aile sağlığı merkez" -> family_health),
                # avoid pushing a general domain word down into a narrow depth-3 sibling leaf!
                target_c1 = existing_spec.id
                if (
                    existing_spec.id.count(".") >= 2
                    and existing_spec.parent_id
                    and existing_spec.parent_id in self.specs_by_id
                    and normalize_label(lemma) not in self._lemma_to_specs
                    and normalize_label(lemma) not in normalize_label(existing_spec.label).split()[:1]
                ):
                    target_c1 = existing_spec.parent_id
                parent_scores[target_c1] += 1.15
                evidence.append(
                    f"Alan/üst-kategori eşleşmesi: '{lemma}' ontolojideki '{self.specs_by_id[target_c1].label}' "
                    f"dalıyla doğrudan ilişkili; altında uzmanlaşmış alt kategori önerilebilir"
                )

        # Channel 2: Coordinated Sibling Transfer (X ve Y + Head -> Y's parent votes for X!)
        # Scale by empirical sibling share when rare (< 20% of concept POIs, e.g. 1× "Çay ve Dinlenme"
        # among 9 Dinlenme POIs) and damp cross-domain pulls when Channel 1 already knows the concept's
        # own root domain (e.g. "Özel Eğitim ve Rehabilitasyon Merkezi" must NOT move Eğitim from
        # education into health/Rehabilitasyon Merkezleri!).
        for sib_lemma, sib_count in siblings.most_common(4):
            sib_spec, sib_is_dedicated = self._find_direct_existing_spec(
                sib_lemma, include_attributes=True, include_labels_and_mods=True
            )
            if sib_spec is None:
                # Fallback to lexicon sense of sibling
                for entry in self.resolver.lexicon.get_entries(sib_lemma):
                    for sense in entry.senses:
                        if (
                            sense.concept_id
                            and sense.concept_id in self.specs_by_id
                            and not sense.sense_id.startswith("PROPER")
                        ):
                            sib_spec = self.specs_by_id[sense.concept_id]
                            sib_is_dedicated = False
                            break
                    if sib_spec is not None:
                        break
            if sib_spec is None:
                continue
            if sib_is_dedicated and sib_spec.parent_id and sib_spec.parent_id in self.specs_by_id:
                target_parent_id = sib_spec.parent_id
            elif sib_spec.id.count(".") >= 2:
                target_parent_id = sib_spec.id
            else:
                target_parent_id = self._level2_parent(sib_spec.id)
            if target_parent_id in self.specs_by_id:
                base_sib_w = 0.95 + 0.15 * min(2, sib_count - 1)
                sib_share = (
                    sib_count / total_concept_pois if total_concept_pois > 0 else 1.0
                )
                share_factor = (
                    min(1.0, sib_share / 0.25) if sib_share < 0.20 else 1.0
                )
                cross_domain_factor = (
                    0.45
                    if (
                        existing_spec is not None
                        and self._root_domain(target_parent_id)
                        != self._root_domain(existing_spec.id)
                    )
                    else 1.0
                )
                weight = base_sib_w * share_factor * cross_domain_factor
                parent_scores[target_parent_id] += weight
                evidence.append(
                    f"Eşgüdümlü kardeş aktarımı: '{_turkish_capitalize(sib_lemma)}' ile birlikte kullanıldı "
                    f"→ üst dal '{self.specs_by_id[target_parent_id].label}' (+{weight:.2f})"
                )

        # Channel 3: Observed Venue-Head Type Induction scaled by Empirical Head Domain Entropy & Purity!
        for head_lemma, h_count in venue_heads.most_common(6):
            is_ambig = self._is_transparent_container_head(head_lemma)
            head_entropy = self._head_domain_entropy.get(head_lemma, 0.0)
            # Polymorphic Commercial Head Specialization Law: bare "Market" defaults to grocery,
            # whereas a polymorphic commercial head ("market", "mağaza", "dükkan", "store", "shop",
            # "galeri", "depo") modified by a non-food domain ("Yapı Market", "Medikal Market",
            # "Hırdavat Market", "Çiçek Market") shifts to specialty retail ("retail.stores")
            # unless Channel 1 already anchors the modifier in its own non-retail specialty domain!
            is_poly_commercial = any(
                e.head_role == "POLYMORPHIC_COMMERCIAL"
                for e in self.resolver.lexicon.get_entries(head_lemma)
            )
            if (
                is_poly_commercial
                and head_lemma == "market"
                and "retail.stores" in self.specs_by_id
                and not (
                    existing_spec is not None
                    and self._root_domain(existing_spec.id) == "food"
                )
            ):
                w = 1.05 * (1.0 + 0.12 * min(3, h_count - 1))
                parent_scores["retail.stores"] += w
                evidence.append(
                    f"Mekân başı çıkarımı (çok-biçimli ticari baş → perakende mağaza): "
                    f"'{_turkish_capitalize(head_lemma)}' ×{h_count} "
                    f"→ '{self.specs_by_id['retail.stores'].label}'"
                )
                continue

            dist = self._head_parent_counts.get(head_lemma)
            if dist:
                total_h = sum(dist.values())
                top_p, top_cnt = dist.most_common(1)[0]
                purity = top_cnt / total_h
                # Information-theoretic damping: high-entropy transparent containers
                # (H >= 1.15 bits, e.g. 'merkez', 'salon', 'hizmet') get tiny tie-breaker weight!
                if is_ambig:
                    if total_h <= 1 or purity < 0.35 or head_entropy >= 1.40:
                        base_w = 0.14
                    else:
                        base_w = 0.50 * purity
                else:
                    entropy_factor = max(0.55, 1.0 - 0.25 * head_entropy)
                    base_w = 1.10 * max(0.55, purity) * entropy_factor

                # Scale each head's vote by its empirical occurrence share in this concept so a 1-in-13
                # outlier head (e.g. 1× "Eğitim ve Araştırma Hastanesi" among 13 Eğitim POIs) NEVER
                # hijacks the concept's parent category away from its dominant domain!
                occ_share_factor = (
                    (0.20 + 0.80 * (h_count / total_vh))
                    if total_vh > 0
                    else 1.0
                )
                for p_id, cnt in dist.most_common(3):
                    if p_id not in self.specs_by_id:
                        continue
                    share = cnt / total_h
                    w = base_w * share * occ_share_factor * (1.0 + 0.12 * min(3, h_count - 1))
                    parent_scores[p_id] += w
                if top_p in self.specs_by_id:
                    head_kind = (
                        f"saydam/yüksek-entropili baş, H={head_entropy:.2f} bit, saflık %{purity * 100:.0f}"
                        if is_ambig
                        else f"belirleyici mekân başı, H={head_entropy:.2f} bit, saflık %{purity * 100:.0f}"
                    )
                    evidence.append(
                        f"Mekân başı çıkarımı ({head_kind}): '{_turkish_capitalize(head_lemma)}' ×{h_count} "
                        f"→ '{self.specs_by_id[top_p].label}'"
                    )
            else:
                # Try lexicon sense or industrial/commercial domain cue for the head lemma
                matched_lex = False
                for entry in self.resolver.lexicon.get_entries(head_lemma):
                    for sense in entry.senses:
                        if sense.concept_id and sense.concept_id in self.specs_by_id:
                            p2 = self._level2_parent(sense.concept_id)
                            w = 0.18 if is_ambig else 0.90
                            parent_scores[p2] += w
                            evidence.append(
                                f"Sözlük başı çıkarımı: '{_turkish_capitalize(head_lemma)}' "
                                f"→ '{self.specs_by_id[p2].label}'"
                            )
                            matched_lex = True
                            break
                if not matched_lex and head_lemma in {
                    "makine",
                    "makina",
                    "ekipman",
                    "otomasyon",
                    "kalıp",
                    "döküm",
                    "metal",
                    "çelik",
                }:
                    target_ind = (
                        "services.business.industrial"
                        if "services.business.industrial" in self.specs_by_id
                        else "services.business"
                    )
                    if target_ind in self.specs_by_id:
                        parent_scores[target_ind] += 0.92
                        evidence.append(
                            f"Endüstriyel/teknik baş çıkarımı: '{_turkish_capitalize(head_lemma)}' "
                            f"→ '{self.specs_by_id[target_ind].label}'"
                        )

        # Channel 4: Agentive -CI Prior + Modifier Semantic Role (tie-breaker for ambiguous heads)
        if has_agentive and self._agentive_parent_counts:
            total_ag = sum(self._agentive_parent_counts.values())
            for p_id, cnt in self._agentive_parent_counts.most_common(4):
                if p_id in self.specs_by_id:
                    # Gentle prior (max ~0.35) so specific heads (mağaza, servis, atölye) always win!
                    parent_scores[p_id] += 0.35 * (cnt / total_ag)
            evidence.append(
                "Uzmanlık eki (-CI) dağılımı: Türkçede '-ci/-cı' eki bağımsız uzmanlaşmış mekân/esnaf "
                "alt kategorisi üretir"
            )

        mod_role_hint = _MODIFIER_SEMANTIC_ROLES.get(lemma, "")
        if mod_role_hint:
            if any(k in mod_role_hint for k in ("yiyecek", "yemek", "mutfak", "ürün")):
                if "food.restaurants" in self.specs_by_id:
                    parent_scores["food.restaurants"] += 0.50
            elif any(k in mod_role_hint for k in ("tatlı", "pasta")):
                if "food.bakery_dessert" in self.specs_by_id:
                    parent_scores["food.bakery_dessert"] += 0.55
            elif any(k in mod_role_hint for k in ("içecek", "çay", "kahve")):
                if "food.cafe" in self.specs_by_id:
                    parent_scores["food.cafe"] += 0.50

        # Leaf-Brand / Over-Deep Leaf Non-Parent Guard:
        # Never attach a NEW subcategory under a depth-4 leaf node (e.g. banks.yapikredi,
        # hair.mens, courses.language, clinics.family_health); promote its vote to its parent!
        for cid in list(parent_scores):
            if cid.count(".") >= 3 and cid in self.specs_by_id:
                spec_leaf = self.specs_by_id[cid]
                if spec_leaf.parent_id and spec_leaf.parent_id in self.specs_by_id:
                    parent_scores[spec_leaf.parent_id] += parent_scores.pop(cid)

        # Ancestor reinforcement: if a specific level-3 parent (e.g. food.restaurants.kebab)
        # AND its level-2 parent (food.restaurants) both received votes, add a share of level-2
        # support to level-3 so specific sibling-backed placement beats overly generic level-2.
        for cid in list(parent_scores):
            if cid.count(".") >= 2:
                anc = self._level2_parent(cid)
                if anc != cid and anc in parent_scores:
                    parent_scores[cid] += 0.45 * parent_scores[anc]

        ordered_parents = sorted(
            parent_scores.items(),
            key=lambda kv: (-kv[1], -kv[0].count("."), kv[0]),
        )

        # Safe Abstention Gate: if the strongest parent vote is ultra-weak (< 0.28, e.g. only
        # from ambiguous container heads like "Temizlik Hizmetleri" without any domain cue),
        # do NOT fabricate a misleading parent category — defer to expert review!
        top_score = ordered_parents[0][1] if ordered_parents else 0.0
        sug_parent_id: str | None = (
            ordered_parents[0][0] if (ordered_parents and top_score >= 0.28) else None
        )
        sug_parent_label: str | None = (
            self.specs_by_id[sug_parent_id].label
            if sug_parent_id and sug_parent_id in self.specs_by_id
            else None
        )
        alt_labels: list[str] = []
        for p_id, score in ordered_parents[1:4]:
            if p_id in self.specs_by_id and score >= 0.25:
                lbl = self.specs_by_id[p_id].label
                if lbl != sug_parent_label and lbl not in alt_labels:
                    alt_labels.append(lbl)

        if existing_spec is not None and is_dedicated_leaf and existing_spec.id.count(".") >= 2:
            action: TaxonomyAction = "reinforce_existing_category"
        elif sug_parent_id is not None:
            action = "create_new_subcategory"
        else:
            action = "review_domain_concept"

        parent_conf = min(1.0, top_score / 1.5)
        return (
            action,
            existing_cid,
            existing_label,
            sug_parent_id,
            sug_parent_label,
            tuple(alt_labels),
            tuple(evidence),
            parent_conf,
        )

    # ------------------------------------------------------------------
    # Step 3: Corpus-Level Paradigm Aggregation & Granularity Selection
    # ------------------------------------------------------------------

    def discover_concept_paradigms(
        self,
        pois: Sequence[POI],
        *,
        min_support: int = 2,
    ) -> list[InducedConceptCategoryProposal]:
        """Aggregate morphosyntactic frames across POIs and induce optimal-granularity concepts."""
        if min_support < 2:
            raise ValueError("min_support must be at least 2 for concept induction.")

        occ_by_lemma: dict[str, list[ConceptFrameOccurrence]] = defaultdict(list)
        head_role_pois: dict[str, set[str]] = defaultdict(set)

        for poi in pois:
            if not poi.name or not poi.name.strip():
                continue
            analysis = self.resolver.analyze_phrase(poi.name.strip())
            if not analysis.tokens:
                continue
            for occ in self._extract_poi_frames(poi, analysis):
                occ_by_lemma[occ.concept_lemma].append(occ)
                if occ.venue_head_lemma:
                    head_role_pois[occ.venue_head_lemma].add(poi.id)

        # Unify ASCII-lossy spelling variants with their Turkish-diacritic canonical lemma
        # (e.g. "sac" -> "saç", "kofte" -> "köfte", "doner" -> "döner", "aracilik" -> "aracılık"),
        # while NEVER merging two distinct Turkish dictionary lemmas that differ in meaning:
        #   1. Two distinct diacritic-bearing dictionary words ("dış" vs "diş", "acı" vs "açı") NEVER merge.
        #   2. An ASCII dictionary word ("cam" [glass] vs "çam" [pine], "sac" [sheet] vs "saç" [hair])
        #      ONLY merges into a diacritic lemma if they share an ontology concept OR share a concrete
        #      syntactic context (same venue head, same sibling, or both take -CI agentive)!
        def _is_diacritic_loss_variant(alt: str, canonical: str) -> bool:
            if alt == canonical or len(alt) != len(canonical):
                return False
            for c_alt, c_can in zip(alt, canonical):
                if c_alt == c_can:
                    continue
                if c_alt.isascii() and c_alt == _ascii_fold(c_can):
                    continue
                return False
            alt_entries = self.resolver.lexicon.get_entries(alt)
            if not alt_entries:
                return True
            # Distinct diacritic-bearing dictionary lemma ("dış" != "diş") NEVER merges
            if alt != _ascii_fold(alt):
                return False
            # Pure-ASCII dictionary lemma ("cam" vs "çam", "sac" vs "saç", "doner" vs "döner"):
            # check ontology concept overlap OR shared syntactic context!
            can_entries = self.resolver.lexicon.get_entries(canonical)
            alt_cids = {
                s.concept_id
                for e in alt_entries
                for s in e.senses
                if s.concept_id and not s.sense_id.startswith("PROPER")
            }
            can_cids = {
                s.concept_id
                for e in can_entries
                for s in e.senses
                if s.concept_id and not s.sense_id.startswith("PROPER")
            }
            if alt_cids and (alt_cids & can_cids):
                return True
            alt_occs = occ_by_lemma.get(alt, ())
            can_occs = occ_by_lemma.get(canonical, ())
            alt_heads = {o.venue_head_lemma for o in alt_occs if o.venue_head_lemma}
            can_heads = {o.venue_head_lemma for o in can_occs if o.venue_head_lemma}
            if alt_heads & can_heads:
                return True
            alt_sibs = {o.coordinated_sibling for o in alt_occs if o.coordinated_sibling}
            can_sibs = {o.coordinated_sibling for o in can_occs if o.coordinated_sibling}
            if alt_sibs & can_sibs:
                return True
            ag_frames = {"AGENTIVE_POSSESSIVE_HEAD", "AGENTIVE_PREFIX_TITLE", "AGENTIVE_BARE_HEAD"}
            if any(o.frame_type in ag_frames for o in alt_occs) and any(
                o.frame_type in ag_frames for o in can_occs
            ):
                return True
            return False

        by_folded: dict[str, list[str]] = defaultdict(list)
        for lem in list(occ_by_lemma):
            by_folded[_ascii_fold(lem)].append(lem)
        for _folded, variants in by_folded.items():
            if len(variants) <= 1:
                continue
            # Prefer the variant with more Turkish diacritics (and higher occurrence count)
            variants.sort(
                key=lambda v: (
                    -sum(1 for ch in v if not ch.isascii()),
                    -len(occ_by_lemma[v]),
                    v,
                )
            )
            canonical_roots: list[str] = []
            for v in variants:
                target = next(
                    (c for c in canonical_roots if _is_diacritic_loss_variant(v, c)),
                    None,
                )
                if target is not None:
                    occ_by_lemma[target].extend(occ_by_lemma.pop(v))
                else:
                    canonical_roots.append(v)

        # Information-Theoretic Left-Boundary Expansion (Accessor Variety = 1 Law):
        # If a non-agentive compound modifier/fragment (e.g. "hatip" in "İmam Hatip Lisesi",
        # "kredi kooperatifi" in "Tarım Kredi Kooperatifi", or "aracılık" in "Sigorta Aracılık Hizmetleri")
        # has strict Left Accessor Variety == 1 (ZERO competing left tokens!) and that fixed common
        # Turkish NOUN L precedes >= min_support POIs and >= 75% of all occurrences, automatically
        # expand the concept boundary leftward to "L + lemma"!
        expanded_occ_by_lemma: dict[str, list[ConceptFrameOccurrence]] = {}
        for lem, occs in occ_by_lemma.items():
            distinct_pids = {o.poi_id for o in occs}
            has_ag = any(
                o.frame_type in {"AGENTIVE_POSSESSIVE_HEAD", "AGENTIVE_PREFIX_TITLE", "AGENTIVE_BARE_HEAD"}
                for o in occs
            )
            if (
                not has_ag
                and len(distinct_pids) >= min_support
                and all(
                    o.frame_type in {"COMPOUND_MODIFIER_HEAD", "COORDINATED_MODIFIER_HEAD"}
                    for o in occs
                )
            ):
                left_present = [o for o in occs if o.immediate_left_token]
                noun_left_pois = {
                    o.poi_id for o in left_present if o.immediate_left_is_noun
                }
                folded_lefts = {_ascii_fold(o.immediate_left_token or "") for o in left_present}
                if (
                    len(folded_lefts) == 1
                    and len(noun_left_pois) >= min_support
                    and len(noun_left_pois) >= 0.75 * len(distinct_pids)
                    and all(o.immediate_left_is_noun for o in left_present)
                ):
                    left_variants = [o.immediate_left_token for o in left_present if o.immediate_left_token]
                    left_variants.sort(
                        key=lambda v: (0 if v != _ascii_fold(v) else 1, v)
                    )
                    fixed_left = left_variants[0]
                    expanded_key = f"{fixed_left} {lem}"
                    rebased_occs: list[ConceptFrameOccurrence] = []
                    for o in occs:
                        # Strip the absorbed fixed_left token from the right edge of instance_context
                        new_inst = o.instance_context
                        if new_inst and new_inst != "<STANDALONE>":
                            itoks = new_inst.split()
                            if itoks and _ascii_fold(normalize_label(itoks[-1])) == _ascii_fold(fixed_left):
                                itoks.pop()
                            new_inst = " ".join(itoks) if itoks else "<STANDALONE>"
                        rebased_occs.append(
                            ConceptFrameOccurrence(
                                poi_id=o.poi_id,
                                poi_name=o.poi_name,
                                concept_lemma=expanded_key,
                                frame_type=o.frame_type,
                                surface_form=f"{_turkish_capitalize(fixed_left)} {o.surface_form}",
                                venue_head_lemma=o.venue_head_lemma,
                                coordinated_sibling=o.coordinated_sibling,
                                instance_context=new_inst,
                                idiomatic_concept_id=o.idiomatic_concept_id,
                            )
                        )
                    expanded_occ_by_lemma.setdefault(expanded_key, []).extend(rebased_occs)
                    continue
            expanded_occ_by_lemma.setdefault(lem, []).extend(occs)
        occ_by_lemma = expanded_occ_by_lemma

        proposals: list[InducedConceptCategoryProposal] = []
        productive_frame_set: frozenset[ConceptFrameType] = frozenset(
            {
                "AGENTIVE_POSSESSIVE_HEAD",
                "AGENTIVE_PREFIX_TITLE",
                "AGENTIVE_BARE_HEAD",
                "COMPOUND_MODIFIER_HEAD",
                "COORDINATED_MODIFIER_HEAD",
            }
        )

        for lemma, occs in occ_by_lemma.items():
            # Gate 1: Must have genuinely productive morphosyntactic frame backing.
            # Without -CI agentive specialization, require at least `min_support` distinct POIs
            # in productive frames (so a single "X Derneği" + a bare unrelated "Gölpark X"
            # never over-generalizes into "X Dernekleri").
            productive_occs = [o for o in occs if o.frame_type in productive_frame_set]
            if not productive_occs:
                continue

            # Gate 2: Reject superordinate venue heads that act predominantly as right-hand
            # heads of OTHER concepts in this corpus (unless taking dominant -CI specialization)
            agentive_poi_ids = {
                o.poi_id
                for o in productive_occs
                if o.frame_type in {"AGENTIVE_POSSESSIVE_HEAD", "AGENTIVE_PREFIX_TITLE", "AGENTIVE_BARE_HEAD"}
            }
            has_agentive = bool(agentive_poi_ids)
            all_poi_ids = {o.poi_id for o in occs}
            if len(all_poi_ids) < min_support:
                continue
            agentive_share = len(agentive_poi_ids) / len(all_poi_ids)
            # Dominant Agentive Law: a single 1-in-20 outlier -CI hit ("1× Sporcu" among 25 "Spor Salonu",
            # "1× Sigortacı" among 20 "Sigorta Acenteliği") MUST NOT commandeer the entire concept's
            # taxonomy gates or category naming!
            is_dominant_agentive = has_agentive and (
                agentive_share >= 0.30 or (len(agentive_poi_ids) >= 2 and agentive_share >= 0.25)
            )
            productive_poi_ids = {o.poi_id for o in productive_occs}
            if not has_agentive and len(productive_poi_ids) < min_support:
                continue
            if len(head_role_pois.get(lemma, ())) >= 2 and not is_dominant_agentive:
                continue

            # Collect distinct evidence facets
            frame_types: list[ConceptFrameType] = []
            agentive_surfaces: Counter[str] = Counter()
            venue_heads: Counter[str] = Counter()
            compound_surfaces: Counter[str] = Counter()
            siblings: Counter[str] = Counter()
            instances: Counter[str] = Counter()
            sample_pois: list[str] = []
            seen_sample_ids: set[str] = set()
            seen_sample_frames: set[ConceptFrameType] = set()

            # Prefer selecting samples covering distinct morphosyntactic frames first
            for occ in occs:
                if occ.frame_type not in frame_types:
                    frame_types.append(occ.frame_type)
                if occ.frame_type in {
                    "AGENTIVE_POSSESSIVE_HEAD",
                    "AGENTIVE_PREFIX_TITLE",
                    "AGENTIVE_BARE_HEAD",
                }:
                    agentive_surfaces[occ.surface_form] += 1
                elif occ.frame_type in {"COMPOUND_MODIFIER_HEAD", "COORDINATED_MODIFIER_HEAD"}:
                    compound_surfaces[occ.surface_form] += 1
                if occ.venue_head_lemma:
                    venue_heads[occ.venue_head_lemma] += 1
                if occ.coordinated_sibling:
                    siblings[occ.coordinated_sibling] += 1
                if occ.instance_context and occ.instance_context != "<STANDALONE>":
                    # Strip trailing toponyms ("Ali Van", "Ali Kastamonu" -> "Ali") so
                    # branches of one franchise chain don't inflate independent business diversity!
                    inst_toks = occ.instance_context.split()
                    while len(inst_toks) > 1 and _is_toponym_token(
                        normalize_label(inst_toks[-1]), None
                    ):
                        inst_toks.pop()
                    clean_inst = " ".join(inst_toks) if inst_toks else occ.instance_context
                    instances[clean_inst] += 1

                if (
                    occ.poi_id not in seen_sample_ids
                    and occ.frame_type not in seen_sample_frames
                    and len(sample_pois) < 6
                ):
                    seen_sample_ids.add(occ.poi_id)
                    seen_sample_frames.add(occ.frame_type)
                    sample_pois.append(occ.poi_name)

            # Fill remaining sample slots up to 6
            for occ in occs:
                if occ.poi_id not in seen_sample_ids and len(sample_pois) < 6:
                    seen_sample_ids.add(occ.poi_id)
                    sample_pois.append(occ.poi_name)

            # Compute Paradigm Richness (3 orthogonal linguistic axes):
            #   Axis 1: Derivational agentive specialization (-CI)
            #   Axis 2: Syntactic venue-head modification (X + VenueHead)
            #   Axis 3: Coordinated sibling usage (X ve Y + VenueHead)
            has_compound_head = any(
                o.frame_type == "COMPOUND_MODIFIER_HEAD" for o in occs
            )
            has_coord_head = any(
                o.frame_type == "COORDINATED_MODIFIER_HEAD" for o in occs
            )
            paradigm_richness = (
                int(has_agentive)
                + int(has_compound_head or (has_coord_head and bool(venue_heads)))
                + int(has_coord_head)
            )
            distinct_instances = len(instances)

            # Gate 3 (Granularity Quality & Instance Diversity Filter):
            # Avoid promoting a single brand/adjective/fragment when it has NO -CI agentive
            # specialization and fewer than 2 independent business instances (e.g. inst=1).
            is_known_dict_word = bool(self.resolver.lexicon.get_entries(lemma))
            if not has_agentive and distinct_instances < 2:
                continue
            if (
                not has_agentive
                and not has_coord_head
                and distinct_instances < 2
                and not is_known_dict_word
            ):
                continue
            # Also require either paradigm_richness >= 2, OR distinct_instances >= 2, OR len(venue_heads) >= 2
            if paradigm_richness < 2 and distinct_instances < 2 and len(venue_heads) < 2:
                continue

            # Gate 4 (Cross-Sector Head Coherence Guard):
            # If a non-dominant-agentive, non-coordinated lemma occurs ONLY with concrete heads belonging to
            # completely disjoint root domains (e.g. 'Ziraat Bankası' [services] + 'Ziraat Fakültesi'
            # [education], or 'Yapı Market' [retail] + 'Yapı Kooperatifi' [services]) and NO single
            # domain reaches min_support, reject the polysemy collision!
            if not is_dominant_agentive and not has_coord_head and len(venue_heads) >= 2:
                domain_pois: dict[str, set[str]] = defaultdict(set)
                for occ in occs:
                    h_lem = occ.venue_head_lemma
                    if not h_lem or h_lem in _AMBIGUOUS_CONTAINER_HEADS:
                        continue
                    dist_h = self._head_parent_counts.get(h_lem)
                    top_root: str | None = None
                    if h_lem == "market":
                        top_root = "retail"
                    elif dist_h:
                        top_p, top_cnt = dist_h.most_common(1)[0]
                        if (top_cnt / sum(dist_h.values())) >= 0.70:
                            top_root = self._root_domain(top_p)
                    else:
                        for entry in self.resolver.lexicon.get_entries(h_lem):
                            for sense in entry.senses:
                                if sense.concept_id and sense.concept_id in self.specs_by_id:
                                    top_root = self._root_domain(sense.concept_id)
                                    break
                            if top_root:
                                break
                    if top_root:
                        domain_pois[top_root].add(occ.poi_id)
                if len(domain_pois) >= 2 and max(len(s) for s in domain_pois.values()) < min_support:
                    continue

            idiomatic_cid = next(
                (o.idiomatic_concept_id for o in occs if o.idiomatic_concept_id),
                None,
            )

            (
                action,
                existing_cid,
                existing_label,
                sug_parent_id,
                sug_parent_label,
                alt_parent_labels,
                parent_evidence,
                parent_conf,
            ) = self._infer_parent_and_action(
                lemma=lemma,
                has_agentive=has_agentive,
                is_dominant_agentive=is_dominant_agentive,
                total_concept_pois=len(all_poi_ids),
                venue_heads=venue_heads,
                siblings=siblings,
                idiomatic_concept_id=idiomatic_cid,
            )

            # Synthesize canonical Turkish subcategory label & ID
            canon_concept = _turkish_title(lemma)
            dominant_head, dominant_head_cnt = (
                venue_heads.most_common(1)[0] if venue_heads else (None, 0)
            )
            dominant_head_inverse_harmony = bool(
                dominant_head is not None
                and any(
                    e.inverse_harmony
                    for e in self.resolver.lexicon.get_entries(dominant_head)
                )
            )
            total_vh_cnt = sum(venue_heads.values())
            dominant_head_share = (
                dominant_head_cnt / total_vh_cnt if total_vh_cnt > 0 else 0.0
            )
            # Only name a category with Turkish '-CI + -lAr' ("Kebapçılar", "Kahveciler", "Kumpirciler")
            # when -CI is genuinely dominant (>= 30% of POIs), NOT outnumbered by a specific
            # non-container venue head, AND a lone single-POI -CI outlier NEVER overrides an existing
            # non-agentive ontology category (e.g. 1× "Sigortacı" must not rename "Sigorta Acenteleri"
            # into "Sigortacılar", whereas genuine agentive categories like "Kebapçılar" or novel
            # concepts like "Kumpirciler" retain -CI + -lAr!).
            existing_spec_obj = self.specs_by_id.get(existing_cid) if existing_cid else None
            is_existing_non_agentive_cat = bool(
                action == "reinforce_existing_category"
                and existing_spec_obj is not None
                and normalize_label(lemma)
                not in {normalize_label(s) for s in existing_spec_obj.agentive_stems}
            )
            use_agentive_plural_label = (
                is_dominant_agentive
                and (
                    dominant_head is None
                    or dominant_head in _AMBIGUOUS_CONTAINER_HEADS
                    or dominant_head_cnt <= len(agentive_poi_ids)
                )
                and (not is_existing_non_agentive_cat or len(agentive_poi_ids) >= 2)
            )
            if idiomatic_cid is not None and existing_label is not None:
                proposed_cat_label = existing_label
                proposed_slug = _slugify_concept_id_segment(lemma)
            elif use_agentive_plural_label:
                proposed_cat_label = _inflect_turkish_agentive_plural(lemma)
                proposed_slug = _slugify_concept_id_segment(
                    _inflect_turkish_agentive_singular(lemma)
                )
            elif (
                dominant_head is not None
                and " " not in lemma
                and (len(venue_heads) == 1 or dominant_head_share >= 0.50)
            ):
                proposed_cat_label = (
                    f"{canon_concept} {_inflect_turkish_head_plural_possessive(dominant_head, inverse_harmony=dominant_head_inverse_harmony)}"
                )
                proposed_slug = (
                    f"{_slugify_concept_id_segment(lemma)}_"
                    f"{_slugify_concept_id_segment(dominant_head)}"
                )
            elif " " in lemma and lemma.endswith(("ları", "leri")):
                proposed_cat_label = canon_concept
                proposed_slug = _slugify_concept_id_segment(lemma)
            elif " " in lemma and dominant_head is not None:
                # Multi-word compound: either already ends with singular possessive head
                # ("jandarma karakolu" -> "Jandarma Karakolları", "tarım kredi kooperatifi" -> "Tarım Kredi Kooperatifleri")
                # OR is a left-expanded modifier preceding dominant_head ("imam hatip" + "lise" -> "İmam Hatip Liseleri")!
                lemma_parts = lemma.split()
                last_stripped = _strip_inflectional_for_bootstrap(lemma_parts[-1])
                if _ascii_fold(last_stripped) == _ascii_fold(dominant_head):
                    prefix_title = _turkish_title(" ".join(lemma_parts[:-1]))
                    proposed_cat_label = (
                        f"{prefix_title} {_inflect_turkish_head_plural_possessive(dominant_head, inverse_harmony=dominant_head_inverse_harmony)}"
                    )
                    proposed_slug = _slugify_concept_id_segment(
                        f"{' '.join(lemma_parts[:-1])} {dominant_head}"
                    )
                else:
                    proposed_cat_label = (
                        f"{canon_concept} {_inflect_turkish_head_plural_possessive(dominant_head, inverse_harmony=dominant_head_inverse_harmony)}"
                    )
                    proposed_slug = _slugify_concept_id_segment(f"{lemma} {dominant_head}")
            elif action == "reinforce_existing_category" and existing_label is not None:
                # Use the clean professional ontology label ("Sigorta Acenteleri", "Spor Salonları ve Kulüpleri",
                # "Çay Bahçeleri") instead of generic "<Concept> Hizmetleri" when reinforcing an existing node!
                proposed_cat_label = existing_label
                proposed_slug = _slugify_concept_id_segment(lemma)
            else:
                proposed_cat_label = f"{canon_concept} Hizmetleri" if len(venue_heads) >= 2 else f"{canon_concept} Mekanları"
                proposed_slug = _slugify_concept_id_segment(lemma)

            # Prevent self-parenting (e.g. "Güzellik Salonları -> Güzellik Salonları" or
            # "Çay Bahçeleri -> Çay Bahçeleri"): when proposed label matches the suggested
            # parent's label, treat that node as the existing category to reinforce!
            if (
                sug_parent_id is not None
                and sug_parent_label is not None
                and normalize_label(proposed_cat_label) == normalize_label(sug_parent_label)
            ):
                matched_spec = self.specs_by_id[sug_parent_id]
                action = "reinforce_existing_category"
                existing_cid = matched_spec.id
                existing_label = matched_spec.label
                if matched_spec.parent_id and matched_spec.parent_id in self.specs_by_id:
                    sug_parent_id = matched_spec.parent_id
                    sug_parent_label = self.specs_by_id[sug_parent_id].label

            if existing_cid is not None and action == "reinforce_existing_category":
                proposed_cid = existing_cid
            elif sug_parent_id is not None:
                proposed_cid = f"{sug_parent_id}.{proposed_slug}"
            else:
                proposed_cid = f"discovered.{proposed_slug}"

            # Build ready-to-use ontology keywords & agentive stems
            kw_candidates: list[str] = []
            if has_agentive:
                kw_candidates.append(_inflect_turkish_agentive_singular(lemma))
            if " " not in lemma:
                for h_lem, _ in venue_heads.most_common(3):
                    kw_candidates.append(f"{lemma} {h_lem}")
            kw_candidates.append(lemma)
            suggested_keywords = tuple(dict.fromkeys(kw_candidates))
            suggested_agentive_stems = (lemma,) if has_agentive else ()

            # Confidence calibration combining support, paradigm richness, instance diversity & parent evidence
            raw_conf = (
                0.48
                + 0.12 * min(3, paradigm_richness)
                + 0.05 * min(3, max(0, len(all_poi_ids) - 1))
                + 0.04 * min(3, distinct_instances)
                + 0.08 * parent_conf
            )
            confidence = round(min(0.97, raw_conf), 3)

            # Compose rich, human-readable Turkish Knowledge Summary & Granularity Rationale
            summary_parts: list[str] = [
                f"'{canon_concept}' kavramı {len(all_poi_ids)} farklı POI'de "
                f"{len(frame_types)} ayrı dilbilgisel kalıpta tespit edildi."
            ]
            if agentive_surfaces:
                ag_list = ", ".join(k for k, _ in agentive_surfaces.most_common(3))
                summary_parts.append(f"Uzmanlık eki (-CI) kanıtı: {ag_list}.")
            if venue_heads:
                vh_list = ", ".join(_turkish_capitalize(k) for k, _ in venue_heads.most_common(4))
                summary_parts.append(f"Odaklı mekân başları: {vh_list}.")
            if siblings:
                sib_list = ", ".join(_turkish_capitalize(k) for k, _ in siblings.most_common(3))
                summary_parts.append(f"Eşgüdümlü kardeş kavram(lar): {sib_list}.")

            inst_preview = ", ".join(k for k, _ in instances.most_common(3))
            head_preview = ", ".join(_turkish_capitalize(k) for k, _ in venue_heads.most_common(2))
            granularity_parts: list[str] = []
            if inst_preview:
                granularity_parts.append(
                    f"İşletme-özel adlar ({inst_preview}) aşırı spesifik olduğu için genellendi"
                )
            if head_preview:
                granularity_parts.append(
                    f"üst mekân başları ({head_preview}) aşırı genel olduğu için üst kategori belirleyicisi olarak ayrıldı"
                )
            granularity_parts.append(
                f"temel düzeyde (basic-level) '{canon_concept}' kavramı seçildi."
            )
            raw_gran = "; ".join(granularity_parts)
            granularity_rationale = (
                _turkish_capitalize(raw_gran[0]) + raw_gran[1:] if raw_gran else ""
            )

            if action == "reinforce_existing_category" and existing_label and sug_parent_label:
                review_note = (
                    f"Ontolojideki '{sug_parent_label} > {existing_label}' kategorisi veriyle "
                    f"doğrulandı; yeni gözlenen yüzey kalıpları ({', '.join(suggested_keywords[:4])}) "
                    f"anahtar kelime listesini zenginleştirmek için öneriliyor."
                )
            elif action == "create_new_subcategory" and sug_parent_label:
                if alt_parent_labels and not siblings and all(
                    h in _AMBIGUOUS_CONTAINER_HEADS for h in venue_heads
                ):
                    review_note = (
                        f"YENİ KATEGORİ ÖNERİSİ: '{sug_parent_label}' altına '{proposed_cat_label}' "
                        f"alt kategorisi eklenmesi önerilir (alternatif üst dallar: "
                        f"{', '.join(alt_parent_labels[:2])}; uzman onayı gerektirir)."
                    )
                else:
                    review_note = (
                        f"YENİ KATEGORİ ÖNERİSİ: '{sug_parent_label}' altına '{proposed_cat_label}' "
                        f"alt kategorisi eklenmesi önerilir (uzman onayıyla tek tıkla ontolojiye aktarılabilir)."
                    )
            else:
                review_note = (
                    f"Yeni alan kavramı '{canon_concept}'; üst kategori ataması uzman incelemesine sunuldu."
                )

            proposals.append(
                InducedConceptCategoryProposal(
                    concept_lemma=lemma,
                    canonical_concept_label=canon_concept,
                    support=len(all_poi_ids),
                    paradigm_richness=paradigm_richness,
                    observed_frames=tuple(frame_types),
                    observed_frame_labels_tr=tuple(FRAME_LABELS_TR[f] for f in frame_types),
                    has_agentive_specialization=has_agentive,
                    agentive_surfaces=tuple(k for k, _ in agentive_surfaces.most_common(5)),
                    focused_venue_heads=tuple(
                        _turkish_capitalize(k) for k, _ in venue_heads.most_common(5)
                    ),
                    compound_surfaces=tuple(k for k, _ in compound_surfaces.most_common(5)),
                    coordinated_siblings=tuple(
                        _turkish_capitalize(k) for k, _ in siblings.most_common(5)
                    ),
                    distinct_instance_count=distinct_instances,
                    instance_contexts=tuple(k for k, _ in instances.most_common(6)),
                    sample_pois=tuple(sample_pois),
                    taxonomy_action=action,
                    taxonomy_action_label_tr=TAXONOMY_ACTION_LABELS_TR[action],
                    proposed_concept_id=proposed_cid,
                    proposed_category_label=proposed_cat_label,
                    suggested_parent_id=sug_parent_id,
                    suggested_parent_label=sug_parent_label,
                    alternative_parent_labels=alt_parent_labels,
                    existing_concept_id=existing_cid,
                    existing_category_label=existing_label,
                    suggested_keywords=suggested_keywords,
                    suggested_agentive_stems=suggested_agentive_stems,
                    confidence=confidence,
                    knowledge_summary=" ".join(summary_parts),
                    granularity_rationale=granularity_rationale,
                    parent_induction_evidence=parent_evidence,
                    expert_review_note=review_note,
                )
            )

        proposals.sort(
            key=lambda p: (
                -p.paradigm_richness,
                -p.support,
                -p.confidence,
                p.canonical_concept_label.casefold(),
            )
        )
        return proposals
