"""Formal Context-Free Grammar & CYK Chart Parser for Turkish POI Phrases.

Layer 3A (Pure Turkish Syntax — Sense- & Ontology-Agnostic):
Enumerates all grammatically well-formed recursive binary constituency trees
for Turkish nominal, spatial-adjunct, instrumental, and coordinated phrases
strictly from Layer 1-2 morphosyntactic leaf features.

Core Turkish grammatical laws encoded directly in the CFG (zero domain hacks):
1. Obligatory left *tamlayan* for ``N_POSS3`` (``-(s)I``): a possessive head
   noun (``tesisi``, ``bahçesi``, ``fabrikası``, ``müzesi``, ``bankası``)
   cannot promote to an independent NP without first binding to a left
   tamlayan (``NP_BARE``, ``NP_GEN``, ``NP_POSS``, or ``NP_COORD_BARE``).
2. Turkish right-headed compound closure: an already-possessive compound
   ``NP_POSS`` combines rightward only with ``N_POSS3``, ``NP_POSS``,
   ``N_SPATIAL_REL``, ``POSTP_INST``, or a coordination tail — never forming
   an unmarked bare nominal unless strict grammar yields zero parses.
3. Obligatory right *tamlanan* for ``NP_GEN`` (``-(n)In``): a genitive-marked
   tamlayan (``Hasan'ın``, ``Ali Usta'nın``) binds only to ``N_POSS3``,
   ``NP_POSS``, or ``N_SPATIAL_REL``.
4. Spatial / Postpositional Adjunct Law (``PP_SPATIAL``): a landmark NP
   followed by an inflected Turkish spatial relational noun
   (``karşısında``, ``karşısı``, ``yanındaki``, ``arkasında``, ``içindeki``,
   ``üzerinde``, ``altında``, ``civarında``) or a locative ``-ki`` relativizer
   (``ADJP_REL``: ``caddedeki``, ``kattaki``) closes into an adjunct
   ``PP_SPATIAL`` that modifies the subject NP from the left or right without
   contaminating the subject's internal tamlayan-tamlanan structure.
   A bare ``PP_SPATIAL`` root with no subject NP (``Adalet Sarayı Karşısı``,
   ``Belediye Yanı``) represents a location-only reference, not a venue type.
5. First-Class Coordination Law (``ve``, ``veya``, coordinating ``ile``):
   Binarized in Chomsky Normal Form so CYK enumerates BOTH structural scopes:
   - Shared-head modifier coordination: ``[[Döner [ve İskender]] Salonu]``,
     ``[[Ağız [ve Diş]] [Sağlığı Polikliniği]]``, ``[[Kültür [ile Sanat]] Merkezi]``
   - Multi-venue coordination: ``[Kafe [ve [Oyun Salonu]]]``, ``[Market [ve Manav]]``
6. Instrumental / Comitative Adjunct Law (``ile``, ``-(y)lA``):
   ``[Lazer ile] [Epilasyon Merkezi]``, ``[Odun ateşiyle] [Pide Salonu]``.
7. Positional homograph law: a clause-initial token (``i == 0``) whose only
   dictionary parse is ``N_POSS3`` (e.g. proper names ``Hakkı``, ``Fehmi``)
   is also licensed as ``NP_BARE`` because no left tamlayan can precede it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Literal

from poi_classifier.text import normalize_label

if TYPE_CHECKING:
    from poi_classifier.domain.turkish_morphosyntax import (
        PhraseConstituent,
        ScoredWordHypothesis,
    )

NPCategory = Literal[
    "N_POSS3",
    "NP_BARE",
    "NP_POSS_PERS",
    "NP_GEN",
    "NP_POSS",
    "N_SPATIAL_REL",
    "NP_LOC",
    "NP_ACC",
    "NP_DAT",
    "NP_ABL",
    "PP_DIR_RANGE",
    "ADJP_REL",
    "PP_SPATIAL",
    "CONJ",
    "POSTP_INST",
    "PP_INST",
    "COORD_TAIL_BARE",
    "COORD_TAIL_POSS",
    "NP_COORD_BARE",
    "NP_COORD_MULTI",
    "POI_PHRASE",
    "VERB_HEAD",
    "VP",
]

GrammarRuleName = Literal[
    "LEX_BARE",
    "LEX_POSS_PERS",
    "LEX_POSS3",
    "LEX_GEN",
    "LEX_SPATIAL_REL",
    "LEX_ADJP_REL",
    "LEX_NP_LOC",
    "LEX_NP_ACC",
    "LEX_NP_DAT",
    "LEX_NP_ABL",
    "LEX_CONJ",
    "LEX_POSTP_INST",
    "LEX_NP_INST",
    "LEX_VERB",
    "BARE_MODIFICATION",
    "PERS_POSS_MODIFICATION",
    "PERS_POSS_HEAD_MOD",
    "GEN_MODIFICATION",
    "LOC_MODIFICATION",
    "INDEFINITE_COMPOUND",
    "DEFINITE_COMPOUND",
    "CHAINED_LEFT_COMPOUND",
    "CHAINED_RIGHT_COMPOUND",
    "CHAINED_DEFINITE_COMPOUND",
    "CHAINED_DOUBLE_COMPOUND",
    "COLLOQUIAL_POST_POSS_HEAD",
    "SPATIAL_PP",
    "SPATIAL_REL_MOD",
    "SPATIAL_PP_STACK",
    "POI_SPATIAL_LEFT",
    "POI_SPATIAL_RIGHT",
    "POI_SPATIAL_WRAP",
    "COORD_RHS_BARE",
    "COORD_RHS_POSS",
    "COORD_SHARED_MOD",
    "SHARED_HEAD_INDEFINITE",
    "SHARED_HEAD_COMPOUND",
    "SHARED_HEAD_BARE",
    "MULTI_VENUE_COORD",
    "INST_PP",
    "INST_ADJUNCT_LEFT",
    "ABL_DAT_RANGE",
    "DIR_RANGE_MOD",
    "DAT_MODIFICATION",
    "DAT_COMPOUND_MOD",
    "ABL_MODIFICATION",
    "ABL_COMPOUND_MOD",
    "OBJECT_VERB",
    "DATIVE_VERB",
    "ABLATIVE_VERB",
    "LOCATIVE_VERB",
    "SPATIAL_VERB",
    "INST_VERB",
    "BARE_COMP_VERB",
]

GRAMMAR_RULE_LABELS_TR: dict[GrammarRuleName, str] = {
    "LEX_BARE": "Yalın Ad / Sözcük",
    "LEX_POSS_PERS": "1./2. Kişi İyelikli Ad (-m/-n/-mIz/-nIz)",
    "LEX_POSS3": "İyelikli Tamlanan (-(s)I)",
    "LEX_GEN": "İlgi Ekli Tamlayan (-(n)In)",
    "LEX_SPATIAL_REL": "Konum İlişki Başı (karşısında/yanındaki/arkası)",
    "LEX_ADJP_REL": "Sıfatlaştıran Yer Öbeği (-dAki)",
    "LEX_NP_LOC": "Bulunma Durumlu Ad (-dA)",
    "LEX_NP_ACC": "Belirtme Durumlu Nesne (-(y)I)",
    "LEX_NP_DAT": "Yönelme Durumlu Ad (-(y)A)",
    "LEX_NP_ABL": "Ayrılma Durumlu Ad (-DAn)",
    "LEX_CONJ": "Eşgüdüm Bağlacı (ve / veya / ile)",
    "LEX_POSTP_INST": "Araç / Birliktelik İlgeci (ile)",
    "LEX_NP_INST": "Vasıta Ekli Ad (-(y)lA)",
    "LEX_VERB": "Eylem Başı (Fiil)",
    "BARE_MODIFICATION": "Takısız / Sıfat / Özel Ad Öbeği",
    "PERS_POSS_MODIFICATION": "Kişi İyelikli Tamlayan + Ad Öbeği",
    "PERS_POSS_HEAD_MOD": "Ad + 1./2. Kişi İyelikli Baş",
    "GEN_MODIFICATION": "İlgi Ekli Tamlayan Öbeği",
    "LOC_MODIFICATION": "Bulunma Durumlu Tamlayan Öbeği (NP + NP_LOC)",
    "INDEFINITE_COMPOUND": "Belirtisiz İsim Tamlaması",
    "DEFINITE_COMPOUND": "Belirtili İsim Tamlaması",
    "CHAINED_LEFT_COMPOUND": "Zincirleme Tamlama (Tamlayanı Tamlama)",
    "CHAINED_RIGHT_COMPOUND": "Zincirleme Tamlama (Tamlananı Tamlama)",
    "CHAINED_DEFINITE_COMPOUND": "Belirtili Zincirleme Tamlama",
    "CHAINED_DOUBLE_COMPOUND": "Çift Tamlamalı Zincirleme Tamlama",
    "COLLOQUIAL_POST_POSS_HEAD": "İyelik Düşmeli / Yabancı Baş Öbeği",
    "SPATIAL_PP": "Konum / Referans Eklentisi (PP_SPATIAL)",
    "SPATIAL_REL_MOD": "Sıfatlaştıran Konum Eklentisi (-dAki)",
    "SPATIAL_PP_STACK": "Zincirleme Konum Eklentisi",
    "POI_SPATIAL_LEFT": "Ön Konum Eklentili Mekân İfadesi",
    "POI_SPATIAL_RIGHT": "Art Konum Eklentili Mekân İfadesi",
    "POI_SPATIAL_WRAP": "Çoklu Konum Eklentili Mekân İfadesi",
    "COORD_RHS_BARE": "Bağlaç + Yalın Öbek (ve/ile Y)",
    "COORD_RHS_POSS": "Bağlaç + İyelikli Öbek (ve/ile Y-sI)",
    "COORD_SHARED_MOD": "Eşgüdümlü Tamlayan Öbeği (X ve/ile Y)",
    "SHARED_HEAD_INDEFINITE": "Ortak Başlı Eşgüdümlü Tamlama ([X ve Y] + Baş-sI)",
    "SHARED_HEAD_COMPOUND": "Ortak Başlı Zincirleme Eşgüdüm ([X ve Y] + [A B-sI])",
    "SHARED_HEAD_BARE": "Ortak Başlı Takısız Eşgüdüm ([X ve Y] + Baş)",
    "MULTI_VENUE_COORD": "Çoklu Mekân Eşgüdümü (Mekân 1 ve Mekân 2)",
    "INST_PP": "Araç / Birliktelik Öbeği (NP + ile)",
    "INST_ADJUNCT_LEFT": "Araç / Yöntem Eklentili Mekân ([X ile/-(y)lA] + NP)",
    "ABL_DAT_RANGE": "Ayrılma → Yönelme Aralığı (-DAn -(y)A, ör. evden eve)",
    "DIR_RANGE_MOD": "Yön Aralığı Niteleyicili Öbek ([evden eve] + NP)",
    "DAT_MODIFICATION": "Yönelme Ekli Ad Öbeği (NP_DAT + NP_BARE, ör. Geleceğe Adım)",
    "DAT_COMPOUND_MOD": "Yönelme Ekli Tamlama (NP_DAT + NP_POSS)",
    "ABL_MODIFICATION": "Ayrılma Ekli Ad / Ortaç Öbeği (NP_ABL + NP_BARE, ör. Güneşten Gelen)",
    "ABL_COMPOUND_MOD": "Ayrılma Ekli Tamlama (NP_ABL + NP_POSS, ör. Doğadan Lezzetler)",
    "OBJECT_VERB": "Belirtili Nesne + Eylem (NP_ACC + VERB)",
    "DATIVE_VERB": "Yönelme Tümleci + Eylem (NP_DAT + VERB)",
    "ABLATIVE_VERB": "Ayrılma Tümleci + Eylem (NP_ABL + VERB)",
    "LOCATIVE_VERB": "Bulunma Tümleci + Eylem (NP_LOC + VERB)",
    "SPATIAL_VERB": "Konum Eklentisi + Eylem (PP_SPATIAL + VERB)",
    "INST_VERB": "Araç Eklentisi + Eylem (PP_INST + VERB)",
    "BARE_COMP_VERB": "Yalın Tümleç + Eylem (NP_BARE + VERB)",
}

_CASE_SUFFIX_FUNCTIONS: frozenset[str] = frozenset(
    {"ACCUSATIVE", "GENITIVE", "DATIVE", "LOCATIVE", "ABLATIVE", "INSTRUMENTAL"}
)
_NON_GEN_CASE_FUNCTIONS: frozenset[str] = frozenset(
    {"ACCUSATIVE", "DATIVE", "LOCATIVE", "ABLATIVE", "INSTRUMENTAL"}
)
_PERSONAL_POSS_FUNCTIONS: frozenset[str] = frozenset(
    {"POSSESSIVE_1SG", "POSSESSIVE_2SG", "POSSESSIVE_1PL", "POSSESSIVE_2PL"}
)
_APOSTROPHE_GENITIVE_SURFACES: frozenset[str] = frozenset(
    {"ın", "in", "un", "ün", "nın", "nin", "nun", "nün"}
)
# Pure Turkish orthography: apostrophe-delimited inflectional case/clitic suffixes
# attached to proper-noun stems ("Hasan'ın", "İzmir'de", "Kadıköy'deki", "Ankara'ya",
# "İstanbul'dan", "Ahmet'le", "Atatürk'ü"). Maps normalized suffix surface to
# (licensed_categories, canonical_function_tags).
_APOSTROPHE_INFLECTION_MAP: dict[str, tuple[tuple[NPCategory, ...], tuple[str, ...]]] = {
    # Genitive (İlgi)
    **{
        s: (("NP_GEN",), ("GENITIVE",))
        for s in ("ın", "in", "un", "ün", "nın", "nin", "nun", "nün")
    },
    # Locative + relational -ki ("İzmir'deki", "Kadıköy'deki", "Türkiye'deki")
    **{
        s: (("ADJP_REL",), ("LOCATIVE+RELATIONAL_KI",))
        for s in ("daki", "deki", "taki", "teki", "ndaki", "ndeki")
    },
    # Locative (Bulunma: "İzmir'de", "Kızılay'da", "Beşiktaş'ta")
    **{
        s: (("NP_LOC",), ("LOCATIVE",))
        for s in ("da", "de", "ta", "te", "nda", "nde")
    },
    # Ablative (Ayrılma: "İstanbul'dan", "Ankara'dan")
    **{
        s: (("NP_ABL",), ("ABLATIVE",))
        for s in ("dan", "den", "tan", "ten", "ndan", "nden")
    },
    # Dative (Yönelme: "Ankara'ya", "İzmir'e", "Atatürk'e")
    **{
        s: (("NP_DAT",), ("DATIVE",))
        for s in ("a", "e", "ya", "ye", "na", "ne")
    },
    # Instrumental / Comitative (Vasıta: "Ahmet'le", "Ali'yle")
    **{
        s: (("PP_INST",), ("INSTRUMENTAL",))
        for s in ("la", "le", "yla", "yle")
    },
    # 3sg Possessive with s-buffer ("Türkiye'si", "Ankara'sı")
    **{
        s: (("N_POSS3",), ("POSSESSIVE_3SG",))
        for s in ("sı", "si", "su", "sü")
    },
    # Accusative with y-buffer ("Ankara'yı", "Ali'yi")
    **{
        s: (("NP_ACC",), ("ACCUSATIVE",))
        for s in ("yı", "yi", "yu", "yü")
    },
    # Ambiguous -I after consonant-final proper stem ("Atatürk'ü", "İzmir'i"):
    # preserve BOTH possessive-3sg and accusative for syntactic disambiguation!
    **{
        s: (("N_POSS3", "NP_ACC"), ("POSSESSIVE_3SG", "ACCUSATIVE"))
        for s in ("ı", "i", "u", "ü")
    },
}
_APOSTROPHE_RE_TEMPLATE = r"{host}\s*['’`´]\s*{suffix}"

# Pure uninflected Turkish spatial relational base lemmas (yer-yön adları).
# Owned strictly by Layer 3A (syntax): Layer 0-1-2 perform pure Turkish morphology
# (e.g. "karşısında" -> karşı + -sı[POSSESSIVE_3SG] + -nda[LOCATIVE],
# "bitişiğinde" -> bitişik + -i[POSSESSIVE_3SG] + -nde[LOCATIVE]), and Layer 3A
# classifies a token as N_SPATIAL_REL ONLY when its base lemma belongs here AND
# it carries spatial inflection (POSSESSIVE_3SG / LOCATIVE / RELATIONAL_KI).
# Bare forms ("iç giyim", "dış ticaret", "üst geçit", "yan sanayi", "ön büro")
# remain ordinary NP_BARE modifiers!
SPATIAL_RELATIONAL_ROOTS: frozenset[str] = frozenset(
    {
        "karşı",
        "yan",
        "arka",
        "ön",
        "iç",
        "dış",
        "üst",
        "üzer",
        "alt",
        "kenar",
        "köşe",
        "yakın",
        "civar",
        "çevre",
        "giriş",
        "çıkış",
        "çapraz",
        "bitişik",
        "hiza",
    }
)

# Layer-3A-only ASCII fallback for 2-3 char non-ASCII spatial roots ("ön", "iç", "dış", "üst")
# whose roots are below Layer-0's 4-char ASCII-Trie threshold.
_SHORT_ASCII_SPATIAL_SURFACES: frozenset[str] = frozenset(
    {
        "onu",
        "onunde",
        "onundeki",
        "ici",
        "icinde",
        "icindeki",
        "disi",
        "disinda",
        "disindaki",
        "ustu",
        "ustunde",
        "ustundeki",
    }
)

_COORDINATOR_SURFACES: frozenset[str] = frozenset({"ve", "veya"})
_ILE_SURFACES: frozenset[str] = frozenset({"ile"})


def is_spatial_relator_token(
    raw_token: str,
    hyps: Sequence[ScoredWordHypothesis],
) -> bool:
    """Layer-3A check: True iff Layer-2 morphology parses token as an inflected spatial noun."""
    norm = normalize_label(raw_token)
    if norm in _SHORT_ASCII_SPATIAL_SURFACES:
        return True
    for h in hyps:
        if h.morphotactic_prob < 0.25 or h.combined_word_prob < 0.05:
            continue
        lem = h.root_entry.lemma
        if lem not in SPATIAL_RELATIONAL_ROOTS:
            continue
        funcs = {a.function for a in h.applied_suffixes}
        # Must carry spatial inflection (POSS3 / LOCATIVE / RELATIONAL_KI);
        # bare roots ("iç giyim", "ön büro", "üst geçit") are NOT spatial relators.
        if h.has_possessive_3sg or "LOCATIVE" in funcs or "RELATIONAL_KI" in funcs:
            return True
    return False


@dataclass(frozen=True)
class AtomicNPUnit:
    """One indivisible syntactic leaf unit fed into the Turkish CYK parser."""

    start_token: int
    end_token: int
    raw_text: str
    categories: tuple[NPCategory, ...]
    is_adjective_only: bool = False
    is_atomic_entity: bool = False
    is_numeral: bool = False
    category_priors: tuple[tuple[NPCategory, float], ...] = ()
    category_chains: tuple[tuple[NPCategory, tuple[str, ...]], ...] = ()

    def prior_for(self, cat: NPCategory) -> float:
        for c, p in self.category_priors:
            if c == cat:
                return p
        return 1.0

    def chains_for(self, cat: NPCategory) -> tuple[str, ...]:
        for c, ch in self.category_chains:
            if c == cat:
                return ch
        return ()


@dataclass(frozen=True)
class SyntaxTreeNode:
    """One immutable node in a recursive binary Turkish phrase parse tree."""

    category: NPCategory
    rule: GrammarRuleName
    start_token: int
    end_token: int
    raw_text: str
    structural_prior: float
    left: SyntaxTreeNode | None = None
    right: SyntaxTreeNode | None = None
    is_colloquial_fallback: bool = False
    supporting_chains: tuple[str, ...] = ()

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None

    @property
    def token_length(self) -> int:
        return self.end_token - self.start_token

    def format_brackets(self, *, is_root: bool = True) -> str:
        """Render exact recursive constituency bracketing, e.g. '[[Akköy Park] [Çay Bahçesi]]'."""
        if self.is_leaf:
            return self.raw_text
        assert self.left is not None and self.right is not None
        left_str = self.left.format_brackets(is_root=False)
        right_str = self.right.format_brackets(is_root=False)
        inner = f"{left_str} {right_str}"
        return f"[{inner}]" if (is_root or not self.is_leaf) else inner

    def collect_all_nodes(self) -> list[SyntaxTreeNode]:
        """Return pre-order list of all nodes in this syntax tree."""
        out: list[SyntaxTreeNode] = [self]
        if self.left is not None:
            out.extend(self.left.collect_all_nodes())
        if self.right is not None:
            out.extend(self.right.collect_all_nodes())
        return out


# Binary CFG production table (supports multiple productions per (left, right) pair so
# genuine structural ambiguities such as shared-head vs multi-venue coordination are
# both generated cleanly and resolved semantically in Layer 3B!):
# (left_cat, right_cat) -> tuple of (result_cat, rule_name, rule_prior)
_STRICT_BINARY_RULES_MULTI: dict[
    tuple[NPCategory, NPCategory], tuple[tuple[NPCategory, GrammarRuleName, float], ...]
] = {
    # --- 1. Core Turkish Nominal Compounds & Modification ---
    ("NP_BARE", "NP_BARE"): (("NP_BARE", "BARE_MODIFICATION", 0.88),),
    ("NP_BARE", "NP_GEN"): (("NP_GEN", "GEN_MODIFICATION", 0.96),),
    ("NP_BARE", "N_POSS3"): (("NP_POSS", "INDEFINITE_COMPOUND", 0.94),),
    ("NP_GEN", "N_POSS3"): (("NP_POSS", "DEFINITE_COMPOUND", 0.97),),
    ("NP_POSS", "N_POSS3"): (("NP_POSS", "CHAINED_LEFT_COMPOUND", 0.95),),
    ("NP_BARE", "NP_POSS"): (("NP_POSS", "CHAINED_RIGHT_COMPOUND", 0.94),),
    ("NP_GEN", "NP_POSS"): (("NP_POSS", "CHAINED_DEFINITE_COMPOUND", 0.97),),
    ("NP_POSS", "NP_POSS"): (("NP_POSS", "CHAINED_DOUBLE_COMPOUND", 0.96),),

    # --- 1B. 1st/2nd-Person Possessive Nominals (NP_POSS_PERS: "Evim Emlak", "Köyümüz Lokantası", "Güzel Evim") ---
    ("NP_POSS_PERS", "NP_BARE"): (("NP_BARE", "PERS_POSS_MODIFICATION", 0.82),),
    ("NP_POSS_PERS", "N_POSS3"): (("NP_POSS", "INDEFINITE_COMPOUND", 0.88),),
    ("NP_POSS_PERS", "NP_POSS"): (("NP_POSS", "CHAINED_RIGHT_COMPOUND", 0.84),),
    ("NP_POSS_PERS", "N_SPATIAL_REL"): (("PP_SPATIAL", "SPATIAL_PP", 0.92),),
    ("NP_POSS_PERS", "ADJP_REL"): (("PP_SPATIAL", "SPATIAL_REL_MOD", 0.92),),
    ("NP_POSS_PERS", "POSTP_INST"): (("PP_INST", "INST_PP", 0.92),),
    ("NP_POSS_PERS", "VERB_HEAD"): (("VP", "BARE_COMP_VERB", 0.84),),
    ("NP_GEN", "NP_POSS_PERS"): (("NP_POSS", "DEFINITE_COMPOUND", 0.96),),
    ("NP_BARE", "NP_POSS_PERS"): (("NP_POSS_PERS", "PERS_POSS_HEAD_MOD", 0.74),),
    ("PP_SPATIAL", "NP_POSS_PERS"): (("POI_PHRASE", "POI_SPATIAL_LEFT", 0.90),),
    ("ADJP_REL", "NP_POSS_PERS"): (("POI_PHRASE", "POI_SPATIAL_LEFT", 0.88),),
    ("NP_POSS_PERS", "PP_SPATIAL"): (("POI_PHRASE", "POI_SPATIAL_RIGHT", 0.90),),

    # --- 2. Turkish Spatial / Postpositional Adjuncts (PP_SPATIAL & ADJP_REL) ---
    # Landmark NP + Spatial Relator ("Yatağan devlet hastanesi karşısında", "Adliye karşısı",
    # "Migros yanındaki", "Havalimanı içindeki", "Eski hastane arkası")
    ("NP_BARE", "N_SPATIAL_REL"): (("PP_SPATIAL", "SPATIAL_PP", 0.96),),
    ("NP_POSS", "N_SPATIAL_REL"): (("PP_SPATIAL", "SPATIAL_PP", 0.97),),
    ("NP_GEN", "N_SPATIAL_REL"): (("PP_SPATIAL", "SPATIAL_PP", 0.97),),
    ("NP_COORD_BARE", "N_SPATIAL_REL"): (("PP_SPATIAL", "SPATIAL_PP", 0.95),),
    # Landmark NP + Locative-ki Relativizer ("Atatürk Caddesindeki", "2. Kattaki")
    ("NP_BARE", "ADJP_REL"): (("PP_SPATIAL", "SPATIAL_REL_MOD", 0.95),),
    ("NP_POSS", "ADJP_REL"): (("PP_SPATIAL", "SPATIAL_REL_MOD", 0.96),),
    ("NP_GEN", "ADJP_REL"): (("PP_SPATIAL", "SPATIAL_REL_MOD", 0.96),),
    # Stacked spatial adjuncts ("Atatürk Caddesinde Hastane karşısında")
    # and modified locative NPs ("Taş Fırında Pide Salonu", "Odun Ateşinde Döner")
    ("NP_BARE", "NP_LOC"): (("NP_LOC", "LOC_MODIFICATION", 0.90),),
    ("NP_POSS", "NP_LOC"): (("NP_LOC", "LOC_MODIFICATION", 0.88),),
    ("PP_SPATIAL", "PP_SPATIAL"): (("PP_SPATIAL", "SPATIAL_PP_STACK", 0.93),),
    ("NP_LOC", "PP_SPATIAL"): (("PP_SPATIAL", "SPATIAL_PP_STACK", 0.92),),
    # Spatial Adjunct attaching to Subject NP (left-adjunct or right-adjunct)
    ("PP_SPATIAL", "NP_BARE"): (("POI_PHRASE", "POI_SPATIAL_LEFT", 0.97),),
    ("PP_SPATIAL", "NP_POSS"): (("POI_PHRASE", "POI_SPATIAL_LEFT", 0.98),),
    ("PP_SPATIAL", "NP_COORD_MULTI"): (("POI_PHRASE", "POI_SPATIAL_LEFT", 0.96),),
    ("PP_SPATIAL", "NP_COORD_BARE"): (("POI_PHRASE", "POI_SPATIAL_LEFT", 0.94),),
    ("PP_SPATIAL", "POI_PHRASE"): (("POI_PHRASE", "POI_SPATIAL_WRAP", 0.95),),
    ("ADJP_REL", "NP_BARE"): (("POI_PHRASE", "POI_SPATIAL_LEFT", 0.93),),
    ("ADJP_REL", "NP_POSS"): (("POI_PHRASE", "POI_SPATIAL_LEFT", 0.94),),
    ("NP_LOC", "NP_BARE"): (("POI_PHRASE", "POI_SPATIAL_LEFT", 0.86),),
    ("NP_LOC", "NP_POSS"): (("POI_PHRASE", "POI_SPATIAL_LEFT", 0.88),),
    ("NP_BARE", "PP_SPATIAL"): (("POI_PHRASE", "POI_SPATIAL_RIGHT", 0.94),),
    ("NP_POSS", "PP_SPATIAL"): (("POI_PHRASE", "POI_SPATIAL_RIGHT", 0.95),),
    ("NP_COORD_MULTI", "PP_SPATIAL"): (("POI_PHRASE", "POI_SPATIAL_RIGHT", 0.94),),

    # --- 3. First-Class Turkish Coordination (ve, veya, coordinating ile) ---
    ("CONJ", "NP_BARE"): (("COORD_TAIL_BARE", "COORD_RHS_BARE", 0.96),),
    ("CONJ", "NP_POSS"): (("COORD_TAIL_POSS", "COORD_RHS_POSS", 0.96),),
    ("CONJ", "NP_COORD_BARE"): (("COORD_TAIL_BARE", "COORD_RHS_BARE", 0.94),),
    # Shared-head modifier coordination ("Döner ve İskender", "Ağız ve Diş", "Kültür ile Sanat")
    # AND standalone bare venue coordination ("Market ve Manav", "Kafe ve Restoran")
    ("NP_BARE", "COORD_TAIL_BARE"): (
        ("NP_COORD_BARE", "COORD_SHARED_MOD", 0.95),
        ("NP_COORD_MULTI", "MULTI_VENUE_COORD", 0.90),
    ),
    ("NP_COORD_BARE", "COORD_TAIL_BARE"): (
        ("NP_COORD_BARE", "COORD_SHARED_MOD", 0.94),
    ),
    # Shared-head binding onto right head ("[[Döner ve İskender] Salonu]",
    # "[[Ağız ve Diş] [Sağlığı Polikliniği]]", "[[Boya ve Kaporta] Servis]")
    ("NP_COORD_BARE", "N_POSS3"): (("NP_POSS", "SHARED_HEAD_INDEFINITE", 0.96),),
    ("NP_COORD_BARE", "NP_POSS"): (("NP_POSS", "SHARED_HEAD_COMPOUND", 0.96),),
    ("NP_COORD_BARE", "NP_BARE"): (("NP_BARE", "SHARED_HEAD_BARE", 0.92),),
    ("NP_BARE", "NP_COORD_BARE"): (("NP_COORD_BARE", "BARE_MODIFICATION", 0.90),),
    ("NP_BARE", "NP_COORD_MULTI"): (("NP_COORD_MULTI", "BARE_MODIFICATION", 0.91),),
    # Multi-venue coordination ("[Kafe [ve [Oyun Salonu]]]", "[[Oyun Salonu] [ve Kafe]]")
    ("NP_BARE", "COORD_TAIL_POSS"): (("NP_COORD_MULTI", "MULTI_VENUE_COORD", 0.95),),
    ("NP_POSS", "COORD_TAIL_POSS"): (("NP_COORD_MULTI", "MULTI_VENUE_COORD", 0.96),),
    ("NP_POSS", "COORD_TAIL_BARE"): (("NP_COORD_MULTI", "MULTI_VENUE_COORD", 0.95),),
    ("NP_COORD_MULTI", "COORD_TAIL_BARE"): (("NP_COORD_MULTI", "MULTI_VENUE_COORD", 0.94),),
    ("NP_COORD_MULTI", "COORD_TAIL_POSS"): (("NP_COORD_MULTI", "MULTI_VENUE_COORD", 0.94),),

    # --- 4. Instrumental / Comitative Postpositional Adjuncts (ile, -(y)lA) ---
    ("NP_BARE", "POSTP_INST"): (("PP_INST", "INST_PP", 0.94),),
    ("NP_POSS", "POSTP_INST"): (("PP_INST", "INST_PP", 0.95),),
    ("NP_BARE", "PP_INST"): (("PP_INST", "INST_PP", 0.96),),
    ("PP_INST", "NP_BARE"): (("NP_BARE", "INST_ADJUNCT_LEFT", 0.93),),
    ("PP_INST", "NP_POSS"): (("NP_POSS", "INST_ADJUNCT_LEFT", 0.95),),

    # --- 5. Turkish Directional Case-Range, Dative & Ablative Nominal Modifiers ---
    # ("Evden Eve Nakliyat", "Geleceğe Adım Anaokulu", "Güneşten Gelen Enerji Sistemleri")
    ("NP_ABL", "NP_DAT"): (("PP_DIR_RANGE", "ABL_DAT_RANGE", 0.94),),
    ("PP_DIR_RANGE", "NP_BARE"): (("NP_BARE", "DIR_RANGE_MOD", 0.94),),
    ("PP_DIR_RANGE", "NP_POSS"): (("NP_POSS", "DIR_RANGE_MOD", 0.95),),
    ("PP_DIR_RANGE", "NP_COORD_MULTI"): (("NP_COORD_MULTI", "DIR_RANGE_MOD", 0.94),),
    ("NP_DAT", "NP_BARE"): (("NP_BARE", "DAT_MODIFICATION", 0.80),),
    ("NP_DAT", "NP_POSS"): (("NP_POSS", "DAT_COMPOUND_MOD", 0.82),),
    ("NP_ABL", "NP_BARE"): (("NP_BARE", "ABL_MODIFICATION", 0.82),),
    ("NP_ABL", "NP_POSS"): (("NP_POSS", "ABL_COMPOUND_MOD", 0.84),),

    # --- 6. Turkish Verbal Predicates & Case-Governed Complements ("kımızı al", "eve git") ---
    # Enables joint morpho-syntactic disambiguation of accusative vs possessive-3sg ("kımızı").
    ("NP_ACC", "VERB_HEAD"): (("VP", "OBJECT_VERB", 0.96),),
    ("NP_DAT", "VERB_HEAD"): (("VP", "DATIVE_VERB", 0.94),),
    ("NP_ABL", "VERB_HEAD"): (("VP", "ABLATIVE_VERB", 0.94),),
    ("NP_LOC", "VERB_HEAD"): (("VP", "LOCATIVE_VERB", 0.94),),
    ("PP_SPATIAL", "VERB_HEAD"): (("VP", "SPATIAL_VERB", 0.95),),
    ("PP_INST", "VERB_HEAD"): (("VP", "INST_VERB", 0.94),),
    ("NP_BARE", "VERB_HEAD"): (("VP", "BARE_COMP_VERB", 0.86),),
}

_RELAXED_BINARY_RULES_MULTI: dict[
    tuple[NPCategory, NPCategory], tuple[tuple[NPCategory, GrammarRuleName, float], ...]
] = {
    **_STRICT_BINARY_RULES_MULTI,
    # Fallback only when strict Turkish grammar finds 0 roots (e.g. "Kadıköy Belediyesi Cafe")
    ("NP_POSS", "NP_BARE"): (("NP_BARE", "COLLOQUIAL_POST_POSS_HEAD", 0.60),),
    ("NP_GEN", "NP_BARE"): (("NP_BARE", "COLLOQUIAL_POST_POSS_HEAD", 0.55),),
}

# Backwards-compatible single-entry view for any callers referencing _STRICT_BINARY_RULES
_STRICT_BINARY_RULES: dict[
    tuple[NPCategory, NPCategory], tuple[NPCategory, GrammarRuleName, float]
] = {k: v[0] for k, v in _STRICT_BINARY_RULES_MULTI.items()}
_RELAXED_BINARY_RULES: dict[
    tuple[NPCategory, NPCategory], tuple[NPCategory, GrammarRuleName, float]
] = {k: v[0] for k, v in _RELAXED_BINARY_RULES_MULTI.items()}


def _has_apostrophe_between(raw_text: str, left_tok: str, right_tok: str) -> bool:
    if not raw_text or not left_tok or not right_tok:
        return False
    pattern = _APOSTROPHE_RE_TEMPLATE.format(
        host=re.escape(left_tok),
        suffix=re.escape(right_tok),
    )
    return bool(re.search(pattern, raw_text, flags=re.IGNORECASE))


def _has_period_between(raw_text: str, left_tok: str, right_tok: str) -> bool:
    if not raw_text or not left_tok or not right_tok:
        return False
    pattern = rf"{re.escape(left_tok)}\s*\.\s*{re.escape(right_tok)}"
    return bool(re.search(pattern, raw_text, flags=re.IGNORECASE))


def _infer_leaf_categories(
    *,
    is_clause_initial: bool,
    raw_token: str = "",
    raw_hyps: Sequence[ScoredWordHypothesis],
    cond_hyps: Sequence[ScoredWordHypothesis] = (),
) -> tuple[
    tuple[NPCategory, ...],
    bool,
    tuple[tuple[NPCategory, float], ...],
    tuple[tuple[NPCategory, tuple[str, ...]], ...],
]:
    """Derive pure morphosyntactic leaf categories, relative Layer-2 priors & chains.

    Strictly unidirectional: consumes ONLY Layer 1-2 morphological hypotheses
    (``raw_hyps``; ``cond_hyps`` is accepted only as a fallback if ``raw_hyps`` is empty).
    Preserves ALL competing morphological readings (e.g. ``kımız + -ı[POSSESSIVE_3SG]``
    as ``N_POSS3`` AND ``kımız + -ı[ACCUSATIVE]`` as ``NP_ACC``) so CYK disambiguates
    them using surrounding syntactic context!
    """
    cats: set[NPCategory] = set()
    bare_pos_set: set[str] = set()
    cat_mass: dict[NPCategory, float] = {}
    cat_chains: dict[NPCategory, list[str]] = {}

    def _license(cat: NPCategory, weight: float, chain: str | None = None) -> None:
        cats.add(cat)
        cat_mass[cat] = cat_mass.get(cat, 0.0) + max(weight, 0.01)
        if chain:
            bucket = cat_chains.setdefault(cat, [])
            if chain not in bucket:
                bucket.append(chain)

    norm_tok = normalize_label(raw_token)
    source_hyps = raw_hyps if raw_hyps else cond_hyps

    # 1. Closed-class conjunctions ("ve", "veya") & dual-role "ile" (CONJ + POSTP_INST)
    if norm_tok in _COORDINATOR_SURFACES:
        return ("CONJ",), False, (("CONJ", 1.0),), (("CONJ", (f"{norm_tok}[CONJ]",)),)
    if norm_tok in _ILE_SURFACES:
        return (
            ("CONJ", "POSTP_INST"),
            False,
            (("CONJ", 1.0), ("POSTP_INST", 1.0)),
            (("CONJ", ("ile[CONJ]",)), ("POSTP_INST", ("ile[POSTP]",))),
        )

    # 2. Inflected Turkish spatial relational heads ("karşısında", "karşısı", "yanındaki", "içindeki")
    if raw_token and is_spatial_relator_token(raw_token, source_hyps):
        sp_chains = [
            h.format_chain(include_functions=True)
            for h in source_hyps
            if h.morphotactic_prob >= 0.25
            and h.combined_word_prob >= 0.05
            and h.root_entry.lemma in SPATIAL_RELATIONAL_ROOTS
            and (
                h.has_possessive_3sg
                or "LOCATIVE" in {a.function for a in h.applied_suffixes}
                or "RELATIONAL_KI" in {a.function for a in h.applied_suffixes}
            )
        ]
        _license("N_SPATIAL_REL", 1.0, sp_chains[0] if sp_chains else f"{norm_tok}[SPATIAL]")
        for ch in sp_chains[1:]:
            _license("N_SPATIAL_REL", 0.01, ch)
        # Non-initial spatial relator is unambiguously spatial; clause-initial can be proper/bare
        if not is_clause_initial:
            return (
                ("N_SPATIAL_REL",),
                False,
                (("N_SPATIAL_REL", 1.0),),
                (("N_SPATIAL_REL", tuple(cat_chains.get("N_SPATIAL_REL", ()))),),
            )

    for h in source_hyps:
        if h.morphotactic_prob < 0.25 or h.combined_word_prob < 0.05:
            continue
        chain = h.format_chain(include_functions=True)
        w = h.combined_word_prob
        if h.root_entry.pos == "CONJ":
            _license("CONJ", w, chain)
            continue
        if h.root_entry.pos == "POSTP" and h.root_entry.lemma == "ile":
            _license("CONJ", w, chain)
            _license("POSTP_INST", w, chain)
            continue
        funcs = {a.function for a in h.applied_suffixes}
        if "RELATIONAL_KI" in funcs and (
            "LOCATIVE" in funcs or "GENITIVE" in funcs or h.has_possessive_3sg
        ):
            _license("ADJP_REL", w, chain)
        elif "INSTRUMENTAL" in funcs:
            _license("PP_INST", w, chain)
        elif "GENITIVE" in funcs:
            _license("NP_GEN", w, chain)
        elif "LOCATIVE" in funcs and "RELATIONAL_KI" not in funcs:
            _license("NP_LOC", w, chain)
        elif "ABLATIVE" in funcs:
            _license("NP_ABL", w, chain)
        elif "DATIVE" in funcs:
            _license("NP_DAT", w, chain)
        elif "ACCUSATIVE" in funcs:
            _license("NP_ACC", w, chain)
        elif h.has_possessive_3sg and not (funcs & _NON_GEN_CASE_FUNCTIONS):
            _license("N_POSS3", w, chain)
        elif (funcs & _PERSONAL_POSS_FUNCTIONS) and not h.has_possessive_3sg and not (
            funcs & _CASE_SUFFIX_FUNCTIONS
        ):
            _license("NP_POSS_PERS", w, chain)
        elif h.effective_pos == "VERB" and not (funcs & _CASE_SUFFIX_FUNCTIONS):
            _license("VERB_HEAD", w, chain)
        elif (
            not h.has_possessive_3sg
            and not (funcs & _PERSONAL_POSS_FUNCTIONS)
            and not (funcs & _CASE_SUFFIX_FUNCTIONS)
        ):
            _license("NP_BARE", w, chain)
            bare_pos_set.add(h.effective_pos)

    if not cats:
        _license("NP_BARE", 1.0, f"{raw_token}[OOV]")

    # Open-class proper-noun / OOV smoothing law:
    # Proper names are an open class in Turkish (e.g. "Hasan" accidentally matching
    # "hasa + -n[2SG]", "Emre" matching "emir + -e[DATIVE]", "Sekin" matching
    # "seki + -n[2SG]"). Only license an unsegmented NP_BARE open-class stem when
    # the top valid morphological parse is an accidental single 1-char suffix split
    # (-n 2SG, -m 1SG, -a/-e DAT) on a non-core stem — NEVER on genuine multi-char
    # genitive/ablative/locative/multi-suffix inflections (Bebeğin, Şehrin, Tıbbın,
    # Gönlümün, Güneşten, Fırında)!
    if (
        cats
        and "NP_BARE" not in cats
        and "N_POSS3" not in cats
        and not (cats & {"CONJ", "POSTP_INST", "N_SPATIAL_REL", "ADJP_REL"})
    ):
        valid_hyps = [
            h
            for h in source_hyps
            if h.morphotactic_prob >= 0.25 and h.combined_word_prob >= 0.05
        ]
        has_exact_root = any(not h.applied_suffixes for h in valid_hyps)
        has_core_head_or_concept = any(
            h.root_entry.head_role
            in {"CONCRETE_HEAD", "POLYMORPHIC_COMMERCIAL", "CONTAINER_HEAD", "ADDRESS_HEAD"}
            or (
                h.sense is not None
                and h.sense.concept_id is not None
                and not h.sense.sense_id.startswith("PROPER")
            )
            for h in valid_hyps
        )
        top_is_single_char_accidental = bool(
            valid_hyps
            and len(valid_hyps[0].applied_suffixes) == 1
            and len(valid_hyps[0].applied_suffixes[0].surface) == 1
            and valid_hyps[0].applied_suffixes[0].function
            in {"POSSESSIVE_1SG", "POSSESSIVE_2SG", "DATIVE"}
        )
        if (
            valid_hyps
            and top_is_single_char_accidental
            and not has_exact_root
            and not has_core_head_or_concept
        ):
            if cats == {"NP_POSS_PERS"} and raw_token[:1].isupper():
                open_w = 0.45
            elif raw_token[:1].isupper():
                open_w = 0.15
            else:
                open_w = 0.10
            _license("NP_BARE", open_w, f"{raw_token}[PROPER_OR_OOV]")

    # Universal Turkish positional law: a clause-initial word has no left tamlayan,
    # so proper-name homographs like "Hakkı" / "Fehmi" (parsed as root + -I -> N_POSS3/NP_ACC)
    # are also licensed as NP_BARE.
    if (
        is_clause_initial
        and "NP_BARE" not in cats
        and "N_POSS3" in cats
    ):
        _license("NP_BARE", 0.05, f"{raw_token}[CLAUSE_INITIAL_BARE]")

    is_adj_only = bool(bare_pos_set) and bare_pos_set == {"ADJ"} and "N_POSS3" not in cats
    order: dict[NPCategory, int] = {
        "NP_BARE": 0,
        "NP_POSS_PERS": 1,
        "N_POSS3": 2,
        "NP_GEN": 3,
        "NP_POSS": 4,
        "N_SPATIAL_REL": 5,
        "ADJP_REL": 6,
        "NP_LOC": 7,
        "NP_ACC": 8,
        "NP_DAT": 9,
        "NP_ABL": 10,
        "PP_DIR_RANGE": 11,
        "PP_SPATIAL": 12,
        "CONJ": 13,
        "POSTP_INST": 14,
        "PP_INST": 15,
        "COORD_TAIL_BARE": 16,
        "COORD_TAIL_POSS": 17,
        "NP_COORD_BARE": 18,
        "NP_COORD_MULTI": 19,
        "POI_PHRASE": 20,
        "VERB_HEAD": 21,
        "VP": 22,
    }
    sorted_cats = tuple(sorted(cats, key=lambda c: order[c]))

    # Smooth relative Layer-2 morphological confidence per leaf category:
    # Unambiguous single-category leaves get 1.0; ambiguous leaves preserve their
    # relative Layer-2 mass gently in [0.82, 1.00] so syntax dominates while stronger
    # morphological readings naturally break structural ties!
    max_mass = max((cat_mass.get(c, 0.0) for c in sorted_cats), default=1.0) or 1.0
    cat_priors = tuple(
        (
            c,
            1.0
            if len(sorted_cats) == 1
            else round(0.82 + 0.18 * min(1.0, cat_mass.get(c, 0.0) / max_mass), 4),
        )
        for c in sorted_cats
    )
    cat_chains_tuple = tuple((c, tuple(cat_chains.get(c, ()))) for c in sorted_cats)
    return sorted_cats, is_adj_only, cat_priors, cat_chains_tuple


class TurkishNPChartParser:
    """Pure Turkish Context-Free Grammar Beam-CYK Chart Parser for POI Phrases."""

    def build_atomic_units(
        self,
        *,
        raw_text: str,
        raw_tokens: Sequence[str],
        raw_hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]],
        hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]] = (),
        primary_constituents: Sequence[PhraseConstituent] = (),
        c_start: int,
        eff_idx: int,
    ) -> list[AtomicNPUnit]:
        """Convert clause tokens [c_start..eff_idx] into pure orthographic & morphological leaves.

        Strict separation of concerns (Layer 3A is sense-, NER-, and ontology-agnostic):
        - Preserves ONLY pure punctuation/orthography repairs where ``TOKEN_PATTERN``
          split a single word/initialism (dotted acronyms like ``E.M.L.`` and
          apostrophe-split Turkish genitives like ``Hasan'ın``).
        - NEVER freezes multi-word semantic/NER spans (such as ``Dr Behçet Uz``)
          before CYK; multi-word entity cohesion is evaluated strictly in Layer 3B!
        - Consumes strictly Layer 1-2 ``raw_hyps_per_token`` (unidirectional flow).
        """
        _ = (hyps_per_token, primary_constituents)
        units: list[AtomicNPUnit] = []
        cursor = c_start
        while cursor <= eff_idx:
            # 1. Pure orthographic dotted initialisms ("E.M.L.", "T.C."):
            #    2+ consecutive single-letter tokens separated by '.' in raw_text.
            if len(raw_tokens[cursor]) == 1 and raw_tokens[cursor].isalpha():
                acr_end = cursor + 1
                while (
                    acr_end <= eff_idx
                    and len(raw_tokens[acr_end]) == 1
                    and raw_tokens[acr_end].isalpha()
                    and _has_period_between(
                        raw_text, raw_tokens[acr_end - 1], raw_tokens[acr_end]
                    )
                ):
                    acr_end += 1
                if acr_end - cursor >= 2:
                    dotted = (
                        ".".join(raw_tokens[k].upper() for k in range(cursor, acr_end))
                        + "."
                    )
                    units.append(
                        AtomicNPUnit(
                            start_token=cursor,
                            end_token=acr_end,
                            raw_text=dotted,
                            categories=("NP_BARE",),
                            is_atomic_entity=True,
                            category_priors=(("NP_BARE", 1.0),),
                            category_chains=(("NP_BARE", (f"{dotted}[INITIALISM]",)),),
                        )
                    )
                    cursor = acr_end
                    continue

            # 2. Pure orthographic apostrophe-split Turkish proper-noun inflections
            #    ("Hasan'ın" -> NP_GEN, "İzmir'de" -> NP_LOC, "Kadıköy'deki" -> ADJP_REL,
            #     "Ankara'ya" -> NP_DAT, "İstanbul'dan" -> NP_ABL, "Ahmet'le" -> PP_INST)
            if cursor + 1 <= eff_idx:
                nxt_norm = normalize_label(raw_tokens[cursor + 1])
                apos_spec = _APOSTROPHE_INFLECTION_MAP.get(nxt_norm)
                if apos_spec is not None and _has_apostrophe_between(
                    raw_text, raw_tokens[cursor], raw_tokens[cursor + 1]
                ):
                    apos_cats, apos_funcs = apos_spec
                    fused = f"{raw_tokens[cursor]}'{raw_tokens[cursor + 1]}"
                    apos_priors = tuple((c, 1.0) for c in apos_cats)
                    apos_chains = tuple(
                        (
                            c,
                            (
                                f"{raw_tokens[cursor]}[PROPER_STEM] + -{raw_tokens[cursor + 1]}[{fn}]",
                            ),
                        )
                        for c, fn in zip(apos_cats, apos_funcs)
                    )
                    units.append(
                        AtomicNPUnit(
                            start_token=cursor,
                            end_token=cursor + 2,
                            raw_text=fused,
                            categories=apos_cats,
                            is_atomic_entity=True,
                            category_priors=apos_priors,
                            category_chains=apos_chains,
                        )
                    )
                    cursor += 2
                    continue

            # 3. Pure Layer 1-2 morphological leaf categorization (all competing hypotheses preserved)
            cats, is_adj_only, cat_priors, cat_chains = _infer_leaf_categories(
                is_clause_initial=(cursor == c_start),
                raw_token=raw_tokens[cursor],
                raw_hyps=raw_hyps_per_token[cursor],
            )
            tok_norm = normalize_label(raw_tokens[cursor])
            is_numeral = tok_norm.isdigit() or bool(
                re.fullmatch(r"\d+[a-zçğıöşü]?", tok_norm)
            )
            units.append(
                AtomicNPUnit(
                    start_token=cursor,
                    end_token=cursor + 1,
                    raw_text=raw_tokens[cursor],
                    categories=cats,
                    is_adjective_only=is_adj_only,
                    is_numeral=is_numeral,
                    category_priors=cat_priors,
                    category_chains=cat_chains,
                )
            )
            cursor += 1

        return units

    @staticmethod
    def select_diverse_top_trees(
        roots: Sequence[SyntaxTreeNode],
        max_total_trees: int,
    ) -> tuple[SyntaxTreeNode, ...]:
        """Select up to ``max_total_trees`` while preserving syntactic category/rule diversity.

        Prevents Catalan left-branching permutations of a single ``(category, rule)``
        bucket (e.g. 15 variants of ``CHAINED_RIGHT_COMPOUND``) from starving genuinely
        distinct syntactic scopes such as ``MULTI_VENUE_COORD``, ``INST_ADJUNCT_LEFT``,
        or ``SHARED_HEAD_INDEFINITE`` before Layer 3B semantic evaluation.
        """
        if len(roots) <= max_total_trees:
            return tuple(roots)

        buckets: dict[tuple[NPCategory, GrammarRuleName], list[SyntaxTreeNode]] = {}
        for node in roots:
            buckets.setdefault((node.category, node.rule), []).append(node)

        ordered_keys = sorted(
            buckets.keys(),
            key=lambda k: (-buckets[k][0].structural_prior, k[0], k[1]),
        )
        selected: list[SyntaxTreeNode] = []
        round_idx = 0
        while len(selected) < max_total_trees:
            added_any = False
            for key in ordered_keys:
                bucket = buckets[key]
                if round_idx < len(bucket):
                    selected.append(bucket[round_idx])
                    added_any = True
                    if len(selected) >= max_total_trees:
                        break
            if not added_any:
                break
            round_idx += 1

        selected.sort(
            key=lambda node: (
                -node.structural_prior,
                node.category,
                node.format_brackets(),
            )
        )
        return tuple(selected)

    def parse(
        self,
        units: Sequence[AtomicNPUnit],
        *,
        max_trees_per_cell: int = 20,
        max_total_trees: int = 12,
    ) -> tuple[SyntaxTreeNode, ...]:
        """Run Beam-CYK over atomic units and return all well-formed phrase parse trees."""

        n = len(units)
        if n == 0:
            return ()

        strict_roots = self._run_cyk(
            units,
            binary_rules=_STRICT_BINARY_RULES_MULTI,
            max_trees_per_cell=max_trees_per_cell,
            is_fallback=False,
        )
        if strict_roots:
            return self.select_diverse_top_trees(strict_roots, max_total_trees)

        # Relaxed fallback only if strict Turkish grammar yields zero complete parses
        relaxed_roots = self._run_cyk(
            units,
            binary_rules=_RELAXED_BINARY_RULES_MULTI,
            max_trees_per_cell=max_trees_per_cell,
            is_fallback=True,
        )
        if relaxed_roots:
            return self.select_diverse_top_trees(relaxed_roots, max_total_trees)

        return ()

    @staticmethod
    def _lexical_rule_for_cat(cat: NPCategory) -> GrammarRuleName:
        if cat == "NP_GEN":
            return "LEX_GEN"
        if cat == "N_POSS3":
            return "LEX_POSS3"
        if cat == "NP_POSS_PERS":
            return "LEX_POSS_PERS"
        if cat == "N_SPATIAL_REL":
            return "LEX_SPATIAL_REL"
        if cat == "ADJP_REL":
            return "LEX_ADJP_REL"
        if cat == "NP_LOC":
            return "LEX_NP_LOC"
        if cat == "NP_ACC":
            return "LEX_NP_ACC"
        if cat == "NP_DAT":
            return "LEX_NP_DAT"
        if cat == "NP_ABL":
            return "LEX_NP_ABL"
        if cat == "CONJ":
            return "LEX_CONJ"
        if cat == "POSTP_INST":
            return "LEX_POSTP_INST"
        if cat == "PP_INST":
            return "LEX_NP_INST"
        if cat == "VERB_HEAD":
            return "LEX_VERB"
        return "LEX_BARE"

    @classmethod
    def _run_cyk(
        cls,
        units: Sequence[AtomicNPUnit],
        *,
        binary_rules: dict[
            tuple[NPCategory, NPCategory],
            tuple[tuple[NPCategory, GrammarRuleName, float], ...],
        ],
        max_trees_per_cell: int,
        is_fallback: bool,
    ) -> list[SyntaxTreeNode]:
        n = len(units)
        if n == 0:
            return []

        # Adaptive beam width for anomalously long spans (e.g. noisy OSM descriptions pasted
        # as a POI name): preserves full exact beam for normal Turkish phrases (n <= 8) while
        # preventing O(N^4 * K^2) blowups on 15-40 word strings!
        if n > 14:
            eff_beam = min(max_trees_per_cell, 4)
        elif n > 10:
            eff_beam = min(max_trees_per_cell, 8)
        elif n > 8:
            eff_beam = min(max_trees_per_cell, 12)
        else:
            eff_beam = max_trees_per_cell

        # Hard cap on pathological >24-word non-NP paragraphs: keep the right-most 16 units
        if n > 24:
            units = units[-16:]
            n = len(units)
            eff_beam = min(eff_beam, 4)

        chart: list[list[dict[NPCategory, list[tuple[SyntaxTreeNode, str]]]]] = [
            [{} for _ in range(n + 1)] for _ in range(n)
        ]

        # Length-1 lexical leaves (weighted by relative Layer-2 morphological prior)
        for i, unit in enumerate(units):
            cell = chart[i][i + 1]
            for cat in unit.categories:
                rule = cls._lexical_rule_for_cat(cat)
                pos_prior = 1.0 if cat != "N_POSS3" or i == n - 1 else 0.96
                prior = round(pos_prior * unit.prior_for(cat), 4)
                node = SyntaxTreeNode(
                    category=cat,
                    rule=rule,
                    start_token=unit.start_token,
                    end_token=unit.end_token,
                    raw_text=unit.raw_text,
                    structural_prior=prior,
                    is_colloquial_fallback=is_fallback,
                    supporting_chains=unit.chains_for(cat),
                )
                cell.setdefault(cat, []).append((node, unit.raw_text))

        # Bottom-up CYK over span lengths 2..n
        for span_len in range(2, n + 1):
            for i in range(0, n - span_len + 1):
                j = i + span_len
                cell = chart[i][j]
                seen_brackets: dict[NPCategory, dict[str, int]] = {}

                for split in range(i + 1, j):
                    left_cell = chart[i][split]
                    right_cell = chart[split][j]
                    if not left_cell or not right_cell:
                        continue

                    for l_cat, l_trees in left_cell.items():
                        for r_cat, r_trees in right_cell.items():
                            prods = binary_rules.get((l_cat, r_cat))
                            if not prods:
                                continue
                            prod_list = (
                                (prods,)
                                if (isinstance(prods, tuple) and len(prods) == 3 and isinstance(prods[0], str))
                                else prods
                            )
                            for res_cat, rule_name, rule_prior in prod_list:
                                # Pure Turkish grammatical guard: a pure adjective leaf cannot serve
                                # as the rightmost nominal head of a bare NP modification, EXCEPT when
                                # preceded by a numeral forming a Turkish measure-adjective modifier
                                # phrase (e.g. "5 boyutlu", "3 yıldızlı", "2 katlı") before a head.
                                is_num_adj_modifier = (
                                    rule_name == "BARE_MODIFICATION"
                                    and j - split == 1
                                    and units[split].is_adjective_only
                                    and split - i == 1
                                    and units[i].is_numeral
                                    and j < n
                                )
                                if (
                                    rule_name in {"BARE_MODIFICATION", "PERS_POSS_MODIFICATION"}
                                    and r_cat == "NP_BARE"
                                    and j - split == 1
                                    and units[split].is_adjective_only
                                    and not is_num_adj_modifier
                                ):
                                    continue
                                eff_rule_prior = 0.95 if is_num_adj_modifier else rule_prior

                                cat_seen = seen_brackets.setdefault(res_cat, {})
                                cat_list = cell.setdefault(res_cat, [])
                                for lt, lt_br in l_trees:
                                    for rt, rt_br in r_trees:
                                        br = f"[{lt_br} {rt_br}]"
                                        node_prior = round(
                                            lt.structural_prior
                                            * rt.structural_prior
                                            * eff_rule_prior,
                                            4,
                                        )
                                        prev_idx = cat_seen.get(br)
                                        if prev_idx is not None:
                                            if node_prior <= cat_list[prev_idx][0].structural_prior:
                                                continue
                                        node = SyntaxTreeNode(
                                            category=res_cat,
                                            rule=rule_name,
                                            start_token=lt.start_token,
                                            end_token=rt.end_token,
                                            raw_text=f"{lt.raw_text} {rt.raw_text}",
                                            structural_prior=node_prior,
                                            left=lt,
                                            right=rt,
                                            is_colloquial_fallback=(
                                                is_fallback
                                                or rule_name == "COLLOQUIAL_POST_POSS_HEAD"
                                            ),
                                        )
                                        if prev_idx is not None:
                                            cat_list[prev_idx] = (node, br)
                                        else:
                                            cat_seen[br] = len(cat_list)
                                            cat_list.append((node, br))

                # Prune each category beam cleanly using precomputed bracket strings
                for cat, trees in cell.items():
                    if len(trees) > eff_beam:
                        trees.sort(key=lambda item: (-item[0].structural_prior, item[1]))
                        del trees[eff_beam:]

        top_cell = chart[0][n]
        root_pairs: list[tuple[SyntaxTreeNode, str]] = []
        # Non-destructive Turkish syntactic root collection (strict separation of concerns):
        # Tier 1 preserves ALL competing well-formed complete phrasal roots together so
        # Layer 3A NEVER silently wipes out valid NP_POSS / NP_BARE / VP parses whenever
        # an ambiguous token (e.g. "Usta" = usta[NOUN] vs us+-ta[LOC], "Hasta" = hasta vs
        # has+-ta[LOC], "Sucu Ali" = NP_BARE vs al+-ı[POSS3]) also licenses a POI_PHRASE
        # or NP_POSS reading! Layer 3B resolves them semantically.
        for primary_cat in ("POI_PHRASE", "NP_POSS", "NP_COORD_MULTI", "NP_BARE", "NP_POSS_PERS"):
            if primary_cat in top_cell:
                root_pairs.extend(top_cell[primary_cat])
        if "VP" in top_cell:
            case_vps = [
                item
                for item in top_cell["VP"]
                if item[0].rule != "BARE_COMP_VERB"
            ]
            if case_vps:
                root_pairs.extend(case_vps)
        # Fallback tiers only when no complete phrasal root exists:
        if not root_pairs and "PP_SPATIAL" in top_cell:
            root_pairs.extend(top_cell["PP_SPATIAL"])
        if not root_pairs and "NP_COORD_BARE" in top_cell:
            root_pairs.extend(top_cell["NP_COORD_BARE"])
        if not root_pairs and "VP" in top_cell:
            root_pairs.extend(top_cell["VP"])
        if not root_pairs and n == 1:
            for single_cat in ("N_POSS3", "NP_ACC", "NP_DAT", "NP_ABL", "NP_LOC", "VERB_HEAD"):
                if single_cat in top_cell:
                    root_pairs.extend(top_cell[single_cat])
        if not root_pairs and "NP_GEN" in top_cell:
            root_pairs.extend(top_cell["NP_GEN"])

        root_pairs.sort(key=lambda item: (-item[0].structural_prior, item[0].category, item[1]))
        return [item[0] for item in root_pairs]
