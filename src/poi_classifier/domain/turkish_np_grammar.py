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
    "NP_GEN",
    "NP_POSS",
    "N_SPATIAL_REL",
    "NP_LOC",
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
]

GrammarRuleName = Literal[
    "LEX_BARE",
    "LEX_POSS3",
    "LEX_GEN",
    "LEX_SPATIAL_REL",
    "LEX_ADJP_REL",
    "LEX_NP_LOC",
    "LEX_CONJ",
    "LEX_POSTP_INST",
    "LEX_NP_INST",
    "BARE_MODIFICATION",
    "GEN_MODIFICATION",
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
]

GRAMMAR_RULE_LABELS_TR: dict[GrammarRuleName, str] = {
    "LEX_BARE": "Yalın Ad / Sözcük",
    "LEX_POSS3": "İyelikli Tamlanan (-(s)I)",
    "LEX_GEN": "İlgi Ekli Tamlayan (-(n)In)",
    "LEX_SPATIAL_REL": "Konum İlişki Başı (karşısında/yanındaki/arkası)",
    "LEX_ADJP_REL": "Sıfatlaştıran Yer Öbeği (-dAki)",
    "LEX_NP_LOC": "Bulunma Durumlu Ad (-dA)",
    "LEX_CONJ": "Eşgüdüm Bağlacı (ve / veya / ile)",
    "LEX_POSTP_INST": "Araç / Birliktelik İlgeci (ile)",
    "LEX_NP_INST": "Vasıta Ekli Ad (-(y)lA)",
    "BARE_MODIFICATION": "Takısız / Sıfat / Özel Ad Öbeği",
    "GEN_MODIFICATION": "İlgi Ekli Tamlayan Öbeği",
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
}

_CASE_SUFFIX_FUNCTIONS: frozenset[str] = frozenset(
    {"ACCUSATIVE", "GENITIVE", "DATIVE", "LOCATIVE", "ABLATIVE", "INSTRUMENTAL"}
)
_NON_GEN_CASE_FUNCTIONS: frozenset[str] = frozenset(
    {"ACCUSATIVE", "DATIVE", "LOCATIVE", "ABLATIVE", "INSTRUMENTAL"}
)
_APOSTROPHE_GENITIVE_SURFACES: frozenset[str] = frozenset(
    {"ın", "in", "un", "ün", "nın", "nin", "nun", "nün"}
)
_APOSTROPHE_RE_TEMPLATE = r"{host}\s*['’`´]\s*{suffix}"

# Turkish spatial relational nouns (yer-yön adları) that form postpositional
# spatial adjuncts ONLY when carrying spatial inflection (POSS3 / LOCATIVE / RELATIONAL_KI)
# or as lexicalized inflected spatial stems. Bare forms ("iç giyim", "dış ticaret",
# "üst geçit", "yan sanayi", "ön büro") remain ordinary NP_BARE modifiers!
SPATIAL_RELATIONAL_ROOTS: frozenset[str] = frozenset(
    {
        "karşı",
        "karsi",
        "yan",
        "arka",
        "ön",
        "on",
        "iç",
        "ic",
        "dış",
        "dis",
        "üst",
        "ust",
        "üzer",
        "uzer",
        "üzeri",
        "uzeri",
        "alt",
        "kenar",
        "köşe",
        "kose",
        "yakın",
        "yakin",
        "civar",
        "çevre",
        "cevre",
        "giriş",
        "giris",
        "çıkış",
        "cikis",
        "çapraz",
        "capraz",
        "bitişik",
        "bitisik",
        "hiza",
        "karşısı",
        "karşısında",
        "yanında",
        "arkasında",
        "önünde",
        "içinde",
        "dışında",
        "üstünde",
        "üzerinde",
        "altında",
        "yakınında",
        "civarında",
        "çevresinde",
        "girişinde",
        "çıkışında",
        "çaprazında",
        "bitişiğinde",
    }
)

# Lexicalized inflected spatial surface forms (handles ASCII & Zemberek pre-inflected roots)
LEXICALIZED_SPATIAL_REL_SURFACES: frozenset[str] = frozenset(
    {
        "karşısı",
        "karsisi",
        "karşısında",
        "karsisinda",
        "karşısındaki",
        "karsisindaki",
        "yanı",
        "yani",
        "yanında",
        "yaninda",
        "yanındaki",
        "yanindaki",
        "arkası",
        "arkasi",
        "arkasında",
        "arkasinda",
        "arkasındaki",
        "arkasindaki",
        "önü",
        "onu",
        "önünde",
        "onunde",
        "önündeki",
        "onundeki",
        "içi",
        "ici",
        "içinde",
        "icinde",
        "içindeki",
        "icindeki",
        "dışı",
        "disi",
        "dışında",
        "disinda",
        "dışındaki",
        "disindaki",
        "üstü",
        "ustu",
        "üstünde",
        "ustunde",
        "üstündeki",
        "ustundeki",
        "üzeri",
        "uzeri",
        "üzerinde",
        "uzerinde",
        "üzerindeki",
        "uzerindeki",
        "altı",
        "alti",
        "altında",
        "altinda",
        "altındaki",
        "altindaki",
        "kenarı",
        "kenari",
        "kenarında",
        "kenarinda",
        "kenarındaki",
        "kenarindaki",
        "yakını",
        "yakini",
        "yakınında",
        "yakininda",
        "yakınındaki",
        "yakinindaki",
        "civarı",
        "civari",
        "civarında",
        "civarinda",
        "civarındaki",
        "civarindaki",
        "çevresi",
        "cevresi",
        "çevresinde",
        "cevresinde",
        "girişi",
        "girisi",
        "girişinde",
        "girisinde",
        "girişindeki",
        "girisindeki",
        "çıkışı",
        "cikisi",
        "çıkışında",
        "cikisinda",
        "çaprazı",
        "caprazi",
        "çaprazında",
        "caprazinda",
        "çaprazındaki",
        "caprazindaki",
        "bitişiği",
        "bitisigi",
        "bitişiğinde",
        "bitisiginde",
        "bitişiğindeki",
        "bitisigindeki",
        "hizası",
        "hizasi",
        "hizasında",
        "hizasinda",
    }
)

_COORDINATOR_SURFACES: frozenset[str] = frozenset({"ve", "veya"})
_ILE_SURFACES: frozenset[str] = frozenset({"ile"})


def is_spatial_relator_token(
    raw_token: str,
    hyps: Sequence[ScoredWordHypothesis],
) -> bool:
    """Return True if token is an inflected Turkish spatial postpositional relator."""
    norm = normalize_label(raw_token)
    if norm in LEXICALIZED_SPATIAL_REL_SURFACES:
        return True
    for h in hyps:
        if h.morphotactic_prob < 0.25 or h.combined_word_prob < 0.05:
            continue
        lem = h.root_entry.lemma
        funcs = {a.function for a in h.applied_suffixes}
        if h.effective_head_role == "SPATIAL_REL_HEAD" or lem in SPATIAL_RELATIONAL_ROOTS:
            # Must carry spatial inflection (POSS3 / LOCATIVE / RELATIONAL_KI) or already be
            # a lexicalized inflected spatial noun (e.g. "karşısında", "yanında", "içinde").
            if (
                h.has_possessive_3sg
                or "LOCATIVE" in funcs
                or "RELATIONAL_KI" in funcs
                or lem in LEXICALIZED_SPATIAL_REL_SURFACES
            ):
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


def _infer_leaf_categories(
    *,
    is_clause_initial: bool,
    raw_token: str = "",
    raw_hyps: Sequence[ScoredWordHypothesis],
    cond_hyps: Sequence[ScoredWordHypothesis],
) -> tuple[tuple[NPCategory, ...], bool]:
    """Derive pure morphosyntactic leaf categories from Layer 1-2 hypotheses."""
    cats: set[NPCategory] = set()
    bare_pos_set: set[str] = set()

    norm_tok = normalize_label(raw_token)
    combined_hyps = (*cond_hyps, *raw_hyps)

    # 1. Closed-class conjunctions ("ve", "veya") & dual-role "ile" (CONJ + POSTP_INST)
    if norm_tok in _COORDINATOR_SURFACES:
        return ("CONJ",), False
    if norm_tok in _ILE_SURFACES:
        return ("CONJ", "POSTP_INST"), False

    # 2. Inflected Turkish spatial relational heads ("karşısında", "karşısı", "yanındaki", "içindeki")
    if raw_token and is_spatial_relator_token(raw_token, combined_hyps):
        cats.add("N_SPATIAL_REL")
        # Non-initial spatial relator is unambiguously spatial; clause-initial can be proper/bare
        if not is_clause_initial:
            return ("N_SPATIAL_REL",), False

    for h in combined_hyps:
        if h.morphotactic_prob < 0.25 or h.combined_word_prob < 0.05:
            continue
        if h.root_entry.pos == "CONJ":
            cats.add("CONJ")
            continue
        if h.root_entry.pos == "POSTP" and h.root_entry.lemma == "ile":
            cats.add("CONJ")
            cats.add("POSTP_INST")
            continue
        funcs = {a.function for a in h.applied_suffixes}
        if "RELATIONAL_KI" in funcs and ("LOCATIVE" in funcs or "GENITIVE" in funcs or h.has_possessive_3sg):
            cats.add("ADJP_REL")
        elif "INSTRUMENTAL" in funcs:
            cats.add("PP_INST")
        elif "GENITIVE" in funcs:
            cats.add("NP_GEN")
        elif "LOCATIVE" in funcs and not ("RELATIONAL_KI" in funcs):
            cats.add("NP_LOC")
        elif h.has_possessive_3sg and not (funcs & _NON_GEN_CASE_FUNCTIONS):
            cats.add("N_POSS3")
        elif not h.has_possessive_3sg and not (funcs & _CASE_SUFFIX_FUNCTIONS):
            cats.add("NP_BARE")
            bare_pos_set.add(h.effective_pos)

    if not cats:
        cats.add("NP_BARE")

    # Universal Turkish positional law: a clause-initial word has no left tamlayan,
    # so proper-name homographs like "Hakkı" / "Fehmi" are also licensed as NP_BARE.
    if (
        is_clause_initial
        and "NP_BARE" not in cats
        and "NP_GEN" not in cats
        and "CONJ" not in cats
        and "PP_INST" not in cats
        and "ADJP_REL" not in cats
        and "NP_LOC" not in cats
    ):
        cats.add("NP_BARE")

    is_adj_only = bool(bare_pos_set) and bare_pos_set == {"ADJ"} and "N_POSS3" not in cats
    order: dict[NPCategory, int] = {
        "NP_BARE": 0,
        "N_POSS3": 1,
        "NP_GEN": 2,
        "NP_POSS": 3,
        "N_SPATIAL_REL": 4,
        "ADJP_REL": 5,
        "NP_LOC": 6,
        "PP_SPATIAL": 7,
        "CONJ": 8,
        "POSTP_INST": 9,
        "PP_INST": 10,
        "COORD_TAIL_BARE": 11,
        "COORD_TAIL_POSS": 12,
        "NP_COORD_BARE": 13,
        "NP_COORD_MULTI": 14,
        "POI_PHRASE": 15,
    }
    return tuple(sorted(cats, key=lambda c: order[c])), is_adj_only


class TurkishNPChartParser:
    """Pure Turkish Context-Free Grammar Beam-CYK Chart Parser for POI Phrases."""

    def build_atomic_units(
        self,
        *,
        raw_text: str,
        raw_tokens: Sequence[str],
        raw_hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]],
        hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]],
        primary_constituents: Sequence[PhraseConstituent],
        c_start: int,
        eff_idx: int,
    ) -> list[AtomicNPUnit]:
        """Convert clause tokens [c_start..eff_idx] into indivisible syntactic leaves."""

        units: list[AtomicNPUnit] = []
        cursor = c_start
        while cursor <= eff_idx:
            # 1. Preserve atomic dotted acronyms ("E.M.L.") and titled person spans ("Dr Behcet uz")
            matched_atom = next(
                (
                    c
                    for c in primary_constituents
                    if c.start_token_index == cursor
                    and c.end_token_index <= eff_idx
                    and c.constituent_role in {"TITLED_PERSON", "PROPER_ACRONYM"}
                ),
                None,
            )
            if matched_atom is not None:
                units.append(
                    AtomicNPUnit(
                        start_token=matched_atom.start_token_index,
                        end_token=matched_atom.end_token_index,
                        raw_text=matched_atom.raw_text,
                        categories=("NP_BARE",),
                        is_atomic_entity=True,
                    )
                )
                cursor = matched_atom.end_token_index
                continue

            # 2. Fuse apostrophe-split Turkish genitive clitics ("Hasan'ın", "Usta'nın")
            if cursor + 1 <= eff_idx:
                nxt_norm = normalize_label(raw_tokens[cursor + 1])
                if nxt_norm in _APOSTROPHE_GENITIVE_SURFACES and _has_apostrophe_between(
                    raw_text, raw_tokens[cursor], raw_tokens[cursor + 1]
                ):
                    units.append(
                        AtomicNPUnit(
                            start_token=cursor,
                            end_token=cursor + 2,
                            raw_text=f"{raw_tokens[cursor]}'{raw_tokens[cursor + 1]}",
                            categories=("NP_GEN",),
                            is_atomic_entity=True,
                        )
                    )
                    cursor += 2
                    continue

            # 3. Standard morphological leaf categorization
            cats, is_adj_only = _infer_leaf_categories(
                is_clause_initial=(cursor == c_start),
                raw_token=raw_tokens[cursor],
                raw_hyps=raw_hyps_per_token[cursor],
                cond_hyps=hyps_per_token[cursor],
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
                )
            )
            cursor += 1

        return units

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
            return tuple(strict_roots[:max_total_trees])

        # Relaxed fallback only if strict Turkish grammar yields zero complete parses
        relaxed_roots = self._run_cyk(
            units,
            binary_rules=_RELAXED_BINARY_RULES_MULTI,
            max_trees_per_cell=max_trees_per_cell,
            is_fallback=True,
        )
        if relaxed_roots:
            return tuple(relaxed_roots[:max_total_trees])

        return ()

    @staticmethod
    def _lexical_rule_for_cat(cat: NPCategory) -> GrammarRuleName:
        if cat == "NP_GEN":
            return "LEX_GEN"
        if cat == "N_POSS3":
            return "LEX_POSS3"
        if cat == "N_SPATIAL_REL":
            return "LEX_SPATIAL_REL"
        if cat == "ADJP_REL":
            return "LEX_ADJP_REL"
        if cat == "NP_LOC":
            return "LEX_NP_LOC"
        if cat == "CONJ":
            return "LEX_CONJ"
        if cat == "POSTP_INST":
            return "LEX_POSTP_INST"
        if cat == "PP_INST":
            return "LEX_NP_INST"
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

        # Length-1 lexical leaves
        for i, unit in enumerate(units):
            cell = chart[i][i + 1]
            for cat in unit.categories:
                rule = cls._lexical_rule_for_cat(cat)
                prior = 1.0 if cat != "N_POSS3" or i == n - 1 else 0.96
                node = SyntaxTreeNode(
                    category=cat,
                    rule=rule,
                    start_token=unit.start_token,
                    end_token=unit.end_token,
                    raw_text=unit.raw_text,
                    structural_prior=prior,
                    is_colloquial_fallback=is_fallback,
                )
                cell.setdefault(cat, []).append((node, unit.raw_text))

        # Bottom-up CYK over span lengths 2..n
        for span_len in range(2, n + 1):
            for i in range(0, n - span_len + 1):
                j = i + span_len
                cell = chart[i][j]
                seen_brackets: dict[NPCategory, set[str]] = {}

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
                                    rule_name == "BARE_MODIFICATION"
                                    and j - split == 1
                                    and units[split].is_adjective_only
                                    and not is_num_adj_modifier
                                ):
                                    continue
                                eff_rule_prior = 0.95 if is_num_adj_modifier else rule_prior

                                cat_seen = seen_brackets.setdefault(res_cat, set())
                                cat_list = cell.setdefault(res_cat, [])
                                for lt, lt_br in l_trees:
                                    for rt, rt_br in r_trees:
                                        br = f"[{lt_br} {rt_br}]"
                                        if br in cat_seen:
                                            continue
                                        cat_seen.add(br)
                                        node_prior = round(
                                            lt.structural_prior
                                            * rt.structural_prior
                                            * eff_rule_prior,
                                            4,
                                        )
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
                                        cat_list.append((node, br))

                # Prune each category beam cleanly using precomputed bracket strings
                for cat, trees in cell.items():
                    if len(trees) > eff_beam:
                        trees.sort(key=lambda item: (-item[0].structural_prior, item[1]))
                        del trees[eff_beam:]

        top_cell = chart[0][n]
        root_pairs: list[tuple[SyntaxTreeNode, str]] = []
        # Collect valid complete root categories in principled Turkish syntactic priority:
        # 1. POI_PHRASE (Spatial Adjunct + Subject NP)
        # 2. Both NP_POSS and NP_COORD_MULTI when coordination exists (so Layer 3B
        #    compositional semantics can disambiguate shared-head vs multi-venue!)
        # 3. NP_BARE
        # 4. Bare PP_SPATIAL (location-only reference like "Adalet Sarayı Karşısı")
        # 5. NP_COORD_BARE / degenerate single-word N_POSS3 / NP_GEN
        if "POI_PHRASE" in top_cell:
            root_pairs.extend(top_cell["POI_PHRASE"])
        if "NP_POSS" in top_cell or "NP_COORD_MULTI" in top_cell:
            if not root_pairs:
                if "NP_POSS" in top_cell:
                    root_pairs.extend(top_cell["NP_POSS"])
                if "NP_COORD_MULTI" in top_cell:
                    root_pairs.extend(top_cell["NP_COORD_MULTI"])
        if not root_pairs and "NP_BARE" in top_cell:
            root_pairs.extend(top_cell["NP_BARE"])
        if not root_pairs and "PP_SPATIAL" in top_cell:
            root_pairs.extend(top_cell["PP_SPATIAL"])
        if not root_pairs and "NP_COORD_BARE" in top_cell:
            root_pairs.extend(top_cell["NP_COORD_BARE"])
        if not root_pairs and n == 1 and "N_POSS3" in top_cell:
            root_pairs.extend(top_cell["N_POSS3"])
        if not root_pairs and "NP_GEN" in top_cell:
            root_pairs.extend(top_cell["NP_GEN"])

        root_pairs.sort(key=lambda item: (-item[0].structural_prior, item[1]))
        return [item[0] for item in root_pairs]
