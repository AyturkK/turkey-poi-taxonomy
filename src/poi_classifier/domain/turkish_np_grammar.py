"""Formal Context-Free Grammar & CYK Chart Parser for Turkish Noun Phrases.

Layer 3A (Pure Turkish Syntax — Sense- & Ontology-Agnostic):
Enumerates all grammatically well-formed recursive binary constituency trees
for Turkish nominal phrases (*belirtisiz / belirtili / zincirleme isim
tamlamaları*, *takısız tamlama*, and *sıfat tamlaması*) strictly from
morphosyntactic leaf features (``NP_BARE``, ``N_POSS3``, ``NP_GEN``).

Core Turkish grammatical laws encoded directly in the CFG (no domain hacks):
1. Obligatory left *tamlayan* for ``N_POSS3`` (``-(s)I``): a possessive head
   noun (``tesisi``, ``bahçesi``, ``fabrikası``, ``müzesi``, ``bankası``)
   cannot promote to an independent NP without first binding to a left
   tamlayan (``NP_BARE``, ``NP_GEN``, or ``NP_POSS``).
   -> Eliminates ungrammatical parses like ``[İş [Bankası Müzesi]]`` or
      unbound ``[Hava] + [Dondurma] + [Tesisi]``.
2. Turkish right-headed compound closure: an already-possessive compound
   ``NP_POSS`` (e.g. ``İş Bankası``, ``İstanbul Üniversitesi``) combines
   rightward only with ``N_POSS3`` (``[[İş Bankası] Müzesi]``) or another
   ``NP_POSS`` (``[[İş Bankası] [Kültür Merkezi]]``), never forming a bare
   nominal phrase (unless strict grammar yields zero parses, e.g. colloquial
   dropped-``-(s)I`` loanwords like ``Kadıköy Belediyesi Cafe``).
3. Obligatory right *tamlanan* for ``NP_GEN`` (``-(n)In``): a genitive-marked
   tamlayan (``Hasan'ın``, ``Ali Usta'nın``) binds only to ``N_POSS3`` or
   ``NP_POSS``, never to an unmarked ``NP_BARE``.
4. Positional homograph law: a clause-initial token (``i == 0``) whose only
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
]

GrammarRuleName = Literal[
    "LEX_BARE",
    "LEX_POSS3",
    "LEX_GEN",
    "BARE_MODIFICATION",
    "GEN_MODIFICATION",
    "INDEFINITE_COMPOUND",
    "DEFINITE_COMPOUND",
    "CHAINED_LEFT_COMPOUND",
    "CHAINED_RIGHT_COMPOUND",
    "CHAINED_DEFINITE_COMPOUND",
    "CHAINED_DOUBLE_COMPOUND",
    "COLLOQUIAL_POST_POSS_HEAD",
]

GRAMMAR_RULE_LABELS_TR: dict[GrammarRuleName, str] = {
    "LEX_BARE": "Yalın Ad / Sözcük",
    "LEX_POSS3": "İyelikli Tamlanan (-(s)I)",
    "LEX_GEN": "İlgi Ekli Tamlayan (-(n)In)",
    "BARE_MODIFICATION": "Takısız / Sıfat / Özel Ad Öbeği",
    "GEN_MODIFICATION": "İlgi Ekli Tamlayan Öbeği",
    "INDEFINITE_COMPOUND": "Belirtisiz İsim Tamlaması",
    "DEFINITE_COMPOUND": "Belirtili İsim Tamlaması",
    "CHAINED_LEFT_COMPOUND": "Zincirleme Tamlama (Tamlayanı Tamlama)",
    "CHAINED_RIGHT_COMPOUND": "Zincirleme Tamlama (Tamlananı Tamlama)",
    "CHAINED_DEFINITE_COMPOUND": "Belirtili Zincirleme Tamlama",
    "CHAINED_DOUBLE_COMPOUND": "Çift Tamlamalı Zincirleme Tamlama",
    "COLLOQUIAL_POST_POSS_HEAD": "İyelik Düşmeli / Yabancı Baş Öbeği",
}

_CASE_SUFFIX_FUNCTIONS: frozenset[str] = frozenset(
    {"ACCUSATIVE", "GENITIVE", "DATIVE", "LOCATIVE", "ABLATIVE"}
)
_NON_GEN_CASE_FUNCTIONS: frozenset[str] = frozenset(
    {"ACCUSATIVE", "DATIVE", "LOCATIVE", "ABLATIVE"}
)
_APOSTROPHE_GENITIVE_SURFACES: frozenset[str] = frozenset(
    {"ın", "in", "un", "ün", "nın", "nin", "nun", "nün"}
)
_APOSTROPHE_RE_TEMPLATE = r"{host}\s*['’`´]\s*{suffix}"


@dataclass(frozen=True)
class AtomicNPUnit:
    """One indivisible syntactic leaf unit fed into the Turkish NP CYK parser."""

    start_token: int
    end_token: int
    raw_text: str
    categories: tuple[NPCategory, ...]
    is_adjective_only: bool = False
    is_atomic_entity: bool = False
    is_numeral: bool = False


@dataclass(frozen=True)
class SyntaxTreeNode:
    """One immutable node in a recursive binary Turkish NP parse tree."""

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


# Binary CFG production table: (left_cat, right_cat) -> (result_cat, rule_name, rule_prior)
_STRICT_BINARY_RULES: dict[
    tuple[NPCategory, NPCategory], tuple[NPCategory, GrammarRuleName, float]
] = {
    ("NP_BARE", "NP_BARE"): ("NP_BARE", "BARE_MODIFICATION", 0.88),
    ("NP_BARE", "NP_GEN"): ("NP_GEN", "GEN_MODIFICATION", 0.96),
    ("NP_BARE", "N_POSS3"): ("NP_POSS", "INDEFINITE_COMPOUND", 0.94),
    ("NP_GEN", "N_POSS3"): ("NP_POSS", "DEFINITE_COMPOUND", 0.97),
    ("NP_POSS", "N_POSS3"): ("NP_POSS", "CHAINED_LEFT_COMPOUND", 0.95),
    ("NP_BARE", "NP_POSS"): ("NP_POSS", "CHAINED_RIGHT_COMPOUND", 0.94),
    ("NP_GEN", "NP_POSS"): ("NP_POSS", "CHAINED_DEFINITE_COMPOUND", 0.97),
    ("NP_POSS", "NP_POSS"): ("NP_POSS", "CHAINED_DOUBLE_COMPOUND", 0.96),
}

_RELAXED_BINARY_RULES: dict[
    tuple[NPCategory, NPCategory], tuple[NPCategory, GrammarRuleName, float]
] = {
    **_STRICT_BINARY_RULES,
    # Fallback only when strict Turkish grammar finds 0 roots (e.g. "Kadıköy Belediyesi Cafe")
    ("NP_POSS", "NP_BARE"): ("NP_BARE", "COLLOQUIAL_POST_POSS_HEAD", 0.60),
    ("NP_GEN", "NP_BARE"): ("NP_BARE", "COLLOQUIAL_POST_POSS_HEAD", 0.55),
}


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
    raw_hyps: Sequence[ScoredWordHypothesis],
    cond_hyps: Sequence[ScoredWordHypothesis],
) -> tuple[tuple[NPCategory, ...], bool]:
    """Derive pure morphosyntactic leaf categories from Layer 1-2 hypotheses."""
    cats: set[NPCategory] = set()
    bare_pos_set: set[str] = set()

    combined_hyps = (*cond_hyps, *raw_hyps)
    for h in combined_hyps:
        if h.morphotactic_prob < 0.25 or h.combined_word_prob < 0.05:
            continue
        funcs = {a.function for a in h.applied_suffixes}
        if "GENITIVE" in funcs:
            cats.add("NP_GEN")
        elif h.has_possessive_3sg and not (funcs & _NON_GEN_CASE_FUNCTIONS):
            cats.add("N_POSS3")
        elif not h.has_possessive_3sg and not (funcs & _CASE_SUFFIX_FUNCTIONS):
            cats.add("NP_BARE")
            bare_pos_set.add(h.effective_pos)

    if not cats:
        cats.add("NP_BARE")

    # Universal Turkish positional law: a clause-initial word has no left tamlayan,
    # so proper-name homographs like "Hakkı" / "Fehmi" are also licensed as NP_BARE.
    if is_clause_initial and "NP_BARE" not in cats and "NP_GEN" not in cats:
        cats.add("NP_BARE")

    is_adj_only = bool(bare_pos_set) and bare_pos_set == {"ADJ"} and "N_POSS3" not in cats
    order: dict[NPCategory, int] = {
        "NP_BARE": 0,
        "N_POSS3": 1,
        "NP_GEN": 2,
        "NP_POSS": 3,
    }
    return tuple(sorted(cats, key=lambda c: order[c])), is_adj_only


class TurkishNPChartParser:
    """Pure Turkish Context-Free Grammar Beam-CYK Chart Parser for NPs."""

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
        """Run Beam-CYK over atomic units and return all well-formed NP parse trees."""

        n = len(units)
        if n == 0:
            return ()

        strict_roots = self._run_cyk(
            units,
            binary_rules=_STRICT_BINARY_RULES,
            max_trees_per_cell=max_trees_per_cell,
            is_fallback=False,
        )
        if strict_roots:
            return tuple(strict_roots[:max_total_trees])

        # Relaxed fallback only if strict Turkish grammar yields zero complete parses
        relaxed_roots = self._run_cyk(
            units,
            binary_rules=_RELAXED_BINARY_RULES,
            max_trees_per_cell=max_trees_per_cell,
            is_fallback=True,
        )
        if relaxed_roots:
            return tuple(relaxed_roots[:max_total_trees])

        return ()

    @staticmethod
    def _run_cyk(
        units: Sequence[AtomicNPUnit],
        *,
        binary_rules: dict[
            tuple[NPCategory, NPCategory], tuple[NPCategory, GrammarRuleName, float]
        ],
        max_trees_per_cell: int,
        is_fallback: bool,
    ) -> list[SyntaxTreeNode]:
        n = len(units)
        if n == 0:
            return []

        # Adaptive beam width for anomalously long spans (e.g. noisy OSM descriptions pasted
        # as a POI name): preserves full exact beam for normal Turkish NPs (n <= 8) while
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
        # (Turkish NPs are strictly right-headed, so the governing head & modifiers live on the right).
        if n > 24:
            units = units[-16:]
            n = len(units)
            eff_beam = min(eff_beam, 4)

        # chart[i][j][cat] -> list of (SyntaxTreeNode, bracket_str) covering units[i:j]
        # Carrying bracket_str incrementally makes deduplication O(1) instead of recursive O(span_len)!
        chart: list[list[dict[NPCategory, list[tuple[SyntaxTreeNode, str]]]]] = [
            [{} for _ in range(n + 1)] for _ in range(n)
        ]

        # Length-1 lexical leaves
        for i, unit in enumerate(units):
            cell = chart[i][i + 1]
            for cat in unit.categories:
                rule: GrammarRuleName = (
                    "LEX_GEN"
                    if cat == "NP_GEN"
                    else ("LEX_POSS3" if cat == "N_POSS3" else "LEX_BARE")
                )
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
                            prod = binary_rules.get((l_cat, r_cat))
                            if prod is None:
                                continue
                            res_cat, rule_name, rule_prior = prod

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
        # Prefer complete NP_POSS roots over NP_BARE when the phrase ends in a possessive head
        # (e.g. "İş Bankası Kültür Merkezi" resolves "Merkezi" as N_POSS3 rather than ADJ "merkezî").
        if "NP_POSS" in top_cell:
            root_pairs.extend(top_cell["NP_POSS"])
        elif "NP_BARE" in top_cell:
            root_pairs.extend(top_cell["NP_BARE"])
        elif n == 1 and "N_POSS3" in top_cell:
            # Degenerate 1-word possessive input (e.g. standalone "Tesisi")
            root_pairs.extend(top_cell["N_POSS3"])
        elif "NP_GEN" in top_cell:
            root_pairs.extend(top_cell["NP_GEN"])

        root_pairs.sort(key=lambda item: (-item[0].structural_prior, item[1]))
        return [item[0] for item in root_pairs]
