"""Layer 3B: Syntax-Directed Bottom-Up Compositional Semantics for Turkish POIs.

Evaluates CYK syntax trees produced by Layer 3A (``turkish_np_grammar.py``) bottom-up
to derive a unified, explainable ``StructuredSemanticInterpretation`` consumed across:
  - Module 2 (CYK Syntax Lab)
  - Module 3 (Context Roles & Compositional Trace Lab)
  - Module 4 (Evidence Descent & Classification)
  - Module 5 (Concept Induction & Distributional Pattern Discovery)

Implements 5 universal Turkish semantic composition operators (zero per-word hacks):
  1. ``ATTACH_SPATIAL``: isolates ``PP_SPATIAL`` / ``ADJP_REL`` landmarks as WHERE
     adjuncts (weight 0.0 for primary venue classification) and flags bare ``PP_SPATIAL``
     roots (``Adalet Sarayı Karşısı``, ``Belediye Yanı``) as ``LOCATION_ONLY_REF``
     for safe abstention.
  2. ``SPECIALIZE_POLYMORPHIC``: when a polymorphic commercial head (``market``,
     ``mağaza``, ``dükkan``, ``store``, ``shop``, ``galeri``, ``depo``, ``satış``)
     is modified by a non-proper domain/product modifier (``medikal``, ``teknoloji``,
     ``yapı``, ``balık``, ``tarım``, ``oto``), suppresses the head's default grocery
     sense and specializes into the modifier's retail/service domain. Proper brands
     (``Yıldız Market``, ``Şok Market``) retain the head's default sense.
  3. ``GOVERN_CONTAINER``: scopes transparent container heads (``büro``, ``ofis``,
     ``merkez``, ``salon``, ``ev``, ``tesis``, ``hizmet``) strictly to their local
     subject subtree so external spatial landmarks never leak across ``PP_SPATIAL``.
  4. ``SUBTYPE_OR_SPONSOR``: opaque concrete heads (``hastane``, ``müze``, ``otel``,
     ``taksi``, ``eczane``) accept same-branch subtypes and treat cross-branch left
     phrases as possessor/sponsor modifiers (``İş Bankası Müzesi`` -> Müze).
  5. ``COMPOSE_COORDINATION`` & ``ATTACH_INSTRUMENTAL``: resolves shared-head modifier
     coordination (``[[Döner ve İskender] Salonu]``, ``[[Kültür ile Sanat] Merkezi]``)
     vs. multi-venue coordination (``[Kafe] ve [Oyun Salonu]``) and instrumental
     adjuncts (``[Lazer ile] [Epilasyon Merkezi]``, ``[Odun ateşiyle] [Pide Salonu]``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Literal

from poi_classifier.domain.turkish_np_grammar import SyntaxTreeNode
from poi_classifier.text import normalize_label

if TYPE_CHECKING:
    from poi_classifier.domain.turkish_morphosyntax import (
        HeadRole,
        PhraseRole,
        RootLexicon,
        ScoredWordHypothesis,
    )

CompositionOperator = Literal[
    "ATOMIC_HEAD",
    "ATTACH_SPATIAL",
    "LOCATION_ONLY_REF",
    "SPECIALIZE_POLYMORPHIC",
    "GOVERN_CONTAINER",
    "SUBTYPE_OR_SPONSOR",
    "APPOSITIVE_PROFESSION_NAME",
    "COMPOUND_TEMPLATE",
    "SHARED_HEAD_COORDINATION",
    "MULTI_VENUE_COORDINATION",
    "ATTACH_INSTRUMENTAL",
    "ADDRESS_PROTECT",
    "PROPER_OR_UNRESOLVED",
]

# Non-domain evaluative/positional adjectives that do NOT specialize a polymorphic head
# (e.g. "Yeni Market", "Büyük Market", "Ucuz Market", "Merkez Market" stay Süpermarketler!)
_NON_SPECIALIZING_GENERIC_MODIFIERS: frozenset[str] = frozenset(
    {
        "yeni",
        "eski",
        "büyük",
        "buyuk",
        "küçük",
        "kucuk",
        "özel",
        "ozel",
        "genel",
        "merkez",
        "merkezi",
        "ana",
        "ilk",
        "ikinci",
        "üçüncü",
        "ucuncu",
        "son",
        "tarihi",
        "meşhur",
        "meshur",
        "seyyar",
        "mobil",
        "modern",
        "klasik",
        "lüks",
        "luks",
        "has",
        "öz",
        "oz",
        "gerçek",
        "gercek",
        "doğal",
        "dogal",
        "taze",
        "ucuz",
        "ekonomik",
        "aile",
        "halk",
        "şehir",
        "sehir",
        "çarşı",
        "carsi",
        "sahil",
        "cadde",
        "köşe",
        "kose",
        "meydan",
        "mahalle",
        "köy",
        "koy",
        "kardeş",
        "kardeşler",
        "kardesler",
        "mini",
        "süper",
        "super",
        "mega",
        "hiper",
        "ekspres",
        "express",
        "plus",
        "elit",
        "prestij",
        "güven",
        "guven",
        "star",
        "altın",
        "altin",
        "gümüş",
        "gumus",
        "yıldız",
        "yildiz",
        "güneş",
        "gunes",
        "ay",
        "deniz",
        "mavi",
        "yeşil",
        "yesil",
        "beyaz",
        "kara",
        "kırmızı",
        "kirmizi",
        "sarı",
        "sari",
        "ak",
        "kuzey",
        "güney",
        "doğu",
        "batı",
    }
)


@dataclass(frozen=True)
class SpatialAdjunctFrame:
    """One isolated WHERE / landmark adjunct phrase (never contributes primary venue type)."""

    start_token: int
    end_token: int
    raw_text: str
    landmark_text: str
    landmark_concept_id: str | None
    relation_lemma: str
    relation_surface: str
    relator_token_index: int | None = None


@dataclass(frozen=True)
class InstrumentalAdjunctFrame:
    """One instrumental/comitative modifier (e.g. 'Lazer ile', 'Odun ateşiyle')."""

    start_token: int
    end_token: int
    raw_text: str
    instrument_text: str


@dataclass(frozen=True)
class CoordinatedModifierPair:
    """Two modifiers sharing one syntactic head via 've'/'veya'/'ile' (e.g. 'Döner ve İskender Salonu')."""

    left_token_index: int
    right_token_index: int
    left_lemma: str
    right_lemma: str
    head_token_index: int
    head_lemma: str
    connector_surface: str


@dataclass(frozen=True)
class SubjectEntityFrame:
    """One composed WHAT subject entity extracted from the syntax tree."""

    start_token: int
    end_token: int
    raw_text: str
    head_token_index: int | None
    head_lemma: str | None
    head_behavior: str
    composed_concept_ids: tuple[str, ...]
    suppressed_default_concept_id: str | None = None
    specializing_modifier_index: int | None = None
    specializing_modifier_lemma: str | None = None
    coordinated_modifier_indices: tuple[int, ...] = ()
    composition_operator: CompositionOperator = "ATOMIC_HEAD"
    explanation: str = ""


@dataclass(frozen=True)
class TokenRoleOverride:
    """Tree-derived role, weight multiplier, and explanation for a single token."""

    token_index: int
    phrase_role: PhraseRole
    role_weight_multiplier: float
    role_explanation: str


@dataclass(frozen=True)
class StructuredSemanticInterpretation:
    """Unified Layer-3B compositional meaning of a Turkish POI clause/phrase."""

    clause_start: int
    clause_end: int
    winning_tree_brackets: str
    winning_root_category: str
    winning_root_rule: str
    is_location_only_reference: bool
    spatial_adjuncts: tuple[SpatialAdjunctFrame, ...] = ()
    instrumental_adjuncts: tuple[InstrumentalAdjunctFrame, ...] = ()
    subject_entities: tuple[SubjectEntityFrame, ...] = ()
    coordinated_modifier_pairs: tuple[CoordinatedModifierPair, ...] = ()
    token_role_overrides: tuple[TokenRoleOverride, ...] = ()
    composition_trace: tuple[str, ...] = ()
    semantic_score: float = 0.0


@dataclass(frozen=True)
class SemanticTreeNodeTrace:
    """Recursive bottom-up semantic evaluation node attached to each CYK syntax node."""

    category: str
    rule: str
    start_token: int
    end_token: int
    raw_text: str
    operator: CompositionOperator
    head_lemma: str | None
    head_behavior: str
    semantic_role_label_tr: str
    concept_ids: tuple[str, ...]
    suppressed_default_cid: str | None
    is_complete_venue: bool
    is_location_only: bool
    structural_prior: float
    local_bonus: float
    cumulative_bonus: float
    step_explanation: str
    supporting_chains: tuple[str, ...] = ()
    left: SemanticTreeNodeTrace | None = None
    right: SemanticTreeNodeTrace | None = None


@dataclass(frozen=True)
class LeafMorphAssignment:
    """Exact Layer-2 morphological reading assigned to one leaf token in a candidate branch."""

    token_index: int
    raw_token: str
    annotated_chain: str
    lemma: str
    effective_pos: str
    effective_head_role: str
    has_agentive: bool
    has_possessive_3sg: bool
    concept_id: str | None
    word_prob: float
    is_alternative_reading: bool = False


@dataclass(frozen=True)
class SemanticSlotItem:
    """One human-readable semantic slot in a candidate tree (e.g. Title / Person / Venue Type)."""

    start_token: int
    end_token: int
    raw_text: str
    slot_kind: str
    slot_label_tr: str
    plausibility_note_tr: str = ""


@dataclass(frozen=True)
class CascadeStageNote:
    """One transparent coarse-to-fine evaluation note from Stages 1..4 of Layer 3B."""

    stage: Literal[
        "STAGE_1_LOGICAL_GATE",
        "STAGE_2_COMPOSITIONAL_ROLES",
        "STAGE_3_LEXICAL_CONCEPTUAL",
        "STAGE_4_PROBABILISTIC_RANKING",
    ]
    rule_code: str
    delta: float
    is_elimination: bool
    span_text: str
    explanation_tr: str


@dataclass(frozen=True)
class EliminatedSemanticCandidate:
    """A CYK parse tree rejected at Stage 1 (hard logical gate) with an explicit rationale."""

    brackets: str
    root_category: str
    root_rule: str
    structural_prior: float
    elimination_stage: Literal["STAGE_1_LOGICAL_GATE"]
    elimination_rule_code: str
    elimination_rule_label_tr: str
    elimination_reason_tr: str
    offending_span: str
    semantic_slots: tuple[SemanticSlotItem, ...] = ()


@dataclass(frozen=True)
class EvaluatedSemanticCandidate:
    """One fully evaluated (CYK tree x morphological reading) candidate with posterior probability."""

    rank: int
    interpretation: StructuredSemanticInterpretation
    semantic_tree: SemanticTreeNodeTrace
    structural_prior: float
    semantic_bonus: float
    entity_cohesion_bonus: float
    total_score: float
    posterior_prob: float
    semantic_pattern_tr: str
    discovery_candidates: tuple[str, ...] = ()
    cohesion_notes: tuple[str, ...] = ()
    is_colloquial_fallback: bool = False
    morph_prior_adjustment: float = 0.0
    lexical_grounding_bonus: float = 0.0
    conceptual_plausibility_bonus: float = 0.0
    leaf_morph_assignments: tuple[LeafMorphAssignment, ...] = ()
    chosen_hyps_by_token: tuple[tuple[int, ScoredWordHypothesis], ...] = ()
    cascade_notes: tuple[CascadeStageNote, ...] = ()
    semantic_slots: tuple[SemanticSlotItem, ...] = ()
    slot_summary_tr: str = ""
    plausibility_tier: Literal["high", "medium", "low_rare"] = "high"


@dataclass(frozen=True)
class SemanticCascadeResult:
    """Complete output of Layer 3B's 4-stage coarse-to-fine evaluation cascade."""

    total_input_candidates: int
    stage1_eliminated_count: int
    surviving_candidates: tuple[EvaluatedSemanticCandidate, ...]
    eliminated_candidates: tuple[EliminatedSemanticCandidate, ...]
    stage1_fallback_bypassed: bool = False


@dataclass(frozen=True)
class _EvalState:
    """Internal bottom-up semantic evaluation state for one SyntaxTreeNode."""

    start_token: int
    end_token: int
    raw_text: str
    head_token_index: int | None
    head_lemma: str | None
    head_behavior: str
    concept_ids: tuple[str, ...]
    suppressed_default_cid: str | None = None
    specializing_mod_idx: int | None = None
    specializing_mod_lemma: str | None = None
    is_location_only: bool = False
    is_complete_venue: bool = False
    has_agentive: bool = False
    spatial_adjuncts: tuple[SpatialAdjunctFrame, ...] = ()
    instrumental_adjuncts: tuple[InstrumentalAdjunctFrame, ...] = ()
    subject_entities: tuple[SubjectEntityFrame, ...] = ()
    coordinated_pairs: tuple[CoordinatedModifierPair, ...] = ()
    coord_mod_indices: tuple[int, ...] = ()
    connector_surface: str = ""
    operator: CompositionOperator = "ATOMIC_HEAD"
    role_overrides: tuple[TokenRoleOverride, ...] = ()
    trace: tuple[str, ...] = ()
    semantic_bonus: float = 0.0
    node_trace: SemanticTreeNodeTrace | None = None


class TurkishCompositionalSemanticsEngine:
    """Bottom-up syntax-directed semantic composer over Turkish CYK trees."""

    def __init__(
        self,
        lexicon: RootLexicon,
        *,
        ontology_root_by_id: Mapping[str, str],
        ontology_ancestors_by_id: Mapping[str, frozenset[str]],
        compound_modifier_lemmas: frozenset[str] = frozenset(),
    ) -> None:
        self.lexicon = lexicon
        self.ontology_root_by_id = ontology_root_by_id
        self.ontology_ancestors_by_id = ontology_ancestors_by_id
        self.compound_modifier_lemmas: frozenset[str] = frozenset(
            normalize_label(m) for m in compound_modifier_lemmas if m
        )

    def _is_same_branch(self, left_cid: str | None, head_cid: str | None) -> bool:
        if left_cid is None or head_cid is None:
            return False
        if left_cid == head_cid:
            return True
        if head_cid in self.ontology_ancestors_by_id.get(left_cid, frozenset()):
            return True
        if left_cid in self.ontology_ancestors_by_id.get(head_cid, frozenset()):
            return True
        return self.ontology_root_by_id.get(left_cid) == self.ontology_root_by_id.get(head_cid)

    def _specialize_polymorphic_target(
        self,
        *,
        mod_lemma: str,
        mod_cid: str | None,
        head_lemma: str,
        head_default_cid: str | None,
        allow_word_template: bool = True,
    ) -> tuple[str | None, str]:
        """Compute composed target concept for SPECIALIZE_POLYMORPHIC(mod, poly_head)."""
        # 1. Explicit registered 2-word compound template wins ONLY when left is a 1-token leaf!
        if allow_word_template:
            comp = self.lexicon.get_compound_sense(mod_lemma, head_lemma)
            if comp is not None and comp.concept_id is not None:
                return (
                    comp.concept_id,
                    f"Kayıtlı bileşik uzmanlaştırma: '{mod_lemma} + {head_lemma}' → {comp.label}",
                )

        if mod_cid is None:
            return None, ""

        mod_root = self.ontology_root_by_id.get(mod_cid)
        # 2. Food/restaurant product modifying a retail market ("Balık Market", "Et Market",
        #    "Tavuk Market", "Şarküteri Market") is food retail (retail.grocery), NOT a restaurant
        #    and NOT a generic supermarket!
        if mod_root == "food" and (
            mod_cid.startswith("food.restaurants") or mod_cid.startswith("food.bakery")
        ):
            target = "retail.grocery" if "retail.grocery" in self.ontology_root_by_id else "retail.stores"
            return (
                target,
                f"Çok-biçimli ticari baş özelleşmesi: yiyecek/ürün tamlayanı '{mod_lemma}' + '{head_lemma}' "
                f"→ gıda perakendesi ({target}); varsayılan süpermarket anlamı bastırıldı",
            )

        # 3. Domain/service/retail modifier with its own specialty category ("Medikal Market" ->
        #    health.pharmacy_medical, "Teknoloji Market" -> retail.stores.electronics,
        #    "Kırtasiye Market" -> retail.stores.books_stationery, "Tarım Market" -> services.agriculture):
        #    specialize directly into the modifier's domain and suppress default supermarket!
        #    Guard settlement/administrative categories ("Köy Pazarı", "Köy Ürünleri Pazarı")
        #    so retail markets/bazaars are NEVER misclassified as municipal settlements.
        if mod_cid.startswith("public.settlements") and head_lemma in {
            "pazar",
            "market",
            "bakkal",
            "büfe",
            "manav",
            "şarküteri",
        }:
            target_food = (
                "retail.grocery"
                if "retail.grocery" in self.ontology_root_by_id
                else "retail.stores"
            )
            return (
                target_food,
                f"Yerleşim/üretim tipi tamlayanı '{mod_lemma}' + '{head_lemma}' → "
                f"gıda/üretici pazarı ({target_food})",
            )
        if mod_cid != head_default_cid:
            return (
                mod_cid,
                f"Çok-biçimli ticari baş özelleşmesi: '{mod_lemma}' ({mod_cid}) + '{head_lemma}' "
                f"→ varsayılan '{head_default_cid or 'genel'}' bastırıldı, alan '{mod_cid}' baskın oldu",
            )
        return head_default_cid, ""

    def _classify_span_semantic_role_tr(
        self,
        state: _EvalState,
        *,
        title_indices: set[int],
        titled_person_indices: set[int],
        toponym_indices: set[int],
    ) -> str:
        """Derive a human-readable Turkish syntactic-semantic role label for any tree span."""
        idxs = range(state.start_token, state.end_token)
        if state.is_location_only or state.head_behavior == "SPATIAL_REL":
            return "Konum Referansı (WHERE)"
        if state.head_behavior == "INSTRUMENTAL":
            return "Araç / Yöntem Eklentisi"
        if state.head_behavior == "CONJ":
            return "Eşgüdüm Bağlacı"
        if state.head_behavior == "POSTP_INST":
            return "Araç İlgeci (ile)"
        if state.operator == "MULTI_VENUE_COORDINATION":
            return "Çoklu Mekân Eşgüdümü"
        if state.operator == "SHARED_HEAD_COORDINATION":
            return "Ortak Başlı Eşgüdümlü Mekân" if state.is_complete_venue else "Eşgüdümlü Alan Tamlayanı"
        if state.operator == "ATTACH_SPATIAL":
            return "Konum Eklentili Mekân"
        if state.operator == "ATTACH_INSTRUMENTAL":
            return "Araç Niteleyicili Mekân"
        if state.operator == "SPECIALIZE_POLYMORPHIC":
            return "Özelleşmiş Ticari Mekân"
        if state.operator == "COMPOUND_TEMPLATE":
            return "Yerleşik Bileşik Mekân"
        if state.operator == "GOVERN_CONTAINER":
            return "Alan Yönetimli Hizmet Mekânı"
        if state.operator == "APPOSITIVE_PROFESSION_NAME":
            return "Uzmanlık (-CI) + Özel Ad İşletmesi"
        if state.operator == "ADDRESS_PROTECT":
            return "Adres / Konum Başı"
        if all(i in title_indices or i in titled_person_indices for i in idxs) and any(
            i in title_indices for i in idxs
        ):
            return "Ünvanlı Kişi / Özel Ad"
        if all(i in toponym_indices for i in idxs):
            return "Yer / Toponim Belirteci"
        if state.has_agentive and (state.end_token - state.start_token) == 1:
            return "Meslek / Uzmanlık (-CI)"
        if state.head_behavior == "CONCRETE_HEAD":
            return "Özelleşmiş Hizmet Mekânı" if (state.end_token - state.start_token) >= 2 else "Somut Hizmet Mekânı"
        if state.head_behavior == "POLYMORPHIC_COMMERCIAL":
            return "Çok-Biçimli Ticari Baş"
        if state.head_behavior == "CONTAINER_HEAD":
            return "Taşıyıcı / Saydam Baş"
        if state.head_behavior == "ADDRESS_HEAD":
            return "Adres Başı"
        if state.head_behavior == "PERSONAL_POSS_MODIFIER":
            return "İyelikli Ad (1./2. Kişi)"
        if state.head_behavior == "DOMAIN_MODIFIER":
            return "Alan / Tür Tamlayanı" if state.concept_ids else "Niteleyici / Ad Öbeği"
        return "Özel Ad / Belirsiz Öbek"

    def _build_node_trace(
        self,
        node: SyntaxTreeNode,
        state: _EvalState,
        *,
        left_state: _EvalState | None,
        right_state: _EvalState | None,
        title_indices: set[int],
        titled_person_indices: set[int],
        toponym_indices: set[int],
    ) -> SemanticTreeNodeTrace:
        prev_bonus = (left_state.semantic_bonus if left_state else 0.0) + (
            right_state.semantic_bonus if right_state else 0.0
        )
        local_bonus = round(state.semantic_bonus - prev_bonus, 4)
        step_expl = (
            state.trace[-1]
            if state.trace
            else (
                f"Yaprak '{node.raw_text}' ({node.category}) → "
                f"{state.head_behavior}"
                + (f" [{', '.join(state.concept_ids)}]" if state.concept_ids else "")
            )
        )
        role_lbl = self._classify_span_semantic_role_tr(
            state,
            title_indices=title_indices,
            titled_person_indices=titled_person_indices,
            toponym_indices=toponym_indices,
        )
        return SemanticTreeNodeTrace(
            category=node.category,
            rule=node.rule,
            start_token=node.start_token,
            end_token=node.end_token,
            raw_text=node.raw_text,
            operator=state.operator,
            head_lemma=state.head_lemma,
            head_behavior=state.head_behavior,
            semantic_role_label_tr=role_lbl,
            concept_ids=state.concept_ids,
            suppressed_default_cid=state.suppressed_default_cid,
            is_complete_venue=state.is_complete_venue,
            is_location_only=state.is_location_only,
            structural_prior=round(node.structural_prior, 4),
            local_bonus=local_bonus,
            cumulative_bonus=round(state.semantic_bonus, 4),
            step_explanation=step_expl,
            supporting_chains=node.supporting_chains,
            left=left_state.node_trace if left_state else None,
            right=right_state.node_trace if right_state else None,
        )

    def _summarize_semantic_pattern_tr(
        self,
        root_trace: SemanticTreeNodeTrace,
    ) -> str:
        if root_trace.left is not None and root_trace.right is not None:
            return (
                f"[{root_trace.left.semantic_role_label_tr}: \"{root_trace.left.raw_text}\"] + "
                f"[{root_trace.right.semantic_role_label_tr}: \"{root_trace.right.raw_text}\"]"
            )
        return f"[{root_trace.semantic_role_label_tr}: \"{root_trace.raw_text}\"]"

    def _extract_discovery_candidates(
        self,
        root_trace: SemanticTreeNodeTrace,
        interp: StructuredSemanticInterpretation,
    ) -> tuple[str, ...]:
        """Extract candidate concept phrase(s) this interpretation offers to Discovery."""
        if interp.is_location_only_reference:
            return ()
        cands: list[str] = []

        def _add(text: str) -> None:
            norm = normalize_label(text)
            if norm and norm not in cands:
                cands.append(norm)

        # Left-headed appositive occupation + proper name ("Hamsici Osman", "Lastikçi Fatih"):
        # the candidate venue concept is the left agentive profession head, NEVER the person's name!
        if root_trace.operator == "APPOSITIVE_PROFESSION_NAME" and root_trace.left is not None:
            _add(root_trace.left.raw_text)
        # Look at top-level right-side nominal subtree (the candidate concept head / compound)
        elif root_trace.right is not None and root_trace.operator not in {
            "ATTACH_SPATIAL",
            "MULTI_VENUE_COORDINATION",
            "LOCATION_ONLY_REF",
        }:
            if (
                root_trace.operator == "GOVERN_CONTAINER"
                and root_trace.left is not None
                and root_trace.left.operator == "APPOSITIVE_PROFESSION_NAME"
                and root_trace.left.left is not None
            ):
                _add(root_trace.left.left.raw_text)
            elif (
                root_trace.operator == "GOVERN_CONTAINER"
                and root_trace.left is not None
                and root_trace.left.semantic_role_label_tr == "Meslek / Uzmanlık (-CI)"
            ):
                _add(root_trace.left.raw_text)
            elif root_trace.right.head_behavior not in {"SPATIAL_REL", "CONJ", "POSTP_INST"}:
                _add(root_trace.right.raw_text)
        for subj in interp.subject_entities:
            _add(subj.raw_text)
        if not cands and root_trace.head_lemma:
            _add(root_trace.head_lemma)
        return tuple(cands[:4])

    def _is_hyp_compatible_with_leaf_category(
        self,
        hyp: ScoredWordHypothesis,
        category: str,
        supporting_chains: tuple[str, ...],
    ) -> bool:
        """Check if a Layer-2 morphological hypothesis is licensed by a CYK leaf category."""
        if supporting_chains:
            ch = hyp.format_chain(include_functions=True)
            if ch in supporting_chains:
                return True
        funcs = {a.function for a in hyp.applied_suffixes}
        if category == "N_POSS3":
            return hyp.has_possessive_3sg
        if category == "NP_GEN":
            return "GENITIVE" in funcs
        if category == "NP_ACC":
            return "ACCUSATIVE" in funcs
        if category == "NP_DAT":
            return "DATIVE" in funcs
        if category == "NP_ABL":
            return "ABLATIVE" in funcs
        if category == "NP_LOC":
            return "LOCATIVE" in funcs
        if category == "PP_INST":
            return "INSTRUMENTAL" in funcs
        if category == "ADJP_REL":
            return "RELATIONAL_KI" in funcs
        if category == "VERB_HEAD":
            return hyp.effective_pos == "VERB"
        pers_poss = {"POSSESSIVE_1SG", "POSSESSIVE_2SG", "POSSESSIVE_1PL", "POSSESSIVE_2PL"}
        non_bare = {
            "GENITIVE",
            "ACCUSATIVE",
            "DATIVE",
            "LOCATIVE",
            "ABLATIVE",
            "INSTRUMENTAL",
            "POSSESSIVE_3SG",
            *pers_poss,
        }
        if category == "NP_POSS_PERS":
            return bool(funcs & pers_poss) and not (funcs & (non_bare - pers_poss))
        if category == "NP_BARE":
            return not (funcs & non_bare)
        return True

    def _enumerate_morph_assignments_for_tree(
        self,
        tree: SyntaxTreeNode,
        *,
        raw_tokens: Sequence[str],
        selected_per_token: Sequence[ScoredWordHypothesis | None],
        hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]] | None,
        max_combos_per_tree: int = 4,
    ) -> list[
        tuple[
            list[ScoredWordHypothesis | None],
            float,
            float,
            tuple[LeafMorphAssignment, ...],
            tuple[tuple[int, ScoredWordHypothesis], ...],
        ]
    ]:
        """Enumerate competing surviving Layer-2 morphological readings licensed by ``tree``.

        Eliminates the Layer 3A -> 3B single-hypothesis bottleneck: when a CYK leaf carries
        multiple genuinely distinct morphological analyses (e.g. ``midyeci[NOUN]`` p=0.59 vs
        ``midye[NOUN] + -ci[AGENTIVE]`` p=0.41, or ``çorbacı + -sı`` vs ``çorba + -cı + -sı``),
        evaluates ALL distinct readings jointly instead of discarding runner-up hypotheses!
        """
        base_sel = list(selected_per_token)
        if hyps_per_token is None:
            # Backwards-compatible fallback when caller passes only selected_per_token
            chosen_pairs = tuple(
                (i, h) for i, h in enumerate(base_sel) if h is not None
            )
            return [(base_sel, 0.0, 0.0, (), chosen_pairs)]

        leaves = [n for n in tree.collect_all_nodes() if n.is_leaf]
        # Per-leaf candidate lists: (token_index, leaf_candidates, p_best_tok, has_ungrounded_peer, min_cid_depth)
        # Note: ``None`` in ``leaf_candidates`` represents an explicit unsegmented Open-Class
        # Proper/OOV reading (e.g. "Hasan[PROPER_OR_OOV]" competing cleanly against accidental
        # inflected dictionary splits like "hasa + -n[POSSESSIVE_2SG]").
        ambiguous_leaves: list[
            tuple[int, list[ScoredWordHypothesis | None], float, bool, int]
        ] = []
        fixed_leaf_choice: dict[int, ScoredWordHypothesis | None] = {}
        apos_proper_leaf_chains: dict[int, tuple[str, str]] = {}
        open_proper_leaf_chains: dict[int, str] = {}
        clause_initial_bare_indices: set[int] = set()

        for leaf in leaves:
            if leaf.category in {"CONJ", "POSTP_INST"}:
                continue
            # For apostrophe-fused proper-noun inflections ("Hasan'ın", "Hüseyin'in", "İzmir'de"),
            # Turkish orthography explicitly marks the host token as an uninflected proper stem:
            # clear the split suffix token(s) and NEVER coerce the host into spurious inflected
            # splits (e.g. "Hasan" -> "hasa + -n[2SG]")!
            idx = leaf.start_token
            is_apos_fused = (leaf.end_token - leaf.start_token >= 2) and (
                "'" in leaf.raw_text or "’" in leaf.raw_text
            )
            if is_apos_fused:
                for k in range(leaf.start_token + 1, leaf.end_token):
                    if 0 <= k < len(base_sel):
                        base_sel[k] = None
                        fixed_leaf_choice[k] = None
                apos_chain = (
                    leaf.supporting_chains[0]
                    if leaf.supporting_chains
                    else f"{raw_tokens[idx]}[PROPER_STEM]"
                )
                apos_proper_leaf_chains[idx] = (leaf.raw_text, apos_chain)
                if 0 <= idx < len(hyps_per_token):
                    uninflected_stems = [
                        h
                        for h in hyps_per_token[idx]
                        if not h.applied_suffixes
                        and h.morphotactic_prob >= 0.25
                        and h.combined_word_prob >= 0.05
                    ]
                    if uninflected_stems:
                        fixed_leaf_choice[idx] = uninflected_stems[0]
                    else:
                        base_sel[idx] = None
                        fixed_leaf_choice[idx] = None
                continue

            if not (0 <= idx < len(hyps_per_token)):
                continue
            tok_hyps = hyps_per_token[idx]
            if not tok_hyps:
                continue

            effective_cat = leaf.category
            eff_chains = leaf.supporting_chains

            compat: list[ScoredWordHypothesis] = []
            for h in tok_hyps:
                # Never allow morphotactically invalid analyses (e.g. sına[VERB] + -n[2SG], p=0.001)
                if h.morphotactic_prob < 0.25:
                    continue
                if h.combined_word_prob < 0.05 and h is not base_sel[idx]:
                    continue
                if self._is_hyp_compatible_with_leaf_category(h, effective_cat, eff_chains):
                    compat.append(h)

            if not compat:
                # Either all Layer-2 readings were morphotactically invalid (e.g. "Sinan" -> sına[VERB]+-n)
                # or CYK licensed NP_BARE via open-class proper smoothing / CLAUSE_INITIAL_BARE fallback.
                # Treat cleanly as an unsegmented proper/OOV stem instead of forcing an invalid split!
                base_sel[idx] = None
                fixed_leaf_choice[idx] = None
                if any("[CLAUSE_INITIAL_BARE]" in ch for ch in eff_chains) and any(
                    h.has_possessive_3sg and h.morphotactic_prob >= 0.25 for h in tok_hyps
                ):
                    clause_initial_bare_indices.add(idx)
                raw_tok = raw_tokens[idx] if idx < len(raw_tokens) else leaf.raw_text
                open_proper_leaf_chains[idx] = f"{raw_tok}[PROPER_OR_OOV]"
                continue

            # Deduplicate hypotheses sharing identical semantic-morphological behavior
            dedup_map: dict[tuple[object, ...], ScoredWordHypothesis] = {}
            for h in compat:
                cid = (
                    h.sense.concept_id
                    if (
                        h.sense is not None
                        and h.sense.concept_id is not None
                        and not h.sense.sense_id.startswith("PROPER")
                    )
                    else None
                )
                sig = (
                    h.root_entry.lemma,
                    h.has_agentive,
                    h.has_possessive_3sg,
                    h.effective_head_role,
                    cid,
                    tuple(a.function for a in h.applied_suffixes),
                )
                prev = dedup_map.get(sig)
                if prev is None or h.combined_word_prob > prev.combined_word_prob:
                    dedup_map[sig] = h

            distinct_hyps = sorted(
                dedup_map.values(),
                key=lambda x: (-x.combined_word_prob, not x.has_agentive),
            )[:3]

            # Open-class Proper/OOV peer hypothesis:
            # When an NP_BARE token was explicitly licensed [PROPER_OR_OOV] by Layer 3A and has
            # NO exact 0-suffix lexicon root and NO grounded concept / derivational / participial
            # / plural stem, include an unsegmented PROPER_OR_OOV candidate.
            has_exact_unsegmented = any(not h.applied_suffixes for h in distinct_hyps)
            has_grounded_or_deriv_head = any(
                h.has_agentive
                or h.effective_head_role
                in {"CONCRETE_HEAD", "POLYMORPHIC_COMMERCIAL", "CONTAINER_HEAD", "ADDRESS_HEAD"}
                or (
                    h.sense is not None
                    and h.sense.concept_id is not None
                    and not h.sense.sense_id.startswith("PROPER")
                )
                or any(
                    a.function
                    in {
                        "AGENTIVE",
                        "NESS_ABSTRACTION",
                        "WITH_ATTR",
                        "WITHOUT_ATTR",
                        "PARTICIPLE_AN",
                        "PARTICIPLE_MIS",
                        "VERBAL_NOUN",
                        "INFINITIVE",
                        "PLURAL",
                    }
                    for a in h.applied_suffixes
                )
                for h in distinct_hyps
            )
            layer3a_licensed_open_proper = any("[PROPER_OR_OOV]" in ch for ch in eff_chains)
            needs_open_proper_peer = (
                effective_cat == "NP_BARE"
                and layer3a_licensed_open_proper
                and not has_exact_unsegmented
                and not has_grounded_or_deriv_head
            )
            distinct: list[ScoredWordHypothesis | None] = list(distinct_hyps)
            if needs_open_proper_peer:
                raw_tok = raw_tokens[idx] if idx < len(raw_tokens) else leaf.raw_text
                open_proper_leaf_chains[idx] = f"{raw_tok}[PROPER_OR_OOV]"
                distinct = [None, *distinct_hyps[:2]]

            if len(distinct) <= 1:
                fixed_leaf_choice[idx] = distinct[0]
            else:
                p_best = max(
                    (h.combined_word_prob if h is not None else 0.50)
                    for h in distinct
                )
                cids_present = [
                    h.sense.concept_id
                    for h in distinct
                    if h is not None
                    and h.sense is not None
                    and h.sense.concept_id is not None
                    and not h.sense.sense_id.startswith("PROPER")
                ]
                has_ungrounded_peer = len(cids_present) > 0 and len(cids_present) < len(distinct)
                min_cid_depth = min((c.count(".") for c in cids_present), default=0)
                ambiguous_leaves.append(
                    (idx, distinct, p_best, has_ungrounded_peer, min_cid_depth)
                )

        # Build Cartesian product over ambiguous leaves (bounded to max_combos_per_tree)
        # Keep at most 2 ambiguous leaves expanded fully; for others keep top reading.
        ambiguous_leaves.sort(
            key=lambda item: (
                not any((h is not None and h.has_agentive) for h in item[1]),
                not any(h is None for h in item[1]),
                not item[3],
                -len(item[1]),
                item[0],
            )
        )
        expanded = ambiguous_leaves[:2]
        for idx, distinct, _pb, _ug, _md in ambiguous_leaves[2:]:
            fixed_leaf_choice[idx] = distinct[0]

        combos: list[list[tuple[int, ScoredWordHypothesis | None, float, bool, int, bool]]] = [[]]
        for idx, distinct, p_best, has_ungrounded_peer, min_cid_depth in expanded:
            next_combos: list[
                list[tuple[int, ScoredWordHypothesis | None, float, bool, int, bool]]
            ] = []
            raw_top_chain = (
                hyps_per_token[idx][0].format_chain(include_functions=True)
                if hyps_per_token[idx]
                else ""
            )
            for prefix in combos:
                for h in distinct:
                    is_alt = (
                        True
                        if h is None
                        else (h.format_chain(include_functions=True) != raw_top_chain)
                    )
                    next_combos.append(
                        [*prefix, (idx, h, p_best, has_ungrounded_peer, min_cid_depth, is_alt)]
                    )
            combos = next_combos

        # Prioritize combos: keep open-proper, baseline top-prior & highest-grounded/agentive alternatives
        def _combo_sort_key(
            c: list[tuple[int, ScoredWordHypothesis | None, float, bool, int, bool]]
        ) -> tuple[float, int]:
            prod_p = 1.0
            has_ag_or_open = 0
            for _idx, h, p_b, _ug, _md, _ia in c:
                hp = p_b if h is None else max(h.combined_word_prob, 1e-3)
                prod_p *= max(hp, 1e-3)
                if h is None or h.has_agentive:
                    has_ag_or_open += 1
            return (-prod_p, -has_ag_or_open)

        combos.sort(key=_combo_sort_key)
        combos = combos[:max_combos_per_tree]

        results: list[
            tuple[
                list[ScoredWordHypothesis | None],
                float,
                float,
                tuple[LeafMorphAssignment, ...],
                tuple[tuple[int, ScoredWordHypothesis], ...],
            ]
        ] = []

        for combo in combos:
            sel_copy = list(base_sel)
            for idx, h in fixed_leaf_choice.items():
                sel_copy[idx] = h

            log_ratio_sum = 0.0
            lex_ground_bonus = 0.0
            assignments: list[LeafMorphAssignment] = []

            combo_by_idx: dict[int, tuple[ScoredWordHypothesis | None, bool]] = {}
            for idx, h, p_best, has_ungrounded_peer, min_cid_depth, is_alt in combo:
                sel_copy[idx] = h
                combo_by_idx[idx] = (h, is_alt)
                if h is None:
                    # Open-class proper/OOV hypothesis competes neutrally with ungrounded accidental splits
                    continue
                ratio = max(h.combined_word_prob, 1e-4) / max(p_best, 1e-4)
                log_ratio_sum += math.log(min(1.0, ratio))
                cid = (
                    h.sense.concept_id
                    if (
                        h.sense is not None
                        and h.sense.concept_id is not None
                        and not h.sense.sense_id.startswith("PROPER")
                    )
                    else None
                )
                if has_ungrounded_peer and cid is not None:
                    lex_ground_bonus += 0.08
                elif cid is not None and cid.count(".") > min_cid_depth:
                    lex_ground_bonus += 0.04

            # Account for fixed-leaf category constraints whose compatible Layer-2 reading is weaker
            # than the token's best Layer-2 reading (e.g. "Suyu" forced into NP_BARE "şüyu" p=0.08
            # vs N_POSS3 "su+-u" p=0.69), and penalize low-prior CLAUSE_INITIAL_BARE fallback.
            for idx, h in fixed_leaf_choice.items():
                if (
                    h is not None
                    and 0 <= idx < len(hyps_per_token)
                    and hyps_per_token[idx]
                ):
                    tok_best_p = max(
                        (
                            x.combined_word_prob
                            for x in hyps_per_token[idx]
                            if x.morphotactic_prob >= 0.25
                        ),
                        default=h.combined_word_prob,
                    )
                    if h.combined_word_prob < tok_best_p:
                        log_ratio_sum += math.log(
                            max(h.combined_word_prob, 1e-4) / max(tok_best_p, 1e-4)
                        )
            clause_bare_adj = -0.14 * len(clause_initial_bare_indices)
            morph_adj = round(max(-0.26, 0.12 * log_ratio_sum + clause_bare_adj), 4)
            lex_ground_bonus = round(min(0.16, lex_ground_bonus), 4)

            for leaf in leaves:
                idx = leaf.start_token
                if not (0 <= idx < len(sel_copy)):
                    continue
                if idx in apos_proper_leaf_chains:
                    fused_raw, apos_chain = apos_proper_leaf_chains[idx]
                    h_stem = sel_copy[idx]
                    stem_lemma = (
                        h_stem.root_entry.lemma
                        if h_stem is not None
                        else normalize_label(raw_tokens[idx] if idx < len(raw_tokens) else fused_raw)
                    )
                    assignments.append(
                        LeafMorphAssignment(
                            token_index=idx,
                            raw_token=fused_raw,
                            annotated_chain=apos_chain,
                            lemma=stem_lemma,
                            effective_pos="NOUN",
                            effective_head_role="PROPER_OR_AMBIGUOUS",
                            has_agentive=False,
                            has_possessive_3sg=(leaf.category == "N_POSS3"),
                            concept_id=None,
                            word_prob=1.0,
                            is_alternative_reading=False,
                        )
                    )
                    continue
                h = sel_copy[idx]
                if h is None:
                    if idx in open_proper_leaf_chains:
                        raw_tok = raw_tokens[idx] if idx < len(raw_tokens) else leaf.raw_text
                        assignments.append(
                            LeafMorphAssignment(
                                token_index=idx,
                                raw_token=raw_tok,
                                annotated_chain=open_proper_leaf_chains[idx],
                                lemma=normalize_label(raw_tok),
                                effective_pos="PROPER",
                                effective_head_role="PROPER_OR_AMBIGUOUS",
                                has_agentive=False,
                                has_possessive_3sg=False,
                                concept_id=None,
                                word_prob=0.5,
                                is_alternative_reading=(idx in combo_by_idx),
                            )
                        )
                    continue
                is_alt = combo_by_idx[idx][1] if idx in combo_by_idx else False
                cid = (
                    h.sense.concept_id
                    if (
                        h.sense is not None
                        and h.sense.concept_id is not None
                        and not h.sense.sense_id.startswith("PROPER")
                    )
                    else None
                )
                assignments.append(
                    LeafMorphAssignment(
                        token_index=idx,
                        raw_token=raw_tokens[idx] if idx < len(raw_tokens) else leaf.raw_text,
                        annotated_chain=h.format_chain(include_functions=True),
                        lemma=h.root_entry.lemma,
                        effective_pos=h.effective_pos,
                        effective_head_role=h.effective_head_role,
                        has_agentive=h.has_agentive,
                        has_possessive_3sg=h.has_possessive_3sg,
                        concept_id=cid,
                        word_prob=round(h.combined_word_prob, 4),
                        is_alternative_reading=is_alt,
                    )
                )

            chosen_pairs = tuple(
                (i, h) for i, h in enumerate(sel_copy) if h is not None
            )
            results.append(
                (sel_copy, morph_adj, lex_ground_bonus, tuple(assignments), chosen_pairs)
            )

        return results

    def _is_compound_modifier_token(
        self,
        idx: int,
        norm_tokens: Sequence[str],
        assigned_sel: Sequence[ScoredWordHypothesis | None],
    ) -> bool:
        if not self.compound_modifier_lemmas or not (0 <= idx < len(norm_tokens)):
            return False
        nt = normalize_label(norm_tokens[idx])
        if nt in self.compound_modifier_lemmas:
            return True
        sel = assigned_sel[idx] if idx < len(assigned_sel) else None
        if sel is not None and normalize_label(sel.root_entry.lemma) in self.compound_modifier_lemmas:
            return True
        return False

    def _check_stage1_logical_gate(
        self,
        sem_tree: SemanticTreeNodeTrace,
        *,
        raw_tokens: Sequence[str],
        assigned_sel: Sequence[ScoredWordHypothesis | None],
        title_indices: set[int],
        unconditional_title_indices: set[int] | None = None,
    ) -> tuple[str, str, str, str] | None:
        """Stage 1 (Hard Logical Gate): detect truly impossible/degenerate structural readings.

        Returns ``(rule_code, rule_label_tr, reason_tr, offending_span)`` if the tree
        violates a hard universal Turkish semantic-logical constraint, else ``None``.
        """
        hard_title_indices = (
            unconditional_title_indices
            if unconditional_title_indices is not None
            else title_indices
        )
        venue_behaviors = {
            "CONCRETE_HEAD",
            "POLYMORPHIC_COMMERCIAL",
            "CONTAINER_HEAD",
            "ADDRESS_HEAD",
            "MULTI_VENUE",
        }

        def _scan(node: SemanticTreeNodeTrace) -> tuple[str, str, str, str] | None:
            if node.left is None or node.right is None:
                return None

            left_n = node.left
            right_n = node.right

            # Rule 1A: ORPHAN_HONORIFIC_TITLE
            # Strictly applies to unconditional abbreviated/pure titles ("Dr", "Prof", "Uzm",
            # "Op", "Dt", "Hz") that CANNOT serve as standalone proper names. Ambiguous/contextual
            # titles ("Hacı", "Usta", "Fatih", "Sultan") are NOT hard-eliminated here so Layer 3B
            # can evaluate both Title and Proper-Name interpretations probabilistically!
            if hard_title_indices and left_n.start_token < left_n.end_token:
                left_all_hard_titles = all(
                    i in hard_title_indices for i in range(left_n.start_token, left_n.end_token)
                )
                right_is_venue = right_n.is_complete_venue or right_n.head_behavior in venue_behaviors
                if left_all_hard_titles and right_is_venue:
                    return (
                        "ORPHAN_HONORIFIC_TITLE",
                        "Sahipsiz Ünvan Başı",
                        (
                            f"'{left_n.raw_text}' kesin kişi ünvanı herhangi bir kişi adına bağlanmadan "
                            f"tek başına mekân öbeğine ('{right_n.raw_text}') bağlandı; "
                            "Türkçede kısaltmalı kişi ünvanları doğrudan mekân türü niteleyicisi olamaz."
                        ),
                        left_n.raw_text,
                    )

            # Rule 1B: STRANDED_QUANTIFIER_NUMERAL
            # A bare numeral ("5", "24") followed immediately by a "-lI" measure adjective
            # ("Boyutlu", "Nolu", "Katlı") cannot detach from its adjective to modify a venue alone.
            if (
                left_n.end_token - left_n.start_token == 1
                and right_n.end_token - right_n.start_token >= 2
                and (right_n.is_complete_venue or right_n.head_behavior in venue_behaviors)
            ):
                l_idx = left_n.start_token
                l_tok = raw_tokens[l_idx] if l_idx < len(raw_tokens) else left_n.raw_text
                nxt_idx = left_n.end_token
                if l_tok.replace(".", "").isdigit() and nxt_idx < len(assigned_sel):
                    nxt_sel = assigned_sel[nxt_idx]
                    nxt_is_li = bool(
                        nxt_sel is not None
                        and any(a.function == "WITH_LI" for a in nxt_sel.applied_suffixes)
                    ) or normalize_label(raw_tokens[nxt_idx]) in {"nolu", "boyutlu", "katlı", "katli"}
                    if nxt_is_li:
                        return (
                            "STRANDED_QUANTIFIER_NUMERAL",
                            "Kopuk Sayısal Niteleyici",
                            (
                                f"'{left_n.raw_text}' sayısı kendisini izleyen '{raw_tokens[nxt_idx]}' "
                                f"ölçü sıfatıyla birleşmeden doğrudan '{right_n.raw_text}' öbeğine bağlandı."
                            ),
                            left_n.raw_text,
                        )

            res_l = _scan(left_n)
            if res_l is not None:
                return res_l
            return _scan(right_n)

        return _scan(sem_tree)

    def _evaluate_stage3_lexical_conceptual(
        self,
        tree: SyntaxTreeNode,
        sem_tree: SemanticTreeNodeTrace,
        *,
        clause_start: int,
        clause_end: int,
        raw_tokens: Sequence[str],
        norm_tokens: Sequence[str],
        assigned_sel: Sequence[ScoredWordHypothesis | None],
        title_indices: set[int],
    ) -> tuple[float, list[CascadeStageNote]]:
        """Stage 3 (Lexical, Conceptual & Collocational Plausibility — soft probabilistic rules).

        Never eliminates plausible trees; scores lexical/conceptual naturalness transparently:
          - Rewards preserving known institutional subtype compounds intact (e.g. 'Çocuk Hastanesi')
          - Softly penalizes absorbing a known subtype modifier as a rare person surname
            (e.g. 'Dr Behçet Uz Çocuk + Hastanesi')
          - Softly penalizes unattested inner modifier pairs (e.g. '[Uz Çocuk] + Hastanesi')
        """
        bonus = 0.0
        notes: list[CascadeStageNote] = []
        all_nodes = tree.collect_all_nodes()
        node_span_set = {(n.start_token, n.end_token) for n in all_nodes}

        # 3A. Known Institutional Subtype Compound Cohesion (e.g. "Çocuk Hastanesi", "Göz Kliniği")
        for k in range(clause_start, clause_end - 1):
            if k in title_indices:
                continue
            if not self._is_compound_modifier_token(k, norm_tokens, assigned_sel):
                continue
            nxt = k + 1
            nxt_sel = assigned_sel[nxt] if nxt < len(assigned_sel) else None
            nxt_is_head = bool(
                nxt_sel is not None
                and nxt_sel.effective_head_role in {"CONCRETE_HEAD", "CONTAINER_HEAD"}
            )
            if not nxt_is_head:
                continue

            pair_txt = f"{raw_tokens[k]} {raw_tokens[nxt]}"
            if (k, k + 2) in node_span_set:
                bonus += 0.14
                notes.append(
                    CascadeStageNote(
                        stage="STAGE_3_LEXICAL_CONCEPTUAL",
                        rule_code="KNOWN_SUBTYPE_INTACT",
                        delta=0.14,
                        is_elimination=False,
                        span_text=pair_txt,
                        explanation_tr=(
                            f"Sözlük/Kavram uyumu: yerleşik tür tamlaması '{pair_txt}' "
                            "bütün olarak korundu (+0.14)."
                        ),
                    )
                )
            elif any(
                n.start_token < k
                and n.end_token == k + 1
                and any(t in title_indices for t in range(n.start_token, k))
                for n in all_nodes
            ):
                bonus -= 0.14
                notes.append(
                    CascadeStageNote(
                        stage="STAGE_3_LEXICAL_CONCEPTUAL",
                        rule_code="SUBTYPE_SWALLOWED_AS_SURNAME",
                        delta=-0.14,
                        is_elimination=False,
                        span_text=raw_tokens[k],
                        explanation_tr=(
                            f"Sözlük/Kavram uyarısı: '{raw_tokens[k]}' sözcüğü '{raw_tokens[nxt]}' "
                            "başıyla yerleşik bir tür tamlaması kurmaya yatkındır; kişi soyadı/orta adı "
                            "olarak yorumlanması imkânsız olmasa da düşük ihtimallidir (-0.14)."
                        ),
                    )
                )

        # 3B. Unattested Inner Modifier Compound (e.g. "[[Uz Çocuk] Hastanesi]")
        def _scan_unattested(node: SemanticTreeNodeTrace) -> None:
            nonlocal bonus
            if node.left is None or node.right is None:
                return
            l_n = node.left
            r_n = node.right
            if (
                l_n.left is not None
                and l_n.right is not None
                and l_n.rule == "BARE_MODIFICATION"
                and (l_n.end_token - l_n.start_token) == 2
                and (r_n.end_token - r_n.start_token) == 1
                and r_n.head_behavior in {"CONCRETE_HEAD", "POLYMORPHIC_COMMERCIAL", "CONTAINER_HEAD"}
                and not any(i in title_indices for i in range(l_n.start_token, l_n.end_token))
                and l_n.operator
                not in {
                    "COMPOUND_TEMPLATE",
                    "APPOSITIVE_PROFESSION_NAME",
                    "SPECIALIZE_POLYMORPHIC",
                    "GOVERN_CONTAINER",
                    "SHARED_HEAD_COORDINATION",
                }
            ):
                i_l = l_n.start_token
                i_r = l_n.start_token + 1
                l_is_mod = self._is_compound_modifier_token(i_l, norm_tokens, assigned_sel)
                r_is_mod = self._is_compound_modifier_token(i_r, norm_tokens, assigned_sel)
                l_lem = (
                    assigned_sel[i_l].root_entry.lemma
                    if (i_l < len(assigned_sel) and assigned_sel[i_l] is not None)
                    else norm_tokens[i_l]
                )
                r_lem = (
                    assigned_sel[i_r].root_entry.lemma
                    if (i_r < len(assigned_sel) and assigned_sel[i_r] is not None)
                    else norm_tokens[i_r]
                )
                has_comp = self.lexicon.get_compound_sense(l_lem, r_lem) is not None
                if r_is_mod and not l_is_mod and not has_comp:
                    bonus -= 0.16
                    notes.append(
                        CascadeStageNote(
                            stage="STAGE_3_LEXICAL_CONCEPTUAL",
                            rule_code="UNATTESTED_INNER_MODIFIER_COMPOUND",
                            delta=-0.16,
                            is_elimination=False,
                            span_text=l_n.raw_text,
                            explanation_tr=(
                                f"Sözlük/Eşdizimlilik uyarısı: '{l_n.raw_text}' sözlükte/ontolojide "
                                "bilinen bir kavram ikilisi değildir; tek bir tamlayan olarak "
                                f"'{r_n.raw_text}' başına bağlanması düşük ihtimallidir (-0.16)."
                            ),
                        )
                    )
            _scan_unattested(l_n)
            _scan_unattested(r_n)

        _scan_unattested(sem_tree)
        return round(bonus, 4), notes

    def _extract_semantic_slots(
        self,
        sem_tree: SemanticTreeNodeTrace,
        *,
        raw_tokens: Sequence[str],
        norm_tokens: Sequence[str],
        assigned_sel: Sequence[ScoredWordHypothesis | None],
        title_indices: set[int],
    ) -> tuple[tuple[SemanticSlotItem, ...], str]:
        """Decompose a candidate tree into clear, human-readable functional slots."""
        slots: list[SemanticSlotItem] = []

        def _append_person_span_slots(node: SemanticTreeNodeTrace) -> None:
            s_tok, e_tok = node.start_token, node.end_token
            # Split contiguous leading honorific title(s) from the person name tokens inside this span
            t_end = s_tok
            while t_end < e_tok and t_end in title_indices:
                t_end += 1
            if t_end > s_tok:
                slots.append(
                    SemanticSlotItem(
                        start_token=s_tok,
                        end_token=t_end,
                        raw_text=" ".join(raw_tokens[s_tok:t_end]),
                        slot_kind="TITLE",
                        slot_label_tr="Ünvan",
                    )
                )
            if t_end < e_tok:
                title_prefix = " ".join(raw_tokens[s_tok:t_end])
                if title_prefix and node.raw_text.startswith(title_prefix + " "):
                    person_raw_text = node.raw_text[len(title_prefix) + 1 :].strip()
                else:
                    person_raw_text = " ".join(raw_tokens[t_end:e_tok])
                # Count real orthographic words inside the person span (so "Hüseyin'in" counts as 1!)
                p_len = len(person_raw_text.split())
                last_is_subtype = self._is_compound_modifier_token(
                    e_tok - 1, norm_tokens, assigned_sel
                ) and "'" not in person_raw_text
                if p_len == 1:
                    lbl = "Kişi İsmi"
                    note = ""
                elif p_len == 2 and not last_is_subtype:
                    lbl = "Ad Soyad"
                    note = ""
                elif last_is_subtype:
                    lbl = f"Ad / Orta Ad / Soyad (sıra dışı soyad: '{raw_tokens[e_tok - 1]}')"
                    note = "Yerleşik tür sözcüğü soyad olarak yorumlandı"
                else:
                    lbl = f"Kişi Adı ({p_len} parça)"
                    note = ""
                slots.append(
                    SemanticSlotItem(
                        start_token=t_end,
                        end_token=e_tok,
                        raw_text=person_raw_text,
                        slot_kind="PERSON_NAME",
                        slot_label_tr=lbl,
                        plausibility_note_tr=note,
                    )
                )

        def _append_venue_span_slots(node: SemanticTreeNodeTrace) -> None:
            span_len = node.end_token - node.start_token
            if span_len == 1:
                slots.append(
                    SemanticSlotItem(
                        start_token=node.start_token,
                        end_token=node.end_token,
                        raw_text=node.raw_text,
                        slot_kind="VENUE_TYPE",
                        slot_label_tr="Mekân Türü",
                    )
                )
                return
            if (
                node.left is not None
                and node.right is not None
                and node.left.end_token - node.left.start_token == 2
                and node.right.end_token - node.right.start_token == 1
                and node.left.rule == "BARE_MODIFICATION"
                and self._is_compound_modifier_token(
                    node.left.start_token + 1, norm_tokens, assigned_sel
                )
                and not self._is_compound_modifier_token(
                    node.left.start_token, norm_tokens, assigned_sel
                )
            ):
                slots.append(
                    SemanticSlotItem(
                        start_token=node.left.start_token,
                        end_token=node.left.end_token,
                        raw_text=node.left.raw_text,
                        slot_kind="UNATTESTED_MODIFIER",
                        slot_label_tr="Sözlükte Kayıtsız İkili",
                        plausibility_note_tr="Yerleşik kavram ikilisi değil",
                    )
                )
                slots.append(
                    SemanticSlotItem(
                        start_token=node.right.start_token,
                        end_token=node.right.end_token,
                        raw_text=node.right.raw_text,
                        slot_kind="VENUE_TYPE",
                        slot_label_tr="Mekân Türü",
                    )
                )
                return
            if (
                span_len == 2
                and self._is_compound_modifier_token(
                    node.start_token, norm_tokens, assigned_sel
                )
            ):
                slots.append(
                    SemanticSlotItem(
                        start_token=node.start_token,
                        end_token=node.end_token,
                        raw_text=node.raw_text,
                        slot_kind="VENUE_TYPE",
                        slot_label_tr="Mekân Türü (Yerleşik)",
                    )
                )
                return
            if (
                span_len >= 3
                and node.left is not None
                and node.right is not None
                and node.right.is_complete_venue
            ):
                slots.append(
                    SemanticSlotItem(
                        start_token=node.start_token,
                        end_token=node.end_token,
                        raw_text=node.raw_text,
                        slot_kind="UNATTESTED_VENUE_EXT",
                        slot_label_tr="Özgün Mekân Türü Adayı",
                        plausibility_note_tr="Sözlükte kayıtsız genişletilmiş tür",
                    )
                )
                return
            slots.append(
                SemanticSlotItem(
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    slot_kind="VENUE_TYPE",
                    slot_label_tr=node.semantic_role_label_tr,
                )
            )

        if sem_tree.left is None or sem_tree.right is None:
            slots.append(
                SemanticSlotItem(
                    start_token=sem_tree.start_token,
                    end_token=sem_tree.end_token,
                    raw_text=sem_tree.raw_text,
                    slot_kind="ATOMIC",
                    slot_label_tr=sem_tree.semantic_role_label_tr,
                )
            )
        elif sem_tree.operator == "ATTACH_SPATIAL":
            slots.append(
                SemanticSlotItem(
                    start_token=sem_tree.left.start_token,
                    end_token=sem_tree.left.end_token,
                    raw_text=sem_tree.left.raw_text,
                    slot_kind="LOCATION_WHERE",
                    slot_label_tr=sem_tree.left.semantic_role_label_tr,
                )
            )
            slots.append(
                SemanticSlotItem(
                    start_token=sem_tree.right.start_token,
                    end_token=sem_tree.right.end_token,
                    raw_text=sem_tree.right.raw_text,
                    slot_kind="VENUE_TYPE",
                    slot_label_tr=sem_tree.right.semantic_role_label_tr,
                )
            )
        elif sem_tree.operator == "GOVERN_CONTAINER" and sem_tree.left.operator == "APPOSITIVE_PROFESSION_NAME":
            assert sem_tree.left.left is not None and sem_tree.left.right is not None
            slots.append(
                SemanticSlotItem(
                    start_token=sem_tree.left.left.start_token,
                    end_token=sem_tree.left.left.end_token,
                    raw_text=sem_tree.left.left.raw_text,
                    slot_kind="PROFESSION_AGENTIVE",
                    slot_label_tr="Meslek / Uzmanlık (-CI)",
                )
            )
            slots.append(
                SemanticSlotItem(
                    start_token=sem_tree.left.right.start_token,
                    end_token=sem_tree.left.right.end_token,
                    raw_text=sem_tree.left.right.raw_text,
                    slot_kind="PERSON_NAME",
                    slot_label_tr="Kişi / Sahip (+GEN)",
                )
            )
            slots.append(
                SemanticSlotItem(
                    start_token=sem_tree.right.start_token,
                    end_token=sem_tree.right.end_token,
                    raw_text=sem_tree.right.raw_text,
                    slot_kind="CONTAINER_HEAD",
                    slot_label_tr="Taşıyıcı Baş",
                )
            )
        elif sem_tree.operator == "APPOSITIVE_PROFESSION_NAME":
            slots.append(
                SemanticSlotItem(
                    start_token=sem_tree.left.start_token,
                    end_token=sem_tree.left.end_token,
                    raw_text=sem_tree.left.raw_text,
                    slot_kind="PROFESSION_AGENTIVE",
                    slot_label_tr="Meslek / Uzmanlık (-CI)",
                )
            )
            slots.append(
                SemanticSlotItem(
                    start_token=sem_tree.right.start_token,
                    end_token=sem_tree.right.end_token,
                    raw_text=sem_tree.right.raw_text,
                    slot_kind="PERSON_NAME",
                    slot_label_tr="Özel Ad / Kişi",
                )
            )
        elif any(
            i in title_indices
            for i in range(sem_tree.left.start_token, sem_tree.left.end_token)
        ):
            _append_person_span_slots(sem_tree.left)
            _append_venue_span_slots(sem_tree.right)
        else:
            slots.append(
                SemanticSlotItem(
                    start_token=sem_tree.left.start_token,
                    end_token=sem_tree.left.end_token,
                    raw_text=sem_tree.left.raw_text,
                    slot_kind="LEFT_ROLE",
                    slot_label_tr=sem_tree.left.semantic_role_label_tr,
                )
            )
            slots.append(
                SemanticSlotItem(
                    start_token=sem_tree.right.start_token,
                    end_token=sem_tree.right.end_token,
                    raw_text=sem_tree.right.raw_text,
                    slot_kind="RIGHT_ROLE",
                    slot_label_tr=sem_tree.right.semantic_role_label_tr,
                )
            )

        summary = " + ".join(f"{s.raw_text} ({s.slot_label_tr})" for s in slots)
        return tuple(slots), summary

    def evaluate_cascade(
        self,
        trees: Sequence[SyntaxTreeNode],
        *,
        clause_start: int,
        clause_end: int,
        raw_tokens: Sequence[str],
        norm_tokens: Sequence[str],
        selected_per_token: Sequence[ScoredWordHypothesis | None],
        title_indices: set[int],
        titled_person_indices: set[int],
        toponym_indices: set[int],
        hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]] | None = None,
        softmax_temperature: float = 0.25,
        unconditional_title_indices: set[int] | None = None,
    ) -> SemanticCascadeResult:
        """Run Layer 3B's 4-stage coarse-to-fine semantic evaluation cascade.

        Stage 1 (Hard Logical Gate): Eliminates only genuinely impossible/degenerate
          interpretations (e.g. orphan honorific title '[Dr] + [Behçet Uz Çocuk Hastanesi]')
          with explicit transparent rationales — never silently dropped.
        Stage 2 (Compositional Roles): Applies universal Turkish semantic operators and
          extracts human-readable functional slot readings.
        Stage 3 (Lexical, Conceptual & Collocational Plausibility): Scores known compound
          subtypes ('Çocuk Hastanesi'), rare person-surname absorption, unattested inner
          modifier pairs ('Uz Çocuk'), entity cohesion, and multi-morphology grounding
          as soft probabilistic adjustments — preserving rare but possible interpretations!
        Stage 4 (Probabilistic Ranking): Computes softmax posteriors over surviving trees.
        """
        if not trees:
            return SemanticCascadeResult(
                total_input_candidates=0,
                stage1_eliminated_count=0,
                surviving_candidates=(),
                eliminated_candidates=(),
                stage1_fallback_bypassed=False,
            )

        # Build all candidate evaluations first so Stage 1 can inspect semantic roles cleanly
        evaluated_pool: list[
            tuple[
                SyntaxTreeNode,
                list[ScoredWordHypothesis | None],
                float,
                float,
                tuple[LeafMorphAssignment, ...],
                tuple[tuple[int, ScoredWordHypothesis], ...],
                _EvalState,
                tuple[str, str, str, str] | None,
                tuple[SemanticSlotItem, ...],
                str,
                set[int],
            ]
        ] = []

        _NON_TITLE_MORPH_ROLES = {
            "AGENTIVE",
            "LOCATIVE",
            "ABLATIVE",
            "DATIVE",
            "INSTRUMENTAL",
            "POSSESSIVE_1SG",
            "POSSESSIVE_2SG",
        }

        for tree in trees:
            morph_assignments = self._enumerate_morph_assignments_for_tree(
                tree,
                raw_tokens=raw_tokens,
                selected_per_token=selected_per_token,
                hyps_per_token=hyps_per_token,
            )
            for (
                assigned_sel,
                morph_adj,
                lex_ground_bonus,
                leaf_assignments,
                chosen_pairs,
            ) in morph_assignments:
                # Morph-semantic self-consistency: a token only acts as an honorific title
                # in THIS candidate when its chosen morphology preserves the bare title stem
                # (not a derived/oblique split like "ha + -cı[AGENTIVE]" or "us + -ta[LOCATIVE]").
                eff_title_indices = {
                    i
                    for i in title_indices
                    if not (
                        i < len(assigned_sel)
                        and assigned_sel[i] is not None
                        and assigned_sel[i].applied_suffixes
                        and any(
                            s.function in _NON_TITLE_MORPH_ROLES
                            for s in assigned_sel[i].applied_suffixes
                        )
                    )
                }
                eff_uncond_title_indices = (
                    (unconditional_title_indices & eff_title_indices)
                    if unconditional_title_indices is not None
                    else None
                )
                state = self._eval_node(
                    tree,
                    raw_tokens=raw_tokens,
                    norm_tokens=norm_tokens,
                    selected_per_token=assigned_sel,
                    title_indices=eff_title_indices,
                    titled_person_indices=titled_person_indices,
                    toponym_indices=toponym_indices,
                    build_trace=True,
                )
                assert state.node_trace is not None
                stage1_violation = self._check_stage1_logical_gate(
                    state.node_trace,
                    raw_tokens=raw_tokens,
                    assigned_sel=assigned_sel,
                    title_indices=eff_title_indices,
                    unconditional_title_indices=eff_uncond_title_indices,
                )
                slots, slot_summary = self._extract_semantic_slots(
                    state.node_trace,
                    raw_tokens=raw_tokens,
                    norm_tokens=norm_tokens,
                    assigned_sel=assigned_sel,
                    title_indices=eff_title_indices,
                )
                evaluated_pool.append(
                    (
                        tree,
                        assigned_sel,
                        morph_adj,
                        lex_ground_bonus,
                        leaf_assignments,
                        chosen_pairs,
                        state,
                        stage1_violation,
                        slots,
                        slot_summary,
                        eff_title_indices,
                    )
                )

        # Stage 1 Partitioning (with safety fallback if 100% of trees would be eliminated)
        surviving_pool = [row for row in evaluated_pool if row[7] is None]
        eliminated_rows = [row for row in evaluated_pool if row[7] is not None]
        stage1_fallback_bypassed = False
        if not surviving_pool:
            surviving_pool = evaluated_pool
            eliminated_rows = []
            stage1_fallback_bypassed = True

        eliminated_dtos: list[EliminatedSemanticCandidate] = []
        seen_elim_brackets: set[str] = set()
        for row in eliminated_rows:
            tree_e, _sel, _ma, _lg, _la, _cp, _st, viol, slots_e, _ss, _eti = row
            assert viol is not None
            br = tree_e.format_brackets()
            if br in seen_elim_brackets:
                continue
            seen_elim_brackets.add(br)
            code, lbl, reason, offending = viol
            eliminated_dtos.append(
                EliminatedSemanticCandidate(
                    brackets=br,
                    root_category=tree_e.category,
                    root_rule=tree_e.rule,
                    structural_prior=round(tree_e.structural_prior, 4),
                    elimination_stage="STAGE_1_LOGICAL_GATE",
                    elimination_rule_code=code,
                    elimination_rule_label_tr=lbl,
                    elimination_reason_tr=reason,
                    offending_span=offending,
                    semantic_slots=slots_e,
                )
            )
        eliminated_dtos.sort(key=lambda e: (-e.structural_prior, e.brackets))

        # Stages 2 & 3: Score every logically valid candidate transparently
        raw_candidates: list[
            tuple[
                float,
                StructuredSemanticInterpretation,
                SemanticTreeNodeTrace,
                float,
                float,
                float,
                float,
                float,
                float,
                tuple[str, ...],
                bool,
                tuple[LeafMorphAssignment, ...],
                tuple[tuple[int, ScoredWordHypothesis], ...],
                tuple[CascadeStageNote, ...],
                tuple[SemanticSlotItem, ...],
                str,
            ]
        ] = []

        for (
            tree,
            assigned_sel,
            morph_adj,
            lex_ground_bonus,
            leaf_assignments,
            chosen_pairs,
            state,
            _viol,
            slots,
            slot_summary,
            eff_title_indices,
        ) in surviving_pool:
            assert state.node_trace is not None

            # Finalize subject entities
            if state.is_location_only:
                subjects: tuple[SubjectEntityFrame, ...] = ()
            elif state.subject_entities:
                subjects = state.subject_entities
            else:
                subjects = (
                    SubjectEntityFrame(
                        start_token=state.start_token,
                        end_token=state.end_token,
                        raw_text=state.raw_text,
                        head_token_index=state.head_token_index,
                        head_lemma=state.head_lemma,
                        head_behavior=state.head_behavior,
                        composed_concept_ids=state.concept_ids,
                        suppressed_default_concept_id=state.suppressed_default_cid,
                        specializing_modifier_index=state.specializing_mod_idx,
                        specializing_modifier_lemma=state.specializing_mod_lemma,
                        coordinated_modifier_indices=state.coord_mod_indices,
                        composition_operator=state.operator,
                        explanation=state.trace[-1] if state.trace else "",
                    ),
                )

            override_map: dict[int, TokenRoleOverride] = {}
            for ov in state.role_overrides:
                override_map[ov.token_index] = ov
            ordered_overrides = tuple(
                override_map[k] for k in sorted(override_map)
            )

            cascade_notes: list[CascadeStageNote] = [
                CascadeStageNote(
                    stage="STAGE_1_LOGICAL_GATE",
                    rule_code="LOGICAL_GATE_PASSED",
                    delta=0.0,
                    is_elimination=False,
                    span_text=tree.format_brackets(),
                    explanation_tr=(
                        "Kademe 1 (Mantıksal Geçerlilik): Sahipsiz ünvan veya kopuk yapısal "
                        "ihlal yok; aday olasılıksal değerlendirmeye geçti."
                    ),
                )
            ]

            # Stage 3A: Titled-person entity cohesion scoring (supports BOTH pre-nominal
            # "Dr Behçet Uz" AND post-nominal "Mehmet Efendi", "Kemal Usta" titles!)
            entity_cohesion_bonus = 0.0
            cohesion_notes: list[str] = []
            if eff_title_indices and titled_person_indices:
                all_nodes = tree.collect_all_nodes()
                node_span_set = {(n.start_token, n.end_token) for n in all_nodes}
                sorted_titles = sorted(
                    i for i in eff_title_indices if clause_start <= i < clause_end
                )
                visited_p: set[int] = set()
                for t_idx in sorted_titles:
                    if t_idx in visited_p:
                        continue
                    visited_p.add(t_idx)
                    p_start = t_idx
                    while (
                        p_start - 1 >= clause_start
                        and (p_start - 1) in titled_person_indices
                        and (p_start - 1) not in eff_title_indices
                    ):
                        p_start -= 1
                        visited_p.add(p_start)
                    t_end = t_idx + 1
                    while t_end in eff_title_indices:
                        visited_p.add(t_end)
                        t_end += 1
                    p_end = t_end
                    while p_end in titled_person_indices:
                        visited_p.add(p_end)
                        p_end += 1
                    if p_end - p_start >= 2:
                        span_txt = " ".join(raw_tokens[p_start:p_end])
                        if (p_start, p_end) in node_span_set:
                            entity_cohesion_bonus += 0.16
                            note_txt = f"Ünvanlı kişi öbeği '{span_txt}' bütün olarak korundu (+0.16)."
                            cohesion_notes.append(note_txt)
                            cascade_notes.append(
                                CascadeStageNote(
                                    stage="STAGE_3_LEXICAL_CONCEPTUAL",
                                    rule_code="ENTITY_COHESION_INTACT",
                                    delta=0.16,
                                    is_elimination=False,
                                    span_text=span_txt,
                                    explanation_tr=note_txt,
                                )
                            )
                        elif any(
                            (n.start_token < p_start < n.end_token < p_end)
                            or (p_start < n.start_token < p_end < n.end_token)
                            for n in all_nodes
                        ):
                            entity_cohesion_bonus -= 0.16
                            note_txt = (
                                f"Ünvanlı kişi öbeği '{span_txt}' sınırı bölündü ve ad/ünvan "
                                "komşu öbeğe taşındı (-0.16)."
                            )
                            cohesion_notes.append(note_txt)
                            cascade_notes.append(
                                CascadeStageNote(
                                    stage="STAGE_3_LEXICAL_CONCEPTUAL",
                                    rule_code="ENTITY_COHESION_SPLIT",
                                    delta=-0.16,
                                    is_elimination=False,
                                    span_text=span_txt,
                                    explanation_tr=note_txt,
                                )
                            )

            # Stage 3B: Lexical, Conceptual & Collocational Plausibility
            conceptual_bonus, stage3_notes = self._evaluate_stage3_lexical_conceptual(
                tree,
                state.node_trace,
                clause_start=clause_start,
                clause_end=clause_end,
                raw_tokens=raw_tokens,
                norm_tokens=norm_tokens,
                assigned_sel=assigned_sel,
                title_indices=eff_title_indices,
            )
            cascade_notes.extend(stage3_notes)

            total_score = round(
                tree.structural_prior
                + state.semantic_bonus
                + entity_cohesion_bonus
                + conceptual_bonus
                + morph_adj
                + lex_ground_bonus,
                4,
            )
            interp = StructuredSemanticInterpretation(
                clause_start=clause_start,
                clause_end=clause_end,
                winning_tree_brackets=tree.format_brackets(),
                winning_root_category=tree.category,
                winning_root_rule=tree.rule,
                is_location_only_reference=state.is_location_only,
                spatial_adjuncts=state.spatial_adjuncts,
                instrumental_adjuncts=state.instrumental_adjuncts,
                subject_entities=subjects,
                coordinated_modifier_pairs=state.coordinated_pairs,
                token_role_overrides=ordered_overrides,
                composition_trace=state.trace,
                semantic_score=total_score,
            )
            raw_candidates.append(
                (
                    total_score,
                    interp,
                    state.node_trace,
                    round(tree.structural_prior, 4),
                    round(state.semantic_bonus, 4),
                    round(entity_cohesion_bonus, 4),
                    conceptual_bonus,
                    morph_adj,
                    lex_ground_bonus,
                    tuple(cohesion_notes),
                    tree.is_colloquial_fallback,
                    leaf_assignments,
                    chosen_pairs,
                    tuple(cascade_notes),
                    slots,
                    slot_summary,
                )
            )

        raw_candidates.sort(
            key=lambda item: (-item[0], -item[3], item[1].winning_tree_brackets)
        )

        # Stage 4: Softmax Probabilistic Ranking over ALL logically surviving trees
        temp = max(softmax_temperature, 0.05)
        max_sc = raw_candidates[0][0]
        exp_weights = [math.exp((item[0] - max_sc) / temp) for item in raw_candidates]
        z_sum = sum(exp_weights) or 1.0

        surviving_results: list[EvaluatedSemanticCandidate] = []
        for idx, (item, ew) in enumerate(zip(raw_candidates, exp_weights)):
            (
                total_sc,
                interp,
                sem_tree,
                st_prior,
                sem_bonus,
                ent_bonus,
                conc_bonus,
                m_adj,
                l_ground,
                c_notes,
                is_colloq,
                leaf_asgns,
                ch_pairs,
                casc_notes,
                slots_c,
                slot_sum_c,
            ) = item
            post = round(ew / z_sum, 4)
            if idx == 0 or (post >= 0.20 and conc_bonus >= 0.0 and ent_bonus >= 0.0):
                tier: Literal["high", "medium", "low_rare"] = "high"
            elif post >= 0.05 and conc_bonus > -0.15:
                tier = "medium"
            else:
                tier = "low_rare"

            surviving_results.append(
                EvaluatedSemanticCandidate(
                    rank=idx + 1,
                    interpretation=interp,
                    semantic_tree=sem_tree,
                    structural_prior=st_prior,
                    semantic_bonus=sem_bonus,
                    entity_cohesion_bonus=ent_bonus,
                    total_score=total_sc,
                    posterior_prob=post,
                    semantic_pattern_tr=self._summarize_semantic_pattern_tr(sem_tree),
                    discovery_candidates=self._extract_discovery_candidates(
                        sem_tree, interp
                    ),
                    cohesion_notes=c_notes,
                    is_colloquial_fallback=is_colloq,
                    morph_prior_adjustment=m_adj,
                    lexical_grounding_bonus=l_ground,
                    conceptual_plausibility_bonus=conc_bonus,
                    leaf_morph_assignments=leaf_asgns,
                    chosen_hyps_by_token=ch_pairs,
                    cascade_notes=casc_notes,
                    semantic_slots=slots_c,
                    slot_summary_tr=slot_sum_c,
                    plausibility_tier=tier,
                )
            )

        return SemanticCascadeResult(
            total_input_candidates=len(evaluated_pool),
            stage1_eliminated_count=len(eliminated_dtos),
            surviving_candidates=tuple(surviving_results),
            eliminated_candidates=tuple(eliminated_dtos),
            stage1_fallback_bypassed=stage1_fallback_bypassed,
        )

    def evaluate_all_trees(
        self,
        trees: Sequence[SyntaxTreeNode],
        *,
        clause_start: int,
        clause_end: int,
        raw_tokens: Sequence[str],
        norm_tokens: Sequence[str],
        selected_per_token: Sequence[ScoredWordHypothesis | None],
        title_indices: set[int],
        titled_person_indices: set[int],
        toponym_indices: set[int],
        hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]] | None = None,
        softmax_temperature: float = 0.25,
        unconditional_title_indices: set[int] | None = None,
    ) -> list[EvaluatedSemanticCandidate]:
        """Evaluate ALL surviving (CYK tree x morphological reading) candidates via the 4-stage cascade."""
        cascade = self.evaluate_cascade(
            trees,
            clause_start=clause_start,
            clause_end=clause_end,
            raw_tokens=raw_tokens,
            norm_tokens=norm_tokens,
            selected_per_token=selected_per_token,
            title_indices=title_indices,
            titled_person_indices=titled_person_indices,
            toponym_indices=toponym_indices,
            hyps_per_token=hyps_per_token,
            softmax_temperature=softmax_temperature,
            unconditional_title_indices=unconditional_title_indices,
        )
        return list(cascade.surviving_candidates)

    def evaluate_trees(
        self,
        trees: Sequence[SyntaxTreeNode],
        *,
        clause_start: int,
        clause_end: int,
        raw_tokens: Sequence[str],
        norm_tokens: Sequence[str],
        selected_per_token: Sequence[ScoredWordHypothesis | None],
        title_indices: set[int],
        titled_person_indices: set[int],
        toponym_indices: set[int],
        hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]] | None = None,
        unconditional_title_indices: set[int] | None = None,
    ) -> StructuredSemanticInterpretation | None:
        """Evaluate candidate CYK trees (+ surviving morphological readings) and return winner."""
        if not trees:
            return None
        evaluated = self.evaluate_all_trees(
            trees,
            clause_start=clause_start,
            clause_end=clause_end,
            raw_tokens=raw_tokens,
            norm_tokens=norm_tokens,
            selected_per_token=selected_per_token,
            title_indices=title_indices,
            titled_person_indices=titled_person_indices,
            toponym_indices=toponym_indices,
            hyps_per_token=hyps_per_token,
            unconditional_title_indices=unconditional_title_indices,
        )
        return evaluated[0].interpretation if evaluated else None

    def _eval_node(
        self,
        node: SyntaxTreeNode,
        *,
        raw_tokens: Sequence[str],
        norm_tokens: Sequence[str],
        selected_per_token: Sequence[ScoredWordHypothesis | None],
        title_indices: set[int],
        titled_person_indices: set[int],
        toponym_indices: set[int],
        build_trace: bool = False,
    ) -> _EvalState:
        left_s: _EvalState | None = None
        right_s: _EvalState | None = None
        if node.is_leaf:
            state = self._eval_leaf(
                node,
                raw_tokens=raw_tokens,
                norm_tokens=norm_tokens,
                selected_per_token=selected_per_token,
                title_indices=title_indices,
                titled_person_indices=titled_person_indices,
                toponym_indices=toponym_indices,
            )
        else:
            assert node.left is not None and node.right is not None
            left_s = self._eval_node(
                node.left,
                raw_tokens=raw_tokens,
                norm_tokens=norm_tokens,
                selected_per_token=selected_per_token,
                title_indices=title_indices,
                titled_person_indices=titled_person_indices,
                toponym_indices=toponym_indices,
                build_trace=build_trace,
            )
            right_s = self._eval_node(
                node.right,
                raw_tokens=raw_tokens,
                norm_tokens=norm_tokens,
                selected_per_token=selected_per_token,
                title_indices=title_indices,
                titled_person_indices=titled_person_indices,
                toponym_indices=toponym_indices,
                build_trace=build_trace,
            )
            state = self._eval_binary(
                node,
                left_s,
                right_s,
                raw_tokens=raw_tokens,
                norm_tokens=norm_tokens,
                selected_per_token=selected_per_token,
                title_indices=title_indices,
                titled_person_indices=titled_person_indices,
                toponym_indices=toponym_indices,
            )

        if not build_trace:
            return state
        nt = self._build_node_trace(
            node,
            state,
            left_state=left_s,
            right_state=right_s,
            title_indices=title_indices,
            titled_person_indices=titled_person_indices,
            toponym_indices=toponym_indices,
        )
        return _EvalState(
            start_token=state.start_token,
            end_token=state.end_token,
            raw_text=state.raw_text,
            head_token_index=state.head_token_index,
            head_lemma=state.head_lemma,
            head_behavior=state.head_behavior,
            concept_ids=state.concept_ids,
            suppressed_default_cid=state.suppressed_default_cid,
            specializing_mod_idx=state.specializing_mod_idx,
            specializing_mod_lemma=state.specializing_mod_lemma,
            is_location_only=state.is_location_only,
            is_complete_venue=state.is_complete_venue,
            has_agentive=state.has_agentive,
            spatial_adjuncts=state.spatial_adjuncts,
            instrumental_adjuncts=state.instrumental_adjuncts,
            subject_entities=state.subject_entities,
            coordinated_pairs=state.coordinated_pairs,
            coord_mod_indices=state.coord_mod_indices,
            connector_surface=state.connector_surface,
            operator=state.operator,
            role_overrides=state.role_overrides,
            trace=state.trace,
            semantic_bonus=state.semantic_bonus,
            node_trace=nt,
        )

    def _eval_leaf(
        self,
        node: SyntaxTreeNode,
        *,
        raw_tokens: Sequence[str],
        norm_tokens: Sequence[str],
        selected_per_token: Sequence[ScoredWordHypothesis | None],
        title_indices: set[int],
        titled_person_indices: set[int],
        toponym_indices: set[int],
    ) -> _EvalState:
        # --- Base case: Leaf node ---
        if True:
            idx = node.start_token
            sel = selected_per_token[idx] if idx < len(selected_per_token) else None
            norm = norm_tokens[idx] if idx < len(norm_tokens) else normalize_label(node.raw_text)
            lemma = sel.root_entry.lemma if sel is not None else norm
            head_role: str = sel.effective_head_role if sel is not None else "PROPER_OR_AMBIGUOUS"
            cid = (
                sel.sense.concept_id
                if (
                    sel is not None
                    and sel.sense is not None
                    and sel.sense.concept_id is not None
                    and not sel.sense.sense_id.startswith("PROPER")
                )
                else None
            )
            if idx in title_indices or idx in titled_person_indices or idx in toponym_indices:
                cid = None
                head_role = "PROPER_OR_AMBIGUOUS"

            if node.category == "CONJ":
                return _EvalState(
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    head_token_index=idx,
                    head_lemma=norm,
                    head_behavior="CONJ",
                    concept_ids=(),
                    connector_surface=node.raw_text,
                    role_overrides=(
                        TokenRoleOverride(
                            token_index=idx,
                            phrase_role="COORDINATOR_CONJ",
                            role_weight_multiplier=0.0,
                            role_explanation=f"Eşgüdüm bağlacı '{node.raw_text}'",
                        ),
                    ),
                )

            if node.category == "POSTP_INST":
                return _EvalState(
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    head_token_index=idx,
                    head_lemma=norm,
                    head_behavior="POSTP_INST",
                    concept_ids=(),
                    connector_surface=node.raw_text,
                    role_overrides=(
                        TokenRoleOverride(
                            token_index=idx,
                            phrase_role="INSTRUMENTAL_ADJUNCT",
                            role_weight_multiplier=0.0,
                            role_explanation=f"Araç / birliktelik ilgeci '{node.raw_text}'",
                        ),
                    ),
                )

            if node.category == "PP_INST":
                inst = InstrumentalAdjunctFrame(
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    instrument_text=node.raw_text,
                )
                return _EvalState(
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    head_token_index=idx,
                    head_lemma=lemma,
                    head_behavior="INSTRUMENTAL",
                    concept_ids=(),
                    instrumental_adjuncts=(inst,),
                    role_overrides=(
                        TokenRoleOverride(
                            token_index=idx,
                            phrase_role="INSTRUMENTAL_ADJUNCT",
                            role_weight_multiplier=0.20,
                            role_explanation=f"Vasıta ekli araç/yöntem niteleyicisi '{node.raw_text}'",
                        ),
                    ),
                )

            if node.category in {"N_SPATIAL_REL", "ADJP_REL", "NP_LOC"}:
                if node.category == "N_SPATIAL_REL":
                    ov = TokenRoleOverride(
                        token_index=idx,
                        phrase_role="SPATIAL_RELATOR",
                        role_weight_multiplier=0.0,
                        role_explanation=f"Konum ilişkisi başı '{node.raw_text}' (yer referansı kurar)",
                    )
                else:
                    ov = TokenRoleOverride(
                        token_index=idx,
                        phrase_role="SPATIAL_LANDMARK",
                        role_weight_multiplier=0.0,
                        role_explanation=f"Bulunma/-ki konum eklentisi '{node.raw_text}'",
                    )
                return _EvalState(
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    head_token_index=idx,
                    head_lemma=lemma,
                    head_behavior="SPATIAL_REL",
                    concept_ids=(),
                    is_location_only=(node.category == "N_SPATIAL_REL"),
                    role_overrides=(ov,),
                )

            leaf_has_agentive = bool(sel is not None and sel.has_agentive)
            if (
                head_role == "DOMAIN_MODIFIER"
                and sel is not None
                and not cid
                and any(
                    a.function
                    in {"POSSESSIVE_1SG", "POSSESSIVE_2SG", "POSSESSIVE_1PL", "POSSESSIVE_2PL"}
                    for a in sel.applied_suffixes
                )
            ):
                head_role = "PERSONAL_POSS_MODIFIER"
            is_venue = head_role in {
                "CONCRETE_HEAD",
                "POLYMORPHIC_COMMERCIAL",
                "ADDRESS_HEAD",
            } or (leaf_has_agentive and cid is not None)
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=idx,
                head_lemma=lemma,
                head_behavior=head_role,
                concept_ids=(cid,) if cid is not None else (),
                is_complete_venue=is_venue,
                has_agentive=leaf_has_agentive,
            )

        # --- Recursive evaluation of binary children ---
    def _eval_binary(
        self,
        node: SyntaxTreeNode,
        left: _EvalState,
        right: _EvalState,
        *,
        raw_tokens: Sequence[str],
        norm_tokens: Sequence[str],
        selected_per_token: Sequence[ScoredWordHypothesis | None],
        title_indices: set[int],
        titled_person_indices: set[int],
        toponym_indices: set[int],
    ) -> _EvalState:

        # --- Operator 1: Spatial Adjunct Construction (PP_SPATIAL) ---
        if node.rule in {"SPATIAL_PP", "SPATIAL_REL_MOD"}:
            landmark_cid = left.concept_ids[0] if left.concept_ids else None
            rel_surface = right.raw_text
            rel_lemma = right.head_lemma or normalize_label(rel_surface)
            adj = SpatialAdjunctFrame(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                landmark_text=left.raw_text,
                landmark_concept_id=landmark_cid,
                relation_lemma=rel_lemma,
                relation_surface=rel_surface,
                relator_token_index=right.head_token_index,
            )
            # Mark every token in landmark as SPATIAL_LANDMARK (weight 0.0) and relator as SPATIAL_RELATOR
            overrides: list[TokenRoleOverride] = []
            for k in range(left.start_token, left.end_token):
                overrides.append(
                    TokenRoleOverride(
                        token_index=k,
                        phrase_role="SPATIAL_LANDMARK",
                        role_weight_multiplier=0.0,
                        role_explanation=(
                            f"Konum referansı (WHERE): '{left.raw_text}' "
                            f"('{rel_surface}' eklentisi içinde; ana tür değil)"
                        ),
                    )
                )
            for k in range(right.start_token, right.end_token):
                overrides.append(
                    TokenRoleOverride(
                        token_index=k,
                        phrase_role="SPATIAL_RELATOR",
                        role_weight_multiplier=0.0,
                        role_explanation=f"Konum ilişkisi başı '{raw_tokens[k]}' (referans eklentisi)",
                    )
                )
            trace_step = (
                f"SPATIAL_PP: [{left.raw_text}] + '{rel_surface}' → Konum Referansı "
                f"(ana mekân türünden ayrıldı)"
            )
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=right.head_token_index,
                head_lemma=rel_lemma,
                head_behavior="SPATIAL_REL",
                concept_ids=(),
                is_location_only=True,
                spatial_adjuncts=(adj,),
                operator="LOCATION_ONLY_REF",
                role_overrides=tuple(overrides),
                trace=(*left.trace, trace_step),
                semantic_bonus=0.25,
            )

        if node.rule == "SPATIAL_PP_STACK":
            overrides_s: list[TokenRoleOverride] = list(left.role_overrides) + list(right.role_overrides)
            if not left.spatial_adjuncts:
                for k in range(left.start_token, left.end_token):
                    overrides_s.append(
                        TokenRoleOverride(
                            token_index=k,
                            phrase_role="SPATIAL_LANDMARK",
                            role_weight_multiplier=0.0,
                            role_explanation=f"Zincirleme konum referansı '{left.raw_text}'",
                        )
                    )
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=right.head_token_index,
                head_lemma=right.head_lemma,
                head_behavior="SPATIAL_REL",
                concept_ids=(),
                is_location_only=True,
                spatial_adjuncts=(*left.spatial_adjuncts, *right.spatial_adjuncts),
                operator="LOCATION_ONLY_REF",
                role_overrides=tuple(overrides_s),
                trace=(*left.trace, *right.trace),
                semantic_bonus=0.20,
            )

        # --- Operator 1B: ATTACH_SPATIAL (PP_SPATIAL + SubjectNP or SubjectNP + PP_SPATIAL) ---
        if node.rule in {"POI_SPATIAL_LEFT", "POI_SPATIAL_RIGHT", "POI_SPATIAL_WRAP"}:
            if node.rule in {"POI_SPATIAL_LEFT", "POI_SPATIAL_WRAP"}:
                adj_side, subj_side = left, right
                adj_node = node.left
            else:
                subj_side, adj_side = left, right
                adj_node = node.right

            is_explicit_spatial = (
                bool(adj_side.spatial_adjuncts)
                or (adj_node is not None and adj_node.category == "ADJP_REL")
                or (adj_side.end_token - adj_side.start_token >= 2)
                or any(
                    k in toponym_indices
                    for k in range(adj_side.start_token, adj_side.end_token)
                )
            )
            spatial_attach_bonus = 0.35 if is_explicit_spatial else 0.0

            adj_frames = adj_side.spatial_adjuncts
            adj_overrides = list(adj_side.role_overrides)
            if not adj_frames:
                # Bare ADJP_REL / NP_LOC adjunct (e.g. "Caddedeki diş kliniği")
                adj_frames = (
                    SpatialAdjunctFrame(
                        start_token=adj_side.start_token,
                        end_token=adj_side.end_token,
                        raw_text=adj_side.raw_text,
                        landmark_text=adj_side.raw_text,
                        landmark_concept_id=adj_side.concept_ids[0] if adj_side.concept_ids else None,
                        relation_lemma=adj_side.head_lemma or "loc",
                        relation_surface=adj_side.raw_text,
                        relator_token_index=adj_side.head_token_index,
                    ),
                )
                for k in range(adj_side.start_token, adj_side.end_token):
                    adj_overrides.append(
                        TokenRoleOverride(
                            token_index=k,
                            phrase_role="SPATIAL_LANDMARK",
                            role_weight_multiplier=0.0,
                            role_explanation=f"Konum eklentisi '{adj_side.raw_text}' (ana tür değil)",
                        )
                    )

            # Build explicit SubjectEntityFrame for subj_side if not already split into multi-entities
            subj_entities = subj_side.subject_entities or (
                SubjectEntityFrame(
                    start_token=subj_side.start_token,
                    end_token=subj_side.end_token,
                    raw_text=subj_side.raw_text,
                    head_token_index=subj_side.head_token_index,
                    head_lemma=subj_side.head_lemma,
                    head_behavior=subj_side.head_behavior,
                    composed_concept_ids=subj_side.concept_ids,
                    suppressed_default_concept_id=subj_side.suppressed_default_cid,
                    specializing_modifier_index=subj_side.specializing_mod_idx,
                    specializing_modifier_lemma=subj_side.specializing_mod_lemma,
                    coordinated_modifier_indices=subj_side.coord_mod_indices,
                    composition_operator=subj_side.operator,
                    explanation=subj_side.trace[-1] if subj_side.trace else "",
                ),
            )
            trace_step = (
                f"ATTACH_SPATIAL: Konum eklentisi [{adj_side.raw_text}] ayrıştırıldı → "
                f"Asıl mekân öbeği: [{subj_side.raw_text}]"
            )
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=subj_side.head_token_index,
                head_lemma=subj_side.head_lemma,
                head_behavior=subj_side.head_behavior,
                concept_ids=subj_side.concept_ids,
                suppressed_default_cid=subj_side.suppressed_default_cid,
                specializing_mod_idx=subj_side.specializing_mod_idx,
                specializing_mod_lemma=subj_side.specializing_mod_lemma,
                is_location_only=False,
                is_complete_venue=subj_side.is_complete_venue,
                spatial_adjuncts=(*adj_frames, *subj_side.spatial_adjuncts),
                instrumental_adjuncts=subj_side.instrumental_adjuncts,
                subject_entities=subj_entities,
                coordinated_pairs=subj_side.coordinated_pairs,
                coord_mod_indices=subj_side.coord_mod_indices,
                operator="ATTACH_SPATIAL",
                role_overrides=(*adj_overrides, *subj_side.role_overrides),
                trace=(*adj_side.trace, *subj_side.trace, trace_step),
                semantic_bonus=round(
                    adj_side.semantic_bonus + subj_side.semantic_bonus + spatial_attach_bonus, 4
                ),
            )

        # --- Operator 2: Instrumental / Comitative Adjuncts (ile, -(y)lA) ---
        if node.rule == "INST_PP":
            inst = InstrumentalAdjunctFrame(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                instrument_text=left.raw_text,
            )
            overrides_i = [
                TokenRoleOverride(
                    token_index=k,
                    phrase_role="INSTRUMENTAL_ADJUNCT",
                    role_weight_multiplier=0.20,
                    role_explanation=f"Araç/yöntem eklentisi ('{node.raw_text}')",
                )
                for k in range(node.start_token, node.end_token)
            ]
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=left.head_token_index,
                head_lemma=left.head_lemma,
                head_behavior="INSTRUMENTAL",
                concept_ids=(),
                instrumental_adjuncts=(inst,),
                operator="ATTACH_INSTRUMENTAL",
                role_overrides=tuple(overrides_i),
                trace=(f"INST_PP: [{left.raw_text}] + '{right.raw_text}' → Araç/birliktelik öbeği",),
                semantic_bonus=0.10,
            )

        if node.rule == "INST_ADJUNCT_LEFT":
            inst_frames = left.instrumental_adjuncts or (
                InstrumentalAdjunctFrame(
                    start_token=left.start_token,
                    end_token=left.end_token,
                    raw_text=left.raw_text,
                    instrument_text=left.raw_text,
                ),
            )
            # Prefer instrumental reading when right is ALREADY a self-sufficient multi-word venue
            # (e.g. "Lazer ile [Epilasyon Merkezi]", "Odun ateşiyle [Pide Salonu]")
            bonus = 0.28 if (right.end_token - right.start_token >= 2 and right.concept_ids) else 0.05
            trace_step = (
                f"ATTACH_INSTRUMENTAL: [{left.raw_text}] araç/yöntem eklentisi → "
                f"Asıl mekân: [{right.raw_text}]"
            )
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=right.head_token_index,
                head_lemma=right.head_lemma,
                head_behavior=right.head_behavior,
                concept_ids=right.concept_ids,
                suppressed_default_cid=right.suppressed_default_cid,
                specializing_mod_idx=right.specializing_mod_idx,
                specializing_mod_lemma=right.specializing_mod_lemma,
                is_complete_venue=right.is_complete_venue,
                spatial_adjuncts=right.spatial_adjuncts,
                instrumental_adjuncts=(*inst_frames, *right.instrumental_adjuncts),
                subject_entities=right.subject_entities,
                coordinated_pairs=right.coordinated_pairs,
                operator="ATTACH_INSTRUMENTAL",
                role_overrides=(*left.role_overrides, *right.role_overrides),
                trace=(*left.trace, *right.trace, trace_step),
                semantic_bonus=round(left.semantic_bonus + right.semantic_bonus + bonus, 4),
            )

        # --- Operator 3: Coordination Tail & Coordination Composition (ve / veya / ile) ---
        if node.rule in {"COORD_RHS_BARE", "COORD_RHS_POSS"}:
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=right.head_token_index,
                head_lemma=right.head_lemma,
                head_behavior=right.head_behavior,
                concept_ids=right.concept_ids,
                suppressed_default_cid=right.suppressed_default_cid,
                specializing_mod_idx=right.specializing_mod_idx,
                specializing_mod_lemma=right.specializing_mod_lemma,
                is_complete_venue=right.is_complete_venue,
                subject_entities=right.subject_entities,
                coordinated_pairs=right.coordinated_pairs,
                coord_mod_indices=right.coord_mod_indices
                or ((right.head_token_index,) if right.head_token_index is not None else ()),
                connector_surface=left.connector_surface or left.raw_text,
                role_overrides=(*left.role_overrides, *right.role_overrides),
                trace=right.trace,
                semantic_bonus=right.semantic_bonus,
            )

        if node.rule == "COORD_SHARED_MOD":
            # [A] + [ve/ile B] -> coordinated modifier pair waiting for a shared right head
            l_idx = left.head_token_index
            r_idx = right.head_token_index
            mod_indices = tuple(
                dict.fromkeys(
                    (
                        *(left.coord_mod_indices or ((l_idx,) if l_idx is not None else ())),
                        *(right.coord_mod_indices or ((r_idx,) if r_idx is not None else ())),
                    )
                )
            )
            merged_cids = tuple(dict.fromkeys((*left.concept_ids, *right.concept_ids)))
            # Semantic preference: shared-modifier coordination is strongest when neither side
            # is already a complete independent building head (e.g. "Döner ve İskender", "Kültür ile Sanat")
            both_modifiers = (
                left.head_behavior not in {"CONCRETE_HEAD", "ADDRESS_HEAD"}
                and right.head_behavior not in {"CONCRETE_HEAD", "ADDRESS_HEAD"}
            )
            bonus = 0.24 if both_modifiers else -0.05
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=r_idx,
                head_lemma=right.head_lemma,
                head_behavior="DOMAIN_MODIFIER",
                concept_ids=merged_cids,
                coord_mod_indices=mod_indices,
                connector_surface=right.connector_surface,
                operator="SHARED_HEAD_COORDINATION",
                role_overrides=(*left.role_overrides, *right.role_overrides),
                trace=(
                    *left.trace,
                    *right.trace,
                    f"COORD_SHARED_MOD: [{left.raw_text}] {right.connector_surface} [{right.raw_text}] "
                    "(ortak baş bekleyen eşgüdümlü tamlayan)",
                ),
                semantic_bonus=round(left.semantic_bonus + right.semantic_bonus + bonus, 4),
            )

        if node.rule in {"SHARED_HEAD_INDEFINITE", "SHARED_HEAD_COMPOUND", "SHARED_HEAD_BARE"}:
            # [[A ve/ile B]] + Head -> distribute Head over both A and B!
            head_idx = right.head_token_index
            head_lem = right.head_lemma or normalize_label(right.raw_text)
            pairs: list[CoordinatedModifierPair] = list(left.coordinated_pairs) + list(right.coordinated_pairs)
            if head_idx is not None and len(left.coord_mod_indices) >= 2:
                m_idxs = left.coord_mod_indices
                for p_i in range(len(m_idxs) - 1):
                    li, ri = m_idxs[p_i], m_idxs[p_i + 1]
                    l_sel = selected_per_token[li] if li < len(selected_per_token) else None
                    r_sel = selected_per_token[ri] if ri < len(selected_per_token) else None
                    l_lem = l_sel.root_entry.lemma if l_sel is not None else norm_tokens[li]
                    r_lem = r_sel.root_entry.lemma if r_sel is not None else norm_tokens[ri]
                    pairs.append(
                        CoordinatedModifierPair(
                            left_token_index=li,
                            right_token_index=ri,
                            left_lemma=l_lem,
                            right_lemma=r_lem,
                            head_token_index=head_idx,
                            head_lemma=head_lem,
                            connector_surface=left.connector_surface or "ve",
                        )
                    )

            # Compose concepts: transparent container or polymorphic head inherits coordinated modifier domains
            if right.head_behavior == "CONTAINER_HEAD":
                composed_cids = left.concept_ids or right.concept_ids
                suppressed_def = None
            elif right.head_behavior == "POLYMORPHIC_COMMERCIAL" and left.concept_ids:
                composed_cids = left.concept_ids
                suppressed_def = right.concept_ids[0] if right.concept_ids else None
            else:
                composed_cids = right.concept_ids or left.concept_ids
                suppressed_def = None

            overrides_sh = list(left.role_overrides) + list(right.role_overrides)
            if right.head_behavior in {"CONTAINER_HEAD", "POLYMORPHIC_COMMERCIAL"}:
                for m_i in left.coord_mod_indices:
                    overrides_sh.append(
                        TokenRoleOverride(
                            token_index=m_i,
                            phrase_role="GOVERNING_DOMAIN_MODIFIER",
                            role_weight_multiplier=1.05,
                            role_explanation=(
                                f"Ortak baş '{right.raw_text}' önündeki eşgüdümlü alan tamlayanı"
                            ),
                        )
                    )
            sh_bonus = 0.30
            if left.is_complete_venue or right.head_behavior == "DOMAIN_MODIFIER":
                sh_bonus = -0.10 if any("COMPOUND_TEMPLATE:" in t for t in left.trace) else 0.05
            trace_step = (
                f"SHARED_HEAD_COORDINATION: [{left.raw_text}] + '{right.raw_text}' → "
                f"baş her iki eşgüdümlü tamlayana dağıtıldı"
            )
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=head_idx,
                head_lemma=head_lem,
                head_behavior=right.head_behavior,
                concept_ids=composed_cids,
                suppressed_default_cid=suppressed_def,
                is_complete_venue=True,
                coordinated_pairs=tuple(pairs),
                coord_mod_indices=left.coord_mod_indices,
                operator="SHARED_HEAD_COORDINATION",
                role_overrides=tuple(overrides_sh),
                trace=(*left.trace, *right.trace, trace_step),
                semantic_bonus=round(left.semantic_bonus + right.semantic_bonus + sh_bonus, 4),
            )

        if node.rule == "MULTI_VENUE_COORD":
            # [Venue 1] + [ve Venue 2] -> two independent SubjectEntityFrames!
            l_ents = left.subject_entities or (
                SubjectEntityFrame(
                    start_token=left.start_token,
                    end_token=left.end_token,
                    raw_text=left.raw_text,
                    head_token_index=left.head_token_index,
                    head_lemma=left.head_lemma,
                    head_behavior=left.head_behavior,
                    composed_concept_ids=left.concept_ids,
                    suppressed_default_concept_id=left.suppressed_default_cid,
                    specializing_modifier_index=left.specializing_mod_idx,
                    specializing_modifier_lemma=left.specializing_mod_lemma,
                    composition_operator=left.operator,
                    explanation=left.trace[-1] if left.trace else "",
                ),
            )
            # Exclude connector token from right entity span
            r_start = right.start_token + 1 if right.end_token - right.start_token > 1 else right.start_token
            r_ents = right.subject_entities or (
                SubjectEntityFrame(
                    start_token=r_start,
                    end_token=right.end_token,
                    raw_text=" ".join(raw_tokens[r_start : right.end_token]),
                    head_token_index=right.head_token_index,
                    head_lemma=right.head_lemma,
                    head_behavior=right.head_behavior,
                    composed_concept_ids=right.concept_ids,
                    suppressed_default_concept_id=right.suppressed_default_cid,
                    specializing_modifier_index=right.specializing_mod_idx,
                    specializing_modifier_lemma=right.specializing_mod_lemma,
                    composition_operator=right.operator,
                    explanation=right.trace[-1] if right.trace else "",
                ),
            )
            all_ents = (*l_ents, *r_ents)
            merged_cids = tuple(dict.fromkeys((*left.concept_ids, *right.concept_ids)))
            # Multi-venue reading wins decisively when BOTH sides are complete independent venues
            # (e.g. "Kafe ve Oyun Salonu", "Kuaför ve Güzellik Salonu", "Oto Yıkama ve Yağ Değişimi")!
            right_is_venue_or_service = right.is_complete_venue or (
                node.right is not None
                and node.right.category == "COORD_TAIL_POSS"
                and (right.end_token - right.start_token) >= 3
            )
            both_venues = left.is_complete_venue and right.is_complete_venue
            if both_venues:
                bonus = 0.40
            elif left.is_complete_venue and right_is_venue_or_service:
                bonus = 0.35
            elif not left.is_complete_venue:
                bonus = -0.15
            else:
                bonus = 0.15
            trace_step = (
                f"MULTI_VENUE_COORD: [{left.raw_text}] + [{right.raw_text}] → "
                f"{len(all_ents)} bağımsız mekân yönü (çok-etiketli)"
            )
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=right.head_token_index,
                head_lemma=right.head_lemma,
                head_behavior="MULTI_VENUE",
                concept_ids=merged_cids,
                is_complete_venue=True,
                subject_entities=all_ents,
                coordinated_pairs=(*left.coordinated_pairs, *right.coordinated_pairs),
                operator="MULTI_VENUE_COORDINATION",
                role_overrides=(*left.role_overrides, *right.role_overrides),
                trace=(*left.trace, *right.trace, trace_step),
                semantic_bonus=round(left.semantic_bonus + right.semantic_bonus + bonus, 4),
            )

        # Preserve MULTI_VENUE when pre-modified on the left (e.g. "1. Sınıf [Oto Yıkama ve Yağ Değişimi]",
        # "24 Saat Açık [Çilingir ve Anahtarcı]", "Evden Eve [Nakliyat ve Depolama]")
        if right.head_behavior == "MULTI_VENUE" and right.subject_entities:
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=right.head_token_index,
                head_lemma=right.head_lemma,
                head_behavior="MULTI_VENUE",
                concept_ids=right.concept_ids,
                is_complete_venue=True,
                subject_entities=right.subject_entities,
                coordinated_pairs=(*left.coordinated_pairs, *right.coordinated_pairs),
                coord_mod_indices=right.coord_mod_indices,
                connector_surface=right.connector_surface,
                operator="MULTI_VENUE_COORDINATION",
                role_overrides=(*left.role_overrides, *right.role_overrides),
                trace=(*left.trace, *right.trace),
                semantic_bonus=round(left.semantic_bonus + right.semantic_bonus + 0.08, 4),
            )

        # --- Operator 4 & 5: Head-Driven Nominal Composition (Address / Polymorphic / Container / Concrete) ---
        head_idx = right.head_token_index
        head_lem = right.head_lemma or normalize_label(right.raw_text)
        head_beh = right.head_behavior

        # 4A. Address Head Guard ("Hisar Caddesi", "Niyazi Yapıcı Apt")
        if head_beh == "ADDRESS_HEAD":
            overrides_a = [
                TokenRoleOverride(
                    token_index=k,
                    phrase_role="SUPPRESSED_POSSESSOR_MODIFIER",
                    role_weight_multiplier=0.0,
                    role_explanation=f"Adres başı '{right.raw_text}' solundaki niteleyici bastırıldı",
                )
                for k in range(left.start_token, left.end_token)
            ]
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=head_idx,
                head_lemma=head_lem,
                head_behavior="ADDRESS_HEAD",
                concept_ids=right.concept_ids,
                is_complete_venue=True,
                operator="ADDRESS_PROTECT",
                role_overrides=(*overrides_a, *right.role_overrides),
                trace=(*right.trace, f"ADDRESS_PROTECT: [{left.raw_text}] + '{right.raw_text}' → Adres başı"),
                semantic_bonus=0.20,
            )

        # 4B. Registered 2-word Compound Template ("Halı Saha", "Çay Bahçesi", "Oto Yıkama", "Yapı Market")
        # Strict Constituent Opacity: only match when BOTH left and right are 1-token leaves!
        # Never reach inside a multi-token bracketed left constituent like "[[Kemal Spor] Tesisleri]".
        if (
            left.head_lemma
            and head_lem
            and (left.end_token - left.start_token == 1)
            and (right.end_token - right.start_token == 1)
        ):
            comp_sense = self.lexicon.get_compound_sense(left.head_lemma, head_lem)
            if comp_sense is not None and comp_sense.concept_id is not None:
                return _EvalState(
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    head_token_index=head_idx,
                    head_lemma=head_lem,
                    head_behavior="CONCRETE_HEAD",
                    concept_ids=(comp_sense.concept_id,),
                    suppressed_default_cid=(
                        right.concept_ids[0]
                        if (right.concept_ids and right.concept_ids[0] != comp_sense.concept_id)
                        else None
                    ),
                    is_complete_venue=True,
                    coordinated_pairs=(*left.coordinated_pairs, *right.coordinated_pairs),
                    operator="COMPOUND_TEMPLATE",
                    role_overrides=(*left.role_overrides, *right.role_overrides),
                    trace=(
                        *left.trace,
                        *right.trace,
                        f"COMPOUND_TEMPLATE: '{left.head_lemma} + {head_lem}' → {comp_sense.label}",
                    ),
                    semantic_bonus=round(left.semantic_bonus + right.semantic_bonus + 0.30, 4),
                )

        # 4C. SPECIALIZE_POLYMORPHIC ("Medikal Market", "Teknoloji Market", "Balık Market", "Oto Galeri")
        if head_beh == "POLYMORPHIC_COMMERCIAL":
            # Check if the immediate modifier on the left is a true domain/product modifier
            mod_idx = left.head_token_index
            mod_lem = left.head_lemma or ""
            mod_cid = left.concept_ids[0] if left.concept_ids else None
            head_default_cid = right.concept_ids[0] if right.concept_ids else None
            mod_is_generic = normalize_label(mod_lem) in _NON_SPECIALIZING_GENERIC_MODIFIERS
            mod_is_proper = (
                mod_idx is None
                or mod_idx in title_indices
                or mod_idx in titled_person_indices
                or mod_idx in toponym_indices
                or left.head_behavior == "PROPER_OR_AMBIGUOUS"
            )
            if (
                not mod_is_generic
                and not mod_is_proper
                and mod_cid is not None
                and mod_lem != head_lem
                and (right.end_token - right.start_token == 1)
                and (right.specializing_mod_idx is None)
            ):
                spec_cid, spec_reason = self._specialize_polymorphic_target(
                    mod_lemma=mod_lem,
                    mod_cid=mod_cid,
                    head_lemma=head_lem,
                    head_default_cid=head_default_cid,
                    allow_word_template=(left.end_token - left.start_token == 1),
                )
                if spec_cid is not None and spec_cid != head_default_cid:
                    overrides_p = list(left.role_overrides) + list(right.role_overrides)
                    overrides_p.append(
                        TokenRoleOverride(
                            token_index=mod_idx,
                            phrase_role="GOVERNING_DOMAIN_MODIFIER",
                            role_weight_multiplier=1.08,
                            role_explanation=(
                                f"Çok-biçimli ticari baş '{right.raw_text}' önündeki özelleştirici alan tamlayanı"
                            ),
                        )
                    )
                    if head_idx is not None:
                        overrides_p.append(
                            TokenRoleOverride(
                                token_index=head_idx,
                                phrase_role="POLYMORPHIC_COMMERCIAL_HEAD",
                                role_weight_multiplier=0.35,
                                role_explanation=(
                                    f"Çok-biçimli ticari baş '{raw_tokens[head_idx]}'; '{raw_tokens[mod_idx]}' "
                                    "alan tamlayanı tarafından özelleştirildi (varsayılan anlam bastırıldı)"
                                ),
                            )
                        )
                    return _EvalState(
                        start_token=node.start_token,
                        end_token=node.end_token,
                        raw_text=node.raw_text,
                        head_token_index=head_idx,
                        head_lemma=head_lem,
                        head_behavior="POLYMORPHIC_COMMERCIAL",
                        concept_ids=(spec_cid,),
                        suppressed_default_cid=head_default_cid,
                        specializing_mod_idx=mod_idx,
                        specializing_mod_lemma=mod_lem,
                        is_complete_venue=True,
                        coordinated_pairs=(*left.coordinated_pairs, *right.coordinated_pairs),
                        coord_mod_indices=right.coord_mod_indices,
                        operator="SPECIALIZE_POLYMORPHIC",
                        role_overrides=tuple(overrides_p),
                        trace=(*left.trace, *right.trace, f"SPECIALIZE_POLYMORPHIC: {spec_reason}"),
                        semantic_bonus=round(left.semantic_bonus + right.semantic_bonus + 0.35, 4),
                    )

            # Otherwise keep right's existing composed/default sense (e.g. "Yıldız Market" -> Süpermarketler,
            # or "Yatağan [Medikal Market]" preserving inner specialization of "Medikal Market"!)
            # Do not grant a stacking bonus per proper/sponsor attachment (prevents right-branching spine bias).
            poly_fallback_bonus = 0.08 if (right.end_token - right.start_token == 1) else 0.0
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=head_idx,
                head_lemma=head_lem,
                head_behavior="POLYMORPHIC_COMMERCIAL",
                concept_ids=right.concept_ids,
                suppressed_default_cid=right.suppressed_default_cid,
                specializing_mod_idx=right.specializing_mod_idx,
                specializing_mod_lemma=right.specializing_mod_lemma,
                is_complete_venue=True,
                coordinated_pairs=(*left.coordinated_pairs, *right.coordinated_pairs),
                coord_mod_indices=right.coord_mod_indices,
                operator=right.operator if right.specializing_mod_idx is not None else "ATOMIC_HEAD",
                role_overrides=(*left.role_overrides, *right.role_overrides),
                trace=(*left.trace, *right.trace),
                semantic_bonus=round(
                    left.semantic_bonus + right.semantic_bonus + poly_fallback_bonus, 4
                ),
            )

        # 4D. GOVERN_CONTAINER (strictly scoped to local subject subtree!)
        if head_beh == "CONTAINER_HEAD":
            if right.concept_ids:
                # Inner subject already specialized (e.g. "Özel [Eğitim Merkezi]" -> keep inner concept)
                return _EvalState(
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    head_token_index=head_idx,
                    head_lemma=head_lem,
                    head_behavior="CONTAINER_HEAD",
                    concept_ids=right.concept_ids,
                    is_complete_venue=True,
                    coordinated_pairs=(*left.coordinated_pairs, *right.coordinated_pairs),
                    operator="GOVERN_CONTAINER",
                    role_overrides=(*left.role_overrides, *right.role_overrides),
                    trace=(*left.trace, *right.trace),
                    semantic_bonus=round(left.semantic_bonus + right.semantic_bonus + 0.10, 4),
                )
            if left.concept_ids and (
                (left.end_token - left.start_token == 1)
                or left.operator
                in {
                    "SHARED_HEAD_COORDINATION",
                    "MULTI_VENUE_COORDINATION",
                    "COMPOUND_TEMPLATE",
                }
            ):
                trace_step = (
                    f"GOVERN_CONTAINER: yerel tamlayan [{left.raw_text}] saydam baş '{right.raw_text}' "
                    f"üzerinde tür yetkisini devraldı"
                )
                return _EvalState(
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    head_token_index=head_idx,
                    head_lemma=head_lem,
                    head_behavior="CONTAINER_HEAD",
                    concept_ids=left.concept_ids,
                    is_complete_venue=True,
                    has_agentive=left.has_agentive,
                    coordinated_pairs=(*left.coordinated_pairs, *right.coordinated_pairs),
                    operator="GOVERN_CONTAINER",
                    role_overrides=(*left.role_overrides, *right.role_overrides),
                    trace=(*left.trace, *right.trace, trace_step),
                    semantic_bonus=round(left.semantic_bonus + right.semantic_bonus + 0.25, 4),
                )
            if left.has_agentive:
                left_tok_exact_lex = (
                    left.head_token_index is not None
                    and 0 <= left.head_token_index < len(norm_tokens)
                    and bool(self.lexicon.get_entries(norm_tokens[left.head_token_index]))
                )
                left_credible_ag = (
                    bool(left.concept_ids)
                    or len(left.head_lemma) >= 3
                    or not left_tok_exact_lex
                )
                if left_credible_ag:
                    trace_step = (
                        f"GOVERN_CONTAINER: ontoloji-dışı uzmanlık öbeği [{left.raw_text}] (-CI), "
                        f"saydam baş '{right.raw_text}' üzerinde yönetici rolünü üstlendi"
                    )
                    return _EvalState(
                        start_token=node.start_token,
                        end_token=node.end_token,
                        raw_text=node.raw_text,
                        head_token_index=head_idx,
                        head_lemma=head_lem,
                        head_behavior="CONTAINER_HEAD",
                        concept_ids=(),
                        specializing_mod_idx=left.head_token_index,
                        specializing_mod_lemma=left.head_lemma,
                        is_complete_venue=True,
                        has_agentive=True,
                        coordinated_pairs=(*left.coordinated_pairs, *right.coordinated_pairs),
                        operator="GOVERN_CONTAINER",
                        role_overrides=(*left.role_overrides, *right.role_overrides),
                        trace=(*left.trace, *right.trace, trace_step),
                        semantic_bonus=round(left.semantic_bonus + right.semantic_bonus + 0.14, 4),
                    )

        # 4E. SUBTYPE_OR_SPONSOR for Opaque Concrete Heads ("Devlet Hastanesi", "İş Bankası Müzesi")
        if head_beh == "CONCRETE_HEAD":
            head_cid = right.concept_ids[0] if right.concept_ids else None
            left_cid = left.concept_ids[0] if left.concept_ids else None
            if left_cid and head_cid and self._is_same_branch(left_cid, head_cid):
                # Prefer deeper same-branch subtype
                l_depth = left_cid.count(".")
                h_depth = head_cid.count(".")
                chosen = left_cid if l_depth > h_depth else head_cid
                return _EvalState(
                    start_token=node.start_token,
                    end_token=node.end_token,
                    raw_text=node.raw_text,
                    head_token_index=head_idx,
                    head_lemma=head_lem,
                    head_behavior="CONCRETE_HEAD",
                    concept_ids=(chosen,),
                    is_complete_venue=True,
                    has_agentive=right.has_agentive,
                    coordinated_pairs=(*left.coordinated_pairs, *right.coordinated_pairs),
                    operator="SUBTYPE_OR_SPONSOR",
                    role_overrides=(*left.role_overrides, *right.role_overrides),
                    trace=(*left.trace, *right.trace),
                    semantic_bonus=round(left.semantic_bonus + right.semantic_bonus + 0.20, 4),
                )
            # Grant local subtype bonus ONLY when directly combining a single-token (non-proper)
            # domain modifier with a bare concrete head (e.g. "Çocuk + Hastanesi"); attaching a
            # multi-token person/sponsor phrase (like "Dr Behçet Uz Çocuk + Hastanesi") or outer
            # sponsor tokens onto an already-composed head stays 0.0 so right-branching spines
            # and absorbed-subtype person spans cannot collect the direct-subtype bonus!
            is_direct_domain_subtype = (
                right.end_token - right.start_token == 1
                and left.head_behavior == "DOMAIN_MODIFIER"
                and (
                    (left.end_token - left.start_token == 1)
                    or (
                        left.end_token - left.start_token == 2
                        and node.left is not None
                        and node.left.rule == "INDEFINITE_COMPOUND"
                    )
                )
            )
            sponsor_bonus = 0.16 if is_direct_domain_subtype else 0.0
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=head_idx,
                head_lemma=head_lem,
                head_behavior="CONCRETE_HEAD",
                concept_ids=right.concept_ids,
                is_complete_venue=True,
                has_agentive=right.has_agentive,
                coordinated_pairs=(*left.coordinated_pairs, *right.coordinated_pairs),
                operator="SUBTYPE_OR_SPONSOR",
                role_overrides=(*left.role_overrides, *right.role_overrides),
                trace=(*left.trace, *right.trace),
                semantic_bonus=round(
                    left.semantic_bonus + right.semantic_bonus + sponsor_bonus, 4
                ),
            )

        # 4F. APPOSITIVE_PROFESSION_NAME (Left-headed Turkish occupation/agentive + proper person name:
        #     "Hamsici Osman", "Lastikçi Fatih", "[Hurdacı Hüseyin'in] Mekanı", "Kebapçı Mehmet")
        right_sel = (
            selected_per_token[right.head_token_index]
            if (
                right.head_token_index is not None
                and 0 <= right.head_token_index < len(selected_per_token)
            )
            else None
        )
        # Strict morph-semantic self-consistency: an appositive "Profession(-CI) + PersonName"
        # ("Haşlamacı Hasan", "Kebapçı Turan") requires an unpossessed proper/bare name on the
        # right — NEVER a 1st/2nd/3rd-person possessive common noun (e.g. "hasa + -n[2SG]") or
        # oblique-cased nominal (e.g. "emir + -e[DATIVE]")!
        right_has_any_possessive = bool(
            right_sel is not None
            and any(
                a.function
                in {
                    "POSSESSIVE_1SG",
                    "POSSESSIVE_2SG",
                    "POSSESSIVE_3SG",
                    "POSSESSIVE_1PL",
                    "POSSESSIVE_2PL",
                }
                for a in right_sel.applied_suffixes
            )
        )
        right_has_oblique_case = bool(
            right_sel is not None
            and any(
                a.function in {"ACCUSATIVE", "DATIVE", "LOCATIVE", "ABLATIVE", "INSTRUMENTAL"}
                for a in right_sel.applied_suffixes
            )
        )
        left_exact_lex = (
            left.head_token_index is not None
            and 0 <= left.head_token_index < len(norm_tokens)
            and bool(self.lexicon.get_entries(norm_tokens[left.head_token_index]))
        )
        left_is_credible_agentive = left.has_agentive and (
            bool(left.concept_ids)
            or len(left.head_lemma) >= 3
            or not left_exact_lex
        )
        right_is_bare_post_title = bool(
            (right.end_token - right.start_token) == 1
            and right.start_token in title_indices
            and right.start_token not in titled_person_indices
            and right.start_token > 0
            and (right.start_token - 1) in titled_person_indices
        )
        if (
            left_is_credible_agentive
            and left.operator != "APPOSITIVE_PROFESSION_NAME"
            and not any("APPOSITIVE_PROFESSION_NAME:" in t for t in left.trace)
            and not right_is_bare_post_title
            and head_beh
            not in {
                "CONCRETE_HEAD",
                "POLYMORPHIC_COMMERCIAL",
                "CONTAINER_HEAD",
                "ADDRESS_HEAD",
                "SPATIAL_REL",
                "INSTRUMENTAL",
                "CONJ",
                "POSTP_INST",
                "MULTI_VENUE",
            }
            and not right.concept_ids
            and not right_has_any_possessive
            and not right_has_oblique_case
        ):
            app_overrides: list[TokenRoleOverride] = [
                *left.role_overrides,
                *right.role_overrides,
            ]
            for k in range(left.start_token, left.end_token):
                if left.head_token_index is not None and k != left.head_token_index:
                    continue
                app_overrides.append(
                    TokenRoleOverride(
                        token_index=k,
                        phrase_role="PRIMARY_HEAD",
                        role_weight_multiplier=1.10,
                        role_explanation=(
                            f"Sol-başlı meslek/uzmanlık eki (-CI) başı '{left.raw_text}'"
                        ),
                    )
                )
            for k in range(right.start_token, right.end_token):
                app_overrides.append(
                    TokenRoleOverride(
                        token_index=k,
                        phrase_role="PROPER_BRAND_OR_NAME",
                        role_weight_multiplier=0.25,
                        role_explanation=(
                            f"Uzmanlık başı '{left.raw_text}' yanındaki özel kişi/işletme adı '{right.raw_text}'"
                        ),
                    )
                )
            trace_step = (
                f"APPOSITIVE_PROFESSION_NAME: Meslek/uzmanlık başı '{left.raw_text}' (-CI) + "
                f"özel ad '{right.raw_text}' → sol-başlı uzmanlık işletmesi (+0.20)"
            )
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=left.head_token_index,
                head_lemma=left.head_lemma,
                head_behavior="CONCRETE_HEAD",
                concept_ids=left.concept_ids,
                is_complete_venue=True,
                has_agentive=True,
                coordinated_pairs=(*left.coordinated_pairs, *right.coordinated_pairs),
                operator="APPOSITIVE_PROFESSION_NAME",
                role_overrides=tuple(app_overrides),
                trace=(*left.trace, *right.trace, trace_step),
                semantic_bonus=round(left.semantic_bonus + right.semantic_bonus + 0.20, 4),
            )

        # 4G. Post-Nominal Turkish Person Title Cohesion ("[Ömer] + [Usta]", "[Kemal] + [Bey]",
        #     "[Ayşe] + [Hanım]") — binds a person name and trailing honorific into ONE person span
        #     so "[Çiğköfteci [Ömer Usta]]" beats "[[Çiğköfteci Ömer] Usta]"!
        _POST_NOMINAL_PERSON_TITLES = {
            "usta",
            "bey",
            "hanım",
            "hanim",
            "efendi",
            "ağa",
            "aga",
            "paşa",
            "pasa",
            "baba",
            "dede",
            "hoca",
            "abi",
            "abla",
            "amca",
            "teyze",
        }
        if (
            (right.end_token - right.start_token) == 1
            and normalize_label(right.raw_text) in _POST_NOMINAL_PERSON_TITLES
            and not right.concept_ids
            and not right_has_any_possessive
            and not right_has_oblique_case
            and not left.is_complete_venue
            and not left.has_agentive
            and left.head_behavior not in {"CONCRETE_HEAD", "POLYMORPHIC_COMMERCIAL", "CONTAINER_HEAD", "ADDRESS_HEAD"}
        ):
            return _EvalState(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                head_token_index=left.head_token_index,
                head_lemma=left.head_lemma,
                head_behavior="PROPER_OR_AMBIGUOUS",
                concept_ids=(),
                is_complete_venue=False,
                coordinated_pairs=(*left.coordinated_pairs, *right.coordinated_pairs),
                operator="PROPER_OR_UNRESOLVED",
                role_overrides=(*left.role_overrides, *right.role_overrides),
                trace=(
                    *left.trace,
                    *right.trace,
                    f"POST_NOMINAL_TITLE: '{left.raw_text}' + '{right.raw_text}' → kişi adı + son ünvan (+0.12)",
                ),
                semantic_bonus=round(left.semantic_bonus + right.semantic_bonus + 0.12, 4),
            )

        # Default fallback propagation
        return _EvalState(
            start_token=node.start_token,
            end_token=node.end_token,
            raw_text=node.raw_text,
            head_token_index=head_idx,
            head_lemma=head_lem,
            head_behavior=head_beh,
            concept_ids=(
                right.concept_ids
                if node.rule == "BARE_MODIFICATION"
                else (right.concept_ids or left.concept_ids)
            ),
            is_complete_venue=right.is_complete_venue or left.is_complete_venue,
            coordinated_pairs=(*left.coordinated_pairs, *right.coordinated_pairs),
            coord_mod_indices=right.coord_mod_indices or left.coord_mod_indices,
            connector_surface=right.connector_surface or left.connector_surface,
            operator="PROPER_OR_UNRESOLVED",
            role_overrides=(*left.role_overrides, *right.role_overrides),
            trace=(*left.trace, *right.trace),
            semantic_bonus=round(left.semantic_bonus + right.semantic_bonus, 4),
        )
