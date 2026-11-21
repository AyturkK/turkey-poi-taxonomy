"""Multi-level Turkish morphosyntactic-to-semantic construction schema induction engine.

Bridges three levels of linguistic representation across a POI corpus:
  1. Surface / Lexical Level (token overlap):
     e.g. ``"Kemal'in Kumpir Yeri"`` vs ``"Hasan'ın Yeri"`` share only 1 word (``"Yeri"``);
     ``"Kumpirci Mehmet Usta"`` vs ``"Dönerci Ahmet"`` share 0 words.
  2. Grammatical Construction Level (CYK + Morphosyntactic Slots):
     e.g. ``[NP_GEN: X-(n)In] + ([NP_BARE: M]) + [N_POSS3: Y-(s)I]`` (Definite / Chained
     Definite Genitive-Possessive Compound) or ``[N_AGENTIVE: X-CI] + [PROPER: Person]``.
  3. Semantic Construction Schema Level (Role-Typed Conceptual Frames):
     e.g. ``[Özel İsim / İşletmeci]'nin + ([Uzmanlık Kavramı]) + [Konukseverlik / Yeme-İçme Mekânı]``
     or ``[Ürün/Zanaat Uzmanlığı + -CI] + [Usta / Kişi Özel Adı]``.

At Level 3, phrases that look completely unrelated at the character/word level
converge into the same semantic schema, allowing the system to:
  - Induce that ``"Kumpirci"`` in ``"Kumpirci Mehmet"`` denotes a specialty food venue
    even without an explicit word like ``"Restoran"``,
  - Extract ``"Kumpir"`` from the inner modifier slot of ``"Kemal'in Kumpir Yeri"``
    by aligning it with ``"Hasan'ın Yeri"`` (``[Özel İsim]'in ([Uzmanlık]) [Mekân]ı``),
  - Recognize recurring left-slot personal/brand names like ``"Kemal"`` as
    ``[Özel İsim / İşletme Adı (Tamlayan Slotu — Kategori Açılmaz)]`` rather than
    venue concepts.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from poi_classifier.domain.concept_induction import (
    CLOSED_CLASS_FUNCTION_WORDS,
    _AMBIGUOUS_CONTAINER_HEADS,
    _NON_CONCEPT_GENERIC_MODIFIERS,
    _PRODUCTIVE_VENUE_HEAD_FALLBACKS,
    is_latin_turkish_text,
)
from poi_classifier.domain.turkish_morphosyntax import (
    _MODIFIER_SEMANTIC_ROLES,
    CompoundNPAndContextResolver,
    PhraseAnalysisResult,
    PhraseTokenAnalysis,
    _is_toponym_token,
)
from poi_classifier.models import POI
from poi_classifier.text import normalize_label

_HOSPITALITY_CONTAINER_LEMMAS: frozenset[str] = frozenset(
    {
        "yer",
        "ev",
        "sofra",
        "mutfak",
        "salon",
        "bahçe",
        "ocak",
        "restoran",
        "lokanta",
        "kafe",
        "kahvehane",
        "kıraathane",
        "pastane",
        "fırın",
        "köşk",
        "konak",
        "saray",
    }
)

_INDUSTRIAL_COMMERCIAL_HEAD_LEMMAS: frozenset[str] = frozenset(
    {
        "makine",
        "makina",
        "malzeme",
        "ekipman",
        "sistem",
        "ürün",
        "alet",
        "parça",
        "atölye",
        "fabrika",
        "imalathane",
        "tesis",
        "sanayi",
        "metal",
        "çelik",
        "otomasyon",
        "servis",
        "tamirhane",
    }
)


@dataclass(frozen=True)
class InducedConstructionSchema:
    """One induced grammatical-to-semantic construction schema discovered across POIs."""

    schema_id: str
    grammatical_template: str
    grammatical_label_tr: str
    semantic_template: str
    semantic_meaning_tr: str
    support: int
    sample_pois: tuple[str, ...]
    extracted_concept_slots: tuple[str, ...]
    extracted_entity_slots: tuple[str, ...]
    extracted_head_slots: tuple[str, ...]
    inferred_domain_label: str


@dataclass(frozen=True)
class MultiLevelSimilarityPair:
    """Three-level similarity comparison showing surface -> syntax -> semantic convergence."""

    poi_a: str
    poi_b: str
    surface_similarity: float
    grammatical_similarity: float
    semantic_schema_similarity: float
    shared_grammatical_pattern: str
    shared_semantic_schema: str
    explanation_tr: str


@dataclass(frozen=True)
class EntitySlotDiagnostic:
    """Recurring proper/person name identified in an entity slot (never promoted to a category)."""

    entity_label: str
    support: int
    slot_role_tr: str
    observed_frames: tuple[str, ...]
    sample_pois: tuple[str, ...]
    explanation_tr: str


@dataclass(frozen=True)
class _POIInstanceSchemaTrace:
    poi_name: str
    surface_tokens: frozenset[str]
    grammatical_id: str
    grammatical_template: str
    grammatical_label_tr: str
    grammatical_features: frozenset[str]
    semantic_id: str
    semantic_template: str
    semantic_meaning_tr: str
    semantic_features: frozenset[str]
    domain_label: str
    concept_slot: str | None
    entity_slot: str | None
    head_slot: str | None


def _title_tr(text: str) -> str:
    words = text.strip().split()
    out: list[str] = []
    for w in words:
        if not w:
            continue
        first = "İ" if w[0] == "i" else ("I" if w[0] == "ı" else w[0].upper())
        out.append(first + w[1:])
    return " ".join(out)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _infer_concept_domain_category(
    concept_lemma: str,
    head_lemma: str | None,
    resolver: CompoundNPAndContextResolver,
) -> tuple[str, str]:
    """Return ``(semantic_slot_type, domain_label_tr)`` for a concept + head combination."""
    norm_c = normalize_label(concept_lemma)
    norm_h = normalize_label(head_lemma or "")

    mod_role = _MODIFIER_SEMANTIC_ROLES.get(norm_c, "")
    if any(k in mod_role for k in ("yiyecek", "yemek", "mutfak", "tatlı", "içecek", "ürün")):
        return "Yiyecek/İçecek Uzmanlığı", "Yeme-İçme ve Konukseverlik"

    if norm_h in _HOSPITALITY_CONTAINER_LEMMAS:
        return "Yiyecek/Mekân Uzmanlığı", "Yeme-İçme ve Konukseverlik"

    if norm_h in _INDUSTRIAL_COMMERCIAL_HEAD_LEMMAS or norm_c in _INDUSTRIAL_COMMERCIAL_HEAD_LEMMAS:
        return "Sanayi/Ticari Ekipman Kavramı", "Sanayi, Üretim ve Ticari Ekipman"

    for entry in resolver.lexicon.get_entries(norm_c):
        for sense in entry.senses:
            if sense.concept_id:
                if sense.concept_id.startswith("food"):
                    return "Yiyecek/İçecek Uzmanlığı", "Yeme-İçme ve Konukseverlik"
                if sense.concept_id.startswith("retail"):
                    return "Perakende Ürün Uzmanlığı", "Perakende ve Mağazacılık"
                if sense.concept_id.startswith("services"):
                    return "Hizmet/Zanaat Uzmanlığı", "Hizmet, Zanaat ve Sanayi"
                if sense.concept_id.startswith("culture"):
                    return "Kültür/Sanat Uzmanlığı", "Kültür ve Sanat"

    if norm_h in _PRODUCTIVE_VENUE_HEAD_FALLBACKS:
        pid = _PRODUCTIVE_VENUE_HEAD_FALLBACKS[norm_h]
        if pid.startswith("food"):
            return "Yiyecek/İçecek Uzmanlığı", "Yeme-İçme ve Konukseverlik"
        if pid.startswith("retail"):
            return "Perakende Ürün Uzmanlığı", "Perakende ve Mağazacılık"
        if pid.startswith("services"):
            return "Hizmet/Zanaat Uzmanlığı", "Hizmet, Zanaat ve Sanayi"

    return "Alan/Ürün Uzmanlığı", "Uzmanlaşmış İşletme / Hizmet"


class TurkishConstructionSchemaEngine:
    """Induce grammatical constructions, semantic schemas, and 3-level phrase convergence."""

    def __init__(self, resolver: CompoundNPAndContextResolver) -> None:
        self.resolver = resolver

    def _classify_poi_schema(
        self,
        poi: POI,
        analysis: PhraseAnalysisResult,
    ) -> _POIInstanceSchemaTrace | None:
        raw_name = (poi.name or "").strip()
        if not raw_name or not is_latin_turkish_text(raw_name):
            return None

        tokens = analysis.tokens
        if not tokens:
            return None

        # Strip peeled trailing legal shells
        eff_end = len(tokens) - 1
        while eff_end >= 0 and tokens[eff_end].phrase_role == "PEELED_LEGAL_SHELL":
            eff_end -= 1
        if eff_end < 0:
            return None

        active_tokens: Sequence[PhraseTokenAnalysis] = tokens[: eff_end + 1]
        surface_set = frozenset(
            t.normalized_token
            for t in active_tokens
            if t.normalized_token not in CLOSED_CLASS_FUNCTION_WORDS
        )

        # Detect apostrophe-split or morphological genitive tamlayan (X'in / X-nın)
        gen_end_idx: int | None = None
        gen_entity_text: str | None = None
        for idx, tok in enumerate(active_tokens[:-1]):
            sel = tok.selected_hypothesis
            has_gen = bool(
                sel is not None
                and any(a.function == "GENITIVE" for a in sel.applied_suffixes)
            )
            is_apostrophe_clitic = tok.normalized_token in {
                "ın",
                "in",
                "un",
                "ün",
                "nın",
                "nin",
                "nun",
                "nün",
            }
            if is_apostrophe_clitic and idx >= 1:
                gen_end_idx = idx
                gen_entity_text = " ".join(t.raw_token for t in active_tokens[:idx])
                break
            if has_gen:
                gen_end_idx = idx
                stem_txt = sel.root_entry.lemma if sel is not None else tok.raw_token
                prefix_parts = [t.raw_token for t in active_tokens[:idx]] + [_title_tr(stem_txt)]
                gen_entity_text = " ".join(prefix_parts)
                break

        head_tok = active_tokens[-1]
        head_sel = head_tok.selected_hypothesis
        head_has_poss3 = bool(head_sel is not None and head_sel.has_possessive_3sg)
        head_has_plural = bool(
            head_sel is not None
            and any(a.function == "PLURAL" for a in head_sel.applied_suffixes)
        )
        head_lemma = (
            head_sel.root_entry.lemma
            if head_sel is not None
            else head_tok.normalized_token
        )

        # --- SCHEMA FAMILY 1: Definite / Chained Definite Genitive-Possessive ("X'in [M] Y'si") ---
        if gen_end_idx is not None and gen_entity_text and head_has_poss3:
            middle_tokens = active_tokens[gen_end_idx + 1 : -1]
            middle_concepts = [
                t
                for t in middle_tokens
                if t.normalized_token not in CLOSED_CLASS_FUNCTION_WORDS
                and t.normalized_token not in _NON_CONCEPT_GENERIC_MODIFIERS
            ]
            concept_slot: str | None = None
            if middle_concepts:
                c_tok = middle_concepts[-1]
                c_lem = (
                    c_tok.selected_hypothesis.root_entry.lemma
                    if c_tok.selected_hypothesis is not None
                    else c_tok.normalized_token
                )
                concept_slot = _title_tr(c_lem)

            is_hosp = (
                head_lemma in _HOSPITALITY_CONTAINER_LEMMAS
                or concept_slot is not None
            )
            gram_id = "GENITIVE_POSSESSIVE_NP"
            gram_Wait = (
                "[NP_GEN: X + -(n)In] + ([NP_BARE: M]) + [N_POSS3: Y + -(s)I]"
            )
            gram_lbl = "Belirtili / Zincirleme Belirtili İsim Tamlaması (X'in [M] Y'si)"
            gram_feats = frozenset(
                {
                    "NP_GEN",
                    "N_POSS3",
                    "DEFINITE_COMPOUND",
                    "POSSESSIVE_HEAD",
                    *(("CHAINED_MODIFIER",) if concept_slot else ()),
                }
            )
            if is_hosp:
                sem_id = "PERSON_OWNED_SPECIALTY_HOSPITALITY_VENUE"
                sem_tmpl = "[Kişi / İşletmeci Özel Adı]'nın + ([Uzmanlık Kavramı]) + [Yeme-İçme / Konukseverlik Mekânı]"
                sem_mean = (
                    "Özel isimli bir kişinin veya ustanın (varsa uzmanlık ürünüyle birlikte) "
                    "yeme-içme / konukseverlik mekânı"
                )
                dom_lbl = "Yeme-İçme ve Konukseverlik"
                sem_feats = frozenset(
                    {
                        "SLOT:PERSON_OWNER",
                        "SLOT:HOSPITALITY_VENUE_HEAD",
                        "DOMAIN:FOOD_HOSPITALITY",
                        "FRAME:OWNER_ESTABLISHMENT",
                        *(("SLOT:PRODUCT_SPECIALTY",) if concept_slot else ()),
                    }
                )
            else:
                sem_id = "ENTITY_OWNED_POSSESSIVE_VENUE"
                sem_tmpl = "[Özel Ad]'ın + ([Alan Kavramı]) + [Mekân / Kurum Başı]"
                sem_mean = "Özel ad sahipliğinde tanımlanan kurum veya hizmet mekânı"
                dom_lbl = "Hizmet ve İşletme"
                sem_feats = frozenset(
                    {
                        "SLOT:PERSON_OWNER",
                        "SLOT:VENUE_HEAD",
                        "FRAME:OWNER_ESTABLISHMENT",
                    }
                )

            return _POIInstanceSchemaTrace(
                poi_name=raw_name,
                surface_tokens=surface_set,
                grammatical_id=gram_id,
                grammatical_template=gram_Wait,
                grammatical_label_tr=gram_lbl,
                grammatical_features=gram_feats,
                semantic_id=sem_id,
                semantic_template=sem_tmpl,
                semantic_meaning_tr=sem_mean,
                semantic_features=sem_feats,
                domain_label=dom_lbl,
                concept_slot=concept_slot,
                entity_slot=_title_tr(gen_entity_text),
                head_slot=_title_tr(head_tok.raw_token),
            )

        # --- SCHEMA FAMILY 2: Agentive Prefix Title + Person ("Kumpirci Mehmet Usta", "Dönerci Ahmet") ---
        first_sel = active_tokens[0].selected_hypothesis
        if (
            len(active_tokens) >= 2
            and first_sel is not None
            and first_sel.has_agentive
            and not first_sel.has_possessive_3sg
        ):
            c_lemma = first_sel.root_entry.lemma
            person_span = " ".join(t.raw_token for t in active_tokens[1:])
            _slot_type, dom_lbl = _infer_concept_domain_category(
                c_lemma, None, self.resolver
            )
            has_usta = any(t.normalized_token in {"usta", "baba", "şef", "efendi"} for t in active_tokens[1:])
            if has_usta and dom_lbl == "Uzmanlaşmış İşletme / Hizmet":
                dom_lbl = "Yeme-İçme ve Konukseverlik"
            return _POIInstanceSchemaTrace(
                poi_name=raw_name,
                surface_tokens=surface_set,
                grammatical_id="AGENTIVE_TITLE_PLUS_PROPER",
                grammatical_template="[N_AGENTIVE: Kök + -CI] + [PROPER: Kişi / Usta Adı]",
                grammatical_label_tr="Uzmanlık Yapım Ekli Ön-Ünvan + Kişi Özel Adı (X-cI + Y)",
                grammatical_features=frozenset(
                    {"N_AGENTIVE", "PROPER_HEAD", "BARE_MODIFICATION", "AGENTIVE_DERIVATION"}
                ),
                semantic_id="AGENTIVE_SPECIALIST_PERSON",
                semantic_template="[Ürün / Alan Uzmanlığı + -CI] + [Usta / Kişi Özel Adı]",
                semantic_meaning_tr=(
                    "Belirli bir üründe/alanda uzmanlaşmış (-cı/-ci) ustanın/kişinin işletmesi"
                ),
                semantic_features=frozenset(
                    {
                        "SLOT:PERSON_OWNER",
                        "SLOT:PRODUCT_SPECIALTY",
                        "FRAME:OWNER_ESTABLISHMENT",
                        "FRAME:AGENTIVE_SPECIALIST",
                        f"DOMAIN:{dom_lbl}",
                    }
                ),
                domain_label=dom_lbl,
                concept_slot=_title_tr(c_lemma),
                entity_slot=_title_tr(person_span),
                head_slot=_title_tr(active_tokens[0].raw_token),
            )

        # --- SCHEMA FAMILY 3: Proper Entity + Possessive Agentive Head ("Karadeniz Kumpircisi") ---
        if (
            len(active_tokens) >= 2
            and head_sel is not None
            and head_sel.has_agentive
            and head_has_poss3
        ):
            c_lemma = head_sel.root_entry.lemma
            entity_span = " ".join(t.raw_token for t in active_tokens[:-1])
            _slot_type, dom_lbl = _infer_concept_domain_category(
                c_lemma, None, self.resolver
            )
            return _POIInstanceSchemaTrace(
                poi_name=raw_name,
                surface_tokens=surface_set,
                grammatical_id="PROPER_PLUS_AGENTIVE_POSS3",
                grammatical_template="[NP_BARE: Özel Ad] + [N_POSS3: Kök + -CI + -(s)I]",
                grammatical_label_tr="Özel Ad + İyelikli Uzmanlık Tamlaması (Y + X-cI-sI)",
                grammatical_features=frozenset(
                    {
                        "NP_BARE",
                        "N_POSS3",
                        "INDEFINITE_COMPOUND",
                        "POSSESSIVE_HEAD",
                        "AGENTIVE_DERIVATION",
                    }
                ),
                semantic_id="BRANDED_AGENTIVE_SPECIALIST_VENUE",
                semantic_template="[İşletme / Bölge Özel Adı] + [Ürün / Alan Uzmanlığı + -CI + -(s)I]",
                semantic_meaning_tr=(
                    "Özel bir işletme veya bölge adıyla tanımlanan uzmanlık (-cısı/-cisi) mekânı"
                ),
                semantic_features=frozenset(
                    {
                        "SLOT:ENTITY_BRAND",
                        "SLOT:PRODUCT_SPECIALTY",
                        "FRAME:AGENTIVE_SPECIALIST",
                        f"DOMAIN:{dom_lbl}",
                    }
                ),
                domain_label=dom_lbl,
                concept_slot=_title_tr(c_lemma),
                entity_slot=_title_tr(entity_span),
                head_slot=_title_tr(head_tok.raw_token),
            )

        # --- SCHEMA FAMILY 4: Entity + Chained Indefinite Compound ("Cenk [İş Makineleri]", "Sahil [Kumpir Evi]") ---
        if len(active_tokens) >= 3:
            mod_tok = active_tokens[-2]
            mod_sel = mod_tok.selected_hypothesis
            mod_lemma = (
                mod_sel.root_entry.lemma
                if mod_sel is not None
                else mod_tok.normalized_token
            )
            entity_span = " ".join(t.raw_token for t in active_tokens[:-2])
            is_known_venue_head = (
                head_lemma in _PRODUCTIVE_VENUE_HEAD_FALLBACKS
                or head_lemma in _AMBIGUOUS_CONTAINER_HEADS
            )

            # 4A: Entity + [CommonNoun + PluralPossessiveHead] ("Cenk İş Makineleri", "Hızlı İş Makineleri")
            if (
                not is_known_venue_head
                and head_has_poss3
                and mod_sel is not None
                and mod_sel.root_entry.pos == "NOUN"
                and not mod_sel.has_possessive_3sg
                and mod_lemma not in _NON_CONCEPT_GENERIC_MODIFIERS
            ):
                compound_concept = _title_tr(f"{mod_lemma} {head_tok.raw_token}")
                _slot_t, dom_lbl = _infer_concept_domain_category(
                    mod_lemma, head_lemma, self.resolver
                )
                plural_tag = "-(lAr)I" if head_has_plural else "-(s)I"
                return _POIInstanceSchemaTrace(
                    poi_name=raw_name,
                    surface_tokens=surface_set,
                    grammatical_id="ENTITY_PLUS_INDEFINITE_NP_POSS",
                    grammatical_template=(
                        f"[NP_BARE: Özel Ad / Sıfat] + [NP_POSS: Cins_Ad + Cins_Ad{plural_tag}]"
                    ),
                    grammatical_label_tr=(
                        "Özel Ad + Belirtisiz İsim Tamlaması ([Özel Ad] + [Tamlayan + Tamlanan-(lAr)I])"
                    ),
                    grammatical_features=frozenset(
                        {
                            "NP_BARE",
                            "NP_POSS",
                            "N_POSS3",
                            "CHAINED_RIGHT_COMPOUND",
                            "INDEFINITE_COMPOUND",
                            "POSSESSIVE_HEAD",
                        }
                    ),
                    semantic_id=f"ENTITY_PLUS_COMPOUND_SECTOR_CONCEPT:{dom_lbl}",
                    semantic_template=(
                        "[İşletme Özel Adı] + [Sektörel Ürün / Ekipman Tamlaması (X + Y-(lAr)I)]"
                    ),
                    semantic_meaning_tr=(
                        f"Özel işletme adı altında kapalı bir belirtisiz isim tamlamasıyla "
                        f"tanımlanan uzmanlaşmış ticari/sanayi kavramı ({dom_lbl})"
                    ),
                    semantic_features=frozenset(
                        {
                            "SLOT:ENTITY_BRAND",
                            "SLOT:COMPOUND_SECTOR_CONCEPT",
                            f"DOMAIN:{dom_lbl}",
                        }
                    ),
                    domain_label=dom_lbl,
                    concept_slot=compound_concept,
                    entity_slot=_title_tr(entity_span),
                    head_slot=_title_tr(f"{mod_tok.raw_token} {head_tok.raw_token}"),
                )

            # 4B: Entity + [Concept + VenueHead] ("Sahil Kumpir Evi", "Yıldız Seramik Atölyesi")
            if is_known_venue_head and mod_lemma not in _NON_CONCEPT_GENERIC_MODIFIERS:
                slot_type, dom_lbl = _infer_concept_domain_category(
                    mod_lemma, head_lemma, self.resolver
                )
                return _POIInstanceSchemaTrace(
                    poi_name=raw_name,
                    surface_tokens=surface_set,
                    grammatical_id="ENTITY_PLUS_MODIFIER_VENUE_HEAD",
                    grammatical_template=(
                        "[NP_BARE: Özel Ad] + [NP_POSS: Uzmanlık_Tamlayanı + Mekân_Başı]"
                    ),
                    grammatical_label_tr=(
                        "Özel Ad + Odaklı Mekân Tamlaması ([Özel Ad] + [Kavram + Mekân Başı])"
                    ),
                    grammatical_features=frozenset(
                        {
                            "NP_BARE",
                            "NP_POSS",
                            "N_POSS3" if head_has_poss3 else "BARE_VENUE_HEAD",
                            "CHAINED_RIGHT_COMPOUND",
                            "POSSESSIVE_HEAD" if head_has_poss3 else "BARE_MODIFICATION",
                        }
                    ),
                    semantic_id=f"BRANDED_FOCUSED_VENUE:{dom_lbl}",
                    semantic_template=(
                        f"[İşletme Özel Adı] + [{slot_type}] + [Mekân Başı]"
                    ),
                    semantic_meaning_tr=(
                        f"Özel bir işletme adıyla belirli bir uzmanlık ürününe/alanına "
                        f"odaklanmış mekân ({dom_lbl})"
                    ),
                    semantic_features=frozenset(
                        {
                            "SLOT:ENTITY_BRAND",
                            "SLOT:PRODUCT_SPECIALTY",
                            "SLOT:HOSPITALITY_VENUE_HEAD"
                            if dom_lbl == "Yeme-İçme ve Konukseverlik"
                            else "SLOT:VENUE_HEAD",
                            f"DOMAIN:{dom_lbl}",
                        }
                    ),
                    domain_label=dom_lbl,
                    concept_slot=_title_tr(mod_lemma),
                    entity_slot=_title_tr(entity_span),
                    head_slot=_title_tr(head_tok.raw_token),
                )

        return None

    def discover_schemas_and_convergence(
        self,
        pois: Sequence[POI],
        *,
        min_support: int = 2,
    ) -> tuple[
        list[InducedConstructionSchema],
        list[MultiLevelSimilarityPair],
        list[EntitySlotDiagnostic],
    ]:
        """Extract recurring grammatical->semantic schemas, pairwise convergence, and entity-slot diagnostics."""
        traces: list[_POIInstanceSchemaTrace] = []
        for poi in pois:
            if not poi.name or not poi.name.strip():
                continue
            analysis = self.resolver.analyze_phrase(poi.name.strip())
            tr = self._classify_poi_schema(poi, analysis)
            if tr is not None:
                traces.append(tr)

        # 1. Group traces by Semantic Schema ID
        by_schema: dict[str, list[_POIInstanceSchemaTrace]] = defaultdict(list)
        for tr in traces:
            by_schema[tr.semantic_id].append(tr)

        schemas: list[InducedConstructionSchema] = []
        for sem_id, group in by_schema.items():
            distinct_pois = list(dict.fromkeys(g.poi_name for g in group))
            if len(distinct_pois) < min_support:
                continue
            rep = group[0]
            concepts = tuple(
                dict.fromkeys(g.concept_slot for g in group if g.concept_slot)
            )
            entities = tuple(
                dict.fromkeys(g.entity_slot for g in group if g.entity_slot)
            )
            heads = tuple(dict.fromkeys(g.head_slot for g in group if g.head_slot))
            schemas.append(
                InducedConstructionSchema(
                    schema_id=sem_id,
                    grammatical_template=rep.grammatical_template,
                    grammatical_label_tr=rep.grammatical_label_tr,
                    semantic_template=rep.semantic_template,
                    semantic_meaning_tr=rep.semantic_meaning_tr,
                    support=len(distinct_pois),
                    sample_pois=tuple(distinct_pois[:6]),
                    extracted_concept_slots=concepts[:8],
                    extracted_entity_slots=entities[:8],
                    extracted_head_slots=heads[:8],
                    inferred_domain_label=rep.domain_label,
                )
            )

        schemas.sort(key=lambda s: (-s.support, s.schema_id))

        # 2. Compute Multi-Level Similarity Pairs (Surface << Grammatical < Semantic)
        #    Bound pairwise comparison window so large corpora (1000+ POIs) stay O(N) fast.
        pair_traces = traces[:180]
        pairs: list[MultiLevelSimilarityPair] = []
        seen_pairs: set[tuple[str, str]] = set()
        for i in range(len(pair_traces)):
            for j in range(i + 1, len(pair_traces)):
                a = pair_traces[i]
                b = pair_traces[j]
                if a.poi_name == b.poi_name:
                    continue
                pair_key = (
                    min(a.poi_name, b.poi_name),
                    max(a.poi_name, b.poi_name),
                )
                if pair_key in seen_pairs:
                    continue

                surf_sim = round(_jaccard(a.surface_tokens, b.surface_tokens), 2)
                gram_sim = round(
                    0.35 * (1.0 if a.grammatical_id == b.grammatical_id else 0.0)
                    + 0.65 * _jaccard(a.grammatical_features, b.grammatical_features),
                    2,
                )
                sem_sim = round(
                    0.45 * (1.0 if a.semantic_id == b.semantic_id else 0.0)
                    + 0.55 * _jaccard(a.semantic_features, b.semantic_features),
                    2,
                )

                # Highlight pairs where surface word overlap is low (<= 0.50)
                # but grammatical & semantic schema similarity converge strongly (>= 0.72)!
                if surf_sim <= 0.50 and gram_sim >= 0.68 and sem_sim >= 0.74:
                    seen_pairs.add(pair_key)
                    if a.semantic_id == b.semantic_id:
                        shared_sem = a.semantic_template
                        meaning = a.semantic_meaning_tr
                    else:
                        shared_sem = f"[Özel Ad / Usta] + [Uzmanlık / Mekân] ({a.domain_label})"
                        meaning = f"Her iki ifade de '{a.domain_label}' alanında uzmanlaşmış işletme şemasını paylaşır"

                    shared_gram = (
                        a.grammatical_label_tr
                        if a.grammatical_id == b.grammatical_id
                        else "İyelikli / Uzmanlık Türetimli Türkçe Ad Öbeği (Tamlama)"
                    )
                    expl = (
                        f"Kelime düzeyinde benzerlik yalnızca %{int(surf_sim * 100)} olsa da, "
                        f"dilbilgisi katmanında (%{int(gram_sim * 100)}) ve anlamsal şema "
                        f"katmanında (%{int(sem_sim * 100)}) yakınlaşır: {meaning}."
                    )
                    pairs.append(
                        MultiLevelSimilarityPair(
                            poi_a=a.poi_name,
                            poi_b=b.poi_name,
                            surface_similarity=surf_sim,
                            grammatical_similarity=gram_sim,
                            semantic_schema_similarity=sem_sim,
                            shared_grammatical_pattern=shared_gram,
                            shared_semantic_schema=shared_sem,
                            explanation_tr=expl,
                        )
                    )

        pairs.sort(
            key=lambda p: (
                -(p.semantic_schema_similarity - p.surface_similarity),
                -p.semantic_schema_similarity,
            )
        )

        # 3. Identify Recurring Proper / Person Names in Entity Slots (e.g. "Kemal")
        entity_occurrences: dict[str, list[_POIInstanceSchemaTrace]] = defaultdict(list)
        for tr in traces:
            if not tr.entity_slot:
                continue
            # Index both the full entity slot and its primary given-name token
            primary_first = tr.entity_slot.split()[0]
            norm_first = normalize_label(primary_first)
            if (
                len(norm_first) >= 3
                and norm_first not in CLOSED_CLASS_FUNCTION_WORDS
                and norm_first not in _NON_CONCEPT_GENERIC_MODIFIERS
                and not _is_toponym_token(norm_first, None)
            ):
                entity_occurrences[ _title_tr(norm_first) ].append(tr)

        entity_diagnostics: list[EntitySlotDiagnostic] = []
        for ent_label, ent_traces in entity_occurrences.items():
            distinct_p = list(dict.fromkeys(t.poi_name for t in ent_traces))
            if len(distinct_p) < min_support:
                continue
            frames = tuple(dict.fromkeys(t.semantic_template for t in ent_traces))
            entity_diagnostics.append(
                EntitySlotDiagnostic(
                    entity_label=ent_label,
                    support=len(distinct_p),
                    slot_role_tr="Özel İsim / İşletmeci Tamlayan Slotu (Kategori Açılmaz)",
                    observed_frames=frames[:3],
                    sample_pois=tuple(distinct_p[:5]),
                    explanation_tr=(
                        f"'{ent_label}' ifadesi {len(distinct_p)} farklı POI'de "
                        f"anlamsal şemanın [Kişi / İşletme Özel Adı] (sol tamlayan) slotunda "
                        f"yer aldı. Sistem bunu yaygın işletmeci/marka özel adı olarak tanır "
                        f"ve taksonomide yeni bir mekân kategorisi olarak önermez."
                    ),
                )
            )

        return schemas, pairs[:10], entity_diagnostics
