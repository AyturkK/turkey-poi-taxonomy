"""Multi-level Turkish morphosyntactic-to-semantic construction schema induction engine.

Bridges three levels of linguistic representation across a POI corpus:
  1. Surface / Lexical Level (token overlap):
     e.g. ``"Kemal'in Kumpir Yeri"`` vs ``"Hasan'ın Yeri"`` share only 1 word (``"Yeri"``);
     ``"Kumpirci Mehmet Usta"`` vs ``"Dönerci Ahmet"`` share 0 words.
  2. Grammatical Construction Level (CYK + Morphosyntactic Slots):
     e.g. ``[NP_GEN: X-(n)In] + ([NP_BARE: M]) + [N_POSS3: Y-(s)I]`` (Definite / Chained
     Definite Genitive-Possessive Compound) or ``[N_AGENTIVE: X-CI] + [PROPER: Person]``.
  3. Semantic Construction Schema Level (Role- & Domain-Typed Conceptual Frames):
     e.g. ``[Özel İsim / İşletmeci]'nin + ([Uzmanlık Kavramı]) + [Konukseverlik / Yeme-İçme Mekânı]``
     or ``[Ürün/Zanaat Uzmanlığı + -CI] + [Usta / Kişi Özel Adı]``.

Crucially, Level-3 semantic similarity enforces **ontology root-domain coherence**:
two phrases from disjoint domains (e.g. ``"Ada Park Sitesi"`` [residential/address] vs.
``"Anadolu Meslek Lisesi"`` [education] vs. ``"Asayiş Büro Amirliği"`` [public/police])
may share Level-2 grammatical syntax (indefinite possessive NP), yet remain semantically
distant, whereas same-domain constructions (``"Kemal'in Kumpir Yeri"`` <-> ``"Hasan'ın Yeri"``)
strongly converge.
"""

from __future__ import annotations

from collections import defaultdict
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

# Heads that UNAMBIGUOUSLY imply food/dining on their own without needing a food modifier
# (domain-agnostic containers like "salon", "ev", "konak", "saray", "köşk", "bahçe", "yer"
# are intentionally EXCLUDED so "Güzellik Salonu", "Düğün Salonu", "Parti Evi", "Osmanlı Konakları"
# are NEVER misclassified as food!).
_UNAMBIGUOUS_FOOD_HEAD_LEMMAS: frozenset[str] = frozenset(
    {
        "sofra",
        "mutfak",
        "ocak",
        "restoran",
        "lokanta",
        "kafe",
        "kahvehane",
        "kıraathane",
        "pastane",
        "fırın",
    }
)

# Genitive-possessive hospitality idiom heads ("Kemal'in Kumpir Yeri", "Hasan'ın Yeri",
# "Ayşe'nin Mutfağı") — used ONLY inside Schema Family 1 (X'in Y'si)!
_GENITIVE_HOSPITALITY_HEADS: frozenset[str] = (
    _UNAMBIGUOUS_FOOD_HEAD_LEMMAS | frozenset({"yer", "ev", "bahçe"})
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

_DOMAIN_ROOT_META: dict[str, tuple[str, str]] = {
    "food": ("Yiyecek/İçecek Uzmanlığı", "Yeme-İçme ve Konukseverlik"),
    "education": ("Eğitim/Öğretim Alanı", "Eğitim ve Öğretim"),
    "health": ("Sağlık/Tedavi Alanı", "Sağlık"),
    "public": ("Kamu/Güvenlik/İdare Alanı", "Kamu ve Yerel Yönetim"),
    "lodging": ("Konaklama/Konut Türü", "Konaklama ve Konut"),
    "retail": ("Perakende Ürün Uzmanlığı", "Perakende ve Mağazacılık"),
    # Level-2 sectoral splits for heterogeneous umbrellas ("services" & "sports_outdoors")
    # so unrelated sectors (e.g. Tarım Kooperatifi vs Erkek Kuaförü, Stadyum vs Tepe,
    # Güzellik Salonu vs Petrol Ofisi) NEVER conflate at semantic similarity 1.0!
    "services": ("Hizmet/Zanaat Uzmanlığı", "Hizmet, Zanaat ve Ticaret"),
    "services.personal_care": ("Kişisel Bakım ve Güzellik", "Kişisel Bakım ve Kuaför"),
    "services.automotive": ("Otomotiv ve Akaryakıt", "Otomotiv ve Akaryakıt"),
    "services.finance_legal": ("Finans, Banka ve Hukuk", "Finans, Banka ve Hukuk"),
    "services.agriculture": ("Tarım ve Hayvancılık", "Tarım ve Hayvancılık"),
    "services.events": ("Etkinlik ve Organizasyon", "Etkinlik ve Toplantı Salonları"),
    "services.cleaning": ("Temizlik Hizmetleri", "Temizlik ve Kuru Temizleme"),
    "services.crafts_repair": ("Esnaf, Tamir ve Stüdyo", "Esnaf, Tamir ve Stüdyo"),
    "services.business": ("İş, İnşaat ve Ticaret", "İş, İnşaat ve Ticaret"),
    "services.industrial": (
        "Sanayi/Ticari Ekipman Kavramı",
        "Sanayi, Üretim ve Ticari Ekipman",
    ),
    "culture": ("Kültür/Sanat Alanı", "Kültür ve Sanat"),
    "sports_outdoors": ("Spor/Rekreasyon Alanı", "Spor ve Açık Alan"),
    "sports_outdoors.facilities": ("Spor Tesisi / Kulübü", "Spor Tesisleri ve Kulüpleri"),
    "sports_outdoors.parks": ("Park ve Mesire Alanı", "Parklar ve Rekreasyon"),
    "sports_outdoors.nature": ("Doğal Alan / Yer Şekli", "Doğal Alanlar ve Yer Şekilleri"),
    "transport": ("Ulaşım/Durak Alanı", "Ulaşım"),
    "address": ("Adres/Yerleşim", "Adres ve Yerleşim"),
}

# Umbrella roots whose Level-2 sub-sectors are genuinely disjoint business sectors
_LEVEL2_SPLIT_UMBRELLAS: frozenset[str] = frozenset({"services", "sports_outdoors"})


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
    domain_root: str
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


def _root_from_concept_id(
    cid: str | None,
    resolver: CompoundNPAndContextResolver,
) -> str | None:
    if not cid:
        return None
    if cid.startswith("services.business.industrial"):
        return "services.industrial"
    parts = cid.split(".")
    if len(parts) >= 2 and parts[0] in _LEVEL2_SPLIT_UMBRELLAS:
        lvl2 = f"{parts[0]}.{parts[1]}"
        if lvl2 in _DOMAIN_ROOT_META:
            return lvl2
    root = resolver.ontology_root_by_id.get(cid)
    if root:
        return root
    return parts[0] if parts else cid


def _resolve_semantic_domain(
    *,
    concept_lemma: str,
    head_lemma: str | None,
    head_tok: PhraseTokenAnalysis | None,
    mod_tok: PhraseTokenAnalysis | None,
    resolver: CompoundNPAndContextResolver,
) -> tuple[str, str, str]:
    """Return ``(domain_root, semantic_slot_type, domain_label_tr)`` grounded in the ontology."""
    norm_c = normalize_label(concept_lemma)
    norm_h = normalize_label(head_lemma or "")

    # 1. Address/residential head check (never conflate with business establishments)
    if head_tok is not None:
        h_sel = head_tok.selected_hypothesis
        if (
            head_tok.phrase_role == "ADDRESS_HEAD"
            or (h_sel is not None and h_sel.effective_head_role == "ADDRESS_HEAD")
        ):
            st, dl = _DOMAIN_ROOT_META["address"]
            return "address", st, dl

    # 1.5. Multi-word Compound Lexicon Sense FIRST (e.g. ("güzellik", "salon") -> services,
    #      ("düğün", "salon") -> services, ("parti", "ev") -> services, ("çay", "ev") -> food,
    #      ("spor", "salon") -> sports_outdoors, ("halı", "saha") -> sports_outdoors)
    if norm_c and norm_h:
        comp_sense = resolver.lexicon.get_compound_sense(norm_c, norm_h)
        if comp_sense is not None and comp_sense.concept_id is not None:
            r = _root_from_concept_id(comp_sense.concept_id, resolver)
            if r and r in _DOMAIN_ROOT_META:
                st, dl = _DOMAIN_ROOT_META[r]
                return r, st, dl

    # 2. Direct concrete head ontology domain (Turkish Right-Headed Domain Dominance)
    if head_tok is not None and head_tok.selected_hypothesis is not None:
        h_sel = head_tok.selected_hypothesis
        if (
            h_sel.effective_head_role == "CONCRETE_HEAD"
            and h_sel.sense is not None
            and h_sel.sense.concept_id is not None
            and not h_sel.sense.sense_id.startswith("PROPER")
            and norm_h not in _AMBIGUOUS_CONTAINER_HEADS
        ):
            r = _root_from_concept_id(h_sel.sense.concept_id, resolver)
            if r and r in _DOMAIN_ROOT_META:
                st, dl = _DOMAIN_ROOT_META[r]
                return r, st, dl

    # 3. Direct modifier / concept ontology sense (especially before transparent container heads)
    if mod_tok is not None and mod_tok.selected_hypothesis is not None:
        m_sel = mod_tok.selected_hypothesis
        if (
            m_sel.sense is not None
            and m_sel.sense.concept_id is not None
            and not m_sel.sense.sense_id.startswith("PROPER")
        ):
            r = _root_from_concept_id(m_sel.sense.concept_id, resolver)
            if r and r in _DOMAIN_ROOT_META:
                st, dl = _DOMAIN_ROOT_META[r]
                return r, st, dl

    # 4. Lexicon senses on head & concept
    if norm_h and norm_h not in _AMBIGUOUS_CONTAINER_HEADS:
        for entry in resolver.lexicon.get_entries(norm_h):
            for sense in entry.senses:
                if sense.concept_id and not sense.sense_id.startswith("PROPER"):
                    r = _root_from_concept_id(sense.concept_id, resolver)
                    if r and r in _DOMAIN_ROOT_META:
                        st, dl = _DOMAIN_ROOT_META[r]
                        return r, st, dl

    if norm_h in _PRODUCTIVE_VENUE_HEAD_FALLBACKS:
        pid = _PRODUCTIVE_VENUE_HEAD_FALLBACKS[norm_h]
        r = _root_from_concept_id(pid, resolver)
        if r and r in _DOMAIN_ROOT_META:
            st, dl = _DOMAIN_ROOT_META[r]
            return r, st, dl

    if norm_c:
        for entry in resolver.lexicon.get_entries(norm_c):
            for sense in entry.senses:
                if sense.concept_id and not sense.sense_id.startswith("PROPER"):
                    r = _root_from_concept_id(sense.concept_id, resolver)
                    if r and r in _DOMAIN_ROOT_META:
                        st, dl = _DOMAIN_ROOT_META[r]
                        return r, st, dl

        # 4.5. Compound-modifier domain consensus from ontology lexicon:
        #      if every registered compound starting with norm_c belongs to a single root domain
        #      (e.g. "güzellik *" -> services, "diş *" -> health, "düğün *" -> services),
        #      inherit that domain cleanly even before an unseen container head!
        mod_comp_roots: set[str] = set()
        for (c_mod, _c_head), c_sense in resolver.lexicon._compound_senses.items():
            if c_mod == norm_c and c_sense.concept_id:
                r = _root_from_concept_id(c_sense.concept_id, resolver)
                if r and r in _DOMAIN_ROOT_META:
                    mod_comp_roots.add(r)
        if len(mod_comp_roots) == 1:
            r = next(iter(mod_comp_roots))
            st, dl = _DOMAIN_ROOT_META[r]
            return r, st, dl

    # 4.6. Non-ambiguous head lexicon sense fallback even for domain-bearing container nouns
    #      such as "konak" (culture.heritage) or "saray" (culture.heritage.castles)
    if norm_h:
        for entry in resolver.lexicon.get_entries(norm_h):
            for sense in entry.senses:
                if sense.concept_id and not sense.sense_id.startswith("PROPER"):
                    r = _root_from_concept_id(sense.concept_id, resolver)
                    if r and r in _DOMAIN_ROOT_META:
                        st, dl = _DOMAIN_ROOT_META[r]
                        return r, st, dl

    mod_role = _MODIFIER_SEMANTIC_ROLES.get(norm_c, "")
    if any(k in mod_role for k in ("yiyecek", "yemek", "mutfak", "tatlı", "içecek")):
        st, dl = _DOMAIN_ROOT_META["food"]
        return "food", st, dl

    if norm_h in _INDUSTRIAL_COMMERCIAL_HEAD_LEMMAS or norm_c in _INDUSTRIAL_COMMERCIAL_HEAD_LEMMAS:
        st, dl = _DOMAIN_ROOT_META["services.industrial"]
        return "services.industrial", st, dl

    if norm_h in _UNAMBIGUOUS_FOOD_HEAD_LEMMAS:
        st, dl = _DOMAIN_ROOT_META["food"]
        return "food", st, dl

    return "generic", "Alan/Ürün Uzmanlığı", "Genel / Belirlenmemiş Alan"


def _has_following_concrete_or_possessive_head(
    tokens: Sequence[PhraseTokenAnalysis],
) -> bool:
    """Return True when tokens after index 0 contain a venue/topographic/possessive head.

    Prevents surname/toponym compounds like ``"Demirci Adliye Sarayı"``,
    ``"Saççılar Yaylası"``, ``"Akıncı Market"`` from being misclassified as
    agentive-prefix + person constructions (``"Kumpirci Mehmet Usta"``).
    """
    for tok in tokens:
        sel = tok.selected_hypothesis
        if tok.phrase_role in {
            "PRIMARY_CONCRETE_HEAD",
            "TRANSPARENT_CONTAINER_HEAD",
            "ADDRESS_HEAD",
        }:
            return True
        if sel is not None:
            if sel.has_possessive_3sg:
                return True
            if sel.effective_head_role in {
                "CONCRETE_HEAD",
                "CONTAINER_HEAD",
                "ADDRESS_HEAD",
            }:
                return True
            if (
                sel.sense is not None
                and sel.sense.concept_id is not None
                and not sel.sense.sense_id.startswith("PROPER")
            ):
                return True
            lem = sel.root_entry.lemma
            if (
                lem in _PRODUCTIVE_VENUE_HEAD_FALLBACKS
                or lem in _AMBIGUOUS_CONTAINER_HEADS
            ):
                return True
    return False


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
        head_tok = active_tokens[-1]
        head_sel = head_tok.selected_hypothesis

        # Exclude pure address / residential street/site heads from commercial venue schemas
        if head_tok.phrase_role == "ADDRESS_HEAD" or (
            head_sel is not None and head_sel.effective_head_role == "ADDRESS_HEAD"
        ):
            return None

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
            mod_tok_ref: PhraseTokenAnalysis | None = None
            if middle_concepts:
                mod_tok_ref = middle_concepts[-1]
                c_lem = (
                    mod_tok_ref.selected_hypothesis.root_entry.lemma
                    if mod_tok_ref.selected_hypothesis is not None
                    else mod_tok_ref.normalized_token
                )
                concept_slot = _title_tr(c_lem)

            dom_root, _slot_t, dom_lbl = _resolve_semantic_domain(
                concept_lemma=concept_slot or "",
                head_lemma=head_lemma,
                head_tok=head_tok,
                mod_tok=mod_tok_ref,
                resolver=self.resolver,
            )
            is_hosp = dom_root == "food" or (
                dom_root == "generic" and head_lemma in _GENITIVE_HOSPITALITY_HEADS
            )
            gram_id = "GENITIVE_POSSESSIVE_NP"
            gram_tmpl = (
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
                dom_root = "food"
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
                        "DOMAIN:food",
                        "FRAME:OWNER_ESTABLISHMENT",
                        *(("SLOT:PRODUCT_SPECIALTY",) if concept_slot else ()),
                    }
                )
            else:
                sem_id = f"ENTITY_OWNED_POSSESSIVE_VENUE:{dom_root}"
                sem_tmpl = f"[Özel Ad]'ın + ([Alan Kavramı]) + [Mekân / Kurum Başı ({dom_lbl})]"
                sem_mean = f"Özel ad sahipliğinde tanımlanan kurum veya hizmet mekânı ({dom_lbl})"
                sem_feats = frozenset(
                    {
                        "SLOT:PERSON_OWNER",
                        "SLOT:VENUE_HEAD",
                        f"DOMAIN:{dom_root}",
                        "FRAME:OWNER_ESTABLISHMENT",
                    }
                )

            return _POIInstanceSchemaTrace(
                poi_name=raw_name,
                surface_tokens=surface_set,
                grammatical_id=gram_id,
                grammatical_template=gram_tmpl,
                grammatical_label_tr=gram_lbl,
                grammatical_features=gram_feats,
                semantic_id=sem_id,
                semantic_template=sem_tmpl,
                semantic_meaning_tr=sem_mean,
                semantic_features=sem_feats,
                domain_root=dom_root,
                domain_label=dom_lbl,
                concept_slot=concept_slot,
                entity_slot=_title_tr(gen_entity_text),
                head_slot=_title_tr(head_tok.raw_token),
            )

        # --- SCHEMA FAMILY 2: Agentive Prefix Title + Person ("Kumpirci Mehmet Usta", "Dönerci Ahmet") ---
        # Guards:
        #   - Exclude plural -CI+-lAr family/place names ("Saççılar Yaylası")
        #   - Exclude -CI+-lIk abstract activities ("Okçuluk Kulübü", "Binicilik Tesisi")
        #   - Exclude toponyms ("Demirci Adliye Sarayı") and any span followed by a concrete/possessive head
        first_tok = active_tokens[0]
        first_sel = first_tok.selected_hypothesis
        first_has_plural = bool(
            first_sel is not None
            and any(a.function == "PLURAL" for a in first_sel.applied_suffixes)
        )
        first_has_ness = bool(
            first_sel is not None
            and any(a.function == "NESS_ABSTRACTION" for a in first_sel.applied_suffixes)
        )
        if (
            len(active_tokens) >= 2
            and first_sel is not None
            and first_sel.has_agentive
            and not first_sel.has_possessive_3sg
            and not first_has_plural
            and not first_has_ness
            and not _is_toponym_token(first_tok.normalized_token, first_sel)
            and not _has_following_concrete_or_possessive_head(active_tokens[1:])
        ):
            c_lemma = first_sel.root_entry.lemma
            person_span = " ".join(t.raw_token for t in active_tokens[1:])
            dom_root, _slot_type, dom_lbl = _resolve_semantic_domain(
                concept_lemma=c_lemma,
                head_lemma=None,
                head_tok=None,
                mod_tok=first_tok,
                resolver=self.resolver,
            )
            has_usta = any(
                t.normalized_token in {"usta", "baba", "şef", "efendi"}
                for t in active_tokens[1:]
            )
            if has_usta and dom_root == "generic":
                dom_root = "food"
                dom_lbl = _DOMAIN_ROOT_META["food"][1]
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
                        f"DOMAIN:{dom_root}",
                    }
                ),
                domain_root=dom_root,
                domain_label=dom_lbl,
                concept_slot=_title_tr(c_lemma),
                entity_slot=_title_tr(person_span),
                head_slot=_title_tr(first_tok.raw_token),
            )

        # --- SCHEMA FAMILY 3: Proper Entity + Possessive Agentive Head ("Karadeniz Kumpircisi") ---
        head_has_ness = bool(
            head_sel is not None
            and any(a.function == "NESS_ABSTRACTION" for a in head_sel.applied_suffixes)
        )
        if (
            len(active_tokens) >= 2
            and head_sel is not None
            and head_sel.has_agentive
            and head_has_poss3
            and not head_has_ness
        ):
            c_lemma = head_sel.root_entry.lemma
            entity_span = " ".join(t.raw_token for t in active_tokens[:-1])
            dom_root, _slot_type, dom_lbl = _resolve_semantic_domain(
                concept_lemma=c_lemma,
                head_lemma=None,
                head_tok=None,
                mod_tok=head_tok,
                resolver=self.resolver,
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
                semantic_id=f"BRANDED_AGENTIVE_SPECIALIST_VENUE:{dom_root}",
                semantic_template="[İşletme / Bölge Özel Adı] + [Ürün / Alan Uzmanlığı + -CI + -(s)I]",
                semantic_meaning_tr=(
                    f"Özel bir işletme veya bölge adıyla tanımlanan uzmanlık (-cısı/-cisi) mekânı "
                    f"({dom_lbl})"
                ),
                semantic_features=frozenset(
                    {
                        "SLOT:ENTITY_BRAND",
                        "SLOT:PRODUCT_SPECIALTY",
                        "FRAME:AGENTIVE_SPECIALIST",
                        f"DOMAIN:{dom_root}",
                    }
                ),
                domain_root=dom_root,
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
                dom_root, _slot_t, dom_lbl = _resolve_semantic_domain(
                    concept_lemma=mod_lemma,
                    head_lemma=head_lemma,
                    head_tok=head_tok,
                    mod_tok=mod_tok,
                    resolver=self.resolver,
                )
                if dom_root == "address":
                    return None
                compound_concept = _title_tr(f"{mod_lemma} {head_tok.raw_token}")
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
                    semantic_id=f"ENTITY_PLUS_COMPOUND_SECTOR_CONCEPT:{dom_root}",
                    semantic_template=(
                        f"[İşletme Özel Adı] + [Sektörel Bileşik Tamlama ({dom_lbl})]"
                    ),
                    semantic_meaning_tr=(
                        f"Özel işletme/kurum adı altında kapalı belirtisiz isim tamlamasıyla "
                        f"tanımlanan uzmanlaşmış kavram ({dom_lbl})"
                    ),
                    semantic_features=frozenset(
                        {
                            "SLOT:ENTITY_BRAND",
                            "SLOT:COMPOUND_SECTOR_CONCEPT",
                            f"DOMAIN:{dom_root}",
                        }
                    ),
                    domain_root=dom_root,
                    domain_label=dom_lbl,
                    concept_slot=compound_concept,
                    entity_slot=_title_tr(entity_span),
                    head_slot=_title_tr(f"{mod_tok.raw_token} {head_tok.raw_token}"),
                )

            # 4B: Entity + [Concept + VenueHead] ("Sahil Kumpir Evi", "Yıldız Seramik Atölyesi")
            if is_known_venue_head and mod_lemma not in _NON_CONCEPT_GENERIC_MODIFIERS:
                dom_root, slot_type, dom_lbl = _resolve_semantic_domain(
                    concept_lemma=mod_lemma,
                    head_lemma=head_lemma,
                    head_tok=head_tok,
                    mod_tok=mod_tok,
                    resolver=self.resolver,
                )
                if dom_root == "address":
                    return None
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
                    semantic_id=f"BRANDED_FOCUSED_VENUE:{dom_root}",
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
                            if dom_root == "food"
                            else "SLOT:VENUE_HEAD",
                            f"DOMAIN:{dom_root}",
                        }
                    ),
                    domain_root=dom_root,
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

        # 1. Group traces by Semantic Schema ID (skip ungrounded 'generic' mega-buckets)
        by_schema: dict[str, list[_POIInstanceSchemaTrace]] = defaultdict(list)
        for tr in traces:
            if tr.domain_root == "generic" and tr.semantic_id.startswith(
                ("ENTITY_PLUS_COMPOUND_SECTOR_CONCEPT:", "BRANDED_FOCUSED_VENUE:")
            ):
                continue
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
        #    Enforce domain coherence: pairs from disjoint known sectors (e.g. education vs.
        #    public/police) NEVER receive high semantic similarity even if syntactically identical!
        pair_traces = [
            t
            for t in traces
            if t.domain_root not in {"address", "generic"}
            or t.semantic_id in {
                "PERSON_OWNED_SPECIALTY_HOSPITALITY_VENUE",
                "AGENTIVE_SPECIALIST_PERSON",
            }
        ][:180]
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

                # Strict Domain Coherence Gate
                disjoint_known_domains = (
                    a.domain_root != b.domain_root
                    and a.domain_root != "generic"
                    and b.domain_root != "generic"
                )
                if disjoint_known_domains:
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
                # but grammatical & semantic schema similarity converge strongly (>= 0.74)!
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
                        f"katmanında (%{int(sem_sim * 100)}) aynı sektör ({a.domain_label}) "
                        f"içinde yakınlaşır: {meaning}."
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

        # Map each pair to its (schema_family, domain_root) for cross-sector diversity selection
        pair_meta: list[tuple[int, str, MultiLevelSimilarityPair]] = []
        trace_by_name = {t.poi_name: t for t in pair_traces}
        for p in pairs:
            ta = trace_by_name.get(p.poi_a)
            # Prioritize high-signal idiomatic/hospitality/agentive schemas before generic compounds
            if ta is not None and ta.semantic_id in {
                "PERSON_OWNED_SPECIALTY_HOSPITALITY_VENUE",
                "AGENTIVE_SPECIALIST_PERSON",
            }:
                fam_prio = 0
            elif ta is not None and ta.semantic_id.startswith("BRANDED_FOCUSED_VENUE:"):
                fam_prio = 1
            else:
                fam_prio = 2
            bucket = ta.semantic_id if ta is not None else p.shared_semantic_schema
            pair_meta.append((fam_prio, bucket, p))

        pair_meta.sort(
            key=lambda item: (
                -(item[2].semantic_schema_similarity - item[2].surface_similarity),
                -item[2].semantic_schema_similarity,
                item[0],
                item[2].poi_a.casefold(),
                item[2].poi_b.casefold(),
            )
        )

        # Greedy POI & cross-sector diversity selection:
        #   - Pass 1: at most 1 pair per POI and at most 2 pairs per semantic schema bucket
        #   - Pass 2 (fill if < 10): relax to at most 2 pairs per POI
        diverse_pairs: list[MultiLevelSimilarityPair] = []
        selected_keys: set[tuple[str, str]] = set()
        poi_usage: dict[str, int] = defaultdict(int)
        bucket_usage: dict[str, int] = defaultdict(int)
        for _prio, bucket, p in pair_meta:
            if poi_usage[p.poi_a] >= 1 or poi_usage[p.poi_b] >= 1 or bucket_usage[bucket] >= 2:
                continue
            pk = (min(p.poi_a, p.poi_b), max(p.poi_a, p.poi_b))
            selected_keys.add(pk)
            diverse_pairs.append(p)
            poi_usage[p.poi_a] += 1
            poi_usage[p.poi_b] += 1
            bucket_usage[bucket] += 1
            if len(diverse_pairs) >= 10:
                break
        if len(diverse_pairs) < 10:
            for _prio, _bucket, p in pair_meta:
                pk = (min(p.poi_a, p.poi_b), max(p.poi_a, p.poi_b))
                if pk in selected_keys or poi_usage[p.poi_a] >= 2 or poi_usage[p.poi_b] >= 2:
                    continue
                selected_keys.add(pk)
                diverse_pairs.append(p)
                poi_usage[p.poi_a] += 1
                poi_usage[p.poi_b] += 1
                if len(diverse_pairs) >= 10:
                    break

        # 3. Identify Recurring Proper / Person Names in Entity Slots (e.g. "Kemal")
        entity_occurrences: dict[str, list[_POIInstanceSchemaTrace]] = defaultdict(list)
        for tr in traces:
            if not tr.entity_slot:
                continue
            primary_first = tr.entity_slot.split()[0]
            norm_first = normalize_label(primary_first)
            if (
                len(norm_first) >= 3
                and norm_first not in CLOSED_CLASS_FUNCTION_WORDS
                and norm_first not in _NON_CONCEPT_GENERIC_MODIFIERS
                and not _is_toponym_token(norm_first, None)
            ):
                entity_occurrences[_title_tr(norm_first)].append(tr)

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

        return schemas, diverse_pairs, entity_diagnostics
