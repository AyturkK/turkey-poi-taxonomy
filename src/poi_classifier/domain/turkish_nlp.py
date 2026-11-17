"""Turkish morphological suffixes, venue idioms, and corporate/address noise filtering."""

from dataclasses import dataclass
import re

from poi_classifier.concept_extraction.phrase import TOKEN_PATTERN
from poi_classifier.text import normalize_label

NOISE_TOKENS: frozenset[str] = frozenset(
    {
        # Corporate / legal suffixes and generic business boilerplate
        "a",
        "ş",
        "aş",
        "a.ş",
        "ltd",
        "şti",
        "sti",
        "san",
        "tic",
        "hiz",
        "paz",
        "ith",
        "ihr",
        "anonim",
        "limited",
        "şirket",
        "şirketi",
        "sanayi",
        "ticaret",
        "holding",
        # Address & administrative fragments when standing alone
        "no",
        "kat",
        "blok",
        "apt",
        "apartman",
        "apartmanı",
        "sokak",
        "sokağı",
        "sk",
        "cad",
        "cadde",
        "caddesi",
        "mah",
        "mahalle",
        "mahallesi",
        "bulvar",
        "bulvarı",
        "blv",
        "yol",
        "yolu",
        "köy",
        "köyü",
        "site",
        "sitesi",
        "meydan",
        "meydanı",
        # Function words
        "ve",
        "ile",
        "için",
        "de",
        "da",
        "bir",
    }
)

_POSSESSIVE_AND_PLURAL_ENDINGS = (
    "ları",
    "leri",
    "lar",
    "ler",
    "sı",
    "si",
    "su",
    "sü",
)
_AGENTIVE_SUFFIXES = ("cı", "ci", "cu", "cü", "çı", "çi", "çu", "çü")

_NON_EATERY_YERI_PREFIXES = frozenset(
    {
        "ören",
        "mesire",
        "piknik",
        "kamp",
        "park",
        "pazar",
        "iş",
        "dinlenme",
        "ibadet",
        "konaklama",
        "alışveriş",
        "çalışma",
        "oyun",
        "gezinti",
    }
)

_NON_EATERY_KONAK_PREFIXES = frozenset(
    {
        "hükümet",
        "hükumet",
        "valilik",
        "kaymakamlık",
        "belediye",
        "öğretmen",
        "memur",
        "asker",
        "polis",
        "misafir",
    }
)

_POSSESSIVE_YERI_RE = re.compile(
    r"\b([\wçğıöşü]+)(?:'|\u2019)?(?:ın|in|un|ün|nın|nin|nun|nün)\s+yeri\b",
    re.IGNORECASE | re.UNICODE,
)
_BARE_YERI_RE = re.compile(
    r"\b([\wçğıöşü]+)\s+yeri\b",
    re.IGNORECASE | re.UNICODE,
)
_SOFRA_MUTFAK_RE = re.compile(
    r"\b([\wçğıöşü]+)\s+(?:sofrası|sofrasi|mutfağı|mutfagi)\b",
    re.IGNORECASE | re.UNICODE,
)
_MEDICAL_TITLE_RE = re.compile(
    r"\b(?:op\.?\s*dr\.?|prof\.?\s*dr\.?|do[çc]\.?\s*dr\.?|uzm\.?\s*dr\.?|dt\.?|dr\.?)\s+[a-zçğıöşü]{2,}",
    re.IGNORECASE | re.UNICODE,
)
_KONAK_RE = re.compile(
    r"\b([\wçğıöşü]+)\s+(?:konağı|konagi)\b",
    re.IGNORECASE | re.UNICODE,
)
_OCAKBASI_RE = re.compile(
    r"\bocakbaşı\b|\bocakbasi\b",
    re.IGNORECASE | re.UNICODE,
)


@dataclass(frozen=True)
class IdiomSignal:
    """Culturally specific Turkish naming pattern mapped to a soft category prior."""

    concept_id: str
    matched_text: str
    weight: float
    reason: str
    cue_id: str = "cue:idiom:custom"


def is_noise_candidate_label(label: str) -> bool:
    """Return True for corporate boilerplate, pure address fragments, or digits."""

    normalized = normalize_label(label)
    if not normalized:
        return True
    tokens = TOKEN_PATTERN.findall(normalized)
    if not tokens:
        return True

    meaningful = [
        token
        for token in tokens
        if len(token) > 1 and not token.isdigit() and token not in NOISE_TOKENS
    ]
    return len(meaningful) == 0


def extract_agentive_stem(token: str) -> str | None:
    """Extract the base noun from a Turkish ``-ci/-cı/-çi/-çı`` specialist word.

    Examples:
        ``"Hamsici"`` -> ``"hamsi"``
        ``"Hamsicisi"`` -> ``"hamsi"``
        ``"Kebapçısı"`` -> ``"kebap"``
        ``"Künefecisi"`` -> ``"künefe"``
    """

    norm = normalize_label(token)
    if not norm or norm in NOISE_TOKENS:
        return None

    for ending in _POSSESSIVE_AND_PLURAL_ENDINGS:
        if norm.endswith(ending) and len(norm) - len(ending) >= 5:
            norm = norm[: -len(ending)]
            break

    for suffix in _AGENTIVE_SUFFIXES:
        if norm.endswith(suffix):
            stem = norm[: -len(suffix)]
            if len(stem) >= 3:
                return stem

    return None


_POSSESSIVE_YERI_HYPOTHESES: tuple[tuple[str, float, str], ...] = (
    ("food.restaurants", 0.58, "Turkish possessive '... Yeri' eatery naming idiom"),
    ("food.cafe.kiraathane", 0.42, "Turkish possessive '... Yeri' kahvehane/kıraathane prior"),
    ("food.cafe.tea_gardens", 0.38, "Turkish possessive '... Yeri' tea garden prior"),
    ("sports_outdoors.parks.picnic", 0.25, "Turkish possessive '... Yeri' picnic/mesire prior"),
)


def _append_possessive_yeri_signals(
    signals: list[IdiomSignal],
    matched_text: str,
    *,
    include_secondary_hypotheses: bool,
) -> None:
    limit = len(_POSSESSIVE_YERI_HYPOTHESES) if include_secondary_hypotheses else 1
    for concept_id, weight, reason in _POSSESSIVE_YERI_HYPOTHESES[:limit]:
        signals.append(
            IdiomSignal(
                concept_id=concept_id,
                matched_text=matched_text,
                weight=weight,
                reason=reason,
                cue_id="cue:idiom:possessive_yeri",
            )
        )


def detect_venue_idioms(
    name: str,
    *,
    include_secondary_hypotheses: bool = False,
) -> list[IdiomSignal]:
    """Detect Turkish venue naming idioms in a POI name."""

    normalized = normalize_label(name)
    if not normalized:
        return []

    signals: list[IdiomSignal] = []

    if _OCAKBASI_RE.search(normalized):
        signals.append(
            IdiomSignal(
                concept_id="food.restaurants.kebab.ocakbasi",
                matched_text="ocakbaşı",
                weight=0.88,
                reason="Turkish 'Ocakbaşı' grill-house idiom",
                cue_id="cue:idiom:ocakbasi",
            )
        )

    sofra_match = _SOFRA_MUTFAK_RE.search(normalized)
    if sofra_match:
        signals.append(
            IdiomSignal(
                concept_id="food.restaurants",
                matched_text=sofra_match.group(0),
                weight=0.68,
                reason="Turkish culinary venue idiom ('Sofrası'/'Mutfağı')",
                cue_id="cue:idiom:sofrasi_mutfagi",
            )
        )
        if include_secondary_hypotheses:
            signals.append(
                IdiomSignal(
                    concept_id="food.restaurants.lokanta",
                    matched_text=sofra_match.group(0),
                    weight=0.52,
                    reason="Turkish culinary frame ('Sofrası'/'Mutfağı') lokanta prior",
                    cue_id="cue:idiom:sofrasi_mutfagi",
                )
            )

    konak_match = _KONAK_RE.search(normalized)
    if konak_match and konak_match.group(1) not in _NON_EATERY_KONAK_PREFIXES:
        signals.append(
            IdiomSignal(
                concept_id="food.restaurants",
                matched_text=konak_match.group(0),
                weight=0.62,
                reason="Turkish 'Konağı' hospitality/eatery idiom",
                cue_id="cue:idiom:konagi",
            )
        )
        if include_secondary_hypotheses:
            signals.append(
                IdiomSignal(
                    concept_id="lodging.pensions",
                    matched_text=konak_match.group(0),
                    weight=0.42,
                    reason="Turkish 'Konağı' guesthouse/konak prior",
                    cue_id="cue:idiom:konagi",
                )
            )

    possessive_yeri = _POSSESSIVE_YERI_RE.search(normalized)
    if possessive_yeri and possessive_yeri.group(1) not in _NON_EATERY_YERI_PREFIXES:
        _append_possessive_yeri_signals(
            signals,
            possessive_yeri.group(0),
            include_secondary_hypotheses=include_secondary_hypotheses,
        )
    else:
        bare_yeri = _BARE_YERI_RE.search(normalized)
        if bare_yeri and bare_yeri.group(1) not in _NON_EATERY_YERI_PREFIXES:
            # Handle forms such as "Hasan'ın Yeri" if apostrophe split tokens, or "<Name> Yeri"
            tokens = TOKEN_PATTERN.findall(normalized)
            if len(tokens) >= 2 and tokens[-1] == "yeri":
                prev = tokens[-2]
                if prev in {"ın", "in", "un", "ün", "nın", "nin", "nun", "nün"}:
                    matched = (
                        " ".join(tokens[-3:])
                        if len(tokens) >= 3
                        else bare_yeri.group(0)
                    )
                    _append_possessive_yeri_signals(
                        signals,
                        matched,
                        include_secondary_hypotheses=include_secondary_hypotheses,
                    )
                elif prev not in _NON_EATERY_YERI_PREFIXES:
                    signals.append(
                        IdiomSignal(
                            concept_id="food.restaurants",
                            matched_text=bare_yeri.group(0),
                            weight=0.54,
                            reason="Turkish '... Yeri' venue naming idiom",
                            cue_id="cue:idiom:bare_yeri",
                        )
                    )
                    if include_secondary_hypotheses:
                        signals.append(
                            IdiomSignal(
                                concept_id="food.cafe.kiraathane",
                                matched_text=bare_yeri.group(0),
                                weight=0.36,
                                reason="Turkish '... Yeri' kahvehane/kıraathane prior",
                                cue_id="cue:idiom:bare_yeri",
                            )
                        )

    medical_match = _MEDICAL_TITLE_RE.search(normalized)
    if medical_match:
        signals.append(
            IdiomSignal(
                concept_id="health.clinics",
                matched_text=medical_match.group(0),
                weight=0.72,
                reason="Turkish medical practitioner title pattern (Dr./Op.Dr./Prof.Dr.)",
                cue_id="cue:idiom:medical_title",
            )
        )

    return signals
