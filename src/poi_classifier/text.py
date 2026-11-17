"""Text normalization shared by candidate extraction methods."""

import unicodedata


_TURKISH_CHAR_MAP = str.maketrans(
    {
        "I": "ı",
        "İ": "i",
        "Â": "a",
        "â": "a",
        "Î": "i",
        "î": "i",
        "Û": "u",
        "û": "u",
    }
)


def normalize_label(value: str) -> str:
    """Normalize whitespace and casing while preserving Turkish letter forms."""

    normalized = unicodedata.normalize("NFKC", value)
    normalized = normalized.translate(_TURKISH_CHAR_MAP)
    return " ".join(normalized.casefold().split())
