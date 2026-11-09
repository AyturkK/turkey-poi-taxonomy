"""Text normalization shared by candidate extraction methods."""

import unicodedata


def normalize_label(value: str) -> str:
    """Normalize whitespace and casing while preserving Turkish letter forms."""

    normalized = unicodedata.normalize("NFKC", value)
    normalized = normalized.translate(str.maketrans({"I": "ı", "İ": "i"}))
    return " ".join(normalized.casefold().split())
