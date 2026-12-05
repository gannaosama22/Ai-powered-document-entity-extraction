"""Entity normalization: turn different spellings of the same thing into one standard form.

Normalization is applied AFTER extraction, only to the entity text. Original offsets
and the original text are never changed.
"""
import re
from datetime import datetime
from dateutil import parser as date_parser

MONTHS = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
          r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")

# Only text that looks like a real calendar date is normalized (safer than guessing).
DATE_PATTERNS = [
    re.compile(r"\b" + MONTHS + r"\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b", re.I),   # January 15, 2025
    re.compile(r"\b\d{1,2}(?:st|nd|rd|th)?\s+" + MONTHS + r"\.?,?\s+\d{4}\b", re.I),        # 15 January 2025
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),                                                   # 2025-01-15
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),                                             # 1/15/2025 (month first)
]

PRODUCT_SYNONYMS = {"lng": "liquefied natural gas", "power": "electricity"}


def normalize_date(text):
    """'January 15, 2025' -> '2025-01-15'. Missing year -> 'XXXX-01-15'. Unknown -> None."""
    text = text.strip()
    if not any(p.fullmatch(text) for p in DATE_PATTERNS):
        return None
    try:
        # Parse twice with different default years: if the result changes, the year was missing.
        a = date_parser.parse(text, default=datetime(2001, 1, 1), dayfirst=False)
        b = date_parser.parse(text, default=datetime(2002, 1, 1), dayfirst=False)
    except (ValueError, OverflowError):
        return None
    return a.strftime("%Y-%m-%d") if a.year == b.year else a.strftime("XXXX-%m-%d")


def normalize_entity(entity):
    """Return the standard form of one entity dict (see pipeline.py for the dict format)."""
    text, label = entity["text"], entity["label"]
    clean = " ".join(text.split()).strip(" ,;:.\"'()<>")
    if label == "DATE":
        return normalize_date(text) or clean
    if label == "REFERENCE":
        return re.sub(r"\s+", "", clean).upper()
    if label == "PRODUCT":
        return PRODUCT_SYNONYMS.get(clean.lower(), clean.lower())
    return clean
