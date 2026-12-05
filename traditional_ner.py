"""Traditional NLP approach: spaCy statistical NER + hand-written rules.

Rules cover what the pretrained NER labels do not: PRODUCT, REFERENCE, DATE.
"""
import re
from functools import lru_cache
import spacy
from spacy.matcher import PhraseMatcher
from normalization import DATE_PATTERNS


class ModelLoadError(RuntimeError):
    """Raised with a human-readable message when a model cannot be loaded."""


@lru_cache(maxsize=1)
def load_spacy_model(name="en_core_web_sm"):
    try:
        return spacy.load(name)
    except OSError as error:
        raise ModelLoadError("spaCy model '" + name + "' is not installed. "
                             "Run: python -m spacy download " + name) from error


# OntoNotes label -> project label (same mapping as the notebook, plus DATE).
def map_spacy_label(label):
    if label == "PERSON":
        return "PER"
    if label == "ORG":
        return "ORG"
    if label in ("GPE", "LOC", "FAC"):
        return "LOC"
    if label in ("NORP", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE"):
        return "MISC"
    if label == "DATE":
        return "DATE"
    return None


PRODUCT_TERMS = ["natural gas", "liquefied natural gas", "LNG", "crude oil", "electricity",
                 "power", "broadband", "fiber optic", "energy services"]

# FIXED: keyword must be a whole word (\b) and the identifier must contain a digit.
# The old pattern matched 'licy' in 'policy', 'study' in 'case study', 'sent' in 'invoice sent'.
REFERENCE_KEYWORD_PATTERN = re.compile(
    r"\b(?:ref(?:erence)?|invoice|po|order|contract|confirmation|rc|case|ticket)\b"
    r"\s*(?:number|no\.?|#|:|-)?\s*"
    r"((?=[A-Z0-9/_-]*\d)[A-Z0-9][A-Z0-9/_-]{3,})\b",
    re.IGNORECASE,
)
# Stand-alone identifiers such as INV-2025-104 (uppercase prefix + at least two number groups).
REFERENCE_CODE_PATTERN = re.compile(r"\b[A-Z]{2,6}-\d{2,}(?:-\d+)+\b")


@lru_cache(maxsize=1)
def get_product_matcher(nlp):
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    matcher.add("PRODUCT", [nlp.make_doc(term) for term in PRODUCT_TERMS])
    return matcher


def _entity(start, end, text, label, score, source):
    return {"start": start, "end": end, "text": text, "label": label, "score": score, "source": source}


def spacy_entities(doc):
    """Convert a processed spaCy doc into project entities (labels we do not use are dropped)."""
    found = []
    for ent in doc.ents:
        label = map_spacy_label(ent.label_)
        if label is not None:
            found.append(_entity(ent.start_char, ent.end_char, ent.text, label, None, "spaCy"))
    return found


def rule_entities(text, nlp):
    """PRODUCT (PhraseMatcher), REFERENCE (regex) and DATE (regex) found by rules."""
    found, seen = [], set()

    def add(start, end, label):
        if (start, end, label) not in seen:
            seen.add((start, end, label))
            found.append(_entity(start, end, text[start:end], label, None, "Rule-based"))

    doc = nlp.make_doc(text)
    for _, start_token, end_token in get_product_matcher(nlp)(doc):
        span = doc[start_token:end_token]
        add(span.start_char, span.end_char, "PRODUCT")
    for match in REFERENCE_KEYWORD_PATTERN.finditer(text):
        add(match.start(1), match.end(1), "REFERENCE")
    for match in REFERENCE_CODE_PATTERN.finditer(text):
        add(match.start(), match.end(), "REFERENCE")
    for pattern in DATE_PATTERNS:
        for match in pattern.finditer(text):
            add(match.start(), match.end(), "DATE")
    return found
