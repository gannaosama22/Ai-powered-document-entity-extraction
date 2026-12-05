"""Preprocessing.

IMPORTANT: two different kinds of preprocessing live here.
  1. USED BY THE NER MODELS  -> mask_metadata(): replaces email header lines with
     spaces of the SAME length, so character positions never change.
  2. DEMONSTRATION ONLY      -> demo_preprocessing(): lowercasing, lemmas, stop words...
     It is shown on the website to teach NLP, but it is NEVER fed to the NER models,
     because lowercasing / stemming / stop-word removal would destroy useful clues
     (capital letters, whole names, "of"/"the" inside organization names).
"""
import re
from evaluation import meta_intervals   # reuse the original header-detection logic


def validate_text(text):
    """Return a clean error message (or None) for unusable input."""
    if text is None or not isinstance(text, str):
        return "Input must be text."
    if text.strip() == "":
        return "Input is empty. Paste an email or document first."
    return None


def mask_metadata(text):
    """Blank out system header lines (Message-ID, Date, X-Folder ...) but keep the length.

    'Message-ID: <123@thyme>'  ->  spaces.  Offsets of every other character stay valid.
    """
    chars = list(text)
    for start, end in meta_intervals(text):
        for i in range(start, end):
            chars[i] = " "
    return "".join(chars)


# ---------------- demonstration only ----------------
def clean_for_display(text):
    """Collapse repeated whitespace. Changes offsets, so display only."""
    return re.sub(r"\s+", " ", text).strip()


def demo_preprocessing(text, nlp):
    """Return each preprocessing stage for the teaching page. Not used by NER."""
    doc = nlp(clean_for_display(text))
    content = [t for t in doc if not t.is_punct and not t.is_space]
    tokens = [t.text for t in doc]
    normalized = [t.lemma_.lower() for t in content]
    without_stop = [t.lemma_.lower() for t in content if not t.is_stop]
    pos_table = [{"token": t.text, "POS": t.pos_, "lemma": t.lemma_, "is_stop_word": t.is_stop}
                 for t in doc if not t.is_space]
    return {
        "original": text,
        "cleaned": clean_for_display(text),
        "tokens": tokens,
        "normalized": normalized,
        "without_stop_words": without_stop,
        "pos_table": pos_table,
    }
