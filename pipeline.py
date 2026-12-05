"""One function the website (and main.py) calls: text in -> structured entities out.

No Streamlit code here, so the same pipeline works from a script, a notebook or the website.
"""
import time
import pandas as pd
from preprocessing import validate_text, mask_metadata
from normalization import normalize_entity
from traditional_ner import load_spacy_model, spacy_entities, rule_entities, ModelLoadError
from transformer_ner import load_hf_pipeline, hf_entities

MODEL_CHOICES = ["spaCy", "Hugging Face", "Both"]


def extract_entities(text, model_choice="Both", mask_headers=True):
    """Run the real models and return {"entities", "timings", "warnings"}.

    Every entity is a dict: text, label, start, end, score, source, normalized.
    Raises ValueError for bad input and ModelLoadError if a required model is unavailable.
    """
    problem = validate_text(text)
    if problem:
        raise ValueError(problem)
    if model_choice not in MODEL_CHOICES:
        raise ValueError("Unknown model choice: " + str(model_choice))

    model_text = mask_metadata(text) if mask_headers else text   # same length as the original
    entities, timings, warnings = [], {}, []

    nlp = load_spacy_model()          # needed for rules and spaCy
    nlp.max_length = max(nlp.max_length, len(text) + 1000)

    if model_choice in ("spaCy", "Both"):
        start = time.perf_counter()
        entities += spacy_entities(nlp(model_text))
        timings["spaCy"] = time.perf_counter() - start

    if model_choice in ("Hugging Face", "Both"):
        try:
            start = time.perf_counter()
            entities += hf_entities(model_text, load_hf_pipeline(), original_text=text)
            timings["Hugging Face"] = time.perf_counter() - start
        except ModelLoadError as error:
            if model_choice == "Hugging Face":
                raise
            warnings.append("Hugging Face model unavailable, showing spaCy + rules only. " + str(error))

    start = time.perf_counter()
    entities += rule_entities(model_text, nlp)
    timings["Rule-based"] = time.perf_counter() - start

    for entity in entities:
        entity["text"] = text[entity["start"]:entity["end"]]   # always the original characters
        entity["normalized"] = normalize_entity(entity)
    entities.sort(key=lambda e: (e["start"], e["end"], e["label"]))
    return {"entities": entities, "timings": timings, "warnings": warnings}


def compare_models(entities):
    """Side-by-side agreement table for spaCy vs Hugging Face (names labels only)."""
    shared = ("PER", "ORG", "LOC", "MISC")
    sp = [e for e in entities if e["source"] == "spaCy" and e["label"] in shared]
    hf = [e for e in entities if e["source"] == "Hugging Face" and e["label"] in shared]
    overlap = lambda a, b: a["start"] < b["end"] and b["start"] < a["end"]
    rows, used = [], set()
    for a in sp:
        same = [i for i, b in enumerate(hf) if (b["start"], b["end"]) == (a["start"], a["end"])]
        near = [i for i, b in enumerate(hf) if overlap(a, b)]
        if same and hf[same[0]]["label"] == a["label"]:
            status, b = "Agree", hf[same[0]]; used.add(same[0])
        elif same:
            status, b = "Different label", hf[same[0]]; used.add(same[0])
        elif near:
            status, b = "Different boundaries", hf[near[0]]; used.add(near[0])
        else:
            status, b = "spaCy only", None
        rows.append({"Status": status, "Position": a["start"], "spaCy": a["text"] + " [" + a["label"] + "]",
                     "Hugging Face": (b["text"] + " [" + b["label"] + "]") if b else ""})
    for i, b in enumerate(hf):
        if i not in used:
            rows.append({"Status": "Hugging Face only", "Position": b["start"], "spaCy": "",
                         "Hugging Face": b["text"] + " [" + b["label"] + "]"})
    return pd.DataFrame(rows, columns=["Status", "Position", "spaCy", "Hugging Face"]).sort_values("Position")
