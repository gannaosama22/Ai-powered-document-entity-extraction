"""Pretrained transformer approach: Hugging Face dslim/bert-base-NER (labels PER, ORG, LOC, MISC)."""
from functools import lru_cache
from traditional_ner import ModelLoadError

MODEL_NAME = "dslim/bert-base-NER"
STRIDE = 64   # overlap between chunks so long emails (> 512 tokens) can be processed


@lru_cache(maxsize=1)
def load_hf_pipeline(model_name=MODEL_NAME):
    """Load the token-classification pipeline (GPU if PyTorch sees one, otherwise CPU)."""
    try:
        import torch
        from transformers import pipeline
    except ImportError as error:
        raise ModelLoadError("transformers/torch are not installed. Run: pip install transformers torch") from error
    device = 0 if torch.cuda.is_available() else -1
    try:
        ner = pipeline("token-classification", model=model_name,
                       aggregation_strategy="simple", device=device)
    except Exception as error:   # no internet, disk full, wrong name ...
        raise ModelLoadError("Could not load '" + model_name + "'. The first run needs internet "
                             "to download the model. Details: " + str(error)) from error
    if not ner.tokenizer.is_fast:
        raise ModelLoadError("A fast tokenizer is required to process long emails with stride.")
    return ner


def map_huggingface_label(label):
    if label.startswith("B-") or label.startswith("I-"):
        label = label[2:]
    return label if label in ("PER", "ORG", "LOC", "MISC") else None


def hf_results_to_entities(results, original_text):
    """Convert raw pipeline output for ONE text into project entities (with safety checks)."""
    found = []
    for item in results:
        label = map_huggingface_label(item.get("entity_group", ""))
        start, end = item.get("start"), item.get("end")
        if label is None or start is None or end is None:
            continue
        start, end = int(start), int(end)
        if start < 0 or end <= start or end > len(original_text):
            continue
        found.append({"start": start, "end": end, "text": original_text[start:end], "label": label,
                      "score": float(item["score"]), "source": "Hugging Face"})
    return found


def hf_entities(text, ner_pipeline, original_text=None):
    """Run the model on `text` (may be a masked copy of the same length as `original_text`)."""
    original_text = original_text if original_text is not None else text
    return hf_results_to_entities(ner_pipeline(text, stride=STRIDE), original_text)
