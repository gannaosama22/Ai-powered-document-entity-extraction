import re
import pandas as pd
import spacy
import streamlit as st
import torch
from transformers import pipeline
from spacy.matcher import PhraseMatcher

st.set_page_config(page_title="Document Entity Extraction", page_icon="📄", layout="wide")

st.title("AI-Powered Document Entity Extraction")
st.write("Paste an email or business document, choose an NER model, and extract entities.")

@st.cache_resource
def load_models():
    nlp_model = spacy.load("en_core_web_sm")

    model_name = "dslim/bert-base-NER"
    device = 0 if torch.cuda.is_available() else -1
    hf_model = pipeline(
        "token-classification",
        model=model_name,
        aggregation_strategy="simple",
        device=device
    )

    matcher = PhraseMatcher(nlp_model.vocab, attr="LOWER")
    product_terms = [
        "natural gas", "liquefied natural gas", "LNG", "crude oil",
        "electricity", "power", "broadband", "fiber optic", "energy services"
    ]
    matcher.add("PRODUCT", [nlp_model.make_doc(term) for term in product_terms])

    return nlp_model, hf_model, matcher

@st.cache_resource
def get_reference_pattern():
    return re.compile(
        r"\b(?:ref(?:erence)?|invoice|po|order|contract|confirmation|rc|case|ticket)"
        r"\s*(?:number|no\.?|#|:|-)?\s*([A-Z0-9][A-Z0-9/-]{3,})\b",
        re.IGNORECASE
    )

def map_spacy_label(label):
    if label == "PERSON":
        return "PER"
    if label == "ORG":
        return "ORG"
    if label in ["GPE", "LOC", "FAC"]:
        return "LOC"
    if label in ["NORP", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE"]:
        return "MISC"
    return None

def map_huggingface_label(label):
    if label.startswith("B-") or label.startswith("I-"):
        label = label[2:]
    return label if label in ["PER", "ORG", "LOC", "MISC"] else None

def extract_rule_entities(text, nlp_model, matcher, reference_pattern):
    found = []
    doc = nlp_model.make_doc(text)

    for _, start_token, end_token in matcher(doc):
        span = doc[start_token:end_token]
        found.append({
            "text": span.text, "label": "PRODUCT",
            "start": span.start_char, "end": span.end_char,
            "score": None, "source": "Rule-based"
        })

    for match in reference_pattern.finditer(text):
        start, end = match.start(1), match.end(1)
        found.append({
            "text": text[start:end], "label": "REFERENCE",
            "start": start, "end": end,
            "score": None, "source": "Rule-based"
        })
    return found

def extract_entities(text, model_choice, nlp_model, hf_model, matcher, reference_pattern):
    results = []

    if model_choice in ["spaCy", "Both"]:
        doc = nlp_model(text)
        for entity in doc.ents:
            label = map_spacy_label(entity.label_)
            if label:
                results.append({
                    "text": entity.text, "label": label,
                    "start": entity.start_char, "end": entity.end_char,
                    "score": None, "source": "spaCy"
                })

    if model_choice in ["Hugging Face", "Both"]:
        hf_results = hf_model(text, stride=64)
        for entity in hf_results:
            label = map_huggingface_label(entity.get("entity_group", ""))
            if label and entity.get("start") is not None and entity.get("end") is not None:
                start, end = int(entity["start"]), int(entity["end"])
                results.append({
                    "text": text[start:end], "label": label,
                    "start": start, "end": end,
                    "score": float(entity["score"]), "source": "Hugging Face"
                })

    results.extend(extract_rule_entities(text, nlp_model, matcher, reference_pattern))
    return sorted(results, key=lambda item: (item["start"], item["end"], item["label"]))

with st.sidebar:
    st.header("Settings")
    model_choice = st.selectbox("NER model", ["Both", "spaCy", "Hugging Face"])
    st.caption("The first run downloads/loads the pretrained models and may take some time.")

document_text = st.text_area(
    "Enter an email or document",
    height=260,
    placeholder="Paste your email or business document here..."
)

if st.button("Extract entities", type="primary"):
    if not document_text.strip():
        st.warning("Please enter some text first.")
    else:
        try:
            with st.spinner("Loading models and extracting entities..."):
                nlp_model, hf_model, matcher = load_models()
                reference_pattern = get_reference_pattern()
                entities = extract_entities(
                    document_text, model_choice, nlp_model,
                    hf_model, matcher, reference_pattern
                )

            st.success(f"Extraction completed. Found {len(entities)} entities.")
            if entities:
                results_df = pd.DataFrame(entities)
                st.dataframe(results_df, use_container_width=True, hide_index=True)

                csv_data = results_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download results as CSV",
                    data=csv_data,
                    file_name="extracted_entities.csv",
                    mime="text/csv"
                )
            else:
                st.info("No supported entities were found in this text.")
        except Exception as error:
            st.error("The models could not be loaded or extraction failed.")
            st.exception(error)

st.divider()
st.caption("Labels: PER = Person, ORG = Organization, LOC = Location, MISC = Miscellaneous, PRODUCT = Product/service, REFERENCE = Reference number.")
