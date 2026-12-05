"""Streamlit website. It only draws the interface; all NLP work is done by pipeline.py."""
import os
import time
import pandas as pd
import streamlit as st

from pipeline import extract_entities, compare_models, MODEL_CHOICES
from traditional_ner import load_spacy_model, ModelLoadError
from preprocessing import demo_preprocessing, mask_metadata
from visualization import (LABEL_NAMES, entity_distribution_chart, model_comparison_chart,
                           metrics_chart, highlight_html)
import evaluation

RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")
CATEGORIES = ["PER", "ORG", "LOC", "DATE", "PRODUCT", "REFERENCE", "MISC"]
EXAMPLE = ("John Smith works at Microsoft in New York on January 15, 2025. "
           "Reference number INV-2025-104. We discussed natural gas prices.")

st.set_page_config(page_title="Document Entity Extraction", layout="wide")
st.session_state.setdefault("input_text", "")


def load_example():
    st.session_state["input_text"] = EXAMPLE


# ---------------------------------------------------------------- Home
def page_home():
    st.title("AI-Powered Document Entity Extraction System")
    st.write("Turns unstructured emails and business documents into a structured table of "
             "people, organizations, locations, dates, products and reference numbers.")
    left, right = st.columns(2)
    with left:
        st.subheader("Objectives")
        st.markdown("- Extract named entities from raw text.\n"
                    "- Compare a traditional approach (spaCy + rules) with a pretrained transformer (BERT).\n"
                    "- Normalize entities (for example dates to ISO format).\n"
                    "- Measure quality honestly with entity-level Precision, Recall and F1 against human annotations.")
        st.subheader("Technologies")
        st.markdown("Python, spaCy (`en_core_web_sm`), Hugging Face Transformers (`dslim/bert-base-NER`), "
                    "PyTorch, regular expressions, pandas, MLflow, Streamlit.")
    with right:
        st.subheader("How it works")
        st.markdown("1. **Input**: you paste text.\n"
                    "2. **Header masking**: email system lines are blanked without moving any character.\n"
                    "3. **spaCy**: tokenization + statistical NER (people, organizations, locations, dates).\n"
                    "4. **Hugging Face BERT**: token classification (people, organizations, locations, misc).\n"
                    "5. **Rules**: PhraseMatcher for products, regex for reference numbers and dates.\n"
                    "6. **Normalization**: for example `January 15, 2025` becomes `2025-01-15`.\n"
                    "7. **Output**: one structured table with positions and the source of each entity.")
    st.info("Which model finds what: Person, Organization, Location come from spaCy and BERT. "
            "Date comes from spaCy and rules (BERT has no date label). Product and Reference Number come from rules only.")


# ---------------------------------------------------------------- Extract
def consolidate(entities):
    """One row per (position, label); lists every source that found it."""
    df = pd.DataFrame(entities)
    rows = []
    for (start, end, label), g in df.groupby(["start", "end", "label"]):
        scores = g["score"].dropna()
        rows.append({"Entity": g["text"].iloc[0], "Normalized": g["normalized"].iloc[0], "Label": label,
                     "Found by": ", ".join(sorted(set(g["source"]))),
                     "Confidence": round(float(scores.max()), 3) if len(scores) else None,
                     "Start": start, "End": end})
    return pd.DataFrame(rows).sort_values(["Start", "End"])


def page_extract():
    st.title("Extract Entities")
    st.text_area("Paste an email, document or business correspondence", height=240, key="input_text")
    c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
    model_choice = c1.selectbox("Model", MODEL_CHOICES, index=2)
    mask = c2.checkbox("Mask email header lines", value=True,
                       help="Blanks Message-ID, X-Folder ... lines. Character positions do not change.")
    c3.write("")
    c4.button("Load example", on_click=load_example)
    if st.button("Extract Entities", type="primary"):
        try:
            with st.spinner("Running the models (the first run loads them)..."):
                st.session_state["result"] = extract_entities(st.session_state["input_text"], model_choice, mask)
                st.session_state["result_text"] = st.session_state["input_text"]
        except ValueError as error:
            st.session_state.pop("result", None)
            st.error(str(error))
        except ModelLoadError as error:
            st.session_state.pop("result", None)
            st.error("Model problem: " + str(error))
        except Exception as error:   # keep the demo alive; show what happened
            st.session_state.pop("result", None)
            st.error("Unexpected error: " + str(error))

    result = st.session_state.get("result")
    if not result:
        return
    text, entities = st.session_state["result_text"], result["entities"]
    for warning in result["warnings"]:
        st.warning(warning)
    if not entities:
        st.info("No entities were found in this text.")
        return

    st.markdown(highlight_html(text, entities), unsafe_allow_html=True)
    table = consolidate(entities)
    tab_cat, tab_cmp, tab_dash, tab_all = st.tabs(["By category", "Model comparison", "Dashboard", "Structured table"])

    with tab_cat:
        for label in CATEGORIES:
            part = table[table["Label"] == label]
            if len(part):
                st.markdown("**%s** (%d)" % (LABEL_NAMES[label], len(part)))
                st.dataframe(part[["Entity", "Normalized", "Found by", "Confidence"]],
                             hide_index=True)

    with tab_cmp:
        sources = {e["source"] for e in entities}
        if "Hugging Face" not in sources or "spaCy" not in sources:
            st.info("Choose **Both** (and make sure the Hugging Face model can load) to compare the two models.")
        else:
            a, b = st.columns(2)
            a.markdown("**spaCy (traditional NLP)**")
            a.markdown(highlight_html(text, entities, "spaCy"), unsafe_allow_html=True)
            b.markdown("**Hugging Face BERT (pretrained)**")
            b.markdown(highlight_html(text, entities, "Hugging Face"), unsafe_allow_html=True)
            comparison = compare_models(entities)
            st.markdown("**Differences** (Person, Organization, Location, Misc only; shared labels)")
            st.dataframe(comparison[comparison["Status"] != "Agree"], hide_index=True)
            st.caption("Agreement between models is not accuracy. Accuracy needs ground truth: see the Evaluation page.")

    with tab_dash:
        df = pd.DataFrame(entities)
        m1, m2, m3 = st.columns(3)
        m1.metric("Distinct entities", len(table))
        m2.metric("Categories found", table["Label"].nunique())
        m3.metric("Total processing time", "%.2f s" % sum(result["timings"].values()))
        st.altair_chart(entity_distribution_chart(table.rename(columns={"Label": "label"})))
        st.markdown("**Entities per source**")
        st.altair_chart(model_comparison_chart(df))
        st.dataframe(pd.DataFrame({"Component": list(result["timings"]),
                                   "Seconds": ["%.3f" % v for v in result["timings"].values()]}),
                     hide_index=True)

    with tab_all:
        st.dataframe(pd.DataFrame(entities)[["text", "normalized", "label", "source", "start", "end", "score"]],
                     hide_index=True)
        st.download_button("Download as CSV", pd.DataFrame(entities).to_csv(index=False), "entities.csv", "text/csv")


# ---------------------------------------------------------------- Preprocessing
def page_preprocessing():
    st.title("Preprocessing Demonstration")
    st.warning("**Demonstration only.** The stages below teach NLP concepts. The NER models do NOT receive the "
               "lowercased, lemmatized or stop-word-free text, because that would remove capital letters and "
               "whole-name context that NER depends on.")
    text = st.text_area("Text to preprocess", value=st.session_state.get("input_text") or EXAMPLE, height=140)
    if not text.strip():
        st.error("Input is empty.")
        return
    try:
        stages = demo_preprocessing(text, load_spacy_model())
    except ModelLoadError as error:
        st.error(str(error))
        return
    st.markdown("**1. Original text**"); st.code(stages["original"], language=None)
    st.markdown("**2. Cleaned text** (whitespace collapsed; changes positions, so display only)")
    st.code(stages["cleaned"], language=None)
    st.markdown("**3. Tokens** (spaCy tokenization; this one IS what spaCy uses internally)")
    st.write(stages["tokens"])
    st.markdown("**4. Normalized tokens** (lemma + lowercase, punctuation removed)"); st.write(stages["normalized"])
    st.markdown("**5. Without stop words**"); st.write(stages["without_stop_words"])
    with st.expander("POS tags and lemmas"):
        st.dataframe(pd.DataFrame(stages["pos_table"]), hide_index=True)
    st.subheader("What the models actually receive")
    st.write("The only preprocessing applied before NER is **header masking**: system lines are replaced by spaces "
             "of the same length.")
    sample = "Message-ID: <123.JavaMail@thyme>\nFrom: phillip.allen@enron.com\nX-Folder: \\Phillip_Allen\n\nHi Tim, meet me in Houston."
    left, right = st.columns(2)
    left.markdown("Before"); left.code(sample, language=None)
    right.markdown("After (same length)"); right.code(mask_metadata(sample), language=None)


# ---------------------------------------------------------------- Evaluation
def read_result(name, **kwargs):
    path = os.path.join(RESULTS_DIR, name)
    return pd.read_csv(path, **kwargs) if os.path.exists(path) else None


def page_evaluation():
    st.title("Dataset and Evaluation")
    st.write("Results below are read from files in `%s/`. Nothing here is typed in by hand. "
             "Ground truth is a human annotation of a small set of emails (see README)." % RESULTS_DIR)
    if st.button("Re-run evaluation from CSV files"):
        try:
            evaluation.run_evaluation(RESULTS_DIR)
            st.success("Evaluation finished and files were updated.")
        except (FileNotFoundError, ValueError) as error:
            st.error(str(error))
    summary = read_result("evaluation_summary.csv")
    if summary is None:
        st.info("No evaluation results yet. Put `annotation_documents.csv`, `ground_truth.csv` and the three "
                "`*_predictions.csv` files in `%s/` and click the button above (or run `python main.py evaluate`)." % RESULTS_DIR)
        return
    gt = read_result("ground_truth.csv", keep_default_na=False)
    if gt is not None:
        st.markdown("**Ground truth:** %d entities. " % len(gt) + ", ".join(
            "%s %d" % (k, v) for k, v in gt["label"].value_counts().items()))
    c1, c2 = st.columns(2)
    scoring = c1.radio("Scoring", ["fixed", "naive"], horizontal=True,
                       help="naive = raw model output. fixed = scope-aware (ignores email header noise, repairs sub-word spans).")
    mode = c2.radio("Matching", ["strict", "lenient"], horizontal=True,
                    help="strict = exact start, end and label. lenient = overlap + same label.")
    view = summary[(summary["Scoring"] == scoring) & (summary["Mode"] == mode)]
    st.dataframe(view, hide_index=True)
    st.altair_chart(metrics_chart(view))
    st.caption("Spaces in 'fixed' scoring: the repair rules are applied to predictions only, so compare the "
               "'naive' and 'fixed' rows to see how much of the error is boundary/header noise.")
    st.info("DATE is not evaluated: the ground truth file contains no DATE annotations.")
    per_label = read_result("evaluation_per_label.csv")
    if per_label is not None:
        st.subheader("Per label")
        st.dataframe(per_label[per_label["Mode"] == mode], hide_index=True)
    breakdown = read_result("evaluation_error_breakdown.csv", index_col=0)
    if breakdown is not None:
        st.subheader("Strict error breakdown (fixed scoring)")
        st.dataframe(breakdown)
    examples = read_result("evaluation_error_examples.csv", keep_default_na=False)
    if examples is not None:
        st.subheader("Error examples")
        model = st.selectbox("Model", sorted(examples["Model"].unique()))
        kind = st.selectbox("Error type", ["False Positive", "False Negative"])
        st.dataframe(examples[(examples["Model"] == model) & (examples["Error"] == kind)].head(200),
                     hide_index=True)


PAGES = {"Home": page_home, "Extract & Compare": page_extract,
         "Preprocessing": page_preprocessing, "Evaluation": page_evaluation}
st.sidebar.title("Entity Extraction")
choice = st.sidebar.radio("Navigate", list(PAGES))
PAGES[choice]()
