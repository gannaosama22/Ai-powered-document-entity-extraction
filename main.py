"""Batch command line for the whole project (the notebook steps, as reusable commands).

  python main.py predict  --data data/emails.zip --results results [--with-hf] [--no-mask]
  python main.py evaluate --results results
  python main.py mlflow   --results results
"""
import argparse
import json
import os
import pandas as pd

import evaluation
from preprocessing import mask_metadata
from traditional_ner import load_spacy_model, spacy_entities, rule_entities
from transformer_ner import load_hf_pipeline, hf_results_to_entities, STRIDE, MODEL_NAME

COLUMNS = ["document_id", "start", "end", "text", "label", "score"]


def load_emails(path, target=10000, chunk_size=5000):
    """Read the zipped Enron CSV in chunks; keep up to `target` unique non-empty emails (notebook Steps 3-6)."""
    if not os.path.exists(path):
        raise FileNotFoundError("Dataset not found: " + path)
    parts, seen = [], set()
    for chunk in pd.read_csv(path, compression="zip", usecols=["file", "message"], chunksize=chunk_size):
        chunk = chunk.dropna(subset=["file", "message"])
        chunk = chunk[chunk["message"].astype(str).str.strip() != ""].drop_duplicates(subset=["file"])
        chunk = chunk[~chunk["file"].isin(seen)].head(target - len(seen))
        parts.append(chunk)
        seen.update(chunk["file"])
        if len(seen) >= target:
            break
    if not parts:
        raise ValueError("No valid emails found.")
    data = pd.concat(parts, ignore_index=True).rename(columns={"file": "document_id", "message": "text"})
    return data


def to_rows(document_id, entities):
    return [{"document_id": document_id, **{k: e[k] for k in COLUMNS[1:]}} for e in entities]


def cmd_predict(args):
    os.makedirs(args.results, exist_ok=True)
    data = load_emails(args.data, args.n)
    print("Emails selected:", len(data))
    originals = data["text"].tolist()
    model_texts = originals if args.no_mask else [mask_metadata(t) for t in originals]   # same length -> same offsets

    nlp = load_spacy_model()
    nlp.max_length = max(nlp.max_length, max(len(t) for t in originals) + 1000)
    sp_rows, rule_rows = [], []
    for doc_id, original, doc in zip(data["document_id"], originals, nlp.pipe(model_texts, batch_size=100)):
        sp_rows += to_rows(doc_id, spacy_entities(doc))
        rule_rows += to_rows(doc_id, rule_entities(doc.text, nlp))
    for name, rows in (("spacy_predictions.csv", sp_rows), ("rule_based_predictions.csv", rule_rows)):
        out = pd.DataFrame(rows, columns=COLUMNS)
        out.to_csv(os.path.join(args.results, name), index=False)
        print(name, len(out), "entities")

    if args.with_hf:
        ner = load_hf_pipeline()
        folder = os.path.join(args.results, "hf_checkpoints")
        os.makedirs(folder, exist_ok=True)
        pieces = []
        for start in range(0, len(data), 100):   # checkpoint every 100 emails; finished batches are skipped
            file = os.path.join(folder, "batch_%d.csv" % (start // 100))
            if not os.path.exists(file):
                rows = []
                results = ner(model_texts[start:start + 100], batch_size=4, stride=STRIDE)
                for doc_id, original, res in zip(data["document_id"][start:start + 100],
                                                 originals[start:start + 100], results):
                    rows += to_rows(doc_id, hf_results_to_entities(res, original))
                pd.DataFrame(rows, columns=COLUMNS).to_csv(file + ".tmp", index=False)
                os.replace(file + ".tmp", file)
            pieces.append(pd.read_csv(file))
            print("Hugging Face:", min(start + 100, len(data)), "/", len(data))
        pd.concat(pieces).to_csv(os.path.join(args.results, "huggingface_predictions.csv"), index=False)

    # Files for human annotation (ground truth is NEVER created from model predictions).
    docs_path = os.path.join(args.results, "annotation_documents.csv")
    if not os.path.exists(docs_path):
        data[["document_id", "text"]].head(50).to_csv(docs_path, index=False)
        pd.DataFrame(columns=["document_id", "start", "end", "text", "label"]).to_csv(
            os.path.join(args.results, "ground_truth.csv"), index=False)
        print("Created annotation_documents.csv and an EMPTY ground_truth.csv. Annotate by hand.")


def cmd_evaluate(args):
    result = evaluation.run_evaluation(args.results)
    pd.set_option("display.width", 200)
    print(result["summary"].to_string(index=False))
    print(result["error_breakdown"].to_string())


def cmd_mlflow(args):
    import mlflow
    summary = pd.read_csv(os.path.join(args.results, "evaluation_summary.csv"))
    view = summary[(summary["Scoring"] == "fixed") & (summary["Mode"] == "strict")]
    mlflow.set_tracking_uri("sqlite:///" + os.path.abspath(os.path.join(args.results, "mlflow.db")).replace("\\", "/"))
    mlflow.set_experiment("Document_Entity_Extraction")
    with mlflow.start_run(run_name="spaCy_vs_HuggingFace_NER"):
        mlflow.log_param("spacy_model", "en_core_web_sm")
        mlflow.log_param("huggingface_model", MODEL_NAME)
        mlflow.log_param("scoring", "fixed/strict")
        for _, row in view.iterrows():
            key = row["Model"].lower().replace(" ", "_")
            for column, suffix in (("Precision", "precision"), ("Recall", "recall"), ("F1-Score", "f1")):
                if pd.notna(row[column]):
                    mlflow.log_metric(key + "_" + suffix, float(row[column]))
    print("Logged. View with: mlflow ui --backend-store-uri sqlite:///" + os.path.join(args.results, "mlflow.db"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict"); p.set_defaults(func=cmd_predict)
    p.add_argument("--data", default="data/emails.zip"); p.add_argument("--results", default="results")
    p.add_argument("--n", type=int, default=10000); p.add_argument("--with-hf", action="store_true")
    p.add_argument("--no-mask", action="store_true", help="run models on the raw text including header lines")
    for name, func in (("evaluate", cmd_evaluate), ("mlflow", cmd_mlflow)):
        q = sub.add_parser(name); q.set_defaults(func=func); q.add_argument("--results", default="results")
    args = parser.parse_args()
    args.func(args)
