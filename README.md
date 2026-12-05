# AI-Powered Document Entity Extraction System

Extracts **Person, Organization, Location, Date, Product and Reference Number** entities from emails and
business documents, compares **spaCy (traditional NLP + rules)** with **Hugging Face `dslim/bert-base-NER`**,
evaluates both against human annotations, and shows everything in a Streamlit website.

## Install and run
```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt                       # also installs en_core_web_sm
streamlit run app.py
```
The first run with the Hugging Face model needs internet (about 400 MB download, cached afterwards).
Without internet or without `torch`, the website still works with spaCy + rules and shows a clear warning.
Everything runs on CPU; a GPU is used automatically if PyTorch sees one.

## Structure
```
app.py                 Streamlit website (interface only)
pipeline.py            extract_entities(): the single function the website calls
preprocessing.py       header masking (used by NER) + demo preprocessing (display only)
normalization.py       dates -> ISO, references -> upper case, product synonyms
traditional_ner.py     spaCy NER + PhraseMatcher (PRODUCT) + regex (REFERENCE, DATE)
transformer_ner.py     Hugging Face token-classification pipeline
evaluation.py          original ner_eval logic (strict/lenient, naive/fixed) + runner + error examples
visualization.py       charts and entity highlighting
main.py                batch commands: predict, evaluate, mlflow
tests/test_project.py  unit tests (python -m pytest tests)
data/                  put emails.zip here
results/               predictions, annotation files, evaluation CSVs
```

## Batch workflow (your Enron dataset)
```bash
python main.py predict --data data/emails.zip --results results --with-hf   # slow on CPU
# annotate results/annotation_documents.csv by hand -> fill results/ground_truth.csv
python main.py evaluate --results results
python main.py mlflow   --results results && mlflow ui --backend-store-uri sqlite:///results/mlflow.db
```
To reuse results you already have, copy `annotation_documents.csv`, `ground_truth.csv` and the three
`*_predictions.csv` files into `results/` (or set the `RESULTS_DIR` environment variable), then open the
**Evaluation** page and click *Re-run evaluation*.

## How the website talks to the NLP code
`app.py` calls `pipeline.extract_entities(text, model_choice, mask_headers)`. That function validates the text,
masks header lines (same length), runs spaCy, the Hugging Face model and the rules, normalizes each entity and
returns a list of dictionaries (`text, label, start, end, score, source, normalized`) plus timings and warnings.
The app only formats that list. There are no stored or invented predictions anywhere.

## Example
Input: `John Smith works at Microsoft in New York on January 15, 2025. Reference number INV-2025-104.`

Output measured with spaCy + rules (Hugging Face adds its own PER/ORG/LOC rows when the model is available):

| Entity | Label | Normalized | Found by |
|---|---|---|---|
| John Smith | PER | John Smith | spaCy |
| Microsoft | ORG | Microsoft | spaCy |
| New York | LOC | New York | spaCy |
| January 15, 2025 | DATE | 2025-01-15 | spaCy, Rule-based |
| INV-2025-104 | REFERENCE | INV-2025-104 | Rule-based |

## Design decisions
- **Not used on purpose:** lowercasing, stop-word removal, stemming, lemmatization. NER relies on capital letters
  and whole names; these steps would destroy that information and shift character positions. They are only
  shown on the *Preprocessing* page for teaching.
- **Used:** header masking (blank system lines, length unchanged), tokenization (inside spaCy), entity normalization.
- **Not evaluated:** DATE (the ground truth contains no DATE annotations). Normalization quality is also unmeasured.
- Evaluation numbers are only what `evaluation.py` computes from your CSV files. Ground truth comes from human
  annotation; model predictions are never used as ground truth.

## Known limitations
- Slash dates such as `01/02/2025` are read month-first (US style).
- The Hugging Face model has no DATE, PRODUCT or REFERENCE labels.
- The product list is small and energy-specific; reference rules cover common patterns only.
- Predictions regenerated with header masking will differ from older, unmasked runs; compare both before drawing conclusions.
