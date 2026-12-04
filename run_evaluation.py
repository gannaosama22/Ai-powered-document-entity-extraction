"""
ner_eval.py - scope-aware NER evaluation for the annotated Enron emails (v2).

Scoring raw model output against ground_truth.csv unfairly inflates false positives
because models also tag things the ground truth intentionally does not score:
  * system metadata header lines (Message-ID, Date, X-Folder, X-Origin, X-FileName ...)
  * pieces of emails / URLs / file names (e.g. "enron" inside phillip.allen@enron.com)
  * labels outside the label set being scored (DATE, MONEY ... or PRODUCT/REFERENCE)
  * Lotus Notes routing noise ("Phillip K Allen/HOU/ECT@ECT", "Scott Mills ->")
  * sub-word truncation from tokenizers ("Tim Bel", "John J Lavor")

Prediction format: DataFrame with columns document_id, start, end, label
(character offsets, end exclusive). Extra columns are ignored.
"""
import re
import pandas as pd

NAME_LABELS = ("PER", "ORG", "LOC", "MISC")
ALL_LABELS = NAME_LABELS + ("PRODUCT", "REFERENCE")
SCORED_LABELS = NAME_LABELS                       # default: the 4 CoNLL-style labels

META_PREFIXES = ("Message-ID", "Date:", "Mime-Version", "Content-Type",
                 "Content-Transfer", "X-Folder", "X-Origin", "X-FileName")

LABEL_MAP = {
    # spaCy (OntoNotes) raw labels
    "PERSON": "PER", "GPE": "LOC", "FAC": "LOC", "NORP": "MISC", "EVENT": "MISC",
    "LAW": "MISC", "LANGUAGE": "MISC", "WORK_OF_ART": "MISC",
    # already-benchmark labels (CoNLL-style B-/I- prefixes are stripped first)
    "PER": "PER", "ORG": "ORG", "LOC": "LOC", "MISC": "MISC",
    "PRODUCT": "PRODUCT", "REFERENCE": "REFERENCE",
}

NOTES_ROUTE = re.compile(r"/(?:HOU|NA|Corp|LON|EWS|SF)\b")
NOTES_REGION = re.compile(r"/(?:HOU|NA|Corp|LON|EWS|SF)(?:/[A-Za-z]+)?(?:@[A-Za-z]+)?")
HEADER_CUT = re.compile(r"\n\s*(?=X-\w+|cc:|To:|Subject:)")
ABBREV_END = re.compile(r"\b(?:Corp|Inc|Ltd|Co|Jr|Sr|St|Mt|Dr|Rd)\.$")


# ----------------------------------------------------------------- helpers
def _overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def meta_intervals(text):
    end = text.find("\n\n"); end = len(text) if end < 0 else end
    out, pos = [], 0
    for line in text[:end].split("\n"):
        if line.startswith(META_PREFIXES):
            out.append((pos, pos + len(line)))
        pos += len(line) + 1
    return out


def notes_intervals(text):
    return [m.span() for m in NOTES_REGION.finditer(text)]


def map_label(lbl):
    return LABEL_MAP.get(re.sub(r"^[BI]-", "", str(lbl)))


def snap_to_words(text, s, e):
    """Expand a span to whole words (repairs sub-word truncation: 'Tim Bel' -> 'Tim Belden')."""
    while s > 0 and text[s - 1].isalnum() and text[s].isalnum():
        s -= 1
    while e < len(text) and text[e].isalnum() and text[e - 1].isalnum():
        e += 1
    return s, e


def trim_span(text, s, e):
    while s < e and (text[s].isspace() or text[s] in "\"'(<"):
        s += 1
    while e > s:
        c = text[e - 1]
        if c.isspace() or c in ",;:!?\"')>":
            e -= 1
        elif c == "." and not ABBREV_END.search(text[s:e]):
            e -= 1
        else:
            break
    return s, e


def normalize_notes(text, s, e):
    """'Phillip K Allen/HOU/ECT@ECT' -> 'Phillip K Allen'; 'Scott Mills ->' -> 'Scott Mills';
    'Keith Holst\\nX-cc' -> 'Keith Holst'."""
    m = NOTES_ROUTE.search(text[s:e])
    if m: e = s + m.start()
    m = HEADER_CUT.search(text[s:e])
    if m: e = s + m.start()
    while e > s and (text[e - 1].isspace() or text[e - 1] in "->/"):
        e -= 1
    return s, e


def merge_adjacent_fragments(text, items):
    """items: list of (s, e, label) for one doc. Merge same-label spans separated by one space."""
    items = sorted(items); out = []
    for s, e, l in items:
        if out and out[-1][2] == l and 0 <= s - out[-1][1] <= 1 and "\n" not in text[out[-1][1]:s]:
            out[-1] = (out[-1][0], e, l)
        else:
            out.append((s, e, l))
    return out


# --------------------------------------------------------------- preparation
def prepare_predictions(docs, gt, preds, scored_labels=SCORED_LABELS, ignore_metadata=True,
                        ignore_unscored_overlap=True, trim=True, normalize_notes_noise=True,
                        snap=False, merge=False):
    """Map labels, repair spans and drop out-of-scope predictions.
    Returns (kept, ignored) DataFrames."""
    scored = set(scored_labels)
    text_by_id = dict(zip(docs.document_id, docs.text))
    gt_by_id = {d: g for d, g in gt.groupby("document_id")}
    kept, ignored = [], []
    per_doc = {}
    for r in preds[preds.document_id.isin(text_by_id)].itertuples():
        text = text_by_id[r.document_id]
        lab = map_label(r.label)
        if lab is None or lab not in scored:
            ignored.append((r.document_id, r.start, r.end, str(r.label), "out_of_scope_label")); continue
        s, e = r.start, r.end
        is_name = lab in NAME_LABELS
        if snap and is_name: s, e = snap_to_words(text, s, e)
        if trim: s, e = trim_span(text, s, e)
        if normalize_notes_noise and is_name:
            if any(ns <= s and e <= ne for ns, ne in notes_intervals(text)):
                ignored.append((r.document_id, s, e, lab, "notes_routing_code")); continue
            s, e = normalize_notes(text, s, e)
        if s >= e: continue
        if ignore_metadata and any(_overlap((s, e), m) for m in meta_intervals(text)):
            ignored.append((r.document_id, s, e, lab, "metadata_header")); continue
        if ignore_unscored_overlap and r.document_id in gt_by_id:
            g = gt_by_id[r.document_id]
            hit_sc = (g.label.isin(scored) & (g.start < e) & (s < g.end)).any()
            hit_un = (~g.label.isin(scored) & (g.start < e) & (s < g.end)).any()
            if hit_un and not hit_sc:
                ignored.append((r.document_id, s, e, lab, "unscored_gt_span")); continue
        per_doc.setdefault(r.document_id, []).append((s, e, lab))
    for d, items in per_doc.items():
        if merge:
            nm = [i for i in items if i[2] in NAME_LABELS]; ot = [i for i in items if i[2] not in NAME_LABELS]
            items = merge_adjacent_fragments(text_by_id[d], nm) + ot
        for s, e, l in set(items): kept.append((d, s, e, l))
    cols = ["document_id", "start", "end", "label"]
    return (pd.DataFrame(kept, columns=cols), pd.DataFrame(ignored, columns=cols + ["reason"]))


# ------------------------------------------------------------------ scoring
def _match(g_doc, p_doc, mode):
    pairs = []
    for gi, g in enumerate(g_doc):
        for pi, p in enumerate(p_doc):
            ok = ((g[0], g[1], g[2]) == (p[0], p[1], p[2]) if mode == "strict"
                  else (g[2] == p[2] and _overlap(g, p)) if mode == "lenient" else _overlap(g, p))
            if ok:
                inter = min(g[1], p[1]) - max(g[0], p[0]); union = max(g[1], p[1]) - min(g[0], p[0])
                pairs.append((-inter / union, gi, pi))
    pairs.sort(); ug, up, m = set(), set(), []
    for _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi); up.add(pi); m.append((gi, pi))
    return m


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def evaluate(docs, gt, preds, model_name="model", scored_labels=SCORED_LABELS, **prep_kwargs):
    """Strict (exact span+label) and lenient (overlap+label) P/R/F1, per-label table,
    strict-error breakdown and the list of ignored predictions."""
    scored = tuple(scored_labels)
    gts = gt[gt.label.isin(scored)]
    kept, ignored = prepare_predictions(docs, gt, preds, scored, **prep_kwargs)
    G = {d: [(r.start, r.end, r.label) for r in g.itertuples()] for d, g in gts.groupby("document_id")}
    P = {d: [(r.start, r.end, r.label) for r in g.itertuples()] for d, g in kept.groupby("document_id")}
    tot = {m: [0, 0, 0] for m in ("strict", "lenient")}
    pl = {l: {m: [0, 0, 0] for m in ("strict", "lenient")} for l in scored}
    bd = dict(FP_boundary=0, FP_wrong_label=0, FP_spurious=0, FN_boundary=0, FN_wrong_label=0, FN_missed=0)
    for d in docs.document_id:
        g, p = G.get(d, []), P.get(d, [])
        for mode in ("strict", "lenient"):
            m = _match(g, p, mode); mg, mp = {a for a, _ in m}, {b for _, b in m}
            tot[mode][0] += len(m); tot[mode][1] += len(p) - len(m); tot[mode][2] += len(g) - len(m)
            for l in scored:
                pl[l][mode][0] += sum(1 for a, _ in m if g[a][2] == l)
                pl[l][mode][1] += sum(1 for i, x in enumerate(p) if i not in mp and x[2] == l)
                pl[l][mode][2] += sum(1 for i, x in enumerate(g) if i not in mg and x[2] == l)
            if mode == "strict":
                lm = _match(g, p, "lenient"); sp = _match(g, p, "span")
                lg, lp = {a for a, _ in lm}, {b for _, b in lm}; sg, spp = {a for a, _ in sp}, {b for _, b in sp}
                for i in range(len(p)):
                    if i in mp: continue
                    bd["FP_boundary" if i in lp else "FP_wrong_label" if i in spp else "FP_spurious"] += 1
                for i in range(len(g)):
                    if i in mg: continue
                    bd["FN_boundary" if i in lg else "FN_wrong_label" if i in sg else "FN_missed"] += 1
    rows = []
    for mode in ("strict", "lenient"):
        tp, fp, fn = tot[mode]; p, r, f = _prf(tp, fp, fn)
        rows.append(dict(Model=model_name, Mode=mode, TP=tp, FP=fp, FN=fn,
                         Precision=round(p, 4), Recall=round(r, 4), **{"F1-Score": round(f, 4)}))
    lrows = []
    for l in scored:
        for mode in ("strict", "lenient"):
            tp, fp, fn = pl[l][mode]; p, r, f = _prf(tp, fp, fn)
            lrows.append(dict(Model=model_name, Label=l, Mode=mode, TP=tp, FP=fp, FN=fn,
                              Precision=round(p, 4), Recall=round(r, 4), **{"F1-Score": round(f, 4)}))
    return dict(summary=pd.DataFrame(rows), per_label=pd.DataFrame(lrows),
                errors=pd.Series(bd, name=model_name),
                ignored=ignored.reason.value_counts().rename(model_name) if len(ignored) else pd.Series(dtype=int, name=model_name),
                kept=kept)


# =====================================================================
#                              RUNNER
# =====================================================================
import os

DATA_DIR = "project_results"   # <-- folder that holds the CSV files below (change if yours differs)
OUT_DIR = DATA_DIR             # where evaluation_summary.csv / evaluation_per_label.csv are written

FILES = dict(docs="annotation_documents.csv", gt="ground_truth.csv",
             spaCy="spacy_predictions.csv", HF="huggingface_predictions.csv",
             RB="rule_based_predictions.csv")

# name -> (prediction file key, labels it is scored on, repair spans to whole words?)
MODELS = {
    "spaCy":        ("spaCy", NAME_LABELS,               True),
    "Hugging Face": ("HF",    NAME_LABELS,               True),
    "Rule-based":   ("RB",    ("PRODUCT", "REFERENCE"),  False),
}
NAIVE = dict(ignore_metadata=False, ignore_unscored_overlap=False, trim=False,
             normalize_notes_noise=False)


def _find(name):
    for d in (DATA_DIR, "."):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"'{name}' not found in '{DATA_DIR}' or the current folder ({os.getcwd()}). "
                            f"Set DATA_DIR at the top of this cell to the folder that contains it.")


def run_all():
    docs = pd.read_csv(_find(FILES["docs"]), keep_default_na=False)
    gt = pd.read_csv(_find(FILES["gt"]), keep_default_na=False)
    ids = set(docs.document_id)          # predictions may cover thousands of docs; GT covers these only
    summ, per_label, errs = [], [], []
    for name, (key, labels, snap) in MODELS.items():
        p = pd.read_csv(_find(FILES[key]), keep_default_na=False)
        p = p[p.document_id.isin(ids)][["document_id", "start", "end", "label"]]
        a = evaluate(docs, gt, p, name, scored_labels=labels, **NAIVE)
        b = evaluate(docs, gt, p, name, scored_labels=labels, snap=snap)
        summ.append(pd.concat([a["summary"].assign(Scoring="naive"), b["summary"].assign(Scoring="fixed")]))
        per_label.append(b["per_label"]); errs.append(b["errors"])
        print(f"{name}: out-of-scope predictions ignored -> {b['ignored'].to_dict()}")
    summary = pd.concat(summ)[["Model", "Scoring", "Mode", "TP", "FP", "FN", "Precision", "Recall", "F1-Score"]]
    per_label = pd.concat(per_label)
    os.makedirs(OUT_DIR, exist_ok=True)
    summary.to_csv(os.path.join(OUT_DIR, "evaluation_summary.csv"), index=False)
    per_label.to_csv(os.path.join(OUT_DIR, "evaluation_per_label.csv"), index=False)
    return summary.reset_index(drop=True), per_label.reset_index(drop=True), pd.concat(errs, axis=1)


summary, per_label_table, error_breakdown = run_all()
try:
    display(summary); display(per_label_table[per_label_table.Mode == "strict"]); display(error_breakdown)
except NameError:                       # plain python (no notebook)
    print(summary.to_string(index=False)); print(error_breakdown.to_string())
