"""
evaluation.py - scope-aware NER evaluation for the annotated Enron emails (original ner_eval v2 logic, unchanged).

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


# ======================================================================
# Additions (new): reusable runner + error examples. Everything above is
# the original ner_eval logic, copied unchanged.
# ======================================================================
import os

# Which prediction file is scored on which labels, and whether spans are
# repaired to whole words ("fixed" scoring). Same settings as the notebook.
MODELS = {
    "spaCy":        ("spacy_predictions.csv",       NAME_LABELS,              True),
    "Hugging Face": ("huggingface_predictions.csv", NAME_LABELS,              True),
    "Rule-based":   ("rule_based_predictions.csv",  ("PRODUCT", "REFERENCE"), False),
}
# "naive" = raw model output; "fixed" = scope-aware scoring (see module docstring).
NAIVE = dict(ignore_metadata=False, ignore_unscored_overlap=False, trim=False,
             normalize_notes_noise=False)


def error_examples(docs, gt, preds, model_name, scored_labels, snap):
    """List every strict False Positive / False Negative with its text (for error analysis)."""
    kept, _ = prepare_predictions(docs, gt, preds, scored_labels, snap=snap)
    gts = gt[gt.label.isin(scored_labels)]
    text_by_id = dict(zip(docs.document_id, docs.text))
    rows = []
    for doc_id in docs.document_id:
        g = [(r.start, r.end, r.label) for r in gts[gts.document_id == doc_id].itertuples()]
        p = [(r.start, r.end, r.label) for r in kept[kept.document_id == doc_id].itertuples()]
        matched = _match(g, p, "strict")
        matched_g = {a for a, _ in matched}
        matched_p = {b for _, b in matched}
        text = text_by_id[doc_id]
        for i, (s, e, lab) in enumerate(p):
            if i not in matched_p:
                rows.append((model_name, "False Positive", doc_id, s, e, lab, text[s:e]))
        for i, (s, e, lab) in enumerate(g):
            if i not in matched_g:
                rows.append((model_name, "False Negative", doc_id, s, e, lab, text[s:e]))
    return pd.DataFrame(rows, columns=["Model", "Error", "document_id", "start", "end", "label", "text"])


def run_evaluation(results_dir, save=True):
    """Evaluate all prediction files in results_dir against ground_truth.csv.

    Needs in results_dir: annotation_documents.csv, ground_truth.csv and the
    *_predictions.csv files. Returns a dict of DataFrames (and saves CSVs).
    Raises FileNotFoundError with a clear message if something is missing.
    """
    def path(name):
        full = os.path.join(results_dir, name)
        if not os.path.exists(full):
            raise FileNotFoundError("Missing file: " + full)
        return full

    docs = pd.read_csv(path("annotation_documents.csv"), keep_default_na=False)
    gt = pd.read_csv(path("ground_truth.csv"), keep_default_na=False)
    if len(gt) == 0:
        raise ValueError("ground_truth.csv is empty. Annotate documents first; "
                         "predictions must never be used as ground truth.")
    ids = set(docs.document_id)   # predictions cover many docs, ground truth covers the reviewed ones

    summaries, per_label, breakdowns, examples = [], [], [], []
    for name, (file_name, labels, snap) in MODELS.items():
        preds = pd.read_csv(path(file_name), keep_default_na=False)
        preds = preds[preds.document_id.isin(ids)][["document_id", "start", "end", "label"]]
        naive = evaluate(docs, gt, preds, name, scored_labels=labels, **NAIVE)
        fixed = evaluate(docs, gt, preds, name, scored_labels=labels, snap=snap)
        summaries.append(pd.concat([naive["summary"].assign(Scoring="naive"),
                                    fixed["summary"].assign(Scoring="fixed")]))
        per_label.append(fixed["per_label"])
        breakdowns.append(fixed["errors"])
        examples.append(error_examples(docs, gt, preds, name, labels, snap))

    result = {
        "summary": pd.concat(summaries)[["Model", "Scoring", "Mode", "TP", "FP", "FN",
                                         "Precision", "Recall", "F1-Score"]],
        "per_label": pd.concat(per_label),
        "error_breakdown": pd.concat(breakdowns, axis=1),
        "error_examples": pd.concat(examples, ignore_index=True),
    }
    if save:
        result["summary"].to_csv(os.path.join(results_dir, "evaluation_summary.csv"), index=False)
        result["per_label"].to_csv(os.path.join(results_dir, "evaluation_per_label.csv"), index=False)
        result["error_breakdown"].to_csv(os.path.join(results_dir, "evaluation_error_breakdown.csv"))
        result["error_examples"].to_csv(os.path.join(results_dir, "evaluation_error_examples.csv"), index=False)
    return result
