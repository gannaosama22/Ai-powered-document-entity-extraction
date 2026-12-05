"""Charts and text highlighting for the website (Altair charts ship with Streamlit)."""
import html
import altair as alt
import pandas as pd

LABEL_COLORS = {"PER": "#c2410c", "ORG": "#1d4ed8", "LOC": "#15803d", "DATE": "#7c3aed",
                "PRODUCT": "#0e7490", "REFERENCE": "#b91c1c", "MISC": "#6b7280"}
LABEL_NAMES = {"PER": "Person", "ORG": "Organization", "LOC": "Location", "DATE": "Date",
               "PRODUCT": "Product", "REFERENCE": "Reference Number", "MISC": "Miscellaneous"}


def _color_scale():
    return alt.Scale(domain=list(LABEL_COLORS), range=list(LABEL_COLORS.values()))


def entity_distribution_chart(entities_df):
    counts = entities_df.groupby("label").size().reset_index(name="count")
    return (alt.Chart(counts).mark_bar().encode(
        x=alt.X("label:N", title="Entity category", sort="-y"), y=alt.Y("count:Q", title="Entities"),
        color=alt.Color("label:N", scale=_color_scale(), legend=None),
        tooltip=["label", "count"]).properties(height=280))


def model_comparison_chart(entities_df):
    counts = entities_df.groupby(["source", "label"]).size().reset_index(name="count")
    return (alt.Chart(counts).mark_bar().encode(
        x=alt.X("label:N", title="Entity category"), y=alt.Y("count:Q", title="Entities"),
        xOffset="source:N", color=alt.Color("source:N", title="Source"),
        tooltip=["source", "label", "count"]).properties(height=280))


def metrics_chart(summary_df):
    """Grouped bars of Precision / Recall / F1 per model (values already 0-1)."""
    long = summary_df.melt(id_vars=["Model"], value_vars=["Precision", "Recall", "F1-Score"],
                           var_name="Metric", value_name="Value")
    return (alt.Chart(long).mark_bar().encode(
        x=alt.X("Model:N", title=None), y=alt.Y("Value:Q", scale=alt.Scale(domain=[0, 1])),
        xOffset="Metric:N", color="Metric:N", tooltip=["Model", "Metric", "Value"]).properties(height=300))


def highlight_html(text, entities, source=None):
    """Return HTML where entity spans are colored. Overlaps: the first (leftmost) span wins."""
    spans = [e for e in entities if source is None or e["source"] == source]
    spans.sort(key=lambda e: (e["start"], -(e["end"] - e["start"])))
    parts, position = [], 0
    for e in spans:
        if e["start"] < position:
            continue
        parts.append(html.escape(text[position:e["start"]]))
        color = LABEL_COLORS.get(e["label"], "#6b7280")
        parts.append('<mark style="background:%s22;border-bottom:2px solid %s;padding:0 2px;border-radius:2px">%s'
                     '<sub style="font-size:0.65em;color:%s;margin-left:3px">%s</sub></mark>'
                     % (color, color, html.escape(text[e["start"]:e["end"]]), color, e["label"]))
        position = e["end"]
    parts.append(html.escape(text[position:]))
    return '<div style="white-space:pre-wrap;line-height:1.8;font-size:0.95rem">' + "".join(parts) + "</div>"
