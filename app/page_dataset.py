"""Screen 1 - Dataset Manager: statistics, distributions, filtering and samples."""
import json

import numpy as np
import plotly.express as px
import streamlit as st

from app.data import load_tables, stamp
from src.tools import paths

st.title("Dataset Manager")
st.caption("FiQA-2018 (BEIR) · https://github.com/beir-cellar/beir · Hugging Face: BeIR/fiqa")

loaded = load_tables(stamp())
if loaded is None:
    st.info("No data yet. Start the workflow on the Workflow Runner screen; Agent 1 downloads FiQA.")
    st.stop()
stage, docs, queries, qrels = loaded
st.write(f"Showing the **{stage}** tables.")

c = st.columns(4)  # four per row, so the numbers are not cut off in a narrow window
c[0].metric("Answers", f"{len(docs):,}")
c[1].metric("Queries", f"{len(queries):,}")
c[2].metric("Judgments", f"{len(qrels):,}")
c[3].metric("Words / answer", f"{docs['n_words'].mean():.1f}")

c = st.columns(4)
c[0].metric("Words / query", f"{queries['n_words'].mean():.1f}")
if paths.FEATURES_INFO.exists():
    f = json.loads(paths.FEATURES_INFO.read_text(encoding="utf-8"))
    if "term_counts" in f:
        c[1].metric("Vocabulary (terms)", f"{f['term_counts']['vocabulary_size']:,}")
        c[2].metric("Terms / answer (median)", f"{f['term_counts']['terms_per_doc_median']:.0f}")
    if "dense" in f:
        c[3].metric("Embedding dimensions", f["dense"]["shape"][1])

tab_dist, tab_docs, tab_queries, tab_out = st.tabs(["Distributions", "Answers", "Queries and judgments", "Outliers"])

with tab_dist:
    left, right = st.columns(2)
    log_x = left.toggle("Log scale for answer length", value=True)
    lengths = docs["n_words"].clip(lower=1)
    fig = px.histogram(x=np.log10(lengths) if log_x else lengths, nbins=60,
                       labels={"x": "log10(words)" if log_x else "words"}, title="Answer length")
    left.plotly_chart(fig, width="stretch")
    fig = px.histogram(queries, x="n_words", nbins=30, title="Query length (words)")
    right.plotly_chart(fig, width="stretch")

    split_counts = qrels.groupby("split")["query_id"].nunique().rename("queries").reset_index()
    left.plotly_chart(px.bar(split_counts, x="split", y="queries", title="Judged queries per split"),
                      width="stretch")
    per_q = qrels.groupby(["split", "query_id"]).size().rename("relevant").reset_index()
    right.plotly_chart(px.histogram(per_q, x="relevant", color="split", barmode="group",
                                    title="Relevant answers per query"), width="stretch")

with tab_docs:
    a, b, c3 = st.columns([2, 2, 1])
    text = a.text_input("Answer contains")
    lo, hi = b.slider("Word count", 0, int(docs["n_words"].max()), (0, int(docs["n_words"].max())))
    n = c3.number_input("Rows", 5, 500, 20)
    view = docs[(docs["n_words"] >= lo) & (docs["n_words"] <= hi)]
    if text:
        view = view[view["text"].str.contains(text, case=False, regex=False)]
    st.write(f"{len(view):,} answers match.")
    st.dataframe(view.head(int(n)).assign(text=lambda d: d["text"].str.slice(0, 300)),
                 width="stretch", hide_index=True)

with tab_queries:
    split = st.selectbox("Split", sorted(qrels["split"].unique()), index=0)
    qids = set(qrels.loc[qrels["split"] == split, "query_id"])
    qv = queries[queries["query_id"].isin(qids)]
    text = st.text_input("Query contains")
    if text:
        qv = qv[qv["text"].str.contains(text, case=False, regex=False)]
    st.dataframe(qv.head(200), width="stretch", hide_index=True)
    if len(qv):
        choice = st.selectbox("Show the relevant answers of", qv["query_id"] + " · " + qv["text"])
        qid = choice.split(" · ")[0]
        rel = qrels[qrels["query_id"] == qid].merge(docs, on="doc_id", how="left")
        for _, r in rel.iterrows():
            st.markdown(f"**{r['doc_id']}** ({r['n_words']} words)")
            st.write(str(r["text"])[:1200])

with tab_out:
    if paths.OUTLIER_CANDIDATES.exists():
        import pandas as pd
        cand = pd.read_parquet(paths.OUTLIER_CANDIDATES)
        info = json.loads(paths.OUTLIER_INFO.read_text(encoding="utf-8"))
        st.write(f"Method: {info['method']}")
        st.write(f"Status: **{info['status']}**")
        st.dataframe(cand["reason"].value_counts().rename("documents"), width="content")
        st.dataframe(cand.merge(docs[["doc_id", "text"]], on="doc_id").assign(
            text=lambda d: d["text"].str.slice(0, 200)).head(300), width="stretch", hide_index=True)
    else:
        st.info("Agent 4 has not run yet.")
