"""Screen 3 - Results & Analysis: measures side by side, top results, charts, export."""
import json

import matplotlib
import pandas as pd
import plotly.express as px
import streamlit as st

from app.data import available_runs, latest_llm_log, load_eval, load_meta, load_per_query, load_run, load_tables, stamp
from src.config import RESULTS_DIR
from src.tools import paths

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAMES = {"tfidf": "TF-IDF", "bm25": "BM25", "dense": "Dense (MiniLM)"}

st.title("Results & Analysis")
runs = available_runs()
if not runs:
    st.info("No evaluated run yet. Run the workflow first.")
    st.stop()
tag = st.selectbox("Run", runs, index=runs.index("main") if "main" in runs else 0)
ev, meta = load_eval(tag), load_meta(tag)
# measure names follow src/params.py at evaluation time (NDCG@10, overlap@10, ...); read them from the run
NDCG = next(m for m in next(iter(ev["measures"].values())) if m.startswith("NDCG@"))
run_stamp = (paths.WORKSPACE / f"06_evaluation_{tag}.json").stat().st_mtime

st.caption(f"{ev['queries_evaluated']} {ev['query_split']} queries · {meta['documents']:,} documents "
           f"(fraction {meta['fraction']}) · outliers removed: {meta['outliers_removed']}")

measures = pd.DataFrame(ev["measures"]).rename(columns=NAMES)
algos = pd.DataFrame({NAMES[m]: {"index s": a["index_seconds"], "search s": a["search_seconds"],
                                 "total s": a["total_seconds"], "peak MB": a["peak_memory_mb"],
                                 "parameters": json.dumps(a["parameters"])}
                      for m, a in meta["algorithms"].items()}).T.astype(  # one row per algorithm
    {"index s": float, "search s": float, "total s": float, "peak MB": float})

tab_m, tab_q, tab_a, tab_llm, tab_x = st.tabs(
    ["Measures", "Top results per query", "Agreement and significance", "LLM usage", "Export"])

with tab_m:
    st.subheader("Quality (mean over queries)")
    st.dataframe(measures.style.highlight_max(axis=1, props="background-color: #c8e6c9; color: #000000; font-weight: bold")
                 .format("{:.4f}"), width="stretch")
    long = measures.reset_index(names="measure").melt(id_vars="measure", var_name="algorithm", value_name="value")
    st.plotly_chart(px.bar(long, x="measure", y="value", color="algorithm", barmode="group"), width="stretch")
    st.subheader("Runtime and memory")
    st.dataframe(algos, width="stretch")
    rt = algos[["index s", "search s"]].astype(float).reset_index(names="algorithm")
    st.plotly_chart(px.bar(rt, x="algorithm", y=["index s", "search s"], title="Runtime (s)"), width="stretch")
    pq = load_per_query(tag, run_stamp).replace({"method": NAMES})
    st.plotly_chart(px.box(pq, x="method", y=NDCG, points=False, title=f"Per-query {NDCG}"), width="stretch")

with tab_q:
    loaded = load_tables(stamp())
    _, docs, queries, _ = loaded
    qrels = pd.read_parquet(paths.QRELS_4 if meta["outliers_removed"] else paths.QRELS_2)
    rel = qrels.groupby("query_id")["doc_id"].apply(set).to_dict()
    qids = list(load_run(tag, list(meta["algorithms"])[0], run_stamp)[0])
    qtext = queries.set_index("query_id")["text"]
    choice = st.selectbox("Query", qids, format_func=lambda q: f"{q} · {qtext.get(q, '')}")
    k = st.slider("Results", 1, 10, 5)
    doc_ids = docs["doc_id"].to_numpy()
    text_of = docs.set_index("doc_id")["text"]
    st.write(f"Relevant answers: {len(rel.get(choice, ()))}")
    cols = st.columns(len(meta["algorithms"]))
    for col, m in zip(cols, meta["algorithms"]):
        q_ids, rows, scores = load_run(tag, m, run_stamp)
        i = list(q_ids).index(choice)
        col.markdown(f"#### {NAMES[m]}")
        ndcg = pq[(pq["method"] == NAMES[m]) & (pq["query_id"] == choice)][NDCG]
        if len(ndcg):
            col.caption(f"{NDCG} = {ndcg.iloc[0]:.3f}")
        for r in range(k):
            d = doc_ids[rows[i, r]]
            mark = "✅" if d in rel.get(choice, ()) else "▫️"
            col.markdown(f"{mark} **{r + 1}.** `{d}` · score {scores[i, r]:.3f}")
            col.caption(str(text_of.get(d, ""))[:300])

with tab_a:
    rows = []
    for pair, v in ev["agreement_and_significance"].items():
        # the evaluation tool names the difference columns after the pair; one row per pair needs common names
        w = next(val for key, val in v.items() if key.startswith("wilcoxon"))
        diff = next(val for key, val in v.items() if key.startswith(f"{NDCG} difference"))
        rel = next(val for key, val in v.items() if key.startswith(f"{NDCG} relative change"))
        a, b = (NAMES[m] for m in pair.split(" vs "))
        overlap = next(key for key in v if key.startswith("overlap@"))
        tau = next(key for key in v if key.startswith("kendall_tau_common@"))
        rows.append({"pair (A vs B)": f"{a} vs {b}", f"{NDCG} B - A": diff, "relative change of B vs A (%)": rel,
                     overlap: v[overlap], f"Kendall tau (common top-{tau.split('@')[1]})": v[tau],
                     "queries with tau": v["queries_with_tau"], "Wilcoxon statistic": w["statistic"],
                     "Wilcoxon p": "< 1e-6" if w["p_value"] < 1e-6 else f"{w['p_value']:.2g}",
                     "significant (p<0.05)": w["p_value"] < 0.05})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("overlap@10: share of the top-10 that both methods return. Kendall tau: order agreement "
               "on the documents both top-100 lists contain. Wilcoxon: paired signed-rank test on per-query " + NDCG + ".")

with tab_llm:
    calls = latest_llm_log()
    if calls:
        df = pd.DataFrame(calls)
        by = df.groupby("agent").agg(calls=("n", "count"), seconds=("seconds", "sum"),
                                     input_tokens=("input_tokens", "sum"), output_tokens=("output_tokens", "sum"))
        st.dataframe(by, width="stretch")
        st.plotly_chart(px.bar(by.reset_index(), x="agent", y="seconds", title="LLM time per agent (s)"),
                        width="stretch")
    else:
        st.info("No LLM calls logged yet.")


def save_figures(tag: str) -> list[str]:
    out = RESULTS_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    files = []
    ax = measures.plot.bar(figsize=(8, 4), rot=0)
    ax.set_ylabel("score")
    ax.set_title(f"Ranking quality ({tag})")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    files.append(out / f"{tag}_measures.png")
    plt.savefig(files[-1], dpi=150)
    plt.close()
    ax = algos[["index s", "search s"]].astype(float).plot.bar(stacked=True, figsize=(6, 4), rot=0)
    ax.set_ylabel("seconds")
    ax.set_title(f"Runtime ({tag})")
    plt.tight_layout()
    files.append(out / f"{tag}_runtime.png")
    plt.savefig(files[-1], dpi=150)
    plt.close()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([pq.loc[pq["method"] == m, NDCG] for m in measures.columns], tick_labels=list(measures.columns))
    ax.set_ylabel(NDCG)
    ax.set_title(f"Per-query {NDCG} ({tag})")
    plt.tight_layout()
    files.append(out / f"{tag}_ndcg_box.png")
    plt.savefig(files[-1], dpi=150)
    plt.close()
    measures.to_csv(RESULTS_DIR / f"{tag}_measures.csv")
    algos.to_csv(RESULTS_DIR / f"{tag}_runtime.csv")
    files += [RESULTS_DIR / f"{tag}_measures.csv", RESULTS_DIR / f"{tag}_runtime.csv"]
    return [str(f) for f in files]


with tab_x:
    st.download_button("Measures (CSV)", measures.to_csv().encode(), f"{tag}_measures.csv", "text/csv")
    st.download_button("Runtime and memory (CSV)", algos.to_csv().encode(), f"{tag}_runtime.csv", "text/csv")
    st.download_button("Per-query results (CSV)", pq.to_csv(index=False).encode(), f"{tag}_per_query.csv", "text/csv")
    st.download_button("Full evaluation (JSON)", json.dumps(ev, indent=2).encode(), f"{tag}_evaluation.json",
                       "application/json")
    if st.button("Save charts and tables for the report"):
        for f in save_figures(tag):
            st.write(f"Saved `{f}`")
