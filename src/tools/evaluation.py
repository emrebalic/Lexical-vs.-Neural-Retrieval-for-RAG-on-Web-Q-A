"""Agent 6 tools: evaluate the three rankings on the hold-out queries with the same measures."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from src import params
from src.tools import metrics, paths
from src.tools.common import load_json, measure, save_json


def eval_path(tag: str):
    return paths.WORKSPACE / f"06_evaluation_{tag}.json"


def per_query_path(tag: str):
    return paths.WORKSPACE / f"06_per_query_{tag}.parquet"


def load_run(tag: str, method: str, doc_ids: np.ndarray) -> dict[str, list[str]]:
    z = np.load(paths.RUNS_DIR / f"{tag}_{method}.npz", allow_pickle=True)
    return {q: list(doc_ids[r]) for q, r in zip(z["query_ids"], z["rows"])}


def change(new: float, old: float) -> dict:
    """Difference and relative change, so that no agent has to compute them."""
    return {"difference": round(new - old, 6),
            "relative change (%)": round(100 * (new / old - 1), 2) if old else None}


def cost_comparison(meta: dict, a: str, b: str) -> dict:
    """Time and memory of algorithm b against algorithm a, from the execution report."""
    out = {}
    for key in ("total_seconds", "peak_memory_mb"):
        va, vb = meta["algorithms"][a][key], meta["algorithms"][b][key]
        out[f"{key} difference ({b} - {a})"] = round(vb - va, 4)
        out[f"{key} ratio ({b} / {a})"] = round(vb / va, 2) if va else None
    return out


def evaluate_runs(tag: str = "main", ks: tuple = params.EVAL_KS, compare_with: str = "") -> dict:
    """Precision@k, MAP@100, NDCG@10, Recall@100 per method; agreement, Wilcoxon and cost per pair.

    compare_with names an earlier, evaluated run: the report then gives, per method in both runs,
    the change of every measure, of the time and of the memory against that run.
    """
    with measure() as m:
        meta = load_json(paths.RUNS_DIR / f"{tag}_meta.json")
        methods = list(meta["algorithms"])
        doc_ids = pd.read_parquet(paths.DOCS_2, columns=["doc_id"])["doc_id"].to_numpy()
        qrels_file = paths.QRELS_4 if meta["outliers_removed"] else paths.QRELS_2
        qrels = pd.read_parquet(qrels_file)
        qrels = qrels[qrels["split"] == meta["query_split"]]
        rel = {q: dict(zip(g["doc_id"], g["score"].astype(int))) for q, g in qrels.groupby("query_id")}
        runs = {mth: load_run(tag, mth, doc_ids) for mth in methods}
        queries = [q for q in runs[methods[0]] if q in rel]

        rows = []
        for mth in methods:
            for q in queries:
                ranked, r = runs[mth][q], rel[q]
                row = {"query_id": q, "method": mth}
                for k in ks:
                    row[f"P@{k}"] = metrics.precision_at_k(ranked, r, k)
                row[f"MAP@{params.RECALL_K}"] = metrics.average_precision(ranked, r, params.RECALL_K)
                row[f"NDCG@{params.NDCG_K}"] = metrics.ndcg_at_k(ranked, r, params.NDCG_K)
                row[f"Recall@{params.RECALL_K}"] = metrics.recall_at_k(ranked, r, params.RECALL_K)
                rows.append(row)
        per_query = pd.DataFrame(rows)
        per_query.to_parquet(per_query_path(tag), index=False)

        measures = [c for c in per_query.columns if c not in ("query_id", "method")]
        summary = per_query.groupby("method")[measures].mean().reindex(methods)

        ak = params.AGREEMENT_K
        ndcg = f"NDCG@{params.NDCG_K}"
        pairs = {}
        for a, b in combinations(methods, 2):
            ov = [metrics.overlap_at_k(runs[a][q], runs[b][q], ak) for q in queries]
            kt = [metrics.kendall_tau_common(runs[a][q], runs[b][q]) for q in queries]
            kt = [t for t in kt if t is not None]
            xa = per_query[per_query["method"] == a].set_index("query_id").loc[queries, ndcg]
            xb = per_query[per_query["method"] == b].set_index("query_id").loc[queries, ndcg]
            pairs[f"{a} vs {b}"] = {f"{ndcg} difference ({b} - {a})": float(summary.at[b, ndcg] - summary.at[a, ndcg]),
                                   f"{ndcg} relative change of {b} vs {a} (%)":
                                       float(100 * (summary.at[b, ndcg] / summary.at[a, ndcg] - 1)) if summary.at[a, ndcg] else None,
                                   f"overlap@{ak}": float(np.mean(ov)),
                                   f"kendall_tau_common@{params.TOP_K}": float(np.mean(kt)),
                                   "queries_with_tau": len(kt),
                                   f"wilcoxon_{ndcg}": metrics.wilcoxon(xa, xb),
                                   **cost_comparison(meta, a, b)}

    report = {
        "tag": tag, "query_split": meta["query_split"], "queries_evaluated": len(queries),
        "queries_without_relevant_docs": len(runs[methods[0]]) - len(queries),
        "outliers_removed": meta["outliers_removed"], "fraction": meta["fraction"],
        "measures": summary.round(4).to_dict(orient="index"),
        "best_by_measure": {c: summary[c].idxmax() for c in measures},
        "agreement_and_significance": pairs,
        "outputs": [str(eval_path(tag)), str(per_query_path(tag))],
        "seconds": m["seconds"],
    }
    if compare_with:
        report[f"change vs run '{compare_with}'"] = compare_runs(report, meta, compare_with)
    return save_json(eval_path(tag), report)


def compare_runs(report: dict, meta: dict, other_tag: str) -> dict:
    """Change of each measure, of the total time and of the peak memory, per method in both runs."""
    if not eval_path(other_tag).exists():
        return {"error": f"run '{other_tag}' has not been evaluated"}
    other = load_json(eval_path(other_tag))
    other_meta = load_json(paths.RUNS_DIR / f"{other_tag}_meta.json")
    out = {}
    for mth, values in report["measures"].items():
        if mth not in other["measures"]:
            continue
        out[mth] = {c: change(v, other["measures"][mth][c]) for c, v in values.items() if c in other["measures"][mth]}
        for key in ("total_seconds", "peak_memory_mb"):
            out[mth][key] = change(meta["algorithms"][mth][key], other_meta["algorithms"][mth][key])
    return out
