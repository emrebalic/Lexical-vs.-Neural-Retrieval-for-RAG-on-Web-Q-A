"""Performance analysis for the report (Section 4 of the assignment).

    .venv\\Scripts\\python -m experiments.performance quick     # k, BM25 grid, outliers, LLM usage
    .venv\\Scripts\\python -m experiments.performance scaling   # all steps on 10 / 50 / 100% of the corpus
    .venv\\Scripts\\python -m experiments.performance figures   # charts from the saved tables

Every number comes from the tools in src/tools; results go to experiments/results/.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from src import params
from src.config import LOG_DIR, RESULTS_DIR, WORKSPACE
from src.tools import evaluation, features, filtering, metrics, outliers, paths, retrieval, transform
from src.tools.common import load_json, save_json

FIG = RESULTS_DIR / "figures"
NAMES = {"tfidf": "TF-IDF", "bm25": "BM25", "dense": "Dense"}
KS = (1, 3, 5, 10, 20, 50, 100)
K1S = (0.5, 0.9, 1.2, 1.5, 2.0)
BS = (0.2, 0.4, 0.6, 0.75, 0.9)
FRACTIONS = (0.1, 0.5, 1.0)


def _qrels(meta: dict) -> dict:
    q = pd.read_parquet(paths.QRELS_4 if meta["outliers_removed"] else paths.QRELS_2)
    q = q[q["split"] == meta["query_split"]]
    return {qid: dict(zip(g["doc_id"], g["score"].astype(int))) for qid, g in q.groupby("query_id")}


# ---------------------------------------------------------------- effect of k
def k_effect(tag: str = "main") -> pd.DataFrame:
    meta = load_json(paths.RUNS_DIR / f"{tag}_meta.json")
    doc_ids = pd.read_parquet(paths.DOCS_2, columns=["doc_id"])["doc_id"].to_numpy()
    rel = _qrels(meta)
    rows = []
    for m in meta["algorithms"]:
        run = evaluation.load_run(tag, m, doc_ids)
        qs = [q for q in run if q in rel]
        for k in KS:
            rows.append({"algorithm": NAMES[m], "k": k,
                         "P@k": np.mean([metrics.precision_at_k(run[q], rel[q], k) for q in qs]),
                         "NDCG@k": np.mean([metrics.ndcg_at_k(run[q], rel[q], k) for q in qs]),
                         "Recall@k": np.mean([metrics.recall_at_k(run[q], rel[q], k) for q in qs])})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "k_effect.csv", index=False)
    return df


# ---------------------------------------------------------------- BM25 k1 / b
def bm25_grid() -> pd.DataFrame:
    """Tune k1, b on the dev queries; the best pair is then evaluated on the test queries."""
    rows = []
    for k1 in K1S:
        for b in BS:
            tag = f"grid_dev_{k1}_{b}"
            retrieval.run_algorithms(["bm25"], k1=k1, b=b, query_split="dev", tag=tag, use_outlier_mask=False)
            ev = evaluation.evaluate_runs(tag)
            rows.append({"k1": k1, "b": b, **ev["measures"]["bm25"]})
            for f in paths.RUNS_DIR.glob(f"{tag}*"):
                f.unlink()
            for f in WORKSPACE.glob(f"06_*_{tag}.*"):
                f.unlink()
    df = pd.DataFrame(rows)
    best = df.loc[df["NDCG@10"].idxmax()]
    retrieval.run_algorithms(["bm25"], k1=best["k1"], b=best["b"], tag="bm25_tuned", use_outlier_mask=False)
    tuned = evaluation.evaluate_runs("bm25_tuned")["measures"]["bm25"]
    default = load_json(WORKSPACE / "06_evaluation_main.json")["measures"]["bm25"]
    df.to_csv(RESULTS_DIR / "bm25_grid_dev.csv", index=False)
    save_json(RESULTS_DIR / "bm25_tuning.json", {
        "grid_on": "dev queries (500)", "best_k1": best["k1"], "best_b": best["b"],
        "best_dev_ndcg10": best["NDCG@10"],
        "test_default": {"k1": params.BM25_K1, "b": params.BM25_B, **default},
        "test_tuned": {"k1": best["k1"], "b": best["b"], **tuned}})
    return df


# ---------------------------------------------------------------- outlier removal
def outlier_effect() -> pd.DataFrame:
    """All three algorithms with and without outlier removal (then the workspace is restored)."""
    outliers.detect_outliers()
    rows, per_query = [], {}
    for removed in (False, True):
        outliers.apply_outlier_decision(remove=removed)
        tag = "outliers_removed" if removed else "outliers_kept"
        run = retrieval.run_algorithms(tag=tag, use_outlier_mask=True)
        ev = evaluation.evaluate_runs(tag)
        per_query[removed] = pd.read_parquet(evaluation.per_query_path(tag))
        for m, v in ev["measures"].items():
            a = run["algorithms"][m]
            rows.append({"outliers_removed": removed, "algorithm": NAMES[m], "documents": run["documents"],
                         "queries_evaluated": ev["queries_evaluated"], **v,
                         "total_seconds": a["total_seconds"], "peak_memory_mb": a["peak_memory_mb"]})
    outliers.apply_outlier_decision(remove=False)  # leave the workspace as the main run had it
    df = pd.DataFrame(rows)
    sig = {}
    for m in NAMES:
        a = per_query[False][per_query[False]["method"] == m].set_index("query_id")["NDCG@10"]
        b = per_query[True][per_query[True]["method"] == m].set_index("query_id")["NDCG@10"]
        common = a.index.intersection(b.index)
        sig[NAMES[m]] = {"queries": len(common), **metrics.wilcoxon(b.loc[common], a.loc[common])}
    df.to_csv(RESULTS_DIR / "outlier_effect.csv", index=False)
    save_json(RESULTS_DIR / "outlier_effect_wilcoxon.json",
              {"test": "Wilcoxon on per-query NDCG@10, removed vs kept, queries evaluated in both", **sig})
    return df


# ---------------------------------------------------------------- significance table
def significance(tag: str = "outliers_kept") -> pd.DataFrame:
    ev = load_json(WORKSPACE / f"06_evaluation_{tag}.json")
    rows = []
    for pair, v in ev["agreement_and_significance"].items():
        w = next(val for key, val in v.items() if key.startswith("wilcoxon"))
        rows.append({"pair": pair, "overlap@10": v["overlap@10"],
                     "kendall_tau_common": v[f"kendall_tau_common@{params.TOP_K}"],
                     "ndcg10_mean_diff_first_minus_second": w["mean_diff"],
                     "wilcoxon_statistic": w["statistic"], "p_value": w["p_value"]})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "significance_main.csv", index=False)
    return df


# ---------------------------------------------------------------- LLM usage
def llm_usage() -> pd.DataFrame:
    """LLM calls, LLM time and wall time per agent, for every completed workflow run."""
    rows = []
    for run_log in sorted(LOG_DIR.glob("run_*.jsonl")):
        events = [json.loads(line) for line in run_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not any(e["kind"] == "final" for e in events) or not any(e["kind"] == "report" for e in events):
            continue
        run_id = run_log.stem[4:]
        calls = [json.loads(line) for line in (LOG_DIR / f"llm_calls_{run_id}.jsonl").read_text(encoding="utf-8").splitlines()]
        wall: dict[str, float] = {}
        starts: dict[str, float] = {}
        for e in events:
            if e["kind"] == "start":
                starts[e["agent"]] = e["elapsed_s"]
            elif e["kind"] == "report":
                wall[e["agent"]] = wall.get(e["agent"], 0) + e["elapsed_s"] - starts.pop(e["agent"])
        wall["main_agent"] = max(e["elapsed_s"] for e in events)
        by = pd.DataFrame(calls).groupby("agent").agg(llm_calls=("n", "count"), llm_seconds=("seconds", "sum"),
                                                      input_tokens=("input_tokens", "sum"),
                                                      output_tokens=("output_tokens", "sum"))
        for agent, r in by.iterrows():
            rows.append({"run": run_id, "agent": agent, **r.to_dict(), "wall_seconds": wall.get(agent)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "llm_usage.csv", index=False)
    return df


# ---------------------------------------------------------------- scaling
def _subsample_raw(fraction: float, dst: Path) -> int:
    """Copy the raw files with a fraction of the answers; every judged answer is kept."""
    (dst / "qrels").mkdir(parents=True, exist_ok=True)
    for f in ("queries.jsonl",):
        shutil.copy(paths.RAW / f, dst / f)
    judged = set()
    for s in ("train", "dev", "test"):
        shutil.copy(paths.RAW / "qrels" / f"{s}.tsv", dst / "qrels" / f"{s}.tsv")
        if s != "train":
            judged |= set(pd.read_csv(paths.RAW / "qrels" / f"{s}.tsv", sep="\t", dtype=str)["corpus-id"])
    lines = (paths.RAW / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
    ids = [json.loads(line)["_id"] for line in lines]
    is_judged = np.array([str(i) in judged for i in ids])
    rng = np.random.default_rng(params.SEED)
    target = int(round(fraction * len(lines)))
    others = np.flatnonzero(~is_judged)
    keep = np.sort(np.concatenate([np.flatnonzero(is_judged),
                                   rng.choice(others, max(0, target - is_judged.sum()), replace=False)]))
    (dst / "corpus.jsonl").write_text("\n".join(lines[i] for i in keep) + "\n", encoding="utf-8")
    return len(keep)


def _sliced_encoder(real_encoder):
    """Embeddings of a subset taken from the full-corpus embeddings.

    A document's embedding does not depend on the other documents, so slicing gives exactly what
    encoding the subset would. Encoding time is measured separately (see ENCODING_RUNS); this
    keeps the scaling run within the free disk space and time.
    """
    full_docs = pd.read_parquet(paths.DOCS_2)
    full_emb = np.load(paths.EMBEDDINGS, mmap_mode="r")
    row_of = {t: i for i, t in enumerate(features.doc_texts(full_docs))}

    def encode_with_info(texts, cache_name=None):
        if cache_name != "docs":  # queries are encoded for real (and timed by the execution step)
            return real_encoder(texts, cache_name)
        emb = np.asarray(full_emb[[row_of[t] for t in texts]])
        return emb, {"from_cache": True, "sliced_from_full_corpus": True, "cache_file": None}
    return encode_with_info


# Dense corpus encoding, measured on this machine (CPU, 12 threads) on 2026-12-13 by
# features.extract_features; the seconds are stored next to each cached embedding file.
ENCODING_RUNS = [
    {"documents": 2941, "encoding_seconds": 65.45, "note": "judged documents only (first scaling attempt)"},
    {"documents": 5757, "encoding_seconds": 121.80, "note": "10% of the corpus"},
    {"documents": 57598, "encoding_seconds": 1229.19, "note": "full corpus"},
]


def scaling() -> pd.DataFrame:
    """Run the six tool steps on 10 / 50 / 100% of the corpus and time each.

    10% and 50% run in a scratch workspace that is deleted afterwards; 100% runs in the real
    workspace (same inputs and settings as the main run, so nothing changes there).
    """
    proc = psutil.Process()
    original = {k: getattr(paths, k) for k in dir(paths) if k.isupper()}
    original_encoder = features.encode_with_info
    rows, algo_rows = [], []
    features.get_encoder()  # load the model once, outside every timed step
    try:
        for frac in FRACTIONS:
            ws = WORKSPACE / f"scaling_{int(frac * 100)}"
            for k, v in original.items():
                setattr(paths, k, v)
            features.encode_with_info = original_encoder
            if frac < 1:
                features.encode_with_info = _sliced_encoder(original_encoder)
                shutil.rmtree(ws, ignore_errors=True)
                raw = ws / "raw"
                _subsample_raw(frac, raw)
                for k, v in original.items():  # point every workspace file into the scratch folder
                    if k in ("CACHE", "RAW_DIR"):
                        continue
                    if k == "RAW":
                        setattr(paths, k, raw)
                    elif k == "WORKSPACE":
                        setattr(paths, k, ws)
                    else:
                        setattr(paths, k, ws / v.name)
                paths.CACHE = ws / "cache"
            paths.RUNS_DIR.mkdir(parents=True, exist_ok=True)
            steps = [
                ("1 transformation", transform.transform_dataset),
                ("2 filtering", filtering.filter_dataset),
                ("3 feature extraction", features.extract_features),
                ("4 outlier detection", outliers.detect_outliers),
                ("4b outlier decision (keep)", lambda: outliers.apply_outlier_decision(remove=False)),
                ("5 algorithm execution", lambda: retrieval.run_algorithms(tag="scale")),
                ("6 evaluation", lambda: evaluation.evaluate_runs("scale")),
            ]
            for name, fn in steps:
                t0 = time.perf_counter()
                rep = fn()
                rows.append({"fraction": frac, "step": name, "seconds": time.perf_counter() - t0,
                             "rss_mb_after": proc.memory_info().rss / 2**20})
                print(f"{frac:>4} {name:<28} {rows[-1]['seconds']:8.2f} s", flush=True)
                if name.startswith("3"):
                    dense = rep.get("dense", {})
                    rows[-1]["dense_from_cache"] = dense.get("from_cache")
                    rows[-1]["dense_encoding_seconds"] = dense.get("encoding_seconds")
                    rows[-1]["documents"] = rep["documents"]
                if name.startswith("5"):
                    for m, a in rep["algorithms"].items():
                        algo_rows.append({"fraction": frac, "documents": rep["documents"], "algorithm": NAMES[m],
                                          **{k: a[k] for k in ("index_seconds", "search_seconds",
                                                               "total_seconds", "peak_memory_mb")}})
                if name.startswith("6"):
                    for m, v in rep["measures"].items():
                        next(r for r in algo_rows if r["fraction"] == frac and r["algorithm"] == NAMES[m]).update(v)
            if frac < 1:
                shutil.rmtree(ws, ignore_errors=True)
    finally:
        for k, v in original.items():
            setattr(paths, k, v)
        features.encode_with_info = original_encoder
    steps_df, algo_df = pd.DataFrame(rows), pd.DataFrame(algo_rows)
    steps_df.to_csv(RESULTS_DIR / "scaling_steps.csv", index=False)
    algo_df.to_csv(RESULTS_DIR / "scaling_algorithms.csv", index=False)
    pd.DataFrame(ENCODING_RUNS).assign(
        docs_per_second=lambda d: d["documents"] / d["encoding_seconds"]).to_csv(
        RESULTS_DIR / "dense_encoding_time.csv", index=False)
    return algo_df


def quick() -> None:
    print(k_effect().pivot(index="k", columns="algorithm", values="NDCG@k").round(4))
    print(significance())
    g = bm25_grid()
    print(g.pivot(index="k1", columns="b", values="NDCG@10").round(4))
    print(json.dumps(load_json(RESULTS_DIR / "bm25_tuning.json"), indent=1))
    print(outlier_effect()[["outliers_removed", "algorithm", "documents", "queries_evaluated", "NDCG@10",
                            "MAP@100", "Recall@100", "total_seconds"]])
    print(json.dumps(load_json(RESULTS_DIR / "outlier_effect_wilcoxon.json"), indent=1))
    print(llm_usage())


if __name__ == "__main__":
    {"quick": quick, "scaling": scaling,
     "figures": lambda: __import__("experiments.figures", fromlist=["main"]).main()}[sys.argv[1]]()
