"""Agent 5 tools: run the three rankers on the same documents and queries.

1. TF-IDF  - vector space model, sublinear tf, cosine similarity
2. BM25    - Okapi BM25 with Lucene idf, parameters k1 and b
3. Dense   - cosine similarity of all-MiniLM-L6-v2 sentence embeddings

TF-IDF and BM25 weights are fitted on the active documents only, so a 10% corpus has its own
idf and average length, as a real 10% index would.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfTransformer

from src import params
from src.tools import paths
from src.tools.common import measure, save_json
from src.tools.features import encode, get_encoder, load_vectorizer

METHODS = ("tfidf", "bm25", "dense")
QUERY_BATCH = 128


def _topk(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-vals, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(vals, order, axis=1)


def _search(score_fn, n_queries: int, k: int):
    idx, val = [], []
    for s in range(0, n_queries, QUERY_BATCH):
        i, v = _topk(score_fn(slice(s, s + QUERY_BATCH)), k)
        idx.append(i)
        val.append(v)
    return np.vstack(idx), np.vstack(val)


def bm25_weights(counts: sp.csr_matrix, k1: float, b: float) -> sp.csr_matrix:
    """Document-term matrix of BM25 term weights: idf * tf*(k1+1) / (tf + k1*(1-b+b*dl/avgdl))."""
    counts = counts.tocsr()
    n = counts.shape[0]
    df = np.bincount(counts.indices, minlength=counts.shape[1])
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
    dl = np.asarray(counts.sum(axis=1)).ravel()
    norm = k1 * (1 - b + b * dl / dl.mean())
    tf = counts.data
    row_norm = np.repeat(norm, np.diff(counts.indptr))
    data = idf[counts.indices] * tf * (k1 + 1) / (tf + row_norm)
    return sp.csr_matrix((data.astype(np.float32), counts.indices, counts.indptr), shape=counts.shape)


def select_documents(fraction: float = 1.0, use_outlier_mask: bool = True,
                     seed: int = params.SEED) -> tuple[np.ndarray, dict]:
    """Row indices of the documents to rank. A fraction < 1 keeps every judged document."""
    docs = pd.read_parquet(paths.DOCS_2, columns=["doc_id"])
    mask = np.ones(len(docs), dtype=bool)
    outliers_removed = False
    # A switched-off outlier agent must not leave the mask of an earlier run in effect.
    outlier_agent_on = "outlier_detection_agent" not in params.DISABLED_AGENTS
    if use_outlier_mask and outlier_agent_on and paths.DOC_MASK.exists():
        mask = np.load(paths.DOC_MASK)
        outliers_removed = bool((~mask).any())
    active = np.flatnonzero(mask)
    if fraction < 1.0:
        judged = set(pd.read_parquet(paths.QRELS_2)["doc_id"])
        is_judged = docs["doc_id"].to_numpy()[active]
        is_judged = np.fromiter((d in judged for d in is_judged), bool, len(active))
        target = int(round(fraction * len(active)))
        rest = active[~is_judged]
        rng = np.random.default_rng(seed)
        n_rest = max(0, target - int(is_judged.sum()))
        active = np.sort(np.concatenate([active[is_judged], rng.choice(rest, n_rest, replace=False)]))
    return active, {"fraction": fraction, "documents": len(active), "outliers_removed": outliers_removed}


def load_queries(split: str = params.QUERY_SPLIT) -> pd.DataFrame:
    q = pd.read_parquet(paths.QUERIES_2)
    return q[q["split"] == split].reset_index(drop=True)


def run_algorithms(methods: list[str] | None = None, k: int = params.TOP_K,
                   k1: float = params.BM25_K1, b: float = params.BM25_B,
                   fraction: float = params.CORPUS_FRACTION, use_outlier_mask: bool = True,
                   query_split: str = params.QUERY_SPLIT, tag: str = "main") -> dict:
    """Rank the active documents for every query with each method; save the top-k lists."""
    methods = list(methods or METHODS)
    active, sel = select_documents(fraction, use_outlier_mask)
    queries = load_queries(query_split)
    nq = len(queries)
    report: dict = {"tag": tag, "query_split": query_split, "queries": nq, "top_k": k,
                    "outliers_removed": sel["outliers_removed"], "fraction": fraction,
                    "documents": sel["documents"], "algorithms": {}}

    if {"tfidf", "bm25"} & set(methods):
        vec = load_vectorizer()
        counts = sp.load_npz(paths.COUNTS)[active]
        qcounts = vec.transform(queries["text"].tolist()).astype(np.float32).tocsr()
    if "dense" in methods:
        get_encoder()  # load the model outside the timed part

    paths.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    for method in methods:
        with measure(memory=True) as m_index:
            if method == "tfidf":
                tf = TfidfTransformer(sublinear_tf=True).fit(counts)
                D = tf.transform(counts).astype(np.float32).T.tocsr()
                Q = tf.transform(qcounts).astype(np.float32)
            elif method == "bm25":
                D = bm25_weights(counts, k1, b).T.tocsr()
                Q = qcounts
            elif method == "dense":
                D = np.load(paths.EMBEDDINGS, mmap_mode="r")[active].T.copy()
        with measure(memory=True) as m_search:
            if method == "dense":
                Q = encode(queries["text"].tolist())
                idx, val = _search(lambda s: Q[s] @ D, nq, k)
            else:
                idx, val = _search(lambda s: (Q[s] @ D).toarray(), nq, k)
        np.savez_compressed(paths.RUNS_DIR / f"{tag}_{method}.npz", rows=active[idx].astype(np.int32),
                            scores=val.astype(np.float32), query_ids=queries["query_id"].to_numpy())
        p = {"k": k}
        if method == "bm25":
            p.update(k1=k1, b=b)
        if method == "tfidf":
            p.update(tf="sublinear", similarity="cosine")
        if method == "dense":
            p.update(model=params.EMBED_MODEL, similarity="cosine",
                     note="corpus embeddings come from feature extraction; query encoding is timed")
        report["algorithms"][method] = {
            "parameters": p,
            "index_seconds": m_index["seconds"], "search_seconds": m_search["seconds"],
            "total_seconds": m_index["seconds"] + m_search["seconds"],
            "peak_memory_mb": max(m_index["peak_mb"], m_search["peak_mb"]),
        }

    report["outputs"] = [str(paths.RUNS_DIR / f"{tag}_{m}.npz") for m in methods]
    save_json(paths.RUNS_DIR / f"{tag}_meta.json", report)
    if tag == "main":
        save_json(paths.EXECUTION_INFO, report)
    return report
