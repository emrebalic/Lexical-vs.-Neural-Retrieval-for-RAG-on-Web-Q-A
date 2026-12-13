"""Agent 4 tools: find outlier documents, and remove them only after the user has approved it.

Two kinds of outliers:
- length: word count outside the IQR fences, computed on log(1 + words) because answer
  lengths are strongly right-skewed
- near_duplicate: cosine similarity of the embeddings >= NEAR_DUP_THRESHOLD with an earlier document

Removal is a mask over the documents (the files of the earlier agents are not changed).
The judgments of a removed near-duplicate move to the document it duplicates; the judgments
of a removed length outlier are lost, and the report says how many.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import params
from src.tools import paths
from src.tools.common import load_json, measure, save_json

CHUNK = 1024


def _near_duplicates(emb: np.ndarray, threshold: float) -> np.ndarray:
    """rep[j] = index of the earliest document j duplicates (rep[j] == j if none)."""
    n = len(emb)
    rep = np.arange(n)
    for start in range(0, n, CHUNK):
        end = min(start + CHUNK, n)
        sims = emb[start:end] @ emb[:end].T            # only earlier documents (and the chunk)
        rows = np.arange(end - start)
        sims[rows[:, None] + start <= np.arange(end)[None, :]] = -1.0
        hits = np.flatnonzero(sims.max(axis=1) >= threshold)
        for r in hits:
            i = int(np.argmax(sims[r] >= threshold))
            rep[start + r] = rep[i]
    return rep


def detect_outliers(iqr_factor: float = params.OUTLIER_IQR_FACTOR,
                    near_dup_threshold: float = params.NEAR_DUP_THRESHOLD) -> dict:
    """Find length outliers and near-duplicate documents. Changes no data."""
    with measure() as m:
        docs = pd.read_parquet(paths.DOCS_2, columns=["doc_id", "n_words"])
        qrels = pd.read_parquet(paths.QRELS_2)
        log_len = np.log1p(docs["n_words"].to_numpy())
        q1, q3 = np.percentile(log_len, [25, 75])
        lo, hi = q1 - iqr_factor * (q3 - q1), q3 + iqr_factor * (q3 - q1)
        short = log_len < lo
        long = log_len > hi

        emb = np.load(paths.EMBEDDINGS)
        rep = _near_duplicates(emb, near_dup_threshold)
        dup = rep != np.arange(len(rep))

        rows = []
        for i in np.flatnonzero(short | long):
            rows.append((i, "length", "short" if short[i] else "long", -1))
        for i in np.flatnonzero(dup & ~(short | long)):
            rows.append((i, "near_duplicate", docs["doc_id"].iat[rep[i]], int(rep[i])))
        cand = pd.DataFrame(rows, columns=["row", "reason", "detail", "dup_of_row"])
        cand.insert(0, "doc_id", docs["doc_id"].to_numpy()[cand["row"].to_numpy()] if len(cand) else [])
        cand["n_words"] = docs["n_words"].to_numpy()[cand["row"].to_numpy()] if len(cand) else []
        cand.to_parquet(paths.OUTLIER_CANDIDATES, index=False)

    judged = set(qrels.loc[qrels["split"] == params.QUERY_SPLIT, "doc_id"])
    length_rows = cand[cand["reason"] == "length"]
    report = {
        "method": {
            "length": f"IQR on log(1+word count), factor {iqr_factor}",
            "near_duplicate": f"cosine of {params.EMBED_MODEL} embeddings >= {near_dup_threshold}",
        },
        "documents": len(docs),
        "length_fences_words": [float(np.expm1(lo)), float(np.expm1(hi))],
        "outliers": {
            "length_short": int(short.sum()),
            "length_long": int(long.sum()),
            "near_duplicate": int((cand["reason"] == "near_duplicate").sum()),
            "total": len(cand),
            "share_of_corpus": len(cand) / len(docs),
        },
        "judged_test_docs_among_length_outliers": int(length_rows["doc_id"].isin(judged).sum()),
        "examples": cand.groupby("reason").head(3)[["doc_id", "reason", "detail", "n_words"]].to_dict("records"),
        "status": "detected, not removed (waiting for approval)",
        "outputs": [str(paths.OUTLIER_CANDIDATES)],
        "seconds": m["seconds"],
    }
    return save_json(paths.OUTLIER_INFO, report)


def apply_outlier_decision(remove: bool, reasons: list[str] | None = None) -> dict:
    """Write the document mask and the matching judgments. Call only after the user decided."""
    reasons = reasons or ["length", "near_duplicate"]
    docs = pd.read_parquet(paths.DOCS_2, columns=["doc_id"])
    qrels = pd.read_parquet(paths.QRELS_2)
    cand = pd.read_parquet(paths.OUTLIER_CANDIDATES)
    mask = np.ones(len(docs), dtype=bool)
    lost = 0
    if remove:
        cand = cand[cand["reason"].isin(reasons)]
        mask[cand["row"].to_numpy()] = False
        dup = cand[cand["reason"] == "near_duplicate"]
        qrels = qrels.assign(doc_id=qrels["doc_id"].replace(dict(zip(dup["doc_id"], dup["detail"]))))
        removed_ids = set(cand.loc[cand["reason"] == "length", "doc_id"])
        lost = int((qrels["doc_id"].isin(removed_ids) & (qrels["split"] == params.QUERY_SPLIT)).sum())
        qrels = qrels[~qrels["doc_id"].isin(removed_ids)].drop_duplicates(["query_id", "doc_id"])
    np.save(paths.DOC_MASK, mask)
    qrels.reset_index(drop=True).to_parquet(paths.QRELS_4, index=False)

    test = qrels[qrels["split"] == params.QUERY_SPLIT]
    report = load_json(paths.OUTLIER_INFO)
    report.update({
        "status": "removed" if remove else "kept (user declined removal)",
        "removed_reasons": reasons if remove else [],
        "documents_removed": int((~mask).sum()),
        "documents_left": int(mask.sum()),
        "test_judgments_lost": lost,
        "test_queries_with_relevant_docs": int(test["query_id"].nunique()),
        "outputs": [str(paths.OUTLIER_CANDIDATES), str(paths.DOC_MASK), str(paths.QRELS_4)],
    })
    return save_json(paths.OUTLIER_INFO, report)
