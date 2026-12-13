"""Ranking measures. `ranked` is a list of doc ids in rank order, `rel` maps doc id -> grade > 0."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def precision_at_k(ranked, rel, k):
    return sum(1 for d in ranked[:k] if d in rel) / k


def recall_at_k(ranked, rel, k):
    return sum(1 for d in ranked[:k] if d in rel) / len(rel) if rel else 0.0


def average_precision(ranked, rel, k=None):
    """AP over the top-k list, divided by the number of relevant documents (trec_eval MAP)."""
    if not rel:
        return 0.0
    hits, total = 0, 0.0
    for i, d in enumerate(ranked[:k] if k else ranked, start=1):
        if d in rel:
            hits += 1
            total += hits / i
    return total / len(rel)


def ndcg_at_k(ranked, rel, k):
    """NDCG with linear gains (the grade) and log2 discount, as in trec_eval / BEIR."""
    dcg = sum(rel.get(d, 0) / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def overlap_at_k(a, b, k):
    return len(set(a[:k]) & set(b[:k])) / k


def kendall_tau_common(a, b):
    """Kendall tau-b of the ranks of the documents that both lists contain.

    It answers: when both methods retrieve a document, do they order those documents the same
    way? Set agreement is measured separately by overlap@k. None if fewer than 3 are shared.
    """
    pos_b = {d: i for i, d in enumerate(b)}
    common = [(i, pos_b[d]) for i, d in enumerate(a) if d in pos_b]
    if len(common) < 3:
        return None
    tau = stats.kendalltau([c[0] for c in common], [c[1] for c in common]).statistic
    return None if np.isnan(tau) else float(tau)


def wilcoxon(x, y) -> dict:
    """Paired Wilcoxon signed-rank test on per-query scores."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.allclose(x, y):
        return {"statistic": 0.0, "p_value": 1.0, "significant_at_0.05": False, "mean_diff": 0.0}
    res = stats.wilcoxon(x, y, zero_method="wilcox")
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue),
            "significant_at_0.05": bool(res.pvalue < 0.05), "mean_diff": float((x - y).mean())}
