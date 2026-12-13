"""Ranking measures checked against values computed by hand."""
import math

import numpy as np
import pytest
import scipy.sparse as sp

from src.tools import metrics
from src.tools.retrieval import _topk, bm25_weights

RANKED = ["a", "b", "c", "d", "e"]
REL = {"b": 1, "d": 1, "z": 1}          # z is relevant but never retrieved


def test_precision():
    assert metrics.precision_at_k(RANKED, REL, 1) == 0.0
    assert metrics.precision_at_k(RANKED, REL, 2) == 0.5
    assert metrics.precision_at_k(RANKED, REL, 5) == pytest.approx(2 / 5)


def test_recall():
    assert metrics.recall_at_k(RANKED, REL, 5) == pytest.approx(2 / 3)
    assert metrics.recall_at_k(RANKED, {}, 5) == 0.0


def test_average_precision():
    # hits at ranks 2 and 4: (1/2 + 2/4) / 3 relevant
    assert metrics.average_precision(RANKED, REL) == pytest.approx((0.5 + 0.5) / 3)
    assert metrics.average_precision(RANKED, REL, k=3) == pytest.approx(0.5 / 3)


def test_ndcg():
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert metrics.ndcg_at_k(RANKED, REL, 5) == pytest.approx(dcg / idcg)
    assert metrics.ndcg_at_k(["b", "d", "z"], REL, 3) == pytest.approx(1.0)
    graded = {"a": 2, "b": 1}
    assert metrics.ndcg_at_k(["b", "a"], graded, 2) == pytest.approx(
        (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3)))


def test_agreement():
    assert metrics.overlap_at_k(["a", "b", "c"], ["c", "x", "a"], 3) == pytest.approx(2 / 3)
    assert metrics.kendall_tau_common(["a", "b", "c"], ["a", "b", "c"]) == pytest.approx(1.0)
    assert metrics.kendall_tau_common(["a", "b", "c"], ["c", "b", "a"]) == pytest.approx(-1.0)
    # shared: a, b, c. Second list swaps b and c: 2 concordant, 1 discordant pair
    assert metrics.kendall_tau_common(["a", "x", "b", "c"], ["a", "c", "y", "b"]) == pytest.approx(1 / 3)
    assert metrics.kendall_tau_common(["a", "b"], ["a", "b"]) is None


def test_wilcoxon():
    same = metrics.wilcoxon([0.1, 0.2], [0.1, 0.2])
    assert same["p_value"] == 1.0
    res = metrics.wilcoxon(np.linspace(0.5, 1, 30), np.linspace(0, 0.4, 30))
    assert res["p_value"] < 0.001 and res["mean_diff"] > 0


def test_topk_sorted():
    scores = np.array([[0.1, 0.9, 0.5, 0.7]])
    idx, val = _topk(scores, 3)
    assert idx.tolist() == [[1, 3, 2]]
    assert val[0].tolist() == pytest.approx([0.9, 0.7, 0.5])


def test_bm25_weight_by_hand():
    # 2 docs, 2 terms. doc0: t0 x2 (dl=2); doc1: t0 x1, t1 x1 (dl=2). avgdl=2.
    counts = sp.csr_matrix(np.array([[2, 0], [1, 1]], dtype=np.float32))
    k1, b = 1.2, 0.75
    w = bm25_weights(counts, k1, b).toarray()
    idf_t0 = math.log(1 + (2 - 2 + 0.5) / (2 + 0.5))
    idf_t1 = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    assert w[0, 0] == pytest.approx(idf_t0 * 2 * (k1 + 1) / (2 + k1), rel=1e-5)
    assert w[1, 1] == pytest.approx(idf_t1 * 1 * (k1 + 1) / (1 + k1), rel=1e-5)
    assert w[0, 1] == 0


def test_save_json_keeps_small_p_values(tmp_path):
    from src.tools.common import load_json, save_json
    save_json(tmp_path / "r.json", {"p": 1.234567e-30, "x": 0.12345678, "big": 1229.1907061})
    r = load_json(tmp_path / "r.json")
    assert r["p"] == 1.23457e-30 and r["x"] == 0.123457 and r["big"] == 1229.190706
