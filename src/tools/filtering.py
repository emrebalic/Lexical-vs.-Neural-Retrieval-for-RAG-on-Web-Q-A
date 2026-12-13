"""Agent 2 tools: remove invalid, duplicate and irrelevant records; set aside the hold-out queries."""
from __future__ import annotations

import pandas as pd

from src.tools import paths
from src.tools.common import measure


def filter_dataset() -> dict:
    """Drop empty and exactly duplicated documents, unjudged and unused queries.

    Duplicate documents are merged into the first copy, and their relevance judgments are moved
    to it, so no judgment is lost. Test queries are the hold-out set; dev queries tune BM25.
    """
    with measure() as m:
        docs = pd.read_parquet(paths.DOCS_1)
        queries = pd.read_parquet(paths.QUERIES_1)
        qrels = pd.read_parquet(paths.QRELS_1)
        n_docs, n_queries, n_qrels = len(docs), len(queries), len(qrels)

        empty = docs["n_words"] == 0
        docs = docs[~empty]

        key = docs["text"].str.lower()
        first = docs.groupby(key, sort=False)["doc_id"].transform("first")
        dup_map = dict(zip(docs["doc_id"][first != docs["doc_id"]], first[first != docs["doc_id"]]))
        docs = docs[first == docs["doc_id"]].reset_index(drop=True)

        qrels = qrels.assign(doc_id=qrels["doc_id"].replace(dup_map))
        qrels = qrels[qrels["doc_id"].isin(set(docs["doc_id"])) & (qrels["score"] > 0)]
        qrels = qrels.drop_duplicates(["query_id", "doc_id"]).reset_index(drop=True)

        empty_q = queries["n_words"] == 0
        queries = queries[~empty_q]
        split_of = qrels.drop_duplicates("query_id").set_index("query_id")["split"]
        queries = queries.assign(split=queries["query_id"].map(split_of))
        unjudged = queries["split"].isna()
        unused = queries["split"] == "train"
        queries = queries[~unjudged & ~unused].reset_index(drop=True)
        qrels = qrels[qrels["query_id"].isin(set(queries["query_id"]))].reset_index(drop=True)

        docs.to_parquet(paths.DOCS_2, index=False)
        queries.to_parquet(paths.QUERIES_2, index=False)
        qrels.to_parquet(paths.QRELS_2, index=False)

    return {
        "docs": {"before": n_docs, "empty_removed": int(empty.sum()),
                 "duplicates_merged": len(dup_map), "after": len(docs)},
        "queries": {"before": n_queries, "empty_removed": int(empty_q.sum()),
                    "unjudged_removed": int(unjudged.sum()),
                    "train_split_not_used": int(unused.sum()), "after": len(queries),
                    "test_holdout": int((queries["split"] == "test").sum()),
                    "dev_tuning": int((queries["split"] == "dev").sum())},
        "qrels": {"before": n_qrels, "after": len(qrels),
                  "relevant_per_test_query": round(
                      qrels[qrels["split"] == "test"].groupby("query_id").size().mean(), 2)},
        "outputs": [str(paths.DOCS_2), str(paths.QUERIES_2), str(paths.QRELS_2)],
        "seconds": m["seconds"],
    }
