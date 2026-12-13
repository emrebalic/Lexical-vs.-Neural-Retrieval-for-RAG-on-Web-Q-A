"""Agent 1 tools: download FiQA and turn the raw JSONL/TSV files into clean, uniform tables."""
from __future__ import annotations

import html
import io
import re
import unicodedata
import urllib.request
import zipfile

import pandas as pd

from src.tools import paths
from src.tools.common import measure

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
SPLITS = ("train", "dev", "test")
_WS = re.compile(r"\s+")


def download_dataset(force: bool = False) -> dict:
    """Download FiQA-2018 (BEIR) into data/raw/fiqa unless it is already there."""
    if not force and (paths.RAW / "corpus.jsonl").exists():
        return {"status": "already present", "path": str(paths.RAW)}
    with urllib.request.urlopen(BEIR_URL, timeout=120) as r:
        blob = r.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        z.extractall(paths.RAW.parent)
    return {"status": "downloaded", "path": str(paths.RAW), "zip_mb": round(len(blob) / 2**20, 1)}


def normalise_text(s) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = unicodedata.normalize("NFKC", html.unescape(str(s)))
    return _WS.sub(" ", s).strip()


def transform_dataset() -> dict:
    """Load corpus, queries and qrels; normalise IDs and text; write tables to the workspace."""
    with measure() as m:
        corpus = pd.read_json(paths.RAW / "corpus.jsonl", lines=True, dtype=False)
        queries = pd.read_json(paths.RAW / "queries.jsonl", lines=True, dtype=False)
        qrels = pd.concat(
            [pd.read_csv(paths.RAW / "qrels" / f"{s}.tsv", sep="\t", dtype=str).assign(split=s)
             for s in SPLITS if (paths.RAW / "qrels" / f"{s}.tsv").exists()],
            ignore_index=True,
        )
        before = {
            "docs": {"records": len(corpus), "features": list(corpus.columns),
                     "missing_text": int(corpus["text"].isna().sum())},
            "queries": {"records": len(queries), "features": list(queries.columns)},
            "qrels": {"records": len(qrels), "features": list(qrels.columns)},
        }

        docs = pd.DataFrame({
            "doc_id": corpus["_id"].astype(str).str.strip(),
            "title": corpus.get("title", pd.Series([""] * len(corpus))).map(normalise_text),
            "text": corpus["text"].map(normalise_text),
        })
        docs["n_chars"] = docs["text"].str.len().astype("int32")
        docs["n_words"] = docs["text"].str.split().str.len().fillna(0).astype("int32")

        q = pd.DataFrame({
            "query_id": queries["_id"].astype(str).str.strip(),
            "text": queries["text"].map(normalise_text),
        })
        q["n_words"] = q["text"].str.split().str.len().fillna(0).astype("int32")

        qr = pd.DataFrame({
            "query_id": qrels["query-id"].astype(str).str.strip(),
            "doc_id": qrels["corpus-id"].astype(str).str.strip(),
            "score": pd.to_numeric(qrels["score"], errors="coerce").fillna(0).astype("int8"),
            "split": qrels["split"],
        })

        docs.to_parquet(paths.DOCS_1, index=False)
        q.to_parquet(paths.QUERIES_1, index=False)
        qr.to_parquet(paths.QRELS_1, index=False)

    after = {
        "docs": {"records": len(docs), "features": list(docs.columns)},
        "queries": {"records": len(q), "features": list(q.columns)},
        "qrels": {"records": len(qr), "features": list(qr.columns),
                  "per_split": qr["split"].value_counts().to_dict()},
    }
    return {
        "before": before,
        "after": after,
        "outputs": [str(paths.DOCS_1), str(paths.QUERIES_1), str(paths.QRELS_1)],
        "seconds": m["seconds"],
    }
