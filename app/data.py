"""Cached readers of the workspace files for the GUI screens."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from src.config import LOG_DIR
from src.tools import paths


def mtime(path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner="Loading tables...")
def load_tables(_stamp: float):
    """The filtered tables if Agent 2 has run, else the transformed ones, else the raw files."""
    if paths.DOCS_2.exists():
        return ("filtered (Agent 2)", pd.read_parquet(paths.DOCS_2), pd.read_parquet(paths.QUERIES_2),
                pd.read_parquet(paths.QRELS_2))
    if paths.DOCS_1.exists():
        return ("transformed (Agent 1)", pd.read_parquet(paths.DOCS_1), pd.read_parquet(paths.QUERIES_1),
                pd.read_parquet(paths.QRELS_1))
    if (paths.RAW / "corpus.jsonl").exists():
        from src.tools.transform import SPLITS
        docs = pd.read_json(paths.RAW / "corpus.jsonl", lines=True, dtype=False).rename(columns={"_id": "doc_id"})
        docs["doc_id"] = docs["doc_id"].astype(str)
        docs["n_words"] = docs["text"].fillna("").str.split().str.len()
        q = pd.read_json(paths.RAW / "queries.jsonl", lines=True, dtype=False).rename(columns={"_id": "query_id"})
        q["query_id"] = q["query_id"].astype(str)
        q["n_words"] = q["text"].fillna("").str.split().str.len()
        qr = pd.concat([pd.read_csv(paths.RAW / "qrels" / f"{s}.tsv", sep="\t", dtype=str).assign(split=s)
                        for s in SPLITS], ignore_index=True)
        qr = qr.rename(columns={"query-id": "query_id", "corpus-id": "doc_id"})
        return "raw files", docs, q, qr
    return None


def stamp() -> float:
    return max(mtime(paths.DOCS_2), mtime(paths.DOCS_1), mtime(paths.RAW / "corpus.jsonl"))


def available_runs() -> list[str]:
    return sorted(p.name[len("06_evaluation_"):-len(".json")] for p in paths.WORKSPACE.glob("06_evaluation_*.json"))


def load_eval(tag: str) -> dict:
    return json.loads((paths.WORKSPACE / f"06_evaluation_{tag}.json").read_text(encoding="utf-8"))


def load_meta(tag: str) -> dict:
    return json.loads((paths.RUNS_DIR / f"{tag}_meta.json").read_text(encoding="utf-8"))


@st.cache_data
def load_per_query(tag: str, _stamp: float) -> pd.DataFrame:
    return pd.read_parquet(paths.WORKSPACE / f"06_per_query_{tag}.parquet")


@st.cache_data
def load_run(tag: str, method: str, _stamp: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(paths.RUNS_DIR / f"{tag}_{method}.npz", allow_pickle=True)
    return z["query_ids"], z["rows"], z["scores"]


def latest_llm_log() -> list[dict]:
    logs = sorted(LOG_DIR.glob("llm_calls_*.jsonl"))
    if not logs:
        return []
    return [json.loads(line) for line in logs[-1].read_text(encoding="utf-8").splitlines() if line.strip()]
