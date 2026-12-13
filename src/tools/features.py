"""Agent 3 tools: build the representations the three rankers need.

- term counts (shared by TF-IDF and BM25; their weights are computed from it at run time, so
  they always use the statistics of the documents actually being ranked)
- TF-IDF matrix of the whole filtered corpus
- dense sentence embeddings (computed once and cached)
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from src import config, params
from src.tools import paths
from src.tools.common import measure, save_json

_MODEL = None


def doc_texts(docs: pd.DataFrame) -> list[str]:
    return (docs["title"].fillna("") + " " + docs["text"]).str.strip().tolist()


def get_encoder():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(params.EMBED_MODEL, device=config.EMBED_DEVICE)
    return _MODEL


def encode(texts: list[str], cache_name: str | None = None) -> np.ndarray:
    """L2-normalised embeddings; cached on disk under a hash of the model and the texts."""
    return encode_with_info(texts, cache_name)[0]


def encode_with_info(texts: list[str], cache_name: str | None = None) -> tuple[np.ndarray, dict]:
    """Embeddings plus whether they came from the cache and how long the encoding took."""
    cache = None
    if cache_name:
        h = hashlib.md5((params.EMBED_MODEL + "\n".join(texts)).encode("utf-8")).hexdigest()[:12]
        cache = paths.CACHE / f"{cache_name}_{h}.npy"
        if cache.exists():
            info = json.loads(cache.with_suffix(".json").read_text()) if cache.with_suffix(".json").exists() else {}
            return np.load(cache), {"from_cache": True, "cache_file": str(cache), **info}
    t0 = time.perf_counter()
    emb = get_encoder().encode(texts, batch_size=params.EMBED_BATCH, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=len(texts) > 1000)
    emb = emb.astype(np.float32)
    info = {"encoding_seconds": time.perf_counter() - t0, "device": str(get_encoder().device)}
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, emb)
        cache.with_suffix(".json").write_text(json.dumps(info))
    return emb, {"from_cache": False, "cache_file": str(cache) if cache else None, **info}


def _store_embeddings(emb: np.ndarray, cache_file: str | None) -> None:
    """Write the embeddings to the workspace as a hard link to the cache file (no second copy on
    disk; the C: drive is nearly full), or as a normal file if linking is not possible."""
    paths.EMBEDDINGS.unlink(missing_ok=True)
    if cache_file:
        try:
            os.link(cache_file, paths.EMBEDDINGS)
            return
        except OSError:
            pass
    np.save(paths.EMBEDDINGS, emb)


def make_vectorizer() -> CountVectorizer:
    return CountVectorizer(lowercase=True, stop_words=params.STOP_WORDS,
                           token_pattern=params.TOKEN_PATTERN, dtype=np.float32)


def extract_features(methods: list[str] | None = None) -> dict:
    """Build term counts, the TF-IDF matrix and the dense embeddings for the filtered corpus."""
    methods = methods or ["tfidf", "bm25", "dense"]
    docs = pd.read_parquet(paths.DOCS_2)
    texts = doc_texts(docs)
    report: dict = {"documents": len(docs), "outputs": []}

    if {"tfidf", "bm25"} & set(methods):
        with measure() as m:
            vec = make_vectorizer()
            counts = vec.fit_transform(texts).tocsr()
            sp.save_npz(paths.COUNTS, counts)
            paths.VECTORIZER.write_bytes(pickle.dumps(vec))
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        report["term_counts"] = {
            "type": "sparse document-term matrix (raw term frequencies)",
            "vocabulary_size": counts.shape[1], "non_zeros": counts.nnz,
            "terms_per_doc_mean": float(lengths.mean()), "terms_per_doc_median": float(np.median(lengths)),
            "seconds": m["seconds"],
        }
        report["outputs"] += [str(paths.COUNTS), str(paths.VECTORIZER)]
        if "tfidf" in methods:
            with measure() as m:
                tfidf = TfidfTransformer(sublinear_tf=True).fit_transform(counts).astype(np.float32)
                sp.save_npz(paths.TFIDF, tfidf)
            report["tfidf"] = {"type": "sparse TF-IDF matrix, sublinear tf, L2-normalised rows",
                               "shape": list(tfidf.shape), "non_zeros": tfidf.nnz,
                               "seconds": m["seconds"]}
            report["outputs"].append(str(paths.TFIDF))
        if "bm25" in methods:
            report["bm25"] = {"type": "inverted statistics from the term counts (df, doc length)",
                              "avg_doc_length": float(lengths.mean())}

    if "dense" in methods:
        with measure() as m:
            emb, info = encode_with_info(texts, cache_name="docs")
            _store_embeddings(emb, info.pop("cache_file"))
        report["dense"] = {"type": f"dense embeddings ({params.EMBED_MODEL})",
                           "shape": list(emb.shape), "seconds": m["seconds"], **info}
        report["outputs"].append(str(paths.EMBEDDINGS))

    return save_json(paths.FEATURES_INFO, report)


def load_vectorizer() -> CountVectorizer:
    return pickle.loads(paths.VECTORIZER.read_bytes())
