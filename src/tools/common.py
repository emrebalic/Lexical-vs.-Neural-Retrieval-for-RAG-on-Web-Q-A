"""Helpers shared by the tools: JSON reports and time/memory measurement."""
from __future__ import annotations

import json
import time
import tracemalloc
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def _round(v: float) -> float:
    """Six decimals, but six significant digits for small values, so a p-value of 1e-30 is not saved as 0."""
    return float(f"{v:.6g}") if abs(v) < 1 else round(v, 6)


def _plain(obj):
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return _round(float(obj))
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(path: Path, data: dict) -> dict:
    data = _plain(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def measure(memory: bool = False):
    """Yields a dict that receives `seconds`, and `peak_mb` (Python/NumPy allocations) if asked.

    Memory tracking slows pandas code several times, so only the algorithm runs turn it on.
    """
    out: dict = {}
    if memory:
        tracemalloc.start()
    t0 = time.perf_counter()
    try:
        yield out
    finally:
        out["seconds"] = time.perf_counter() - t0
        if memory:
            out["peak_mb"] = tracemalloc.get_traced_memory()[1] / 2**20
            tracemalloc.stop()
