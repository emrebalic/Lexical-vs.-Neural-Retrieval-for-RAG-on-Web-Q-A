"""Central paths and settings. Every module imports locations from here."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Shared workspace (Figure 1): agents exchange file paths, never the data itself.
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
WORKSPACE = ROOT / "workspace"
LOG_DIR = ROOT / "logs"
RESULTS_DIR = ROOT / "experiments" / "results"

for _d in (RAW_DIR, WORKSPACE, LOG_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DATASET_NAME = "fiqa"

LLM_API_BASE = os.getenv("LLM_API_BASE", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL_ID = os.getenv("LLM_MODEL_ID", "")
EMBED_DEVICE = os.getenv("EMBED_DEVICE") or None

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
