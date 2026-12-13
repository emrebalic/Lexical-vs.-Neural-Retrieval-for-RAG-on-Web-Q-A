"""File names in the shared workspace. Agents pass these paths to each other, never the data."""
from src.config import RAW_DIR, WORKSPACE

RAW = RAW_DIR / "fiqa"

# Agent 1 - Transformation
DOCS_1 = WORKSPACE / "01_docs.parquet"
QUERIES_1 = WORKSPACE / "01_queries.parquet"
QRELS_1 = WORKSPACE / "01_qrels.parquet"

# Agent 2 - Filtering
DOCS_2 = WORKSPACE / "02_docs.parquet"
QUERIES_2 = WORKSPACE / "02_queries.parquet"
QRELS_2 = WORKSPACE / "02_qrels.parquet"

# Agent 3 - Feature extraction (row i of every matrix is row i of DOCS_2)
COUNTS = WORKSPACE / "03_term_counts.npz"
VECTORIZER = WORKSPACE / "03_vectorizer.pkl"
TFIDF = WORKSPACE / "03_tfidf.npz"
EMBEDDINGS = WORKSPACE / "03_embeddings.npy"
FEATURES_INFO = WORKSPACE / "03_features.json"

# Agent 4 - Outlier detection
OUTLIER_CANDIDATES = WORKSPACE / "04_outlier_candidates.parquet"
DOC_MASK = WORKSPACE / "04_doc_mask.npy"
QRELS_4 = WORKSPACE / "04_qrels.parquet"
OUTLIER_INFO = WORKSPACE / "04_outliers.json"

# Agent 5 - Algorithm execution
RUNS_DIR = WORKSPACE / "05_runs"
EXECUTION_INFO = WORKSPACE / "05_execution.json"

# Agent 6 - Evaluation: 06_evaluation_<tag>.json and 06_per_query_<tag>.parquet (see evaluation.py)

CACHE = WORKSPACE / "cache"
