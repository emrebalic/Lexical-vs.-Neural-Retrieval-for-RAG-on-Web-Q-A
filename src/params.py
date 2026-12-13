"""Every tunable parameter of the workflow, in one place.

The agents read their defaults from here; the user can override most of them in the request.
"""

# Ranking
TOP_K = 100                 # results kept per query and method
EVAL_KS = (1, 5, 10)        # cut-offs for Precision@k
NDCG_K = 10
RECALL_K = 100
AGREEMENT_K = 10            # top-k used for overlap and Kendall tau

# BM25 (Lucene/Pyserini defaults; tuned on dev queries in the experiments)
BM25_K1 = 0.9
BM25_B = 0.4

# Tokenisation shared by TF-IDF and BM25
STOP_WORDS = "english"
TOKEN_PATTERN = r"(?u)\b\w\w+\b"

# Dense retrieval
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_BATCH = 64

# Outlier detection
OUTLIER_IQR_FACTOR = 1.5    # fences on log(word count): Q1 - f*IQR, Q3 + f*IQR
NEAR_DUP_THRESHOLD = 0.98   # cosine similarity of embeddings

# Agents
DISABLED_AGENTS: list[str] = []   # e.g. ["outlier_detection_agent"] switches that agent off
TASK_AGENT_MAX_STEPS = 6
MAIN_AGENT_MAX_STEPS = 30
MAX_RETRIES = 1                   # times the main agent may repeat a failed task agent

# Experiments
CORPUS_FRACTION = 1.0       # share of the corpus to rank (all judged documents are always kept)
SEED = 42
QUERY_SPLIT = "test"        # hold-out queries used for evaluation
