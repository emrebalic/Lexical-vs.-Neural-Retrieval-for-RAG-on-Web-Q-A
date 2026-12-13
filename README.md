# Lexical vs. Neural Retrieval for RAG on Web Q&A

BLM3120 – Information Retrieval and Web Search · Term Project · Fall 2026
Emre Baliç – 25011610

A multi-agent data science workflow (smolagents) that ranks user-written web answers
(FiQA-2018, BEIR) for natural-language questions with three ranking algorithms and
compares them:

1. **TF-IDF** (baseline) – vector space model, cosine similarity
2. **BM25** (alternative) – probabilistic model, parameters k1, b
3. **Dense retrieval** (advanced) – `all-MiniLM-L6-v2` sentence embeddings, cosine similarity

A main agent plans the workflow, asks the user for approval and starts six task agents one
at a time (Transformation → Filtering → Feature Extraction → Outlier Detection → Algorithm
Execution → Evaluation). All numbers come from Python tools; the dataset is never sent to the LLM.

## Layout

```
src/
  config.py      paths and settings (.env)
  tools/         data operations used as agent tools
  agents/        main agent, six task agents, LLM-call logging
app/             Streamlit GUI (Dataset Manager, Workflow Runner, Results & Analysis)
experiments/     performance analysis scripts and results
data/raw/        downloaded dataset (not committed)
workspace/       shared workspace files written by the agents (not committed)
logs/            run logs and LLM-call logs (not committed)
```

## Setup (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install --no-cache-dir -r requirements.txt
copy .env.example .env   # then put your key in LLM_API_KEY
```

The CPU build of PyTorch is used: the dense embeddings are computed once and cached.

## Dataset

FiQA-2018 from the BEIR benchmark – https://github.com/beir-cellar/beir
(Hugging Face: `BeIR/fiqa`). ~57.6K answers, 648 test queries, human relevance judgments.
