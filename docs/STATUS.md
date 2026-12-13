# Status

Tick a criterion only after you have checked it. Update this file in the commit that ends a phase.

## Phase 0 - Skeleton

- [x] Repo layout, `src/config.py`, `requirements.txt`, `.gitignore`, `.env.example` pushed to `origin main`
- [x] `.env` filled; a test request to `anthropic/claude-haiku-4.5` returns an answer (2026-12-13)
- [ ] `.venv` imports `torch`, `smolagents`, `sentence_transformers`, `streamlit`

## Phase 1 - Data and algorithm tools

- [ ] FiQA downloads into `data/raw/`
- [ ] Transformation, filtering, feature extraction and outlier tools run from a script and write to `workspace/`
- [ ] TF-IDF, BM25 and dense retrieval return top-100 lists for the test queries
- [ ] Metrics (P@k, MAP, NDCG@10, Recall@100, overlap, Kendall tau, Wilcoxon) pass unit tests on a hand-computed example
- [ ] NDCG@10 on the test queries is in the range BEIR reports for FiQA (BM25 ~0.24, MiniLM ~0.37)

## Phase 2 - Agents

- [ ] Main agent and six task agents in smolagents; the main agent starts one task agent at a time
- [ ] The main agent asks for approval of the plan and of outlier removal
- [ ] Every LLM call is logged with agent, message, answer and duration
- [ ] A full run from one natural-language request finishes and its numbers match the tools' outputs

## Phase 3 - GUI

- [ ] Dataset Manager, Workflow Runner & Agent Monitor, Results & Analysis work in a real browser with no errors
- [ ] A full run started from the GUI, with approvals answered in the GUI

## Phase 4 - Performance analysis

- [ ] Runtime and memory on 10 / 50 / 100% of the corpus
- [ ] Effect of k and BM25 `k1` / `b`; with and without outlier removal; Wilcoxon results
- [ ] LLM calls and time per agent
- [ ] Tables and figures saved in `experiments/results/`

## Phase 5 - Report and submission

- [ ] Report (2 to 5 pages) with all sections in `docs/SPEC.md`, and screenshots of the three screens
- [ ] `TP_25011610.zip` built with the source and the report
