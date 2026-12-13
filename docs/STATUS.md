# Status

Tick a criterion only after you have checked it. Update this file in the commit that ends a phase.

## Phase 0 - Skeleton

- [x] Repo layout, `src/config.py`, `requirements.txt`, `.gitignore`, `.env.example` pushed to `origin main`
- [x] `.env` filled; a test request to `anthropic/claude-haiku-4.5` returns an answer (2026-12-13)
- [x] `.venv` imports `torch` 2.15.0+cpu, `smolagents` 1.26.0, `sentence_transformers`, `streamlit` 1.68.0

## Phase 1 - Data and algorithm tools

- [x] FiQA downloads into `data/raw/` (57,638 answers, 6,648 queries, 17,110 judgments)
- [x] Transformation, filtering, feature extraction and outlier tools run from `experiments.run_pipeline` and write to `workspace/`
- [x] TF-IDF, BM25 and dense retrieval return top-100 lists for the 648 test queries
- [x] Metrics pass unit tests on hand-computed examples (`pytest -q tests`, 10 passed)
- [x] NDCG@10 on the test queries matches BEIR: BM25 0.2348 (BEIR 0.236), MiniLM 0.3681 (SBERT reports 0.369); TF-IDF 0.1682

Notes: dense corpus encoding took 1229 s on CPU (12 threads) and is cached in `workspace/cache/`.
Outliers at default settings: 204 short, 358 long, 81 near-duplicates (643, 1.1%); 27 are judged test documents.

## Phase 2 - Agents

- [x] Main agent and six task agents in smolagents; the main agent starts one task agent at a time (enforced in `StartTaskAgent`)
- [x] The main agent asks for approval of the plan and of outlier removal (both enforced in code)
- [x] Every LLM call is logged with agent, message, answer, duration and tokens (`logs/llm_calls_*.jsonl`)
- [x] A full run from one natural-language request finishes (scripted, 100 s, 25 LLM calls) and its numbers match the tools' outputs

## Phase 3 - GUI

- [x] Dataset Manager, Workflow Runner & Agent Monitor, Results & Analysis work in a real browser with no server errors
- [x] A full run started from the GUI, with approvals answered in the GUI (plan approved, outlier removal declined)
- [x] A follow-up from the GUI ("set BM25 k1=1.2, b=0.75, run only the last two agents") reran only execution and evaluation

## Phase 4 - Performance analysis

- [x] Runtime and memory on 10 / 50 / 100% of the corpus, per algorithm and per workflow step (`experiments.performance scaling`)
- [x] Effect of k and BM25 `k1` / `b` (dev grid: best 0.9 / 0.4 = defaults); with and without outlier removal; Wilcoxon results
- [x] LLM calls and time per agent (`llm_usage.csv`, two completed runs)
- [x] Tables and figures saved in `experiments/results/`; all tables in `experiments/results/summary.md`

Notes: the C: drive ran out of space during the first scaling run (2026-12-13). Subset embeddings are now
sliced from the full-corpus embeddings and `03_embeddings.npy` is a hard link to the cache file.
Dense encoding was measured separately: 2,941 / 5,757 / 57,598 docs in 65 / 122 / 1229 s (~46 docs/s).

## Phase 5 - Report and submission

- [x] Report with all sections in `docs/SPEC.md` and screenshots of the three screens: `docs/report/TP_25011610_report.pdf`
  (5 pages of text, tables and references, measured by printing the report with every figure removed; 10 figures
  sit inside their sections, 9 pages in all; source `docs/report/report.html`). Follows the 12 report items of the
  assignment in order; every performance result of section 4 is given as a table (Tables 1-8) and a chart.
  Includes the dataset source URL.
- [x] `TP_25011610.zip` built with `make_zip.py`: the report PDF at the top and, in `source_code/`, the source and two example run logs
- [x] GUI checked against section 2.7 of the assignment on 2026-12-13: every function of the three screens works;
  fixed the unreadable highlighted cells and the agreement table on Results & Analysis
- [x] Demo preparation (2026-12-13): `docs/DEMO.md` lists how to change a parameter, add a report field and switch an
  agent off, with the expected effects (kept out of the zip). Fixed two demo risks: a switched-off outlier agent no
  longer leaves an earlier removal mask in effect, and Results & Analysis reads the measure names from the run, so
  changing `NDCG_K`, `TOP_K` or `AGREEMENT_K` does not break the screen
- [x] Demo rehearsal (2026-12-13, runs 20261213_210827 and 211803): the main agent had computed a runtime ratio
  itself ("4.3x slower", wrong). `evaluate_rankings` now returns the time and memory difference and ratio per pair,
  and with `compare_with` the change of every measure, time and memory against an earlier run; main rules 6 and 8
  (and Listing 2 in the report) say so. In the rerun every ratio in the final answers came from the tool.
- [ ] The owner emails the zip (not done by the agent)
