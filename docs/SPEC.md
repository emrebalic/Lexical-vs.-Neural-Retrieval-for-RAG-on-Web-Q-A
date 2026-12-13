# Spec

What the course assignment (BLM3120 Term Project, Fall 2026) and the owner's 1-page proposal
require. The original PDFs are not in the repo; this file is the reference.

## Problem

Rank user-written web answers for natural-language questions and compare how well three
methods put the relevant answers on top. Algorithm family: ranking.

1. TF-IDF (baseline): vector space model, cosine similarity.
2. BM25 (alternative): term-frequency saturation and length normalisation, parameters `k1`, `b`.
3. Dense retrieval (advanced): `sentence-transformers/all-MiniLM-L6-v2` embeddings, cosine similarity.

All three rank the same corpus for the same queries and are evaluated with the same measures.

## Dataset

FiQA-2018 from BEIR. Source: https://github.com/beir-cellar/beir (Hugging Face `BeIR/fiqa`).
`corpus.jsonl`, `queries.jsonl`, qrels TSV. ~57.6K answers, 648 test queries, ~2.6 relevant
answers per query. Test queries are the hold-out set; dev queries tune BM25.

## Architecture

- Built with smolagents. The main agent and all task agents are smolagents agents.
- Data operations are Python functions (tools) the agents call.
- The main agent creates one task agent per task, starts ONE at a time, waits for its report,
  checks it, then starts the next one or repeats the failed one. It keeps a log of all start
  messages and reports and writes the final summary.
- A task agent performs one task, reports to the main agent, and never starts another agent.
- Agents exchange file paths in the shared workspace (`workspace/`), never the data.

## Task agents

| # | Agent | Does | Reports |
|---|---|---|---|
| 1 | Transformation | JSONL/TSV to tables; normalise text and IDs; types, missing values | records and features before and after |
| 2 | Filtering | drop empty and duplicate documents, unjudged queries; test = hold-out, dev = BM25 tuning | sizes of each part |
| 3 | Feature extraction | TF-IDF matrix, BM25 index, dense embeddings (computed once, cached) | number and type of features |
| 4 | Outlier detection | extreme lengths (IQR), near-duplicate answers; removed only after user approval | method and number of outliers |
| 5 | Execution | top-100 results per query for each method; time and memory | parameters and runtime of each algorithm |
| 6 | Evaluation | measures below on the test queries | results of each algorithm |

## LLM communication

- Every agent decides its next step by consulting the LLM. It sends its role and rules, the
  tools it may use (main agent: the task agents), its task, and the steps so far with results.
- The LLM answers with a tool call (main agent: start a task agent) or the final report.
- The dataset is never sent to the LLM: only paths, counts, small samples, summary statistics.
- All numbers in reports come from the tools, not the LLM.
- Every LLM call is logged: agent, message sent, answer received, duration.

## User interaction

- The user talks only to the main agent, in natural language: dataset, family, the three
  algorithms, main parameters.
- The main agent presents its plan and asks for approval before starting.
- It asks for approval before a permanent data change (removing outliers).
- The user follows progress and can give follow-ups afterwards (change a parameter, rerun
  only some agents).

## GUI (Streamlit)

1. Dataset Manager: record counts, feature summaries and distributions, filtering and
   browsing of samples.
2. Workflow Runner & Agent Monitor: enter the task, start it, answer the main agent's
   questions; show the running agent, the main-agent/task-agent messages, live status of each task.
3. Results & Analysis: measures of all three side by side, top-5 results of each method for any
   query, charts and comparison tables, export of results and plots.

## Evaluation and performance analysis

- Precision@k, MAP, NDCG@10, Recall@100.
- Agreement between rankings: top-10 overlap, Kendall tau.
- Wilcoxon signed-rank test on per-query NDCG.
- Runtime of each task agent and each algorithm on 10 / 50 / 100% of the corpus (all relevant
  documents kept); memory use and scalability.
- Effect of k and of BM25 `k1` / `b`.
- Results with and without outlier removal.
- Number of LLM calls and time spent by the main agent and each task agent.
- All results as tables and charts.

## Deliverables

- Report, 2 to 5 pages excluding figures and references, covering: motivation and environment
  (language, library and version, model, OS); dataset; design diagram with message order; each
  task agent (task, tools, input, output, report); the prompts of every agent and an example
  agent-LLM exchange; an example user interaction; the three algorithms (assumptions,
  complexity, parameters); use case with screenshots of all three screens; results; discussion;
  technical challenges; conclusions and future work.
- `TP_25011610.zip` with all source files and the report, emailed by the owner.
- Deadline: Sunday 13 Dec 2026, 23:59. Late work loses points in proportion to the delay.
- Demo in class (14 or 21 Dec 2026): run the app, then make an unannounced small change live
  and explain its effect. About 4 to 5 minutes.
