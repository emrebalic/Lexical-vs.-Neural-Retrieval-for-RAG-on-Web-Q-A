"""Run the agent workflow with scripted user answers (for testing and for the report's example).

    .venv\\Scripts\\python -m experiments.scripted_run
"""
from __future__ import annotations

import json

from src.agents.main_agent import Workflow
from src.agents.recorder import RunRecorder

REQUEST = ("Rank the FiQA-2018 answers for the test questions with TF-IDF, BM25 (k1=0.9, b=0.4) "
           "and dense retrieval with all-MiniLM-L6-v2, top 100 results per query. Detect length "
           "outliers and near-duplicate answers and compare the three algorithms.")
ANSWERS = {"plan_approval": "Yes, start.", "outlier_removal": "Yes, remove them.", "clarification": "Use the defaults."}


def scripted(question: str) -> str:
    print(f"\n[main agent asks] {question}")
    kind = "outlier_removal" if "outlier" in question.lower() and "remov" in question.lower() else "plan_approval"
    print(f"[user] {ANSWERS[kind]}")
    return ANSWERS[kind]


def main() -> None:
    rec = RunRecorder(ask_handler=scripted)
    wf = Workflow(rec)
    print("FINAL:\n", wf.send(REQUEST))
    print(json.dumps(rec.llm_stats(), indent=1))
    print("run log:", rec.run_log)


if __name__ == "__main__":
    main()
