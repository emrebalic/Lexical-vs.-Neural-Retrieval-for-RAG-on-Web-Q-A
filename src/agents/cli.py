"""Talk to the main agent in the terminal.

    .venv\\Scripts\\python -m src.agents.cli "Compare TF-IDF, BM25 and dense retrieval on FiQA ..."
"""
from __future__ import annotations

import json
import sys

from src.agents.main_agent import Workflow


def main() -> None:
    first = " ".join(sys.argv[1:]) or input("Task for the main agent:\n> ")
    wf = Workflow()
    print(f"Run log: {wf.rec.run_log}\nLLM-call log: {wf.rec.llm_log}")
    message = first
    while message.strip():
        answer = wf.send(message)
        print(f"\n[main agent] {answer}\n")
        print("LLM calls per agent:", json.dumps(wf.rec.llm_stats(), indent=1))
        message = input("\nFollow-up request (empty line to quit):\n> ")


if __name__ == "__main__":
    main()
