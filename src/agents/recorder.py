"""Run log shared by all agents: events, LLM calls, agent status and the user's decisions.

The CLI and the GUI both read from it; the GUI also answers the main agent's questions
through `ask_handler`.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from typing import Callable

from src.config import LOG_DIR

APPROVE_WORDS = ("yes", "y", "ok", "okay", "sure", "approve", "approved", "start", "go",
                 "proceed", "remove", "evet", "tamam", "onay", "başla", "sil")
DECLINE_WORDS = ("no", "n", "don't", "dont", "do not", "keep", "stop", "cancel", "decline",
                 "hayır", "hayir", "tut", "silme", "iptal")


def is_approval(answer: str) -> bool:
    words = answer.lower().replace(",", " ").replace(".", " ").replace("!", " ").split()
    text = " ".join(words)
    if any(w in words for w in DECLINE_WORDS) or any(p in text for p in ("do not", "don't")):
        return False
    return any(w in words for w in APPROVE_WORDS)


class RunRecorder:
    def __init__(self, ask_handler: Callable[[str], str] | None = None):
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_log = LOG_DIR / f"run_{self.run_id}.jsonl"
        self.llm_log = LOG_DIR / f"llm_calls_{self.run_id}.jsonl"
        self.events: list[dict] = []
        self.llm_calls: list[dict] = []
        self.agent_status: dict[str, str] = {}
        self.current_agent: str | None = None
        self.approvals: dict[str, bool] = {}
        self.tool_results: dict[str, list[dict]] = {}
        self.ask_handler = ask_handler or (lambda q: input(f"\n[main agent asks] {q}\n> "))
        self._lock = threading.Lock()
        self.t0 = time.perf_counter()

    def _write(self, path, record: dict) -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def event(self, kind: str, **data) -> dict:
        rec = {"time": datetime.now().strftime("%H:%M:%S"),
               "elapsed_s": round(time.perf_counter() - self.t0, 2), "kind": kind, **data}
        with self._lock:
            self.events.append(rec)
            self._write(self.run_log, rec)
        return rec

    def llm_call(self, **data) -> None:
        rec = {"time": datetime.now().strftime("%H:%M:%S"), "n": len(self.llm_calls) + 1, **data}
        with self._lock:
            self.llm_calls.append(rec)
            self._write(self.llm_log, rec)

    def ask(self, question: str, kind: str) -> str:
        self.event("question", topic=kind, text=question)
        answer = self.ask_handler(question)
        self.event("answer", topic=kind, text=answer)
        return answer

    def set_status(self, agent: str, status: str) -> None:
        self.agent_status[agent] = status
        self.current_agent = agent if status == "running" else None
        self.event("status", agent=agent, status=status)

    def add_tool_result(self, tool: str, result: dict) -> None:
        agent = self.current_agent or "main_agent"
        self.tool_results.setdefault(agent, []).append({"tool": tool, "result": result})
        self.event("tool_result", agent=agent, tool=tool)

    def llm_stats(self) -> dict:
        """Number of LLM calls and seconds spent per agent."""
        out: dict = {}
        for c in self.llm_calls:
            s = out.setdefault(c["agent"], {"calls": 0, "seconds": 0.0, "input_tokens": 0, "output_tokens": 0})
            s["calls"] += 1
            s["seconds"] = round(s["seconds"] + c["seconds"], 2)
            s["input_tokens"] += c.get("input_tokens") or 0
            s["output_tokens"] += c.get("output_tokens") or 0
        return out
