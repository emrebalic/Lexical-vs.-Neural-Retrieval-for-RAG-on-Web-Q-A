"""Runs the main agent in a background thread so the GUI stays live.

The agent's questions wait here until the user answers them in the Workflow Runner screen.
The object lives at module level, so it survives Streamlit reruns and page switches.
"""
from __future__ import annotations

import threading
import traceback

from src.agents.main_agent import Workflow
from src.agents.recorder import RunRecorder


class GuiSession:
    def __init__(self):
        self.question: str | None = None
        self._answer: str | None = None
        self._answered = threading.Event()
        self.rec = RunRecorder(ask_handler=self._ask)
        self.workflow = Workflow(self.rec)  # builds the agents (no LLM call yet) so the monitor can list them
        self.thread: threading.Thread | None = None
        self.error: str | None = None
        self.final_answers: list[str] = []

    # called from the agent thread
    def _ask(self, question: str) -> str:
        self._answered.clear()
        self.question = question
        self._answered.wait()
        self.question = None
        return self._answer or ""

    # called from the GUI
    def answer(self, text: str) -> None:
        self._answer = text
        self._answered.set()

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def send(self, message: str) -> None:
        if self.running:
            raise RuntimeError("The main agent is still working.")
        self.error = None
        self.thread = threading.Thread(target=self._run, args=(message,), daemon=True)
        self.thread.start()

    def _run(self, message: str) -> None:
        try:
            self.final_answers.append(self.workflow.send(message))
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.rec.event("error", text=traceback.format_exc())


_current: dict = {"session": None}


def get_session() -> GuiSession:
    if _current["session"] is None:
        _current["session"] = GuiSession()
    return _current["session"]


def new_session() -> GuiSession:
    _current["session"] = GuiSession()
    return _current["session"]
