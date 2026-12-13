"""The user's answers decide the approvals, so their parsing and logging are tested."""
from src.agents.recorder import RunRecorder, is_approval


def test_is_approval():
    for yes in ("Yes, start.", "yes remove them", "OK", "Evet, başla", "evet sil", "Approved"):
        assert is_approval(yes), yes
    for no in ("No", "Don't remove them", "do not remove", "keep them", "Hayır", "silme", "maybe later"):
        assert not is_approval(no), no


def test_ask_logs_question_and_answer():
    rec = RunRecorder(ask_handler=lambda q: "Yes, start.")
    assert rec.ask("Shall I start?", "plan_approval") == "Yes, start."
    q, a = rec.events[-2:]
    assert (q["kind"], q["topic"], q["text"]) == ("question", "plan_approval", "Shall I start?")
    assert (a["kind"], a["topic"], a["text"]) == ("answer", "plan_approval", "Yes, start.")
