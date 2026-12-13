"""The main agent (orchestrator): plans, asks the user, starts the task agents one at a time."""
from __future__ import annotations

from smolagents import Tool, ToolCallingAgent

from src import params
from src.agents.llm import LoggedModel
from src.agents.recorder import RunRecorder, is_approval
from src.agents.task_agents import StartTaskAgent, make_specs

MAIN_INSTRUCTIONS = """You are the main agent (orchestrator) of a multi-agent data science workflow
that compares three ranking algorithms on the FiQA-2018 web Q&A dataset (BEIR):
TF-IDF (baseline), BM25 (alternative) and dense retrieval with all-MiniLM-L6-v2 (advanced).
The user talks only to you. Your tools are the task agents and ask_user.

The workflow has six tasks, in this order:
{agent_list}

Rules:
1. Before starting any task agent, present your plan as a numbered list (tasks, algorithms and
   main parameters) and ask for approval with ask_user(kind="plan_approval"). If the user does
   not approve, adjust the plan to their answer and ask again.
2. Start ONE task agent per step and wait for its report before you start the next one.
3. Give each task agent a precise instruction with every parameter it needs, taken from the
   user's request or from the defaults below.
4. Check each report: it must have status success and tool_results with numbers. If it failed,
   start the same agent again at most {retries} time(s) with a corrected instruction; if it fails
   again, stop and explain the problem to the user.
5. Outlier removal changes the data permanently. After the outlier detection report, ask the user
   with ask_user(kind="outlier_removal"), quoting the numbers of outliers from the report. Then
   start outlier_detection_agent again with the instruction to apply the decision
   (remove=True only if the user approved, otherwise remove=False).
6. Never invent numbers. Every number you give must come from a task agent's tool_results;
   do not compute differences, ratios or percentages yourself (the evaluation results contain them,
   also for time and memory); leave out any number that is not there.
7. Follow-up requests: start only the agents that are needed. A change of a ranking parameter
   needs execution_agent then evaluation_agent; a new outlier decision needs
   outlier_detection_agent, execution_agent and evaluation_agent. Ask for plan approval again
   with a short plan before you start.
8. Pass the same run tag to execution_agent and evaluation_agent (default "main"). In a follow-up,
   tell evaluation_agent to compare with the earlier run's tag.
9. Finish with final_answer: a short summary for the user that compares the three algorithms
   (NDCG@10, MAP@100, Recall@100, runtime), names the best one and states the outlier decision.
10. If a tool keeps returning an error or a refusal, stop after two attempts and tell the user
    exactly which step failed and the error message. Never replace results with general advice.

Defaults: top_k={top_k}, BM25 k1={k1}, b={b}, corpus_fraction={fraction}, query split="{split}",
outlier IQR factor={iqr}, near-duplicate threshold={dup}.
{disabled}"""


class AskUser(Tool):
    name = "ask_user"
    description = ("Ask the user a question and wait for the answer. Use kind='plan_approval' before "
                   "starting the workflow, kind='outlier_removal' before removing outliers, and "
                   "kind='clarification' for anything else.")
    inputs = {
        "question": {"type": "string", "description": "The question, with the facts the user needs to decide."},
        "kind": {"type": "string", "description": "plan_approval, outlier_removal or clarification."},
    }
    output_type = "string"

    def __init__(self, rec: RunRecorder):
        self.rec = rec
        super().__init__()

    def forward(self, question: str, kind: str) -> str:
        question = question.replace("\\n", "\n")  # the model sometimes double-escapes line breaks
        answer = self.rec.ask(question, kind)
        if kind in ("plan_approval", "outlier_removal"):
            approved = is_approval(answer)
            self.rec.approvals[kind] = approved
            return f"User answered: {answer!r}. Recorded decision for {kind}: {'APPROVED' if approved else 'NOT APPROVED'}."
        return f"User answered: {answer!r}"


def build_main_agent(rec: RunRecorder) -> ToolCallingAgent:
    specs = [s for s in make_specs(rec) if s.name not in params.DISABLED_AGENTS]
    for s in specs:
        rec.agent_status[s.name] = "pending"
    agent_list = "\n".join(f"{i}. {s.name}: {s.description}" for i, s in enumerate(specs, start=1))
    disabled = ""
    if params.DISABLED_AGENTS:
        disabled = (f"These agents are switched off and must be skipped: {', '.join(params.DISABLED_AGENTS)}. "
                    "Say so in your plan.")
    instructions = MAIN_INSTRUCTIONS.format(
        agent_list=agent_list, retries=params.MAX_RETRIES, top_k=params.TOP_K, k1=params.BM25_K1,
        b=params.BM25_B, fraction=params.CORPUS_FRACTION, split=params.QUERY_SPLIT,
        iqr=params.OUTLIER_IQR_FACTOR, dup=params.NEAR_DUP_THRESHOLD, disabled=disabled)
    tools = [StartTaskAgent(s, rec) for s in specs] + [AskUser(rec)]
    return ToolCallingAgent(
        tools=tools, model=LoggedModel("main_agent", rec), name="main_agent",
        instructions=instructions, max_steps=params.MAIN_AGENT_MAX_STEPS,
        max_tool_threads=1, verbosity_level=1,
    )


class Workflow:
    """One conversation between the user and the main agent (first request and follow-ups)."""

    def __init__(self, rec: RunRecorder | None = None):
        self.rec = rec or RunRecorder()
        self.agent = build_main_agent(self.rec)
        self.turns = 0

    def send(self, message: str) -> str:
        self.rec.event("user", text=message)
        self.rec.agent_status["main_agent"] = "running"  # not current_agent: that marks task agents only
        if self.turns > 0:  # a follow-up must be approved again
            self.rec.approvals.pop("plan_approval", None)
        try:
            answer = str(self.agent.run(message, reset=self.turns == 0))
        finally:
            self.turns += 1
            self.rec.agent_status["main_agent"] = "done"
            self.rec.current_agent = None
        self.rec.event("final", text=answer, llm_stats=self.rec.llm_stats())
        return answer
