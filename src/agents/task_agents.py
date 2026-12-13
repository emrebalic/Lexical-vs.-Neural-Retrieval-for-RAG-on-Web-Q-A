"""The six task agents: their tools, instructions, and how they are built.

Each tool calls a function in `src/tools/` and returns that function's report as JSON.
The report is also stored in the run log, so the numbers the main agent sees can be checked
against what the tools produced.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from smolagents import Tool, ToolCallingAgent, tool

from src import params
from src.agents.llm import LoggedModel
from src.agents.recorder import RunRecorder
from src.tools import evaluation, features, filtering, outliers, retrieval, transform

COMMON_RULES = """
Rules:
- You do exactly one task of the workflow, the one described above. You never start other agents.
- You work only through your tools. You never see the dataset; the tools read and write files
  in the shared workspace and return reports with counts and statistics.
- Choose the tool parameters from the instruction of the main agent; otherwise use the defaults.
- Every number in your report must be copied from a tool result. Never compute, estimate or
  invent a number yourself: no sums, differences, ratios or percentages that the tool did not return.
- If a tool returns an error, you may retry once with corrected parameters; otherwise report the failure.
- Finish by calling final_answer with a short report in this format:
  status: success | failed
  summary: one or two sentences on what you did
  numbers: the key figures from the tool results (name: value)
  outputs: the files written
"""


@dataclass
class AgentSpec:
    name: str
    title: str
    description: str          # what the main agent sees in its tool list
    task: str                 # the role part of the agent's own instructions
    tools: list = field(default_factory=list)


def _dump(report: dict) -> str:
    return json.dumps(report, ensure_ascii=False, default=str)


def make_specs(rec: RunRecorder) -> list[AgentSpec]:
    """Build the task-agent specs; the tools close over the run recorder."""

    def result(tool_name: str, report: dict) -> str:
        rec.add_tool_result(tool_name, report)
        return _dump(report)

    # Agent 1 - Data transformation
    @tool
    def download_fiqa() -> str:
        """Download the FiQA-2018 dataset (BEIR) into data/raw/fiqa if it is not there yet.

        Returns:
            JSON report with the status and the raw data path.
        """
        return result("download_fiqa", transform.download_dataset())

    @tool
    def transform_raw_data() -> str:
        """Load corpus.jsonl, queries.jsonl and the qrels TSV files and convert them into clean,
        uniform tables (string IDs, normalised text, integer grades, missing values filled).

        Returns:
            JSON report with record and feature counts before and after, and the output files.
        """
        return result("transform_raw_data", transform.transform_dataset())

    # Agent 2 - Data filtering
    @tool
    def filter_records() -> str:
        """Remove empty and duplicate documents, unjudged queries and the unused train queries;
        keep test queries as the hold-out set and dev queries for BM25 tuning.

        Returns:
            JSON report with the sizes before and after each filter and of each query split.
        """
        return result("filter_records", filtering.filter_dataset())

    # Agent 3 - Feature extraction
    @tool
    def extract_features(methods: str = "tfidf,bm25,dense") -> str:
        """Build the representations the rankers need: term counts (TF-IDF and BM25), the
        TF-IDF matrix, and dense sentence embeddings (cached after the first run).

        Args:
            methods: Comma-separated subset of tfidf, bm25, dense.

        Returns:
            JSON report with vocabulary size, matrix shapes, embedding size and timings.
        """
        chosen = [m.strip() for m in methods.split(",") if m.strip()]
        return result("extract_features", features.extract_features(chosen))

    # Agent 4 - Outlier detection
    @tool
    def detect_outliers(iqr_factor: float = params.OUTLIER_IQR_FACTOR,
                        near_dup_threshold: float = params.NEAR_DUP_THRESHOLD) -> str:
        """Find documents with extreme lengths (IQR fences on log word count) and near-duplicate
        documents (embedding cosine similarity). Does not change any data.

        Args:
            iqr_factor: Multiplier of the IQR for the length fences.
            near_dup_threshold: Cosine similarity at or above which a document is a near-duplicate.

        Returns:
            JSON report with the method, the number of outliers of each kind and examples.
        """
        return result("detect_outliers", outliers.detect_outliers(iqr_factor, near_dup_threshold))

    @tool
    def apply_outlier_decision(remove: bool, reasons: str = "length,near_duplicate") -> str:
        """Apply the user's decision on the detected outliers. Removing them is only allowed
        after the user has approved it; keeping them is always allowed.

        Args:
            remove: True to remove the detected outliers, False to keep all documents.
            reasons: Comma-separated kinds to remove: length, near_duplicate.

        Returns:
            JSON report with the number of documents removed and left.
        """
        if remove and not rec.approvals.get("outlier_removal"):
            return _dump({"error": "The user has not approved outlier removal. Report this to the main agent."})
        kinds = [r.strip() for r in reasons.split(",") if r.strip()]
        return result("apply_outlier_decision", outliers.apply_outlier_decision(remove, kinds))

    # Agent 5 - Algorithm execution
    @tool
    def run_ranking_algorithms(methods: str = "tfidf,bm25,dense", top_k: int = params.TOP_K,
                               bm25_k1: float = params.BM25_K1, bm25_b: float = params.BM25_B,
                               corpus_fraction: float = params.CORPUS_FRACTION,
                               use_outlier_mask: bool = True, query_split: str = params.QUERY_SPLIT,
                               tag: str = "main") -> str:
        """Rank the documents for every query with TF-IDF, BM25 and dense retrieval under the
        same conditions and save the top-k lists.

        Args:
            methods: Comma-separated subset of tfidf, bm25, dense.
            top_k: Number of results kept per query.
            bm25_k1: BM25 term-frequency saturation parameter.
            bm25_b: BM25 length-normalisation parameter.
            corpus_fraction: Share of the corpus to rank, between 0 and 1 (judged documents are always kept).
            use_outlier_mask: Leave out the documents removed by outlier detection.
            query_split: test (hold-out evaluation) or dev (tuning).
            tag: Name of this run; the evaluation agent needs the same tag.

        Returns:
            JSON report with the parameters, runtime and peak memory of each algorithm.
        """
        chosen = [m.strip() for m in methods.split(",") if m.strip()]
        return result("run_ranking_algorithms", retrieval.run_algorithms(
            chosen, top_k, bm25_k1, bm25_b, corpus_fraction, use_outlier_mask, query_split, tag))

    # Agent 6 - Evaluation
    @tool
    def evaluate_rankings(tag: str = "main", compare_with: str = "") -> str:
        """Evaluate the saved rankings of a run on its queries: Precision@k, MAP@100, NDCG@10,
        Recall@100 per algorithm; overlap, Kendall tau, a Wilcoxon test and the time and memory
        difference and ratio per pair.

        Args:
            tag: Name of the run to evaluate (the tag given to the execution agent).
            compare_with: Tag of an earlier, evaluated run to compare with (for example "main"
                when a follow-up reruns an algorithm with other parameters); empty for none.

        Returns:
            JSON report with the mean measures per algorithm, the best algorithm per measure,
            the agreement, significance and cost results, and, with compare_with, the change of
            every measure, of the time and of the memory against the earlier run.
        """
        return result("evaluate_rankings", evaluation.evaluate_runs(tag, compare_with=compare_with))

    return [
        AgentSpec("transformation_agent", "Data Transformation",
                  "Agent 1. Loads the raw FiQA files and converts them into clean, uniform tables; "
                  "reports records and features before and after.",
                  "You are the Data Transformation agent. Make sure the raw dataset is present "
                  "(download it if needed), then convert it into clean tables.",
                  [download_fiqa, transform_raw_data]),
        AgentSpec("filtering_agent", "Data Filtering",
                  "Agent 2. Removes invalid, duplicate and irrelevant records and sets aside the "
                  "hold-out (test) queries; reports the sizes.",
                  "You are the Data Filtering agent. Filter the transformed tables.",
                  [filter_records]),
        AgentSpec("feature_extraction_agent", "Feature Extraction",
                  "Agent 3. Builds term counts, the TF-IDF matrix and dense embeddings; reports "
                  "the number and type of features.",
                  "You are the Feature Extraction agent. Build the representations for the "
                  "requested ranking methods.",
                  [extract_features]),
        AgentSpec("outlier_detection_agent", "Outlier Detection",
                  "Agent 4. Detects length outliers and near-duplicate documents and reports them; "
                  "applies the user's removal decision when instructed to.",
                  "You are the Outlier Detection agent. If the instruction asks you to detect, call "
                  "detect_outliers only. If it gives the user's decision, call apply_outlier_decision "
                  "with that decision only.",
                  [detect_outliers, apply_outlier_decision]),
        AgentSpec("execution_agent", "Algorithm Execution",
                  "Agent 5. Runs TF-IDF, BM25 and dense retrieval on the prepared data; reports the "
                  "parameters, runtime and memory of each algorithm.",
                  "You are the Algorithm Execution agent. Run the three ranking algorithms with the "
                  "parameters in the instruction.",
                  [run_ranking_algorithms]),
        AgentSpec("evaluation_agent", "Evaluation",
                  "Agent 6. Evaluates the three rankings on the hold-out queries with the same "
                  "measures; reports the results of each algorithm.",
                  "You are the Evaluation agent. Evaluate the run named in the instruction.",
                  [evaluate_rankings]),
    ]


def build_task_agent(spec: AgentSpec, rec: RunRecorder) -> ToolCallingAgent:
    return ToolCallingAgent(
        tools=spec.tools,
        model=LoggedModel(spec.name, rec),
        name=spec.name,
        description=spec.description,
        instructions=spec.task + "\n" + COMMON_RULES,
        max_steps=params.TASK_AGENT_MAX_STEPS,
        max_tool_threads=1,
        verbosity_level=0,
    )


class StartTaskAgent(Tool):
    """Tool of the main agent: start one task agent with an instruction and return its report."""

    inputs = {"instruction": {"type": "string",
                              "description": "What the task agent must do, with all parameters it needs."}}
    output_type = "string"

    def __init__(self, spec: AgentSpec, rec: RunRecorder):
        self.name = spec.name
        self.description = spec.description
        self.spec, self.rec = spec, rec
        self.agent = build_task_agent(spec, rec)
        super().__init__()

    def forward(self, instruction: str) -> str:
        rec = self.rec
        if not rec.approvals.get("plan_approval"):
            return _dump({"agent": self.name, "status": "refused",
                          "reason": "The user has not approved the plan yet. Ask with ask_user(kind='plan_approval')."})
        if rec.current_agent is not None:
            return _dump({"agent": self.name, "status": "refused",
                          "reason": f"{rec.current_agent} is still running; start one agent at a time."})
        rec.set_status(self.name, "running")
        rec.event("start", agent=self.name, instruction=instruction)
        before = len(rec.tool_results.get(self.name, []))
        try:
            answer = str(self.agent.run(instruction, reset=True))
            status = "failed" if "status: failed" in answer.lower() else "success"
        except Exception as e:  # the main agent decides whether to retry
            answer, status = f"status: failed\nsummary: {type(e).__name__}: {e}", "failed"
        tool_results = rec.tool_results.get(self.name, [])[before:]
        if not tool_results:
            status = "failed"
        rec.set_status(self.name, "done" if status == "success" else "failed")
        rec.event("report", agent=self.name, status=status, report=answer)
        return _dump({"agent": self.name, "status": status, "report": answer,
                      "tool_results": [{"tool": t["tool"], "result": _compact(t["result"])} for t in tool_results]})


def _compact(report: dict) -> dict:
    """Tool results as the main agent sees them: without file lists and examples."""
    return {k: v for k, v in report.items() if k not in ("outputs", "examples")}
