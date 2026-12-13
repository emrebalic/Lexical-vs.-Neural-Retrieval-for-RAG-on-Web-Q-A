"""The language model every agent consults, with every call written to the run log."""
from __future__ import annotations

import time

from smolagents import OpenAIServerModel

from src import config
from src.agents.recorder import RunRecorder


def _content_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(p.get("text", f"<{p.get('type')}>") for p in content if isinstance(p, dict))


def render_messages(messages) -> list[dict]:
    out = []
    for m in messages:
        role = m["role"] if isinstance(m, dict) else m.role
        content = m["content"] if isinstance(m, dict) else m.content
        out.append({"role": str(getattr(role, "value", role)), "content": _content_text(content)})
    return out


def render_answer(msg) -> dict:
    calls = [{"tool": c.function.name, "arguments": c.function.arguments} for c in (msg.tool_calls or [])]
    return {"content": _content_text(msg.content), "tool_calls": calls}


class LoggedModel(OpenAIServerModel):
    """OpenAI-compatible model (each::labs router) that records agent, messages, answer, duration."""

    def __init__(self, agent_name: str, recorder: RunRecorder):
        if not (config.LLM_API_KEY and config.LLM_MODEL_ID and config.LLM_API_BASE):
            raise RuntimeError("LLM_API_BASE, LLM_API_KEY and LLM_MODEL_ID must be set in .env")
        super().__init__(model_id=config.LLM_MODEL_ID, api_base=config.LLM_API_BASE,
                         api_key=config.LLM_API_KEY, temperature=0.0)
        self.agent_name = agent_name
        self.recorder = recorder

    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
        t0 = time.perf_counter()
        sent = render_messages(messages)
        tools = [t.name for t in (tools_to_call_from or [])]
        try:
            out = super().generate(messages, stop_sequences=stop_sequences, response_format=response_format,
                                   tools_to_call_from=tools_to_call_from, **kwargs)
        except Exception as e:
            self.recorder.llm_call(agent=self.agent_name, seconds=round(time.perf_counter() - t0, 3),
                                   messages=sent, tools=tools, answer={"error": str(e)})
            raise
        usage = out.token_usage
        self.recorder.llm_call(
            agent=self.agent_name, seconds=round(time.perf_counter() - t0, 3), messages=sent, tools=tools,
            answer=render_answer(out),
            input_tokens=getattr(usage, "input_tokens", None), output_tokens=getattr(usage, "output_tokens", None),
        )
        return out
