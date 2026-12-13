"""Screen 2 - Workflow Runner & Agent Monitor.

The user talks only to the main agent. The monitor refreshes every second while the agents work.
"""
import json

import pandas as pd
import streamlit as st

from app.session import get_session, new_session
from src import params

EXAMPLE = ("Rank the FiQA-2018 answers for the test questions with TF-IDF, BM25 (k1=0.9, b=0.4) and "
           "dense retrieval (all-MiniLM-L6-v2), top 100 results per query. Detect length outliers and "
           "near-duplicate answers, and compare the three algorithms.")
ICON = {"pending": "⚪", "running": "🔵", "done": "🟢", "failed": "🔴", "skipped": "⚫"}

st.title("Workflow Runner & Agent Monitor")
s = get_session()

top = st.columns([4, 1])
top[0].caption(f"Run log: `{s.rec.run_log.name}` · LLM-call log: `{s.rec.llm_log.name}` · "
               f"switched-off agents: {params.DISABLED_AGENTS or 'none'}")
if top[1].button("New conversation", disabled=s.running):
    s = new_session()
    st.rerun()


@st.fragment(run_every=1.0)
def monitor():
    s = get_session()
    busy = s.running
    if st.session_state.get("busy") and not busy:  # run finished: redraw the page to show the input box
        st.session_state["busy"] = False
        st.rerun()
    st.session_state["busy"] = busy
    status = dict(s.rec.agent_status)
    task_agents = [a for a in status if a != "main_agent"]

    # progress of the six tasks
    done = sum(status[a] == "done" for a in task_agents)
    st.progress(done / max(len(task_agents), 1),
                text=f"{done}/{len(task_agents)} tasks finished" +
                     (f" · running: **{s.rec.current_agent}**" if s.rec.current_agent else ""))
    cols = st.columns(max(len(task_agents), 1))
    stats = s.rec.llm_stats()
    for col, a in zip(cols, task_agents):
        st_ = status[a]
        col.markdown(f"{ICON.get(st_, '⚪')} **{a.replace('_agent', '').replace('_', ' ').title()}**  \n"
                     f"{st_} · {stats.get(a, {}).get('calls', 0)} LLM calls")

    chat, msgs = st.columns([3, 2])
    with chat:
        st.subheader("Conversation with the main agent")
        for e in s.rec.events:
            if e["kind"] == "user":
                st.chat_message("user").write(e["text"])
            elif e["kind"] == "question":
                st.chat_message("assistant").write(e["text"])
            elif e["kind"] == "answer":
                st.chat_message("user").write(e["text"])
            elif e["kind"] == "final":
                st.chat_message("assistant").markdown(e["text"])
            elif e["kind"] == "error":
                st.error(e["text"][-1500:])

        if s.question:
            st.warning("The main agent is waiting for your answer.")
            c1, c2 = st.columns(2)
            if c1.button("Yes, approve", type="primary", key=f"yes{len(s.rec.events)}"):
                s.answer("Yes, approved.")
                st.rerun(scope="fragment")
            if c2.button("No", key=f"no{len(s.rec.events)}"):
                s.answer("No, do not do it.")
                st.rerun(scope="fragment")
            with st.form(f"answer{len(s.rec.events)}", clear_on_submit=True):
                text = st.text_input("Or write your answer")
                if st.form_submit_button("Send answer") and text:
                    s.answer(text)
                    st.rerun(scope="fragment")
        elif s.running:
            st.info("The agents are working...")

    with msgs:
        st.subheader("Main agent ↔ task agents")
        for e in s.rec.events:
            if e["kind"] == "start":
                with st.expander(f"→ {e['time']} start {e['agent']}"):
                    st.write(e["instruction"])
            elif e["kind"] == "report":
                mark = "✅" if e["status"] == "success" else "❌"
                with st.expander(f"← {e['time']} {mark} report of {e['agent']}"):
                    st.text(e["report"])

    st.subheader("LLM calls")
    if s.rec.llm_calls:
        df = pd.DataFrame([{"#": c["n"], "time": c["time"], "agent": c["agent"], "seconds": c["seconds"],
                            "input tokens": c.get("input_tokens"), "output tokens": c.get("output_tokens"),
                            "answer": json.dumps(c["answer"], ensure_ascii=False)[:160]}
                           for c in s.rec.llm_calls])
        st.dataframe(df.iloc[::-1], width="stretch", hide_index=True, height=240)
        with st.expander("Calls and time per agent"):
            st.dataframe(pd.DataFrame(stats).T, width="stretch")
        with st.expander("Last LLM call in full (message sent and answer received)"):
            st.json(s.rec.llm_calls[-1], expanded=False)
    else:
        st.caption("No LLM calls yet.")


s = get_session()
if not s.running and not s.question:
    first = s.workflow.turns == 0
    with st.form("task", clear_on_submit=False):
        label = "Task for the main agent" if first else "Follow-up request (e.g. change a parameter, rerun some agents)"
        text = st.text_area(label, value=EXAMPLE if first else "", height=110)
        if st.form_submit_button("Start" if first else "Send", type="primary") and text.strip():
            s.send(text.strip())
            st.rerun()

monitor()
