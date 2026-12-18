"""Streamlit demo for TransQA Agent.  Run:  streamlit run ui.py
The bank must be running in another terminal (uvicorn bank.app:app --port 8000).

Type your own instruction in the chat box ("Test only refunds", "Check USD to KZT rounding",
"Why did R6 fail?"), or click "Run full test" to test all eight rules. The agent remembers
the conversation, so you can ask follow-up questions.
"""
import os

import requests
import streamlit as st

from agent.agent import TransQAAgent, load_env

load_env()
BANK_URL = os.environ.get("BANK_URL", "http://localhost:8000")
ICONS = {"tool": "🔧", "thought": "💭", "review": "🔎", "bug": "🐞", "finish": "✅"}
EXAMPLES = ["Test only the refund rules", "Check currency conversion from USD to KZT",
            "Send 10 transfers from A2 at the same time and check the total money",
            "Which rules failed so far, and why?"]

st.set_page_config(page_title="TransQA Agent", layout="wide")
st.title("TransQA Agent")
st.caption("Tell the agent what to test in your own words, or run the full test of all eight rules.")

with st.sidebar:
    st.header("Settings")
    try:
        requests.get(f"{BANK_URL}/health", timeout=2)
        st.success(f"Bank running at {BANK_URL}")
    except requests.RequestException:
        st.error("Bank not reachable. Start it: uvicorn bank.app:app --port 8000")
    st.write(f"Model: `{os.environ.get('LLM_MODEL', 'gemini-3.8-flash')}`")
    reflection = st.toggle("Reflection (reviewer checks each report)", value=True)
    max_steps = st.slider("Max steps per instruction", 5, 80, 40)
    full_test = st.button("Run full test (all rules)", type="primary", use_container_width=True)
    if st.button("New conversation", use_container_width=True):
        st.session_state.pop("agent", None)
        st.session_state["history"] = []
    st.markdown("**Example prompts**")
    for ex in EXAMPLES:
        st.markdown(f"- {ex}")

if not os.environ.get("LLM_API_KEY"):
    st.warning("No LLM_API_KEY set. Copy .env.example to .env and add your free key.")

history = st.session_state.setdefault("history", [])
if "agent" not in st.session_state:
    st.session_state["agent"] = TransQAAgent(reflection=reflection, max_steps=max_steps)
agent: TransQAAgent = st.session_state["agent"]
agent.reflection, agent.max_steps = reflection, max_steps


def show_reports(reports):
    for r in reports:
        with st.expander(f"🐞 {r['rule_id']} — {r.get('title', '')}", expanded=False):
            st.markdown(f"**Steps:** {r.get('steps', '')}")
            st.markdown(f"**Expected:** {r.get('expected', '')}  \n**Actual:** {r.get('actual', '')}")
            st.markdown(f"**Evidence:** {r.get('evidence', '')}")


for turn in history:  # earlier turns of the conversation
    with st.chat_message("user"):
        st.markdown(turn["prompt"])
    with st.chat_message("assistant"):
        with st.expander(f"Agent steps ({len(turn['events'])})"):
            st.markdown("\n\n".join(turn["events"]))
        st.markdown(turn["answer"] or "_No answer._")
        show_reports(turn["reports"])

prompt = st.chat_input("What should the agent test? e.g. “Test only refunds”")
if full_test:
    prompt = "Run the full test of all eight rules."

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        events = []
        live = st.status("Agent is working...", expanded=True)

        def on_event(kind, data):
            line = f"{ICONS.get(kind, '•')} **{kind}** — {data}"
            events.append(line)
            live.markdown(line)

        agent.on_event = on_event
        result = agent.run(None if full_test else prompt)
        live.update(label=f"Done: {len(events)} steps", state="complete", expanded=False)
        st.markdown(result["answer"] or "_No answer._")
        show_reports(result["new_reports"])
        s = result["stats"]
        st.caption(f"Total so far: {len(result['reports'])} bug reports · {s['llm_calls']} LLM calls · "
                   f"{s['rejected_reports']} reports rejected by reviewer · {s['seconds']} s")
    history.append({"prompt": prompt, "answer": result["answer"], "events": events,
                    "reports": result["new_reports"]})
