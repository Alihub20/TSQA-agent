"""Streamlit demo for TransQA Agent.  Run:  streamlit run ui.py
The bank must be running in another terminal (uvicorn bank.app:app --port 8000).
"""
import os

import requests
import streamlit as st

from agent.agent import TransQAAgent, load_env

load_env()
BANK_URL = os.environ.get("BANK_URL", "http://localhost:8000")

st.set_page_config(page_title="TransQA Agent", layout="wide")
st.title("TransQA Agent")
st.caption("An LLM agent that tests a banking API for transaction bugs.")

with st.sidebar:
    st.header("Settings")
    try:
        requests.get(f"{BANK_URL}/health", timeout=2)
        st.success(f"Bank running at {BANK_URL}")
    except requests.RequestException:
        st.error("Bank not reachable. Start it: uvicorn bank.app:app --port 8000")
    st.write(f"Model: `{os.environ.get('LLM_MODEL', 'gemini-3.8-flash')}`")
    reflection = st.toggle("Reflection (reviewer checks each report)", value=True)
    max_steps = st.slider("Max steps", 10, 80, 40)
    run = st.button("Run agent", type="primary", use_container_width=True)

if not os.environ.get("LLM_API_KEY"):
    st.warning("No LLM_API_KEY set. Copy .env.example to .env and add your free key.")

if run:
    feed = st.container(height=420, border=True)
    icons = {"tool": "🔧", "thought": "💭", "review": "🔎", "bug": "🐞", "finish": "✅"}

    def on_event(kind, data):
        feed.markdown(f"{icons.get(kind, '•')} **{kind}** — {data}")

    with st.spinner("Agent is testing the bank..."):
        result = TransQAAgent(reflection=reflection, max_steps=max_steps, on_event=on_event).run()

    s = result["stats"]
    c = st.columns(4)
    c[0].metric("Bugs reported", len(result["reports"]))
    c[1].metric("Steps", s["steps"])
    c[2].metric("Reports rejected by reviewer", s["rejected_reports"])
    c[3].metric("Time (s)", s["seconds"])
    st.subheader("Bug reports")
    for r in result["reports"]:
        with st.expander(f"{r['rule_id']} — {r.get('title', '')}", expanded=True):
            st.markdown(f"**Steps:** {r.get('steps', '')}")
            st.markdown(f"**Expected:** {r.get('expected', '')}  \n**Actual:** {r.get('actual', '')}")
            st.markdown(f"**Evidence:** {r.get('evidence', '')}")
