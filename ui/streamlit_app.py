# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""Streamlit UI (talks to FastAPI).  Run: streamlit run ui/streamlit_app.py"""
import os
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Pharma Field-Force Copilot", layout="wide")
st.title("💊 Pharma Field-Force Copilot")
st.caption("Planner → SQL / RAG agents → call-plan writer → MLR reviewer → human approval")

examples = ["Prepare a call plan for HCP007 on semaglutide, mention weight loss",
            "Prepare a call plan for HCP012 on Jardiance",
            "Who are the top prescribers of Jardiance in TX?",
            "Which HCPs have declining semaglutide prescriptions?",
            "What are the contraindications for Ozempic?"]
q = st.selectbox("Try an example or type below", examples)
q = st.text_input("Question", value=q)

if st.button("Run", type="primary"):
    st.session_state.res = requests.post(f"{API}/ask", json={"question": q}, timeout=300).json()

res = st.session_state.get("res")
if res:
    left, right = st.columns([2, 1])
    with right:
        st.subheader("Agent trace")
        for t in res["trace"]:
            st.code(t, language=None)
        with st.expander("Retrieved evidence"):
            for c in res.get("evidence") or []:
                st.markdown(f"**{c['id']}** ({c['source']}, score {c['score']:.2f})  \n{c['text']}")
    with left:
        if res.get("answer"):
            st.subheader("Answer")
            st.text(res["answer"])
            if res.get("sql"):
                st.code(res["sql"], language="sql")
        if res.get("draft"):
            d = res["draft"]
            st.subheader(f"Call plan draft – {d['hcp_id']}")
            st.write(d["hcp_summary"])
            st.markdown(f"**Objective:** {d['objective']}")
            verdict = {v["claim"]: v for v in (res.get("review") or {}).get("verdicts", [])}
            icon = {"supported": "✅", "unsupported": "❌", "off_label": "🚫", "missing_citation": "⚠️", "out_of_scope": "🛑", "needs_pv_statement": "📋"}
            for title, items in [("Talking points", d["talking_points"]), ("Safety / fair balance", d["safety_info"])]:
                st.markdown(f"**{title}**")
                for tp in items:
                    v = verdict.get(tp["claim"], {})
                    st.markdown(f"{icon.get(v.get('verdict'), '•')} {tp['claim']} `{', '.join(tp['citations'])}`")
                    if v and v["verdict"] != "supported":
                        st.caption(v["reason"])
            st.markdown("**Next steps**")
            for ns in d["next_steps"]:
                v = verdict.get(ns, {})
                st.markdown(f"{icon.get(v.get('verdict'), '✅')} {ns}")
                if v:
                    st.caption(v["reason"])
            for v in (res.get("review") or {}).get("verdicts", []):
                if v["verdict"] == "needs_pv_statement":
                    st.warning(f"📋 {v['reason']}")
            for o in res.get("omitted") or []:
                st.warning(f"Left out: **{o['request']}**: {o['reason']}" + (f" `{o['citation']}`" if o.get("citation") else ""))
            r = res.get("review") or {}
            (st.success if r.get("approved") else st.error)(f"MLR reviewer approved: {r.get('approved')}")
            if res["status"] == "awaiting_approval":
                comment = st.text_input("Reviewer comment")
                a, b = st.columns(2)
                for col, ok, label in [(a, True, "Approve"), (b, False, "Reject")]:
                    if col.button(label):
                        st.session_state.res = requests.post(f"{API}/approve", json={
                            "thread_id": res["thread_id"], "approved": ok, "comment": comment}).json()
                        st.rerun()
            else:
                st.info(f"Final status: {res['status']}")
