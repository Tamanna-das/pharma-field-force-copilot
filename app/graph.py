# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""LangGraph orchestration: the multi-agent workflow as a state machine.

          planner
         /   |    \\
      sql -> rag -> answer -> END            (Q&A path)
               \\
              report -> reviewer --(fail & revisions left)--> report   (self-correction loop)
                           |
                     human_approval (interrupt: pauses until a human approves/rejects) -> END

Why LangGraph (vs a plain chain): explicit state, conditional edges, LOOPS (revise until the
reviewer passes), checkpointing, and interrupt() for human-in-the-loop.
"""
import operator
from typing import Annotated, Optional, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

from app import config
from app.llm import is_fake, chat
from app.agents.planner import plan as run_planner
from app.agents.sql_agent import sql_agent, hcp_profile
from app.agents.rag_agent import rag_agent
from app.agents.report_agent import report_agent, format_evidence
from app.agents.reviewer import review, off_label_requests


class State(TypedDict, total=False):
    question: str
    plan: dict
    sql: Optional[str]
    sql_rows: list
    hcp: dict
    chunks: list
    draft: dict
    review: dict
    omitted: list       # parts of the request deliberately left out (off-label) - audit trail
    best: dict          # {"draft", "review", "issues", "version"} - best draft so far
    revisions: int
    answer: str
    human: dict
    status: str
    # Annotated reducer: each node RETURNS new trace lines and LangGraph APPENDS them
    # (instead of overwriting). That's how you get an audit trail - important in pharma.
    trace: Annotated[list, operator.add]


# ---------------- nodes: each takes state, returns a PARTIAL update ----------------
def planner_node(s: State):
    p = run_planner(s["question"])
    if p.needs_report and not p.drug:
        p.drug = "empagliflozin"   # default brand focus; a real app would ask the user
    return {"plan": p.model_dump(), "revisions": 0, "best": None, "omitted": None, "trace": [f"planner: {p.model_dump()}"]}


def sql_node(s: State):
    p = s["plan"]
    out = {"trace": []}
    if p.get("hcp_id"):
        out["hcp"] = hcp_profile(p["hcp_id"])
        out["trace"].append(f"sql: hcp_profile({p['hcp_id']}) found={bool(out['hcp'])}")
    if not p["needs_report"]:              # free-form analytics question -> text-to-SQL
        r = sql_agent(s["question"], p.get("drug"))
        out.update(sql=r["sql"], sql_rows=r["rows"])
        out["trace"].append(f"sql: {len(r['rows'])} rows, error={r['error']}")
    return out


def rag_node(s: State):
    p = s["plan"]
    chunks = rag_agent(s["question"], p.get("drug"), for_report=p["needs_report"])
    return {"chunks": chunks, "trace": [f"rag: {[c['id'] for c in chunks]}"]}


def answer_node(s: State):
    rows, chunks = s.get("sql_rows", []), s.get("chunks", [])
    if is_fake():
        parts = []
        if rows:
            parts.append("Data:\n" + "\n".join(str(r) for r in rows[:10]))
        if chunks:
            parts.append("Evidence:\n" + "\n".join(f"- {c['text'][:220]}... [{c['id']}]" for c in chunks[:3]))
        ans = "\n\n".join(parts) or "I couldn't find relevant data."
    else:
        ans = chat().invoke(
            f"Answer the question using ONLY the data and evidence. Cite evidence ids in [brackets]. "
            f"If the answer is not there, say so.\nQuestion: {s['question']}\nSQL rows: {rows[:30]}\n"
            f"Evidence:\n{format_evidence(chunks)}").content
    return {"answer": ans, "status": "answered", "trace": ["answer: done"]}


def report_node(s: State):
    fb = s["review"]["feedback"] if s.get("review") and not s["review"]["approved"] else ""
    omitted = s.get("omitted")
    out = {"trace": []}
    if omitted is None:                       # first draft: check the REQUEST itself for off-label asks
        omitted = off_label_requests(s["question"], s["plan"]["drug"])
        out["omitted"] = omitted
        if omitted:
            out["trace"].append(f"report: omitted off-label request(s): {[o['request'] for o in omitted]}")
    draft = report_agent(s["question"], s.get("hcp", {}), s.get("chunks", []), s["plan"]["drug"], fb, omitted)
    n = s.get("revisions", 0) + (1 if fb else 0)
    out.update(draft=draft, revisions=n)
    out["trace"].append(f"report: draft v{n + 1}")
    return out


def reviewer_node(s: State):
    r = review(s["draft"], s.get("chunks", []), s["plan"]["drug"])
    bad = [v["verdict"] for v in r["verdicts"] if v["verdict"] != "supported"]
    out = {"review": r, "trace": [f"reviewer: approved={r['approved']} issues={bad}"]}
    # Revisions are NOT guaranteed to improve (an LLM can fix one claim and break three).
    # Keep the best-so-far draft and send THAT to the human.
    best = s.get("best")
    if best is None or len(bad) < best["issues"]:
        out["best"] = {"draft": s["draft"], "review": r, "issues": len(bad), "version": s.get("revisions", 0) + 1}
    return out


def human_node(s: State):
    # interrupt() SAVES state via the checkpointer and stops the graph. The API/UI shows the
    # payload to a human; graph.invoke(Command(resume={...})) continues from exactly here.
    best = s.get("best") or {"draft": s["draft"], "review": s["review"], "version": 1}
    decision = interrupt({"draft": best["draft"], "review": best["review"], "version": best["version"],
                          "omitted": s.get("omitted", [])})
    status = "approved" if decision.get("approved") else "rejected"
    return {"human": decision, "status": status, "trace": [f"human: {status} - {decision.get('comment', '')}"]}


# ---------------- routing functions (conditional edges) ----------------
def after_planner(s: State):
    p = s["plan"]
    if p["needs_sql"]:
        return "sql"
    return "rag" if p["needs_rag"] else "answer"


def after_sql(s: State):
    return "rag" if s["plan"]["needs_rag"] else "answer"


def after_rag(s: State):
    return "report" if s["plan"]["needs_report"] else "answer"


def after_review(s: State):
    best = s.get("best")
    if s["review"]["approved"] or (best and best["review"]["approved"]):
        return "human"
    # cap the loop: never let two LLMs argue forever (cost + latency guardrail)
    return "report" if s["revisions"] < config.MAX_REVISIONS else "human"


def build_graph(checkpointer=None):
    g = StateGraph(State)
    for name, fn in [("planner", planner_node), ("sql", sql_node), ("rag", rag_node), ("answer", answer_node),
                     ("report", report_node), ("reviewer", reviewer_node), ("human", human_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", after_planner, ["sql", "rag", "answer"])
    g.add_conditional_edges("sql", after_sql, ["rag", "answer"])
    g.add_conditional_edges("rag", after_rag, ["report", "answer"])
    g.add_edge("report", "reviewer")
    g.add_conditional_edges("reviewer", after_review, ["report", "human"])
    g.add_edge("answer", END)
    g.add_edge("human", END)
    # Checkpointer is REQUIRED for interrupt(). InMemorySaver for dev; SqliteSaver/PostgresSaver in prod.
    return g.compile(checkpointer=checkpointer or InMemorySaver())


graph = build_graph()
