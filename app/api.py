# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""FastAPI backend. Run: uvicorn app.api:app --reload   -> docs at http://localhost:8000/docs

Why a separate API (not just Streamlit): the UI, a CRM plugin or a mobile app can all call
the same endpoints. Pydantic request/response models give automatic validation + Swagger docs.
"""
import uuid
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langgraph.types import Command
from app.graph import graph

app = FastAPI(title="Pharma Field-Force Copilot", version="1.0")


class AskIn(BaseModel):
    question: str
    thread_id: Optional[str] = None


class ApproveIn(BaseModel):
    thread_id: str
    approved: bool
    comment: str = ""


def _shape(result: dict, thread_id: str) -> dict:
    out = {"thread_id": thread_id, "trace": result.get("trace", []), "plan": result.get("plan")}
    if "__interrupt__" in result:                        # paused for human approval
        payload = result["__interrupt__"][0].value
        out.update(status="awaiting_approval", draft=payload["draft"], review=payload["review"],
                   version=payload.get("version"), omitted=payload.get("omitted", []),
                   evidence=result.get("chunks", []))
    else:
        out.update(status=result.get("status"), answer=result.get("answer"), draft=(result.get("best") or {}).get("draft") or result.get("draft"),
                   omitted=result.get("omitted") or [],
                   review=result.get("review"), sql=result.get("sql"), rows=result.get("sql_rows"),
                   evidence=result.get("chunks", []))
    return out


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/ask")
def ask(body: AskIn):
    tid = body.thread_id or str(uuid.uuid4())
    result = graph.invoke({"question": body.question}, {"configurable": {"thread_id": tid}})
    return _shape(result, tid)


@app.post("/approve")
def approve(body: ApproveIn):
    cfg = {"configurable": {"thread_id": body.thread_id}}
    snap = graph.get_state(cfg)                       # read the checkpoint for that thread
    if not snap.next:                                 # nothing paused -> wrong/expired thread
        raise HTTPException(404, "No draft awaiting approval for this thread_id")
    result = graph.invoke(Command(resume={"approved": body.approved, "comment": body.comment}), cfg)
    return _shape(result, body.thread_id)
