# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""pytest -q   (runs in fake mode, no API key)"""
import pytest
from fastapi.testclient import TestClient
from app.agents.sql_agent import validate_sql
from app.api import app

client = TestClient(app)


@pytest.mark.parametrize("bad", ["DROP TABLE hcp", "SELECT 1; DELETE FROM hcp", "UPDATE hcp SET tier='A'",
                                 "PRAGMA table_info(hcp)"])
def test_sql_guardrail_blocks_writes(bad):
    with pytest.raises(ValueError):
        validate_sql(bad)


def test_sql_adds_limit():
    assert "LIMIT" in validate_sql("SELECT * FROM hcp")


def test_qa_flow():
    r = client.post("/ask", json={"question": "Who are the top prescribers of Jardiance in TX?"}).json()
    assert r["status"] == "answered" and r["rows"]


def test_call_plan_hitl_flow():
    r = client.post("/ask", json={"question": "Prepare a call plan for HCP007 on semaglutide, mention weight loss"}).json()
    assert r["status"] == "awaiting_approval"
    assert r["review"]["approved"]                       # off-label claim was removed by the revision loop
    assert any("off_label" in t for t in r["trace"])     # ...after the reviewer caught it
    r2 = client.post("/approve", json={"thread_id": r["thread_id"], "approved": True}).json()
    assert r2["status"] == "approved"


def test_approve_unknown_thread():
    assert client.post("/approve", json={"thread_id": "nope", "approved": True}).status_code == 404


def _draft(next_steps, objective="Reinforce on-label use for glycemic control in type 2 diabetes mellitus."):
    return {"objective": objective, "next_steps": next_steps, "talking_points": [],
            "safety_info": [{"claim": "Contraindicated in MTC or MEN 2.", "citations": ["LBL:semaglutide:contraindications:0"]}]}


def test_reviewer_flags_rep_out_of_scope_next_step():
    from app.agents.reviewer import review
    from app.vectorstore import get_store
    chunks = [c.model_dump() for c in get_store().chunks if c.drug == "semaglutide"]
    r = review(_draft(["Offer clinical guidance on managing common adverse events and appropriate patient selection.",
                       "Offer to connect the HCP with Medical Information for questions.",
                       "Leave approved patient brochures."]), chunks, "semaglutide")
    flagged = [v for v in r["verdicts"] if v["field"] == "next_steps" and v["verdict"] == "out_of_scope"]
    assert len(flagged) == 1 and flagged[0]["claim"].startswith("Offer clinical guidance") and not r["approved"]
    # mentioning adverse events also requires an AE-reporting step (pharmacovigilance)
    assert any(v["verdict"] == "needs_pv_statement" for v in r["verdicts"])


def test_reviewer_flags_off_label_objective():
    from app.agents.reviewer import review
    from app.vectorstore import get_store
    chunks = [c.model_dump() for c in get_store().chunks if c.drug == "semaglutide"]
    r = review(_draft([], objective="Position Ozempic for weight loss in patients with obesity."), chunks, "semaglutide")
    assert any(v["field"] == "objective" and v["verdict"] == "off_label" for v in r["verdicts"])


def test_omitted_request_reported_with_citation():
    from app.agents.reviewer import off_label_requests
    o = off_label_requests("Call plan for HCP007 on semaglutide, mention weight loss", "semaglutide")
    # citation is the label sentence excluding it, if the label has one (chunk number varies with real data)
    assert o[0]["request"] == "weight loss"
    assert o[0]["citation"] is None or o[0]["citation"].startswith("LBL:semaglutide:indications")
    assert off_label_requests("Call plan for HCP007 on semaglutide", "semaglutide") == []


def test_api_returns_omitted():
    r = client.post("/ask", json={"question": "Prepare a call plan for HCP007 on semaglutide, mention weight loss"}).json()
    assert r["omitted"][0]["request"] == "weight loss"


def test_boxed_warning_always_retrieved():
    from app.agents.rag_agent import rag_agent
    ids = [c["id"] for c in rag_agent("call plan", "semaglutide", for_report=True)]
    assert any(":boxed_warning:" in i for i in ids)


def test_pharmacovigilance_statement_required():
    from app.agents.reviewer import review
    from app.vectorstore import get_store
    chunks = [c.model_dump() for c in get_store().chunks if c.drug == "semaglutide"]
    bad = review(_draft(["Schedule a follow-up to review patient experiences and GI tolerability."]), chunks, "semaglutide")
    assert any(v["verdict"] == "needs_pv_statement" for v in bad["verdicts"]) and not bad["approved"]
    good = review(_draft(["Schedule a follow-up to review patient experiences and GI tolerability.",
                          "Report any adverse event you hear about to Drug Safety per company SOP."]), chunks, "semaglutide")
    assert not any(v["verdict"] == "needs_pv_statement" for v in good["verdicts"])


def test_optimal_dosing_is_out_of_scope():
    from app.agents.reviewer import review
    from app.vectorstore import get_store
    chunks = [c.model_dump() for c in get_store().chunks if c.drug == "semaglutide"]
    r = review(_draft([], objective="Explore optimal dosing for his patients with type 2 diabetes mellitus."), chunks, "semaglutide")
    assert any(v["field"] == "objective" and v["verdict"] == "out_of_scope" for v in r["verdicts"])
