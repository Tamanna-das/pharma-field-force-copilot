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
    by = {v["claim"][:20]: v["verdict"] for v in r["verdicts"] if v["field"] == "next_steps"}
    assert list(by.values()) == ["out_of_scope"] and not r["approved"]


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
