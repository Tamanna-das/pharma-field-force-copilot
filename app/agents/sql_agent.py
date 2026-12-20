# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""SQL agent: natural language -> safe SQL -> rows.

Guardrails (say these in interviews!):
 1. Read-only connection (SQLite mode=ro) - even a malicious query cannot write.
 2. Validator: one statement, must be SELECT/WITH, no DDL/DML keywords.
 3. Auto LIMIT so a bad query can't dump the whole table into the prompt.
 4. Self-correction: if SQLite errors, feed the error back to the LLM once.
"""
import re
import sqlite3
from app import config
from app.llm import is_fake, structured
from app.schemas import SQLQuery

FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|replace|vacuum)\b", re.I)


def connect_ro():
    return sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)


def schema_text() -> str:
    """Give the LLM the real DDL - it can't write correct SQL for tables it hasn't seen."""
    with connect_ro() as con:
        rows = con.execute("SELECT sql FROM sqlite_master WHERE type='table'").fetchall()
    return "\n".join(r[0] for r in rows)


def validate_sql(sql: str) -> str:
    s = sql.strip().rstrip(";").strip()
    if ";" in s:
        raise ValueError("Only one statement allowed")
    if not re.match(r"^(select|with)\b", s, re.I):
        raise ValueError("Only SELECT queries allowed")
    if FORBIDDEN.search(s):
        raise ValueError("Write/DDL keyword detected")
    if not re.search(r"\blimit\s+\d+", s, re.I):
        s += f" LIMIT {config.SQL_ROW_LIMIT}"
    return s


def run_sql(sql: str) -> list[dict]:
    with connect_ro() as con:
        con.row_factory = sqlite3.Row          # rows as dicts -> JSON friendly
        return [dict(r) for r in con.execute(sql).fetchall()]


def hcp_profile(hcp_id: str) -> dict:
    """A deterministic TOOL (fixed, tested SQL) for the most common need.
    Design point: don't make the LLM write SQL for things you can hard-code reliably."""
    with connect_ro() as con:
        con.row_factory = sqlite3.Row
        h = con.execute("SELECT * FROM hcp WHERE hcp_id=?", (hcp_id,)).fetchone()   # parameterised = no injection
        if not h:
            return {}
        rx = con.execute("""
            SELECT drug,
                   SUM(CASE WHEN month >= '2026-10' THEN trx END) AS trx_last3m,
                   SUM(CASE WHEN month BETWEEN '2026-07' AND '2026-09' THEN trx END) AS trx_prev3m,
                   SUM(trx) AS trx_ytd
            FROM prescriptions WHERE hcp_id=? GROUP BY drug""", (hcp_id,)).fetchall()
        calls = con.execute("SELECT call_date, channel, notes FROM calls WHERE hcp_id=? ORDER BY call_date DESC LIMIT 3",
                            (hcp_id,)).fetchall()
    return {"hcp": dict(h), "rx": [dict(r) for r in rx], "recent_calls": [dict(c) for c in calls]}


PROMPT = """You write SQLite queries for a pharma field-force analytics database.
Schema:
{schema}
Rules: one SELECT statement, only columns that exist, months are 'YYYY-MM' strings (latest is '2026-12'),
use ORDER BY + LIMIT for "top" questions.
{error}
Question: {question}"""


def fake_sql(question: str, drug: str | None) -> str:
    """Rule-based stand-in for the LLM so the pipeline runs without an API key."""
    q = question.lower()
    d = drug or "empagliflozin"
    m = re.search(r"\b(?:in|from)\s+([A-Z]{2})\b", question)
    state = f" AND h.state='{m.group(1)}'" if m else ""
    if "declin" in q or "drop" in q:
        return f"""SELECT h.hcp_id, h.name, h.specialty, h.tier,
                   SUM(CASE WHEN p.month>='2026-10' THEN p.trx END) - SUM(CASE WHEN p.month BETWEEN '2026-07' AND '2026-09' THEN p.trx END) AS trx_change
                   FROM hcp h JOIN prescriptions p USING(hcp_id) WHERE p.drug='{d}'{state}
                   GROUP BY h.hcp_id ORDER BY trx_change ASC LIMIT 10"""
    return f"""SELECT h.hcp_id, h.name, h.specialty, h.city, h.tier, SUM(p.trx) AS trx_ytd
               FROM hcp h JOIN prescriptions p USING(hcp_id) WHERE p.drug='{d}'{state}
               GROUP BY h.hcp_id ORDER BY trx_ytd DESC LIMIT 10"""


def sql_agent(question: str, drug: str | None = None) -> dict:
    error, raw = "", ""
    for attempt in range(2):                      # 1 try + 1 self-correction
        try:
            if is_fake():
                raw = fake_sql(question, drug)
            else:
                raw = structured(SQLQuery).invoke(
                    PROMPT.format(schema=schema_text(), question=question, error=error)).sql
            sql = validate_sql(raw)
            return {"sql": sql, "rows": run_sql(sql), "error": None}
        except Exception as e:                     # validation or SQLite error
            error = f"Your previous query failed with: {e}. Fix it."
    return {"sql": raw, "rows": [], "error": error}
