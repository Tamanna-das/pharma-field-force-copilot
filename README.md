# 💊 Pharma Field-Force Copilot

**A multi-agent GenAI assistant that drafts compliant HCP call plans for pharma sales reps, and checks its own work against the FDA label before a human approves it.**

`LangGraph` · `RAG (FAISS)` · `Text-to-SQL` · `LLM-as-judge` · `Human-in-the-loop` · `FastAPI` · `Streamlit` · `RAGAS` · `Docker`

<!-- Replace with your recording: docs/demo.gif -->
<!-- ![demo](docs/demo.gif) -->

---

## The problem

Pharma reps need call plans that are **tailored** (who is this doctor and how do they prescribe?) and **compliant**: every claim must be backed by the approved label, with no off-label promotion and with fair-balance safety information. Today, medical-legal-regulatory (MLR) review of content takes weeks.

This project automates the first draft **and** a first-pass MLR review, so human reviewers only see clean, cited drafts.

## How it works

```mermaid
flowchart LR
    Q([Rep question]) --> P[Planner<br/>router]
    P --> S[SQL agent<br/>HCP & Rx data]
    S --> R[RAG agent<br/>FDA labels + trials]
    P --> R
    R --> A[Answer]
    R --> W[Report agent<br/>call plan + citations]
    W --> V{MLR reviewer<br/>rules + LLM judge}
    V -- issues found --> W
    V -- approved / best draft --> H[[Human approval<br/>interrupt]]
    H --> E([Approved plan])
```

| Agent | What it does | Guardrails |
|---|---|---|
| **Planner** | Routes each question to the agents it needs | Pydantic schema output; IDs and drug names re-checked with regex and an alias map |
| **SQL agent** | Prescriber profiles, TRx/NRx trends, call history | Read-only DB connection, SELECT-only validator, auto LIMIT, self-correction on error |
| **RAG agent** | Retrieves FDA label sections and ClinicalTrials.gov records | Mandatory retrieval of indications and safety sections; section-level chunk IDs for citations |
| **Report agent** | Writes a call plan in which every claim cites a chunk | Schema forces a citation per claim; on-label and rep-scope rules in the prompt |
| **MLR reviewer** | Checks every claim, the objective and the next steps | **Rules:** off-label, fabricated citations, superlatives, fair balance, rep scope. **LLM judge:** does the cited text really support the claim? Fails closed. |
| **Human** | Approves or rejects the best draft | LangGraph `interrupt()` + checkpointer; full agent trace for audit |

## Results

| Evaluation | Result |
|---|---|
| Planner routing accuracy (golden set) | **100%** |
| Retrieval hit@3 / MRR | **100% / 0.92** |
| Reviewer accuracy on seeded off-label, superlative and fake-citation claims | **100%** |
| Unsupported claims in the first draft, before vs after error-analysis prompt fixes (real LLM) | **7 → 0** |
| RAGAS faithfulness / context recall (first run, gpt-oss-120b judge) | 0.70 / 0.83 |
| Unit tests (offline, no API calls) | **12 passed** |

### What the reviewer caught with a real LLM
- **Negation flip:** the model wrote that the drug "has been studied" in patients with a history of pancreatitis. The label says it **has not been**.
- **Results the evidence didn't contain:** "SUSTAIN-6 *demonstrated* a reduction…" when the cited trial record lists only the design and outcomes measured.
- **Rep-scope violation:** "Offer clinical guidance on… patient selection". Sales reps may not give clinical advice; that's Medical Affairs' role.
- **Off-label request:** "mention weight loss" for Ozempic. It's left out of the plan and reported back with the label sentence that excludes it.

## Quick start

```bash
git clone https://github.com/Tamanna-das/pharma-field-force-copilot.git
cd pharma-field-force-copilot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                      # LLM_MODEL=fake runs with NO API key
python -m data.seed_hcp && python -m ingest.build_index
python run_cli.py "Prepare a call plan for HCP007 on semaglutide, mention weight loss"
```

**Web app:** run `uvicorn app.api:app --reload` in one terminal and `streamlit run ui/streamlit_app.py` in another.

**Docker:** `docker compose up --build` (API on :8000, UI on :8501).

**Real LLM:** set `LLM_MODEL=groq:openai/gpt-oss-120b` (or any `provider:model` that `init_chat_model` supports) and your API key in `.env`.

**Evaluation:**
```bash
python -m eval.run_eval      # offline
python -m eval.ragas_eval    # needs an LLM
pytest -q
```

## Design decisions

- **Multi-agent, not one prompt.** Narrow prompts and tools are cheaper, easier to test and hallucinate less.
- **Rules before the LLM judge.** Deterministic checks are free and explainable; the LLM judges meaning only on claims that pass the rules.
- **Keep the best draft.** LLM revisions don't always improve, so the human sees the draft with the fewest issues, not the last one.
- **Batch judging plus retry with backoff.** One judge call per draft instead of one per claim, built after hitting free-tier rate limits.
- **Provider-agnostic.** Switching OpenAI, Groq, Gemini or Claude takes one environment variable. A smaller `JUDGE_MODEL` handles routing and judging.

## Project structure

```
app/        graph.py (LangGraph), agents/ (planner, sql, rag, report, reviewer), api.py, schemas.py, vectorstore.py
data/       seed_hcp.py (synthetic HCP DB), labels/, trials/
ingest/     fetch_fda.py (openFDA + ClinicalTrials.gov), build_index.py
eval/       golden.json, run_eval.py, ragas_eval.py
ui/         streamlit_app.py
tests/      pytest suite (fake LLM mode)
```

## Limitations and next steps

- HCP data is **synthetic**. The bundled label files are short summaries; run `python -m ingest.fetch_fda` to fetch the full official labels.
- The golden sets are small. Next: 100+ cases written with medical reviewers, and calibrating the LLM judge against human labels.
- Next: hybrid search (BM25 + vectors) with a reranker, Postgres/pgvector, LangSmith tracing, and auth with role-based access.

> **Disclaimer:** an educational portfolio project. Not medical advice and not for use in real promotional review.

---
Built by **Tamanna Das**. Integrated M.Sc. Life Sciences, NIT Rourkela.
