# 💊 Pharma Field-Force Copilot

[![Author: Tamanna Das](https://img.shields.io/badge/author-Tamanna%20Das-blueviolet)](https://github.com/Tamanna-das)
[![License: All rights reserved](https://img.shields.io/badge/license-All%20rights%20reserved-red)](LICENSE)

> © 2026 **Tamanna Das**. All rights reserved. Original work. You may view and run it to evaluate the author's work; copying, reuse or presenting it as your own is not permitted without written permission. See [LICENSE](LICENSE).

**A multi-agent GenAI assistant that drafts HCP call plans for pharma sales reps, cites the FDA label for every claim, and runs its own medical-legal (MLR) review before a human approves the plan.**

`LangGraph` · `RAG (FAISS)` · `Text-to-SQL` · `LLM-as-judge` · `Human-in-the-loop` · `FastAPI` · `Streamlit` · `Groq (gpt-oss)` · `RAGAS`

![Call plan with per-claim citations and agent trace](docs/ui-call-plan.png)

---

## The problem

Pharma reps need call plans that are **tailored** (who is this doctor and how do they prescribe?) and **compliant**: every claim must be backed by the approved label, with no off-label promotion and with fair-balance safety information. In real companies, medical-legal-regulatory (MLR) review of such content takes weeks.

This project drafts the plan **and** runs a first-pass MLR review, so a human reviewer only sees cited, pre-checked drafts.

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
| **Planner** | Routes each question to the agents it needs | Pydantic schema output; HCP ID and drug re-checked with regex and a brand/generic alias map |
| **SQL agent** | Prescriber profile, TRx/NRx trends, call history | Read-only DB connection, SELECT-only validator, auto LIMIT, one self-correction retry; parameterised query for the HCP profile |
| **RAG agent** | Retrieves FDA label sections and ClinicalTrials.gov records | Boxed warning **always** included (selected by section); indications and safety retrieved on every call plan; at most 2 chunks per section |
| **Report agent** | Writes a call plan in which every claim cites a chunk ID | Schema forces citations; prompt rules for on-label wording, exact population qualifiers, no invented trial results, rep scope, adverse-event reporting |
| **MLR reviewer** | Checks talking points, safety info, objective and next steps | **Rules:** fabricated or missing citations, off-label conditions, superlatives, fair balance, rep scope, pharmacovigilance. **LLM judge:** does the cited text support the claim? (batched, fails closed) |
| **Human** | Approves or rejects the **best** draft | LangGraph `interrupt()` + checkpointer; per-claim verdicts with reasons; off-label requests listed as "left out" |

## Results (measured)

All numbers come from runs of this repository. Data: **real openFDA labels** for Jardiance (empagliflozin), Ozempic (semaglutide) and single-ingredient metformin hydrochloride, plus landmark ClinicalTrials.gov records, giving 363 chunks with `all-MiniLM-L6-v2` embeddings.

| Evaluation | Set size | Result |
|---|---|---|
| Planner routing accuracy (offline) | 5 questions | **100%** |
| Retrieval hit@3 / MRR (offline, real labels) | 6 questions | **100% / 1.00** |
| Rule-reviewer accuracy on seeded bad and good claims (offline) | 7 claims | **100%** |
| **LLM-judge calibration** against hand labels (`gpt-oss-20b` judge, single run) | 16 claims (9 bad, 7 good) | **Recall 100%** (9/9 caught) · **Precision 90%** (1 false alarm) · accuracy 94% |
| Unsupported claims in the first draft, before vs after error-analysis prompt fixes (real LLM, sample labels) | 1 call plan | **7 → 0** |
| Call plan on real labels (real LLM) | 1 call plan | Approved on draft 1; boxed warning cited; full population kept; adverse-event reporting step added |
| Unit tests (offline, LLM forced to fake mode) | 15 tests | **15 passed** |
| RAGAS faithfulness / context recall | 6 questions | 0.70 / 0.83 (preliminary: **sample labels**, `gpt-oss-120b` judge; not yet re-measured on real labels) |

### What the reviewer and evaluations caught
- **Negation flip:** the model wrote that semaglutide "has been studied" in patients with a history of pancreatitis. The label says it **has not been**.
- **Invented trial results:** "SUSTAIN-6 *demonstrated* a reduction…" when the cited trial record lists only the design and outcomes measured.
- **Population widening:** a cardiovascular claim dropped "adults with type 2 diabetes". The judge first missed this, which led to judge rules, worked examples and the calibration set.
- **Rep-scope violations:** "offer clinical guidance… patient selection" and "explore optimal dosing". Reps may not give clinical advice; that's Medical Affairs' role.
- **Missing pharmacovigilance step:** a follow-up to "review patient experiences" with no adverse-event reporting step.
- **Off-label request:** "mention weight loss" for Ozempic is left out of the plan and reported back to the rep.
- **Wrong data source:** openFDA's first match for "empagliflozin" and "metformin" was a **combination product** (Synjardy, Zituvimet). Caught by the golden set and fixed with brand and single-ingredient filtering.

![Next steps, left-out request and approval](docs/ui-approval.png)

## Quick start

*Running the code locally to evaluate it is permitted; copying or reusing it is not (see [LICENSE](LICENSE)).*

```bash
git clone https://github.com/Tamanna-das/pharma-field-force-copilot.git
cd pharma-field-force-copilot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                       # LLM_MODEL=fake runs end to end with NO API key
python -m data.seed_hcp                    # synthetic HCP database
python -m ingest.fetch_fda --drugs empagliflozin semaglutide metformin   # real labels + trials (internet)
python -m ingest.build_index
python run_cli.py "Prepare a call plan for HCP007 on semaglutide, mention weight loss"
```

**Real LLM.** In `.env`:
```
LLM_MODEL=groq:openai/gpt-oss-120b
JUDGE_MODEL=groq:openai/gpt-oss-20b
GROQ_API_KEY=...
```

**Semantic embeddings (optional, downloads PyTorch):** run `pip install sentence-transformers`, set `EMBEDDINGS=local`, then rebuild the index.

**Web app:** run `uvicorn app.api:app --reload` and `streamlit run ui/streamlit_app.py` in two terminals. The UI is at `localhost:8501` and the API docs at `localhost:8000/docs`.

**Evaluation:**
```bash
python -m eval.run_eval            # offline: routing, retrieval, rule reviewer
python -m eval.judge_calibration   # real LLM judge vs 16 hand-labelled claims
python -m eval.ragas_eval          # real LLM: faithfulness, context recall
pytest -q                          # 15 offline tests
```

## Design decisions

- **Multi-agent, not one prompt.** Narrow prompts and tools are cheaper, easier to test and hallucinate less.
- **Deterministic where it matters.** The boxed warning, indications and safety sections are retrieved by section, not left to similarity. Rule checks run before the LLM judge.
- **Fail closed.** If the judge errors or skips a claim, the claim counts as unsupported. Calibration counts judge errors separately, so they can't inflate recall.
- **Best draft, not last draft.** LLM revisions sometimes made drafts worse (1 issue became 6), so the human sees the draft with the fewest issues.
- **Cost and rate limits.** One batched judge call per draft, retry with exponential backoff and jitter, and a smaller `JUDGE_MODEL` for routing and judging.
- **Provider-agnostic.** `init_chat_model("provider:model")` with JSON-schema structured output and a tool-calling fallback.

## Project structure

```
app/        graph.py (LangGraph), agents/ (planner, sql, rag, report, reviewer), api.py, llm.py, schemas.py, vectorstore.py
data/       seed_hcp.py (synthetic HCP DB), labels/ and trials/ (real openFDA + ClinicalTrials.gov JSON)
ingest/     fetch_fda.py (brand + single-ingredient filter, landmark trials by NCT ID), build_index.py
eval/       golden.json, run_eval.py, judge_cases.json, judge_calibration.py, ragas_eval.py
ui/         streamlit_app.py
tests/      15 pytest tests (conftest.py forces fake LLM mode)
docs/       screenshots
GUIDE.md    step-by-step build guide, problems and fixes log, version history
LICENSE     all rights reserved
```

## Limitations (honest)

- HCP prescribing data is **synthetic**.
- Evaluation sets are **small** (5–16 cases each), and judge calibration is a single run. Results are promising, not statistically conclusive.
- Off-label and rep-scope checks use keyword rules. For example, "review patient **eligibility**" isn't flagged while "patient **selection**" is.
- RAGAS hasn't been re-measured on the real labels yet (free-tier daily limits).
- A `Dockerfile` and `docker-compose.yml` are included but **haven't been tested**.

> **Disclaimer:** an educational portfolio project. Not medical advice and not for use in real promotional review.

---

**© 2026 Tamanna Das. All rights reserved.** Designed, built, debugged and evaluated by Tamanna Das ([@Tamanna-das](https://github.com/Tamanna-das)). Reuse, redistribution or presentation of this project or any part of it as someone else's work is not permitted. See [LICENSE](LICENSE).
