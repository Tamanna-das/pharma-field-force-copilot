# Pharma Field-Force Copilot: Build Guide, Problems Log and Interview Notes

This guide matches the **current code** in this repository. Part A is how to build and run it, step by step, with the *why* behind each piece. Part B is every problem we hit and how it was fixed. Part C is the version history. Part D is interview preparation.

```
question ─► planner ─┬─► sql ─► rag ─► answer ─► END                                  (Q&A)
                     └─► sql ─► rag ─► report ─► reviewer ─┬─► human ─► END            (call plan)
                                         ▲                 │  approved, or revisions used up
                                         └──── feedback ───┘  (max 2 revisions; best draft kept)
```

---

# Part A: Build and run, step by step

## Step 0: Setup
```bash
cd pharma-copilot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

**Why:**
- **One venv per project, created inside the project folder.** Package versions can't conflict with other projects.
- **`.env` holds API keys** and is in `.gitignore`, so keys never reach GitHub.
- **`LLM_MODEL=fake`** runs every agent with deterministic rules: no key, no cost. Tests always use it.

**macOS gotchas:**
- zsh does **not** treat `#` as a comment in pasted lines, so paste commands without the `# notes`.
- Paste only the command, never the prompt text before it (`(.venv) … %`).
- Always run commands from the project root (the folder containing `app/`).

## Step 1: Synthetic prescriber database (`data/seed_hcp.py`)
```bash
python -m data.seed_hcp
```
Creates three SQLite tables:
- `hcp`: specialty, tier A/B/C, segment
- `prescriptions`: monthly **TRx** (total) and **NRx** (new) per drug
- `calls`: rep call history

**Why:**
- **Synthetic data:** real prescriber data (IQVIA, Symphony) is licensed. The real *schema* still shows domain knowledge.
- **`random.seed(42)`:** the same database on every run, so demos and evals are reproducible.

## Step 2: Real public evidence (`ingest/fetch_fda.py`)
```bash
python -m ingest.fetch_fda --drugs empagliflozin semaglutide metformin
```

**openFDA labels:**
- Searches **by brand** where one exists (`JARDIANCE`, `OZEMPIC`), fetching 25 candidates.
- **Keeps only single-ingredient labels.** Searching by generic name first returned Synjardy and Zituvimet, which are combination products.
- Prints the brand it saved. Check it every time.

**ClinicalTrials.gov:**
- **Landmark trials fetched by NCT ID:** EMPA-REG OUTCOME (NCT01131676), EMPEROR-Reduced (NCT03057977), SUSTAIN-6 (NCT01720446), FLOW (NCT03819153).
- Plus a few more from a keyword search.

**Why:** the wrong source document silently corrupts every downstream answer. Curated, validated sources come before clever retrieval.

## Step 3: Chunk, embed and index (`app/vectorstore.py`, `ingest/build_index.py`)
```bash
pip install sentence-transformers      # optional; needed for EMBEDDINGS=local
python -m ingest.build_index           # real labels: 363 chunks
```

| Piece | Why |
|---|---|
| Chunk **per label section**; IDs like `LBL:semaglutide:indications:0` | Precise citations, plus metadata filtering |
| 700-character windows, 120 overlap, ending on sentence and word boundaries | A fact on a boundary stays whole in at least one chunk |
| **Contextual header:** embed `"semaglutide contraindications: <text>"` | A contraindications chunk often never contains the word "contraindication" |
| `normalize_L2` + `IndexFlatIP` | Inner product of unit vectors equals cosine similarity. Flat means exact search, fine at this scale. |
| **At most 2 chunks per section** (`max_per_section=2`) | The real Clinical Studies section has 50+ chunks and was filling every result slot |
| `EMBEDDINGS=hash \| local \| openai`, saved in `meta.json` | Queries must use the same embedder as the index |

## Step 4: Contracts (`app/schemas.py`) and the LLM factory (`app/llm.py`)

**Pydantic models:**
- `Plan`, `CallPlan`, `TalkingPoint`, `Review`, `ClaimVerdict` and `OmittedRequest` are validated contracts between the agents.
- Verdicts: `supported | unsupported | off_label | missing_citation | out_of_scope | needs_pv_statement`. Each verdict also records which part of the plan it came from (`field`).

**`structured(schema)`:**
- Primary method: **JSON-schema** structured output.
- **Fallback:** tool calling. gpt-oss sometimes answered in plain text, causing `tool_use_failed`.
- Both are wrapped in **retry with exponential backoff and jitter** (about 8 s, 16 s, 32 s…, 6 attempts).

**Models:**
- `init_chat_model("provider:model", temperature=0)` makes the code provider-agnostic.
- `JUDGE_MODEL` is a smaller model for the planner and judge. On Groq each model has its own rate-limit quota.

## Step 5: The agents (`app/agents/`)

**Planner:** routes the question to agents and never answers it. Regex and an alias map re-check the HCP ID and drug (Ozempic → semaglutide).

**SQL agent:**
- A read-only connection (`mode=ro`), a SELECT-only validator, an automatic LIMIT, and one self-correction retry that feeds the SQLite error back to the LLM.
- `hcp_profile()` is a fixed, parameterised query for the most common need.

**RAG agent:**
- Every **boxed-warning** chunk for the drug, selected **by section**.
- Then a semantic search on the question.
- Then mandatory searches for indications, safety and trial chunks.

**Off-label request check (`off_label_requests`):**
- Runs on the *user's question* before drafting.
- Off-label asks such as "weight loss" are excluded, then reported to the rep with a label citation when one exists.

**Report agent:** the prompt rules, each traced to a real failure:
- Use only the evidence; cite chunk IDs.
- Trial records hold the design, not results.
- Keep negations exact.
- Keep population qualifiers exactly.
- At most 4–6 talking points.
- Next steps are rep activities only, and if a step touches side effects, add the adverse-event reporting step.
- On a revision: fix only the flagged claims and add nothing new.

**MLR reviewer:**

| Layer | Checks |
|---|---|
| Rules on talking points and safety info | Missing or fabricated citation; off-label condition, compared with the indications text after "Limitations of use" is removed (negated claims allowed); superlatives |
| Rules on objective and next steps | Off-label; **rep scope** (clinical guidance, patient selection, dosing advice, "optimal dosing", adverse-event management); superlatives |
| Plan-level rules | Fair balance (safety info present); **pharmacovigilance** (patient-experience steps need an adverse-event reporting step) |
| LLM judge (batched, one call per draft) | Does the cited evidence support the claim? 6 numbered rules (population, invented results, negation, numbers, stronger wording, outside facts) plus 3 worked examples. **Fails closed.** |

## Step 6: The graph (`app/graph.py`)

| Concept | Code | Why |
|---|---|---|
| State | `class State(TypedDict)` | Nodes return partial updates |
| Audit trail | `trace: Annotated[list, operator.add]` | Each node appends its trace line instead of overwriting |
| Routing | `add_conditional_edges` | Plain Python functions pick the next node |
| Revision loop | reviewer → report, at most `MAX_REVISIONS=2` | Self-correction with a cost cap |
| **Best draft** | `best = {draft, review, issues, version}` | Revisions can get worse, so the human sees the draft with the fewest issues |
| Human in the loop | `interrupt()` and `Command(resume=...)`; the `InMemorySaver` checkpointer and a `thread_id` | Pause, save state, resume exactly there |

```bash
python run_cli.py "Prepare a call plan for HCP007 on semaglutide, mention weight loss"
```
The CLI prints each verdict with its reason, the list of left-out requests, and a warning if you approve a draft the reviewer rejected.

## Step 7: API and UI
```bash
uvicorn app.api:app --reload           # terminal 1 → localhost:8000/docs
streamlit run ui/streamlit_app.py      # terminal 2 → localhost:8501
```
- **API:** `POST /ask` returns an answer, or `awaiting_approval` with the draft, review, version and omitted requests. `POST /approve` resumes the paused thread, and returns 404 if nothing is waiting.
- **UI:** shows ✅ ❌ 🚫 ⚠️ 🛑 📋 per claim with the reason, a yellow **Left out** box, the agent trace, the retrieved evidence, and Approve/Reject buttons. Verified on localhost.

## Step 8: Evaluation (`eval/`)
```bash
python -m eval.run_eval            # offline (forces fake mode)
python -m eval.judge_calibration   # real LLM judge
python -m eval.ragas_eval          # real LLM
```

| Eval | What it measures | Latest result |
|---|---|---|
| `run_eval`: routing | Does the planner pick the right agents? (5 questions) | 100% |
| `run_eval`: retrieval | Is the right **section** in the top 3? Matched by ID **prefix**, so re-chunking doesn't break it (6 questions) | hit@3 100%, MRR 1.00 (real labels) |
| `run_eval`: rule reviewer | Seeded bad and good claims (7) | 100% |
| `judge_calibration` | The real LLM judge against 16 hand-labelled claims. Judge errors are excluded and reported, never counted as flags. | Recall 100%, precision 90%, accuracy 94% (`gpt-oss-20b`, one run) |
| `ragas_eval` | Faithfulness and context recall of Q&A answers | 0.70 / 0.83 (sample labels; rerun on real labels pending) |

## Step 9: Real LLM
```
LLM_MODEL=groq:openai/gpt-oss-120b
JUDGE_MODEL=groq:openai/gpt-oss-20b
GROQ_API_KEY=...
```
- `pip install langchain-groq`; it's also listed in `requirements.txt`.
- Groq's free tier has a per-minute token limit (we saw 8,000 TPM) and a per-day request limit (we saw 100 RPD on gpt-oss-120b). Plan evaluation runs around them.

## Step 10: Tests and GitHub
```bash
pytest -q        # 15 passed; tests/conftest.py forces LLM_MODEL=fake
```
- **Before committing:** check that `git status` shows no `.env` and no `.zip`. `*.zip` is in `.gitignore`.
- **Docker:** `Dockerfile` and `docker-compose.yml` are included but **not tested**.

---

# Part B: Problems we hit and how we fixed them

| # | Stage | Problem (symptom) | Root cause | Fix | Lesson for interviews |
|---|---|---|---|---|---|
| 1 | Setup | `unzip: cannot find pharma-copilot.zip` | Commands ran in `~`; the zip was in Downloads, or not downloaded yet | `cd ~/Downloads`; check with `ls … \| grep` before unzipping | Verify inputs exist before running a pipeline |
| 2 | Setup | `cp: key: Not a directory` | zsh read the pasted `# comment` words as arguments | Paste commands without inline comments | Shell differences (zsh vs bash) |
| 3 | Setup | `ModuleNotFoundError: No module named 'data'` | `python -m` was run outside the project root | Run from the folder that contains `app/` | How Python resolves modules |
| 4 | Setup | `zsh: parse error near ')'` (several times) | The prompt text was pasted along with the command | Paste only the command | |
| 5 | Data | openFDA unreachable while building | The build sandbox's network allowlist | Shipped sample label summaries; fetched real data later on the Mac | Offline fallbacks keep CI and demos working |
| 6 | RAG | Chunks started mid-word ("een studied") | The overlap start wasn't aligned to words | Snap chunk starts to word boundaries | |
| 7 | RAG | "Contraindications for Ozempic?" retrieved the wrong chunk | The chunk text never uses the word "contraindication" | **Contextual chunk header** (drug + section) at embed time | |
| 8 | Reviewer | Off-label false positive on "not indicated for type 1 diabetes" | The rule ignored negation | Negated limitation statements are allowed; "Limitations of use" is removed before comparing | Rules need negation awareness |
| 9 | Security | API key pasted into chat | User error | **Rotated the key**; keys go only in `.env` | Exposed keys are rotated, never reused |
| 10 | Config | App still in fake mode after adding the key | `LLM_MODEL` line in `.env` not updated | `sed` the line; print `config.LLM_MODEL` to verify | Config precedence: shell > `.env` > code defaults |
| 11 | LLM | `llama-3.3-70b-versatile` retired by Groq (Aug 2026) | Model deprecation | Switched to `openai/gpt-oss-120b` | Keep model names in config, not code |
| 12 | Writer | **7 unsupported claims** in the first real draft (invented trial results, negation flip) | The model filled gaps from its own training memory | Prompt rules from error analysis: no trial results from CT records, exact negations, no outside knowledge → **0** | Error-analysis-driven prompt engineering |
| 13 | Graph | Revisions got **worse** (1 issue → 6) | The writer rewrote everything each time | Keep the **best-so-far** draft; revision prompt says "fix only the flagged claims" | LLM self-correction isn't monotonic |
| 14 | HITL | Human approved a rejected draft without seeing reasons | The CLI showed only the draft | Print each verdict and reason, plus a warning when overriding | Humans need explanations to review properly |
| 15 | Eval | RAGAS `TimeoutError` | Too many parallel calls on the free tier | `RunConfig(timeout=300, max_workers=2, max_retries=5)` | |
| 16 | Rate limit | `429` tokens per minute (8,000 limit) | One judge call per claim, resending evidence each time | **Batch judge** (one call per draft); retry with exponential backoff and jitter; `JUDGE_MODEL` on its own quota | Cost and quota engineering |
| 17 | Rate limit | `429` requests per day (100) → RAGAS `faithfulness: nan` | Daily quota used up | Use the smaller judge model for RAGAS; rerun on another day; don't report one-sample scores | Per-minute limits need retries; per-day limits need budgeting |
| 18 | Reviewer | "Offer clinical guidance… patient selection" passed | `next_steps` and `objective` weren't reviewed | **Rep-scope rules** on the whole output | Guardrails must cover the whole output |
| 19 | UX/compliance | "Weight loss" was dropped silently | No record of refusals | `off_label_requests()`: exclude it, explain why, cite the label | Refusals should be explained and logged |
| 20 | Tests | `pytest` called Groq and burned quota | Tests read `.env` | `tests/conftest.py` forces `LLM_MODEL=fake` | Unit tests never call paid APIs |
| 21 | Git | A zip got committed; git used an automatic identity | Zip left in the folder; git not configured | `*.zip` in `.gitignore`; `git rm --cached`; `git config` and `--amend --reset-author` before the first push | |
| 22 | Git | `Repository not found` on push | Repository not created and not signed in | `gh auth login` + `gh repo create … --push` | |
| 23 | Packaging | `langchain-groq` missing from requirements | Installed by hand only | Added to `requirements.txt` | Reproducibility for anyone cloning the repo |
| 24 | **Data** | Labels were **Synjardy** and **Zituvimet**, combination products | openFDA generic-name search took the first match | Search by brand; reject multi-ingredient labels; print the brand | **Validate data sources**: the root cause hid behind retrieval misses |
| 25 | Data | EMPEROR-Reduced missing from the trial data | A keyword search returns arbitrary small trials | Fetch landmark trials **by NCT ID** | Curated sources for high-stakes evidence |
| 26 | RAG | Clinical Studies chunks filled every top-3 slot | Section imbalance (50+ chunks) | **At most 2 chunks per section** | Diversity in retrieval |
| 27 | Eval | Golden-set IDs broke after re-chunking | Tests expected exact chunk numbers | Match by **section prefix**; allow several correct sections | Evaluations should be robust to irrelevant changes |
| 28 | Eval | `run_eval` called Groq, then crashed with `tool_use_failed` | Offline eval read the real model; gpt-oss skipped the tool call | `run_eval` forces fake mode; JSON-schema output with a tool-calling fallback; **judge fails closed** | Fail closed vs fail open |
| 29 | Judge | Approved a claim that **dropped "adults with type 2 diabetes"** | Vague judge prompt | 6 numbered rules + 3 worked examples; 16-case **calibration set** → recall 100%, precision 90% | Measure the LLM judge; don't trust it |
| 30 | RAG | Boxed warning **never retrieved** on the real label | Similarity top-k let other warnings win | Boxed-warning chunks always included, **by section** | Must-have safety text is selected deterministically |
| 31 | Compliance | "Review patient experiences" with no adverse-event reporting step | No pharmacovigilance rule | `needs_pv_statement` rule; the writer adds a reporting step | Reps must report adverse events (typically within 24 hours) |
| 32 | Compliance | Objective said "explore **optimal dosing**" | Not covered by the scope regex | Added to rep-scope rules; suggest "review dosing per the PI" | |
| 33 | Eval | Calibration would count judge errors as correct flags | Fail-closed output looks like "flagged" | Errors excluded and reported separately | **Measurement validity** |
| 34 | Eval | `Missed by type: {'faithful': 0}` | Counter incremented on false alarms | Count only real misses | |
| 35 | Delivery | Downloaded fix zips missing several times | The browser download wasn't completed | Check with `ls ~/Downloads \| grep …` before unzipping | |

**Known open issues:**
- Keyword rules miss paraphrases. "Review patient **eligibility**" isn't flagged, while "patient **selection**" is.
- Evaluation sets are small, and judge calibration is a single run.
- RAGAS hasn't been re-measured on the real labels.
- Docker hasn't been tested.

---

# Part C: Version history

| Version | What changed | Evidence |
|---|---|---|
| **v1** (first commit) | Multi-agent graph (planner, SQL, RAG, writer, reviewer, human); FastAPI + Streamlit; offline evals; Docker files. Real-LLM hardening already in: stricter writer prompt, best-draft selection, verdict display in the CLI, RAGAS run config, batch judge, retry/backoff, `JUDGE_MODEL` | Real LLM: 7 → 0 unsupported claims in draft 1 (sample labels); RAGAS 0.70 / 0.83 |
| **v2** | Reviewer checks objective and next steps (rep scope); off-label requests excluded and reported; UI shows both | 12 tests |
| v2.1 | `tests/conftest.py`: tests always run in fake mode | 12 passed, no API calls |
| v2.2 | README rewritten; `langchain-groq` added to requirements | |
| **v3: real data** | Single-ingredient labels (Jardiance, Ozempic, metformin HCl); landmark trials by NCT ID; per-section retrieval cap; prefix-matched golden set; offline `run_eval`; JSON-schema + fallback structured output; fail-closed judge; local MiniLM embeddings | 363 chunks; hit@3 100%, MRR 1.00; 12 passed |
| **v4: safety and judge quality** | Boxed warning always retrieved; judge rules + worked examples; pharmacovigilance rule; "optimal dosing" scope; judge calibration set and script | Judge recall 100%, precision 90%; 15 passed; real-label call plan approved on draft 1 with full population, boxed warning and reporting step |
| v4.1 | Calibration counts only real misses; README and GUIDE rewritten to match the code and measured results | |

---

# Part D: Interview preparation

## The 30-second pitch
> "Pharma reps need call plans that are tailored and compliant. I built a LangGraph multi-agent copilot: a planner routes to a SQL agent for prescriber data, a RAG agent for real FDA labels and trial records, and a writer that cites a label chunk for every claim. A built-in MLR reviewer checks every claim with rules plus an LLM judge, sends drafts back for revision, and a human approves the best draft. I measured the judge against hand-labelled claims (100% recall, 90% precision) and fixed real failures I found: a negation flip, invented trial results, a dropped patient population, and combination-product labels in the data source."

## Resume bullets
- Built a **multi-agent pharma copilot (LangGraph)**: a planner routing to text-to-SQL (read-only, validated, self-correcting), RAG over real FDA labels and ClinicalTrials.gov (FAISS, section-diverse retrieval, 100% hit@3, MRR 1.00), and a call-plan writer that cites a source for every claim.
- Designed a **two-layer MLR guardrail** (rules for off-label claims, citations, fair balance, rep scope and pharmacovigilance, plus a batched LLM judge that fails closed), with human-in-the-loop approval through LangGraph `interrupt`. **Calibrated the LLM judge** on hand-labelled claims: **100% recall, 90% precision**.
- **Error-analysis-driven hardening:** cut unsupported claims per draft from **7 to 0**, kept the best draft when revisions got worse, and fixed a data-source bug (combination-product labels) that the golden-set evaluation exposed. Shipped with FastAPI, Streamlit, 15 offline tests and RAGAS.

## Likely questions
1. **Why multi-agent?** Narrow prompts and tools are cheaper and testable, and each agent has one job.
2. **How do you control hallucination?** Layers: grounded retrieval, a schema that forces citations, a check that cited IDs exist, an LLM judge with explicit rules, temperature 0, and a human. None of them is trusted alone.
3. **How do you know the judge works?** A calibration set with hand labels, measuring recall and precision, with the judge model and prompt held fixed. Judge errors are counted separately.
4. **Fail open or fail closed?** Closed. A broken check blocks content; it never approves it.
5. **What went wrong with real data?** openFDA's first match was a combination product. The golden set caught the symptom (retrieval misses), and a brand check found the root cause.
6. **Rate limits?** Per-minute limits: batch the calls and retry with backoff. Per-day limits: budget the calls and use smaller models for evaluation.
7. **Why best draft, not last?** LLM revisions aren't guaranteed to improve; we observed 1 issue turning into 6.
8. **What's pharmacovigilance?** Monitoring drug safety. A rep who hears about an adverse event must report it to Drug Safety, typically within 24 hours.
9. **Weakest part?** Small evaluation sets, and keyword rules that miss paraphrases. Next: 100+ cases built with medical reviewers, claim checking with NLI models, hybrid search with a reranker, Postgres/pgvector, tracing, and auth.
