# Pharma Field-Force Copilot: Build and Interview Guide

A multi-agent GenAI app. A **LangGraph planner** sends each question to a **SQL agent** (prescriber data), a **RAG agent** (FDA labels and ClinicalTrials.gov), and a **report agent** that writes an HCP call plan with citations. A **mini-MLR reviewer** (rules plus LLM-as-judge) checks every claim, sends a draft back for rewriting when it finds problems, and then a **human approves or rejects** it.

```
question ─► planner ─┬─► sql ─► rag ─► answer ─► END                       (Q&A)
                     └─► sql ─► rag ─► report ─► reviewer ─┬─► human ─► END (call plan)
                                         ▲                 │  approved / max revisions
                                         └──── feedback ───┘  (self-correction loop)
```

---

## Step 0: Set up (10 min)

```bash
unzip pharma-copilot.zip && cd pharma-copilot
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # LLM_MODEL=fake works with no API key
```

**Why:**
- A **virtual environment** keeps this project's package versions separate from other projects, so they can't conflict.
- **`.env`** keeps API keys out of the code and out of git (`.gitignore` excludes it).
- **`LLM_MODEL=fake`** turns on a rule-based stand-in for every agent. You can demo, test, and run CI with no key and no cost. Once everything works, switch to a real LLM (Step 9).

## Step 1: Seed the prescriber database (`data/seed_hcp.py`)

```bash
python -m data.seed_hcp
```

This creates three SQLite tables:
- `hcp`: specialty, tier, segment
- `prescriptions`: monthly **TRx** (total prescriptions) and **NRx** (new prescriptions) per drug
- `calls`: rep call history

**Why:**
- **Synthetic data**: real prescriber data (IQVIA, Symphony) is licensed. Using the real *schema* shows you know the domain.
- **`random.seed(42)`**: the database comes out the same on every run, so demos and evals are reproducible.
- **Tier A/B/C and NRx**: this is ZS vocabulary (targeting and segmentation). NRx is a *leading* indicator: it moves before TRx does.
- **`python -m package.module`** runs a file as part of the package, so `from app import config` resolves from the project root.

## Step 2: Fetch the public evidence (`ingest/fetch_fda.py`)

```bash
python -m ingest.fetch_fda --drugs empagliflozin semaglutide metformin   # needs internet
```

This calls **openFDA** `/drug/label.json` and the **ClinicalTrials.gov v2** `/studies` API. Both are free and need no key.

The repo ships short *sample* label and trial files, so everything also runs offline. Run this command once on your laptop to swap in the full official label text.

**Why:**
- **`params={...}`** instead of building the URL by hand: `requests` URL-encodes the values for you.
- **`timeout=30`**: without a timeout, one slow API call can hang your pipeline forever.
- **`raise_for_status()`**: fail loudly instead of quietly saving an error page as if it were data.
- **Label sections are saved separately** (indications, warnings, ...). That structure becomes metadata in Step 3.

## Step 3: Chunk, embed, and index (`app/vectorstore.py`, `ingest/build_index.py`)

```bash
python -m ingest.build_index
```

| Piece | What it does | Interview line |
|---|---|---|
| `chunk_text(size=700, overlap=120)` | Sliding window that ends on sentence boundaries | "Overlap keeps a fact that sits on a chunk boundary whole in at least one chunk." |
| Chunk **per label section** with ids like `LBL:semaglutide:contraindications:0` | Every chunk carries drug and section metadata | "Metadata gives exact citations and lets me filter, e.g. only indications for the off-label check." |
| **Contextual header**: embed `"semaglutide contraindications: <text>"` | A contraindications passage often never uses the word "contraindication" | "This fixed a retrieval miss I found during evaluation." (It really happened while building this.) |
| `faiss.normalize_L2` + `IndexFlatIP` | Inner product of unit vectors equals cosine similarity | "Flat means exact search. Past about 1M vectors I'd use IVF or HNSW for approximate search." |
| Over-fetch `k*6`, then filter by drug/section | Simple metadata filtering | "Chroma and pgvector filter natively. With FAISS I post-filter." |
| `Embedder("hash" / "local" / "openai")` | Swappable embeddings | "Hash is lexical and offline, good for CI. MiniLM is semantic and free. The query **must** use the same embedder as the index, so I save that choice in `meta.json`." |

**Why FAISS and not Chroma?** I wrote the vector store by hand so I can explain every line. Chroma is the managed alternative: persistence and filtering are built in.

## Step 4: Write the contracts (`app/schemas.py`) and the LLM factory (`app/llm.py`)

- **Pydantic models** (`Plan`, `CallPlan`, `TalkingPoint`, `Review`) define what each agent passes to the next.
- **`llm.with_structured_output(CallPlan)`** uses tool/function calling to make the LLM fill in the schema. Output that doesn't match raises a validation error instead of slipping through as malformed text.
- **`TalkingPoint.citations: List[str]`**: the schema itself *forces* a citation on every claim. This is hallucination control by design.
- **`init_chat_model("provider:model", temperature=0)`**: switch between OpenAI, Groq, Gemini, or Claude by changing one environment variable, so there's no vendor lock-in. `temperature=0` keeps factual content consistent from run to run.
- **`@lru_cache`** builds the client once and reuses it.

## Step 5: Build the agents (`app/agents/`)

**Planner (`planner.py`):** a router. It decides *which* agents run and never answers the question itself.
- *Why:* each agent gets a narrow job with a narrow prompt. That means fewer hallucinations, cheaper calls, and easier debugging.
- After the LLM responds, `hcp_id` and the drug name are **re-checked with regex and an alias map** (Ozempic → semaglutide). Don't trust an LLM with IDs.

**SQL agent (`sql_agent.py`):** text-to-SQL with four guardrails:
1. Read-only connection: `sqlite3.connect("file:...?mode=ro", uri=True)`.
2. `validate_sql`: exactly one statement, must start with SELECT or WITH, no DROP/DELETE/PRAGMA and similar keywords.
3. An automatic `LIMIT`, so a bad query can't flood the prompt.
4. **Self-correction**: if the query fails, the SQLite error goes back to the LLM for one retry.

It also includes `hcp_profile()`, a **fixed, parameterised SQL tool** (`?` placeholders, so no injection). *Design point:* hard-code the common queries and let the LLM write SQL only for open-ended analytics.

**RAG agent (`rag_agent.py`):** runs a semantic search on the question. For call plans it also does **mandatory retrieval** of the indications and safety sections.
- *Why:* the writer *must* see the approved indication (to stay on-label) and the safety text (fair balance). We never leave that to a similarity score.

**Report agent (`report_agent.py`):**
- The prompt lists evidence as `[id] | source | section | text` and says: use only this evidence, cite ids, stay on-label, no superlatives, include safety.
- On a revision, the reviewer's feedback is appended to the prompt.
- *In fake mode*, the first draft deliberately adds an off-label weight-loss claim. This simulates a real LLM over-reaching, so you can watch the reviewer catch it.

**Reviewer (`reviewer.py`):** the mini-MLR review. MLR stands for Medical, Legal, Regulatory.

| Layer 1: rules (cheap, explainable) | Layer 2: LLM-as-judge |
|---|---|
| Citation missing, or an id that wasn't retrieved (**fabricated citation**) | "Does this evidence fully support this claim?" returns a supported/unsupported verdict with a reason |
| **Off-label**: the claim names a condition that isn't in the label's indications. The "Limitations of use" text is stripped before comparing, so *"not indicated for weight management"* doesn't count as approval. | Catches meaning-level problems that rules can't, such as a stronger claim or an added population |
| **Promotional superlatives** ("best", "safest", "better than") | Runs only on claims that passed the rules, which saves cost |
| **Fair balance**: safety info must be present | |

## Step 6: Wire the graph (`app/graph.py`)

| Concept | Code | Why |
|---|---|---|
| Shared state | `class State(TypedDict)` | Every node reads the state and returns a **partial update** |
| Reducer | `trace: Annotated[list, operator.add]` | Nodes *append* to the trace instead of overwriting it, which gives an **audit trail** (pharma needs one) |
| Routing | `add_conditional_edges("planner", after_planner, [...])` | A plain Python function picks the next node |
| Loop | reviewer → report while revisions remain | Self-correction. `MAX_REVISIONS=2` caps it, because two LLMs could otherwise argue forever (cost and latency guardrail). |
| Human-in-the-loop | `interrupt({...})` in `human_node`, then `graph.invoke(Command(resume={...}), cfg)` | Pauses the graph, saves state, and resumes at exactly that point |
| Checkpointer | `compile(checkpointer=InMemorySaver())` | **Required** for `interrupt()`. `thread_id` identifies one saved run. In production, use `PostgresSaver`. |

```bash
python run_cli.py "Prepare a call plan for HCP007 on semaglutide, mention weight loss"
```

Expected trace: `reviewer: approved=False issues=['off_label']` → `report: draft v2` → `reviewer: approved=True` → the graph waits for your y/n.

## Step 7: Add the API and UI

```bash
uvicorn app.api:app --reload          # Swagger UI at http://localhost:8000/docs
streamlit run ui/streamlit_app.py     # http://localhost:8501
```

- **`POST /ask`** returns either an `answer` or `status: awaiting_approval` with the draft and the review.
- **`POST /approve`** resumes the paused thread. It calls `graph.get_state(cfg).next` to check that something is actually waiting, and returns 404 otherwise.
- *Why a separate API:* a CRM such as Veeva, a mobile app, or the Streamlit UI can all reuse the same backend. Pydantic request models give you validation and Swagger docs for free.
- The UI marks each claim ✅ / ❌ / 🚫 / ⚠️ with the reviewer's reason, shows the agent trace and retrieved evidence, and has Approve/Reject buttons.

## Step 8: Evaluate (`eval/`)

```bash
python -m eval.run_eval     # no LLM needed
python -m eval.ragas_eval   # needs a real LLM
```

Current offline results:

| Metric | Result |
|---|---|
| Routing accuracy | 100% |
| Retrieval hit@3 | 100% |
| MRR | 0.92 |
| Reviewer accuracy on 7 seeded claims | 100% (off-label, superlative, and fake-citation claims caught; good claims passed) |

- **Golden set**: questions with known answers that you re-run after *every* prompt or model change. This is **regression testing for LLM apps**.
- **RAGAS** metrics: **Faithfulness** (is the answer grounded in the retrieved context, i.e. a hallucination rate) and **Context Recall** (did retrieval fetch everything needed). RAGAS itself uses an LLM as the judge.
- Be honest about scale: these golden sets are tiny. Say "I'd grow this to 100+ cases written with medical reviewers."

## Step 9: Switch to a real LLM

```bash
pip install langchain-groq           # or langchain-openai / langchain-google-genai
# in .env:
#   LLM_MODEL=groq:llama-3.3-70b-versatile
#   GROQ_API_KEY=...
pip install sentence-transformers    # then set EMBEDDINGS=local in .env
python -m ingest.build_index
```

Rebuild the index whenever you change embeddings. Model names change over time, so check your provider's current model list.

## Step 10: Test, Docker, GitHub

```bash
pytest -q                     # 8 tests: SQL guardrails, Q&A flow, full human-approval flow, 404 case
docker compose up --build     # API on :8000, UI on :8501
```

**Dockerfile:** requirements are copied *before* the code, so Docker caches the pip layer and code edits don't reinstall everything. The database and index are built at image build time, so containers start ready.

**Compose:** the UI reaches the API at `http://api:8000`, because the service name works as a hostname inside the compose network.

Push to GitHub. Add a GIF of the Streamlit flow to the README; recruiters watch the GIF, they don't read the code.

---

## How this maps to ZS (say this in the interview)

| ZS need | This project |
|---|---|
| ZAIDYN-style field-force intelligence (next-best-action, call planning) | SQL agent + HCP profile tool → tailored call objective |
| Medical/content generation that is compliant | Report agent with citations on every claim |
| MLR review bottleneck (content approval takes weeks) | Automated pre-review that flags off-label claims, missing fair balance, and unsupported claims, so human reviewers only see clean drafts |
| Trust and auditability | Agent trace, citation ids, human sign-off, golden-set evals |

## Resume bullets (pick 2–3)

- Built a **multi-agent pharma field-force copilot in LangGraph**. A planner routes queries to text-to-SQL (read-only, validated, self-correcting), RAG over FDA labels and ClinicalTrials.gov (FAISS), and a call-plan writer with claim-level citations.
- Designed a **two-layer MLR guardrail** (rule-based off-label, citation, and fair-balance checks plus LLM-as-judge) with a capped revision loop and **human-in-the-loop approval** via LangGraph `interrupt` and checkpointing. Caught 100% of seeded off-label and unsupported claims on a golden set.
- Shipped it as a **FastAPI + Streamlit** app in Docker, with pytest tests and RAGAS (faithfulness, context recall) plus retrieval hit@k/MRR evaluation. Fixed a retrieval miss by adding contextual chunk headers.

## Likely interview questions, with short answers

1. **Why multi-agent instead of one big prompt?** Separation of concerns: smaller prompts, specialised tools, each piece testable on its own, and a cheaper model can handle routing.
2. **How do you control hallucination?** Retrieval grounding, a schema that forces citations, a check that cited ids actually exist, an LLM judge for support, temperature 0, a "say so if it's not in the evidence" instruction, and finally a human.
3. **What is LLM-as-judge, and what are its risks?** One LLM grades another's output. Risks: the judge has its own bias and inconsistency, and costs money. Mitigations: run rules first, use a strict rubric, calibrate the judge against human labels, and use a different or stronger model as the judge.
4. **How do you stop text-to-SQL from deleting data?** Read-only connection, a statement allow-list, LIMIT, parameterised tools for common queries, and in production a DB role with SELECT only on views.
5. **Chunk size?** It's a trade-off. Small chunks are precise but lose context; large chunks bring noise. I chunk by label section first, then use 700 characters with 120 overlap, and tune with hit@k.
6. **What does interrupt need?** A checkpointer and a `thread_id`. State is saved, and `Command(resume=...)` continues from that point. In production that would be PostgresSaver so the pause survives restarts.
7. **How would you scale this?** Postgres + pgvector, async FastAPI, caching for repeated questions, a cheaper model for planning and a stronger one for writing and judging, tracing with LangSmith or Langfuse, and PII/PHI controls.
8. **What is off-label promotion?** Promoting a drug for a use, population, or dose that isn't in its FDA-approved label. It's illegal for pharma reps, which is why the reviewer checks claims against the **indications** section. Example from this project: Ozempic is not indicated for weight management; Wegovy, a different semaglutide product, is.
9. **What would you improve?** Hybrid search (BM25 + vectors) with a reranker, real MLR rule libraries, claim extraction with NLI models, streaming responses, auth and role-based access, and a larger golden set built with medical reviewers.
