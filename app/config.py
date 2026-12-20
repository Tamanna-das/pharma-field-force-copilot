# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""Central settings. Every module reads config from here, never from os.environ directly.

Why: one place to change models/paths; easy to override in Docker via env vars.
"""
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()  # reads .env in the project root (API keys stay out of code / git)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# "fake" = deterministic rule-based mode, runs with NO API key (great for demos/tests).
# Otherwise "provider:model", e.g. "openai:gpt-4o-mini", "groq:llama-3.3-70b-versatile",
# "google_genai:gemini-2.0-flash", "anthropic:claude-haiku-4-5" (needs that provider's pip package + key).
LLM_MODEL = os.getenv("LLM_MODEL", "fake")

# Optional cheaper/faster model for the planner + judge (separate rate-limit quota per model on Groq).
# e.g. JUDGE_MODEL=groq:openai/gpt-oss-20b . Defaults to LLM_MODEL.
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or LLM_MODEL

# "hash" = offline embeddings (sklearn), "local" = sentence-transformers, "openai" = OpenAI embeddings
EMBEDDINGS = os.getenv("EMBEDDINGS", "hash")

DB_PATH = Path(os.getenv("DB_PATH", DATA_DIR / "hcp.db"))
LABELS_DIR = Path(os.getenv("LABELS_DIR", DATA_DIR / "labels"))
TRIALS_DIR = Path(os.getenv("TRIALS_DIR", DATA_DIR / "trials"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", DATA_DIR / "index"))

TOP_K = int(os.getenv("TOP_K", 5))
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", 2))   # reviewer -> report rewrite loop cap
SQL_ROW_LIMIT = int(os.getenv("SQL_ROW_LIMIT", 50))
