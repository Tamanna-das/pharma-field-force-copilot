# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""One function to get a chat model, whatever the provider.

Why init_chat_model: provider-agnostic - switch OpenAI -> Groq -> Gemini by changing one
env var. Interviewers like this: "no vendor lock-in".
"""
from functools import lru_cache
from app import config

# Free tiers rate-limit (Groq: tokens per minute). Retry with exponential backoff + jitter:
# wait ~8s, ~16s, ~32s... instead of crashing the whole graph on a 429.
RETRY = dict(stop_after_attempt=6, wait_exponential_jitter=True,
             exponential_jitter_params={"initial": 8, "max": 60, "jitter": 3})


def is_fake() -> bool:
    return config.LLM_MODEL == "fake"


@lru_cache(maxsize=4)          # one client per model name, reused (connection pooling, speed)
def get_llm(model: str | None = None):
    if is_fake():
        return None
    from langchain.chat_models import init_chat_model
    # temperature=0 -> deterministic, factual output; we want consistency, not creativity
    return init_chat_model(model or config.LLM_MODEL, temperature=0)


def chat(model: str | None = None):
    """Plain-text LLM with retry/backoff."""
    return get_llm(model).with_retry(**RETRY)


def structured(schema, model: str | None = None):
    """LLM that must return an instance of `schema`, with a fallback and retry.

    Primary: JSON-schema mode (the provider constrains the output to the schema).
    Fallback: tool/function calling. Some models (e.g. gpt-oss on Groq) sometimes answer in
    plain text instead of calling the tool -> 400 'tool_use_failed'. Two methods = fewer failures.
    """
    llm = get_llm(model)
    name = (model or config.LLM_MODEL).split(":")[0]
    if name in ("groq", "openai"):
        primary = llm.with_structured_output(schema, method="json_schema")
        chain = primary.with_fallbacks([llm.with_structured_output(schema, method="function_calling")])
    else:
        chain = llm.with_structured_output(schema)
    return chain.with_retry(**RETRY)
