# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""RAGAS evaluation of the RAG answers (needs a real LLM: set LLM_MODEL + API key).
Run: python -m eval.ragas_eval

Metrics:
  - Faithfulness: are the answer's statements backed by the retrieved contexts? (hallucination)
  - LLMContextRecall: did retrieval fetch everything needed to produce the reference answer?
RAGAS itself uses an LLM as the judge, which is why this script needs a key.
"""
import json
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)   # ragas 0.4 API-move warnings
import uuid
from pathlib import Path
from app import config
from app.graph import graph
from app.llm import get_llm, is_fake

if __name__ == "__main__":
    if is_fake():
        raise SystemExit("RAGAS needs a real LLM. Set LLM_MODEL (e.g. openai:gpt-4o-mini) in .env")
    from ragas import evaluate, EvaluationDataset, RunConfig
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextRecall

    gold = json.loads((Path(__file__).parent / "golden.json").read_text())["retrieval"]
    rows = []
    for ex in gold:
        out = graph.invoke({"question": ex["q"]}, {"configurable": {"thread_id": str(uuid.uuid4())}})
        rows.append({"user_input": ex["q"], "response": out.get("answer", ""),
                     "retrieved_contexts": [c["text"] for c in out.get("chunks", [])],
                     "reference": ex["reference"]})
    ds = EvaluationDataset.from_list(rows)
    res = evaluate(ds, metrics=[Faithfulness(), LLMContextRecall()], llm=LangchainLLMWrapper(get_llm(config.JUDGE_MODEL)),
                   # free tiers rate-limit: fewer parallel workers + longer timeout = no TimeoutError
                   run_config=RunConfig(timeout=300, max_workers=2, max_retries=5))
    print(res)
    res.to_pandas().to_csv(config.DATA_DIR / "ragas_results.csv", index=False)
