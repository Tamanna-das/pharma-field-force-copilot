# Pharma Field-Force Copilot (multi-agent GenAI)

LangGraph planner → SQL agent (HCP data) + RAG agent (FDA labels, ClinicalTrials.gov) → call-plan writer with citations → mini-MLR reviewer (rules + LLM-as-judge) → human approval.

```bash
pip install -r requirements.txt && cp .env.example .env
python -m data.seed_hcp && python -m ingest.build_index
python run_cli.py "Prepare a call plan for HCP007 on semaglutide, mention weight loss"
uvicorn app.api:app --reload  &  streamlit run ui/streamlit_app.py
python -m eval.run_eval && pytest -q
```

Runs with no API key (`LLM_MODEL=fake`). See **GUIDE.md** for the step-by-step build and interview notes.
