# ACL Milestone 3 – Graph-RAG Formula 1 assistant (Team 53)

A Streamlit assistant that answers Formula 1 questions from the Milestone 2 Neo4j knowledge graph
and explains the Milestone 1 podium model's predictions.

> Work in progress. The full README (how to run the app, how the pre-race features are computed,
> that the graph schema is unchanged, which questions are refused, and the report) is completed before submission.

## Setup
```bash
py -3.10 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt
cp config.example.txt config.txt     # then fill in your own Neo4j password and Groq key by hand
.venv/Scripts/python -m pytest -q
.venv/Scripts/python ms1_export/check_bundle.py   # the saved MS1 model reproduces MS1's numbers
```

## Parts (task allocation from the brief)
| Member | Part | Folders |
|---|---|---|
| 1 | Intent classification and entity extraction | `nlu/`, `eval/intent_*` |
| 2 | Graph retrieval; podium prediction and explanation; QA test set; error analysis | `retrieval/`, `prediction/`, `ms1_export/`, `models/`, `data/`, `eval/qa_*` |
| 3 | LLM layer: grounded-answer prompt, model comparison, zero-/few-shot, metrics | `llm/`, `eval/llm_*` |
| 4 | Session state and integration: cache, follow-ups, clarifications, log, trace, Streamlit app, input validation | `app/` |
