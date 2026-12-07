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

## LLM layer (Member 3)
`llm/` turns the retrieved rows into a grounded answer and compares models on the same prompt.

**Hand-over.** The app builds one ctx from the three earlier stages and asks for an answer:
```python
from llm.contract import build_ctx
from llm.answer import answer, compare_models
ctx = build_ctx(message, intent, entities, retrieve(intent, entities))   # retrieval=None for out_of_scope
result = answer(ctx, "gpt-oss-20b")              # an LLMResult; result.to_log() has the brief's log fields
left, right = compare_models(ctx, "gpt-oss-20b", "qwen3.8-27b")   # the identical prompt to both models
```
No model is called for an out-of-scope intent (fixed refusal), a podium prediction (routed to the
prediction view), a missing entity (the user is asked), or empty rows ("The knowledge graph has no data for
that question."). When a call fails or no key is set, `result.error` is "API connection error" and
`result.answer` reads the rows out instead. For the podium explanation, `llm.answer.explain_call` has the
shape of `prediction.explain.call_groq`, so `explain(..., model="qwen3.8-27b", call=explain_call)` words it
with any model of `llm/config.py`.

**Prompt** (`llm/prompts.py`): Persona (a pit-wall data analyst), Context (question, intent, entities,
scope, rows), Task (the grounding rules). Two styles, zero-shot (the app's default) and few-shot (3 worked
examples with real rows), and two task versions: v1, the brief's rules, and v2, the improved rules (the
app's default; report section 8).

**Models** (`llm/config.py`): `gpt-oss-20b` (deployed), `qwen3.8-27b` and `gpt-oss-120b` on Groq's free
plan. Optional free OpenRouter models need `OPENROUTER_API_KEY` in config.txt; only ids ending in `:free` are
ever sent, so nothing can be charged. `python -m llm.check_models` shows which models answer today.

**Evaluation** (needs only the Groq key; Neo4j is not needed):
```bash
.venv/Scripts/python -m eval.llm_eval          # 3 models x zero/few-shot x v1/v2 on the gold rows, cached
.venv/Scripts/python -m eval.llm_report        # eval/results/llm_report.md and the scored CSVs
.venv/Scripts/python -m eval.llm_qual_sheet    # eval/results/llm_qualitative_sheet.csv for two raters
.venv/Scripts/python -m eval.llm_qa_runs       # the whole pipeline (needs Neo4j) -> qa_runs.csv for error_analysis
```
`eval/llm_answer_key.json` lists, per question, the values a correct answer must state;
`eval/llm_gold_entities.json` gives each question's entities with their names. A run on the free plan takes
about 20 minutes (about 600 calls); a stopped run continues from `eval/results/llm_responses.jsonl`.
