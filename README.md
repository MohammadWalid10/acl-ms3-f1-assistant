# ACL Milestone 3 – Graph-RAG Formula 1 assistant (Team 53)

A Streamlit assistant that answers Formula 1 questions from the Milestone 2 Neo4j knowledge graph and
explains the Milestone 1 podium model's predictions. The knowledge graph and the podium model supply the facts.
The language model only turns them into sentences.

- **Grounded question answering.** A question ("Who won the 2019 German Grand Prix?") is classified into an
  intent and its entities are extracted. A follow-up ("And in 2020?") reuses the session's entity cache. A
  parameterised Cypher template runs on the graph, and two chosen language models word only the returned rows,
  side by side.
- **Podium prediction.** A prediction question ("Predict Norris at the 2024 Miami Grand Prix starting from P5"),
  or a manual entry, fills a form of 19 pre-race features. The saved Milestone 1 model scores it, SHAP and LIME
  explain it live, and a language model words the explanation.

## Report
The report is [`docs/report/report.md`](docs/report/report.md), also as a PDF:
[`docs/report/report.pdf`](docs/report/report.pdf). Section 1 is the system architecture, and section 12 maps
each item of the brief to the place that answers it.

## Setup
1. **Python 3.10** (3.11-3.13 also work) and the packages:
   ```bash
   py -3.10 -m venv .venv
   .venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt
   ```
2. **The knowledge graph.** Load the Milestone 2 graph into Neo4j (it is built by Milestone 2's `Create_kg.py`
   from the Kaggle CSVs) and start the database.
3. **Settings.** Copy `config.example.txt` to `config.txt` and fill in your own values:
   - `NEO4J_URI`, for example `neo4j://127.0.0.1:7687` (on Windows `127.0.0.1` connects much faster than
     `localhost`);
   - `NEO4J_USERNAME`, `NEO4J_PASSWORD` and, optionally, `NEO4J_DATABASE`;
   - `GROQ_API_KEY`, a free key from Groq.
   `config.txt` is in `.gitignore`, so the key never enters the repository. An environment variable with the
   same name overrides the file.
4. **Check the setup:**
   ```bash
   .venv/Scripts/python -m pytest -q                  # tests that need Neo4j or the MS1 CSVs skip, with a reason
   .venv/Scripts/python ms1_export/check_bundle.py    # the saved MS1 model reproduces MS1's numbers
   ```

## Run the app
```bash
.venv/Scripts/python -m streamlit run app/streamlit_app.py
```
Then open http://localhost:8501. The page has two views, switched with the **Chat** and **Prediction** buttons.

- **Chat view.**
  - Type a question. The sidebar picks the two models that answer side by side; each answer is labelled with
    its model id.
  - Under each in-domain answer, "Retrieval trace" shows:
    - the intent and the entities, each marked as coming from the message, from the cache, or from both;
    - for a race's podium, the subgraph drawing, a node table, an edge table and the relationship statements;
    - the Cypher and its parameters, the rows, the scope note and the prompt.
  - The sidebar shows the **entity cache**, so a follow-up such as "And in 2020?" visibly reuses the previous
    driver. An ambiguous name ("How many podiums did Schumacher get?") gets a clarifying question with one
    button per candidate.
- **Prediction view.**
  - A prediction question opens it, filled in. The values the message gave are in normal text, the defaults in
    gray.
  - Edit any value, then press **Predict**.
  - "Start a manual entry" gives an empty form. A missing or out-of-range value is refused with a message, and
    no probability is shown.
  - The result shows the probability, the class at the Milestone 1 threshold and the actual finish, with the
    SHAP plot beside the explanation.
- **When something is down.**
  - A failed or keyless model call shows only "API connection error", followed by the rows read out directly.
  - Without Neo4j, the sidebar shows "not reachable", and a question gets "The knowledge graph (Neo4j) cannot
    be reached".
- **The turn log.** Every turn is logged to `logs/turns.jsonl` (git-ignored), one JSON line per model answer.
  Each line has the user message, intent, entities, template, Cypher, rows, prompt, answer, model, latency and
  token counts. The sidebar has a download button.

Questions to try:
- "Who won the 2019 German Grand Prix?"
- "How many points did Lewis Hamilton score in 2018?", then "And in 2020?", "What about Norris?", "2021?" and
  "How many points did he score in 2019?"
- "What was the fastest pit stop at the 2005 Australian Grand Prix?" (no data)
- "What is the capital of France?" (refused)

## How the pre-race features are computed
The podium model uses 19 features known before the race starts:
- grid and qualifying position, and the gap to the fastest qualifier;
- the driver's and the team's championship standing after the previous race;
- driver and team form over their previous 10 races;
- career starts;
- the driver's podium rate in earlier visits to the circuit.

They were computed in Milestone 1 from the Kaggle CSVs, using only races before the race being predicted, and
saved with the model as `data/prerace_features.csv` (8,939 starters, 2003-2024). Standings are not in the
knowledge graph, so they come from MS1's CSVs with MS1's leakage rules. The app loads the saved model and its
preprocessing (`models/ms1_bundle.joblib`) and never retrains it. `ms1_export/check_bundle.py` checks that it
reproduces MS1's numbers.

## The graph schema is unchanged
The assistant reads the Milestone 2 graph as it is:
- the labels Driver, Constructor, Circuit, Season, Status, Race, Result, Qualifying and PitStop;
- its relationships, in their directions;
- no new or renamed label, relationship or property.

All queries are fixed Cypher templates that run in read transactions with parameters only.

## Which questions are refused
- **Questions outside Formula 1, and Formula 1 questions the graph cannot answer** (weather, tyres, lap times,
  sprint races, championship standings tables, salaries, anything after the 2024 season), get "I don't have
  the knowledge to answer that". There is no retrieval and no retrieval trace, and the entity cache is kept.
- **A question whose template finds no rows** (e.g. pit stops before 2011) gets "The knowledge graph has no
  data for that question.", with no language-model call.
- **A race that was not held, or is outside 1950-2024** ("Who won the 2020 Monaco Grand Prix?"), gets "The
  knowledge graph has no race for ...".
- **A question missing an entity, or naming an ambiguous driver** (e.g. "Schumacher"), gets a clarifying
  question instead of a guess.

## Evaluation
Run from the repo root. Scripts that call Groq cache their replies or pace their calls for the free plan.

| Command | What it does | Writes | Report |
|---|---|---|---|
| `.venv/Scripts/python -m eval.intent_eval` | both intent classifiers on the 66 labelled questions and on the QA questions | `eval/results/intent_accuracy.csv`, `intent_held_out_accuracy.csv`, `intent_predictions.csv`, the confusion matrices | 3 |
| `.venv/Scripts/python -m eval.qa_gold` | the gold answers: the correct template's rows on the live graph | `eval/results/qa_gold.json` | 2, 11 |
| `.venv/Scripts/python -m eval.explanation_cases` | the 6 driver-and-race explanation cases | `eval/results/explanation_cases.json` | 6.4 |
| `.venv/Scripts/python -m eval.llm_eval` | 3 models × zero/few-shot × v1/v2 on the gold rows (cached) | `eval/results/llm_responses.jsonl` | 4, 8 |
| `.venv/Scripts/python -m eval.llm_report` | scores the cached answers | `eval/results/llm_report.md`, `llm_scored_*.csv` | 4, 8 |
| `.venv/Scripts/python -m eval.llm_qual_sheet` | the qualitative sheet for the two raters (rewrites it blank: do not rerun after the ratings) | `eval/results/llm_qualitative_sheet.csv` | 5 |
| `.venv/Scripts/python -m eval.llm_ratings` | the raters' mean fluency, agreement and causal flags | printed | 5 |
| `.venv/Scripts/python -m eval.llm_qa_runs` | the whole pipeline on the 56 QA questions, through the app's session rules | `eval/results/qa_runs.csv` | 7 |
| `.venv/Scripts/python -m eval.error_analysis` | each failure at its first pipeline stage | `eval/results/error_analysis.csv` | 7 |

## Repository layout
| Folder | What it holds | Member |
|---|---|---|
| `nlu/` | intent classifiers (rules, LLM) and entity extraction | 1 |
| `retrieval/` | the Cypher templates and `retrieve()` | 2 |
| `prediction/`, `models/`, `data/`, `ms1_export/` | the saved MS1 model, prefill, prediction, SHAP/LIME, the explanation | 2 |
| `llm/` | the grounded-answer prompt, the model calls, the fallback reading, the metrics | 3 |
| `app/` | the session (cache, follow-ups, clarifications), trace, log, prediction form and the Streamlit app | 4 |
| `eval/` | test sets and evaluation scripts; `eval/results/` holds their output | all |
| `tests/` | the unit and live tests (`pytest -q`) | all |
| `docs/report/` | the report and its figures | all |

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
