# Hand-over from Member 4: the app, the session logic and the log

Branch `member4` (from `Milestone3` at `dc1fddb`), pushed; it goes into `Milestone3` through a pull request.
Everything below is built and tested (`pytest -q`: 427 passed on 7 Dec 2026, Neo4j up). The team study guide
(`study-guides/team-study-guide.pdf`) explains it for the evaluation.

## Run the app
```bash
.venv/Scripts/python -m streamlit run app/streamlit_app.py      # http://localhost:8501
```
- Needs `config.txt` (Neo4j and `GROQ_API_KEY`) and Neo4j running with the Milestone 2 graph.
- **Two views,** switched with the Chat and Prediction buttons.
- **Chat:** the sidebar picks Model A and B (never the same), and shows the entity cache, the Neo4j status
  and the log download.
- **Prediction:** opens filled in from a chat prediction ("Predict Norris at the 2024 Miami Grand Prix
  starting from P5"), or via "Start a manual entry".
- **Without a key** (or when a call fails): "API connection error", followed by the rows read out.
- **Without Neo4j:** "The knowledge graph (Neo4j) cannot be reached ...", and the cache is kept.

## What the session logic does (`app/session.py`)
One plain dict per browser session: `{"intent", "entities", "pending", "history", "turns"}`.

`understand(state, message, classify, extract, retrieve)` turns one message into a **turn** dict:
`id, message, question, kind, intent, method, classifier, entities, from_cache, retrieval, ctx, text,
candidates, prediction, answers`. `kind` is one of: answer, no_data, clarify, rephrase, refusal, no_race,
prediction, db_down.

The rules, in order:
1. A reply to a pending "which one?" question picks a candidate: a button sends its name, or the user types
   words of it, or "yes" when there is one candidate.
2. The classifier: `unsure`, or `none` with nothing cached → rephrase. `out_of_scope` → the fixed refusal,
   with no extraction, no trace and the cache kept. `none` → the cached intent.
3. The extractor. `no_race` → "the knowledge graph has no race for ...", and nothing is cached.
4. **Follow-up** (the classifier said `none`, or the message alone misses an entity) → merge into the cache:
   - a named slot replaces the cached one, and the years are one slot;
   - a cached race splits into its circuit and year when the message changes one of them;
   - circuit + one season → a race when the intent needs one (`circuit_to_race`);
   - head-to-head keeps the cached other driver.
   **New question** → its entities replace the cache.
5. Ambiguous names → ask, one at a time. Missing entities (`still_missing`) → ask. `podium_prediction` →
   `turn["prediction"] = {"driver", "race", "given"}`. Otherwise `retrieve`: no rows → no_data, else answer.

`answer_turn(turn, a, b)` calls `llm.answer.compare_models` only for `answer` turns. `run_turn` does both and
adds the turn to the history. A Neo4j error anywhere restores the cache and gives `db_down`.

The QA run (`eval/llm_qa_runs.py`) uses the same `understand`, so the error analysis measures this logic.

## The other files
- `app/trace.py`: `trace_view(turn)` (None for every turn that ran no template). It holds the entities, each
  marked "this message" or "cache", the subgraph (DOT for `st.graphviz_chart`, a node table, an edge table,
  statements) or the value, the scope, the Cypher and the parameters.
- `app/prediction_form.py`: `form_from_chat`, `blank_form`, `fill_medians`, `current_sources` (an edited
  value becomes `user`), `gray_css` (CSS on `st-key-feature_<name>`), and `run_prediction` (refused rows
  return `{"problems"}` only).
- `app/streamlit_app.py` only draws.

## Where the log goes
`logs/turns.jsonl` (git-ignored), one JSON line per model answer, per no-model turn, and per press of Predict.
Each line holds the brief's fields (user message, intent, entities, template, Cypher, rows, prompt, answer,
model id, latency, input and output tokens). It also holds the classifier's method, tokens and latency, the
entities that came from the cache, and for predictions the values, their sources and the graph facts.
