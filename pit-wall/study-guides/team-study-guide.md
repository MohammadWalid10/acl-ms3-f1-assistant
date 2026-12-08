# Formula 1 Graph-RAG assistant: team study guide

ACL Milestone 3 · Team 53 · for the 50-minute evaluation · 8 December 2026

**Read Part A, then only your own part.** The brief says each member "is assessed mainly on the part they
own, and every member is expected to explain how a question flows through the whole pipeline". Part A is the
second half of that sentence: the project as a talk, how to run and use the app, and how one question and one
prediction travel through the code. Your part is the first half: a walk through your own folders.

| Who | Reads | What it walks through |
|---|---|---|
| Everyone | Part A (A1-A8) | the whole system, at the level of the hand-overs |
| Member 1 | Part B | `nlu/`, `eval/intent_*` |
| Member 2 | Part C | `retrieval/`, `prediction/`, `models/`, `data/`, `ms1_export/`, `eval/qa_*`, `eval/explanation_cases.py`, `eval/error_analysis.py` |
| Member 3 | Part D | `llm/`, `eval/llm_*` |
| Member 4 | Part E | `app/` |

**How a member part works.** Keep the repository open beside the guide. The part visits your files in the
order the code runs; each stop names a file and a line, and the code carries the file's real line numbers
(abridged: a gap in the numbers is a left-out line, and a few comments are ours). Then come the decisions you
must defend (what we chose, the alternative, why, and the cost if we were wrong), your numbers, traps, likely
questions and a quiz. Answer the quiz out loud before you read the answers below it.

**Conventions.** [R 3.3] is section 3.3 of `docs/report/report.md`, the source of every number. Amber boxes
are traps: something people often say, then what is true. Every number comes from a run: a test, a script,
the app's log, or a check against the live graph on 8 Dec.

---

# Part A: for everyone

## A1. The project as a talk

Ten slides, about five minutes. Each member presents their own slice (slides 4 to 7); anyone presents the
rest. Learn the bold sentence of each slide; the rest supports it.

**1. The problem. A language model writes fluent Formula 1 answers, but it can invent the numbers.** Ours
cannot: the Milestone 2 **knowledge graph** (a Neo4j graph database of drivers, races and results) and the
Milestone 1 podium model supply every fact, and the language model only turns those facts into sentences.
Symbolic reasoning (the graph) and statistical reasoning (the models) work together to cut hallucination.

**2. Two capabilities. Ask a question, or ask for a prediction.** "How many points did Lewis Hamilton score in
2018?" is answered from the graph (408.0) and worded by two models side by side. "Predict Norris at the 2024
Miami Grand Prix starting from P5" opens a form: the saved MS1 model gives 33.3%, a podium; SHAP shows what
the model relied on; a language model explains it to a fan.

**3. The architecture (the report's Figure 1, below). One graph, two paths, and every stage hands the next
a plain dict.** Question path (left in the figure):
classify the **intent** (the family of question) → extract the **entities** (drivers, teams, circuits, races,
years, as graph ids) → merge them with the session's **entity cache** → run a fixed **Cypher template** (a
parameterised query) → two models word the rows → the chat view with the retrieval trace. Prediction path (right):
19 pre-race features → the saved model → SHAP and LIME → an explanation with graph facts from earlier races.

**4. Member 1: understanding the message. Two classifiers on 11 labels; the LLM is deployed, 64 of 66
right.** The rules get 48 of 66. The LLM reads each label's description, can say it is unsure, and hands over
to the rules if Groq fails. Entities are matched against the graph's own names, so every id is real, and a
shared surname such as Schumacher is never guessed: the app asks.

**5. Member 2: the graph and the prediction. 13 templates answer 9 question types; the language model never
writes Cypher.** Templates take ids and years as parameters, run read-only and end with LIMIT or an
aggregation; no rows gives a fixed message and no model call. The prediction loads the MS1 model unchanged
(threshold 0.171) and explains it live. On the 56-question test set the whole pipeline was right in 166 of
168 runs.

**6. Member 3: the answer. One prompt (persona, context, task), three models, the most faithful deployed.**
gpt-oss-20b added no figure in 164 answers and was the fastest (0.72 s). Worked examples (few-shot) added
about 900 tokens and no accuracy, so the app is zero-shot. The improved task (v2) raised the weakest metric,
correctness, from 0.969 to 0.979. Two raters scored fluency blind to the model.

**7. Member 4: one working system. A session that remembers, asks and logs.** "And in 2020?" reuses the
cached driver: a follow-up replaces only the slot it names, a new question replaces the cache. Merging
everything had given 44 of 46 test questions the wrong entities; this rule gives 0. Eight kinds of turn, a
trace that draws the subgraph, a log line per model answer, and a form that refuses bad input with a message.

**8. Results.**

| What was measured | Result | Report |
|---|---|---|
| Intent classifiers, labelled set (66 questions) | LLM 64 (97.0%), rules 48 (72.7%) | 3.3 |
| Whole pipeline, QA set (56 questions × 3 models) | 166 of 168 right: 2 misreads of one question, 0 hallucinations | 7 |
| Answer step on the gold rows (164 answers per model) | gpt-oss-20b: correctness 0.988, 0 unfaithful | 4 |
| Before and after the prompt fix (v1 → v2) | correctness 0.969 → 0.979, faithfulness 0.988 → 0.996 | 8 |
| Fluency, two raters, 120 answers | gpt-oss-120b 4.46, qwen3.8-27b 4.41, gpt-oss-20b 3.70; kappa 0.61 | 5 |
| Tests | 449 pass | README |

**9. What we are proud of.** Every fact comes from the graph or the model, and the trace shows the Cypher,
parameters and rows. The app asks instead of guessing and fails gently (Groq down → rules and rows read out;
Neo4j down → a clear message, conversation kept). The evaluation is honest: the held-out intent figure is the
one before the prompt fix (48 of 50). The design rules rest on measurements: the follow-up rule (44 of 46 →
0), few-shot (no gain), the deployed model (0 unfaithful).

**10. What it cannot do yet.** One summary template per set of entities means the model must pick the right
column: "poles" (13 fastest in qualifying, 12 started from pole) is the one remaining misread. The test sets
are small (6 questions per label), the conversation lives in one browser tab, and the deployed model is the
least fluent.

<img src="figures/architecture.png" style="width: 12.5cm" />

## A2. Run it from a terminal

All commands run from the repository root, `acl-ms3`, in PowerShell or Git Bash.

| Step | Command or action | You should see |
|---|---|---|
| 1. Packages (once) | `py -3.10 -m venv .venv`, then `.venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt` | scikit-learn 1.7.2 (the model was saved with it) |
| 2. The graph | Neo4j Desktop: start the database with the Milestone 2 graph | 51,113 nodes, 163,510 relationships |
| 3. Settings | copy `config.example.txt` to `config.txt`; fill in `NEO4J_URI=neo4j://127.0.0.1:7687`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `GROQ_API_KEY` | nothing: the file is git-ignored; never show it on screen |
| 4. Tests | `.venv/Scripts/python -m pytest -q` | `449 passed` (tests needing Neo4j skip, with a reason, when it is down) |
| 5. The saved model | `.venv/Scripts/python ms1_export/check_bundle.py` | 16 checks against MS1's printed numbers: `ALL CHECKS PASSED` |
| 6. The app | `.venv/Scripts/python -m streamlit run app/streamlit_app.py` | http://localhost:8501; Ctrl+C stops it |

`127.0.0.1`, not `localhost`: on Windows `localhost` tries IPv6 first (2 s a connection against 0.05 s).

**The evaluation scripts** (`.venv/Scripts/python -m <name>`, output in `eval/results/`): `eval.intent_eval`
(Groq, Neo4j; report 3), `eval.qa_gold` (Neo4j; 2, 11), `eval.explanation_cases` (Neo4j, Groq; 6.4),
`eval.llm_eval` then `eval.llm_report` (Groq, every reply cached; 4, 8), `eval.llm_qa_runs --pause 20` then
`eval.error_analysis` (Neo4j, Groq, about 25 minutes; 7), `eval.llm_ratings` (nothing; 5).

> **Trap.** *What people do:* re-run every script "to be safe". *What is true:* `eval.llm_qual_sheet` rewrites
> the qualitative sheet and blanks the two raters' merged scores. Never run it again.

| You see | Why | Do |
|---|---|---|
| Sidebar: "Knowledge graph (Neo4j): not reachable" | database stopped, or wrong URI or password | start it in Neo4j Desktop; the status is re-checked at most every 30 s |
| Both columns: "API connection error", then the rows read out | no key, a wrong key, a rate limit (HTTP 429), no network | the brief's required behaviour; check `config.txt` |
| "I could not tell what you are asking ..." for "And in 2020?" | a reload started a new session with an empty cache | ask the full question first |

## A3. The interface, and how it works

<img src="figures/app-chat.png" style="width: 11.5cm" />

**What you see** (the chat after "Who won the 2019 German Grand Prix?"):
- **Sidebar.** Model A and Model B (B's list leaves out A's choice, so the columns always differ); the **entity
  cache** (the cached intent and each slot with its graph id; "New conversation" empties it); the Neo4j
  status; "Download the turn log".
- **Chat and Prediction buttons** switch the view. **The thread** holds every question, clarifying question
  (with one button per candidate) and answer.
- **Two answer columns**, each headed by its model id (`groq:openai/gpt-oss-20b`), with latency and tokens.
- **Retrieval trace**, under an in-domain answer: the intent and its classifier; each entity marked "this
  message", "cache" or "cache and this message"; for a race's podium the subgraph drawing, node table, edge
  table and relationship statements, otherwise the rows; the scope note; the Cypher and template name; the
  parameters; the prompt sent to both models.
- **The text box**: text only, with no upload, photo, voice or chart path (brief 5).

**Every reply is one of eight kinds of turn** [R 1.3]. This table answers most "what happens if" questions.

| Kind | When | The user sees | Model | Trace |
|---|---|---|---|---|
| answer | the template returned rows | two answers side by side | yes, one prompt for both | yes |
| no_data | the template ran, no rows | "The knowledge graph has no data for that question." | no | yes |
| clarify | an ambiguous name or a missing entity | the question, with candidate buttons | no | no |
| rephrase | `unsure`, or a follow-up with nothing cached | "I could not tell what you are asking. Could you rephrase the question?" | no | no |
| refusal | out of scope: not F1, or data the graph lacks | "I don't have the knowledge to answer that. ..." | no | no |
| no_race | a race not held, or outside 1950-2024 | 'The knowledge graph has no race for "2020 Monaco Grand Prix": ...' | no | no |
| prediction | a podium question with a driver and a race | the Prediction view, filled in | on Predict | no |
| db_down | Neo4j does not answer | "The knowledge graph (Neo4j) cannot be reached ..." | no | no |

**The prediction view.** 19 number fields; a value the user did not type is gray ("default: this driver's
pre-race value" or "default: training median") and turns normal when edited. "Start a manual entry" empties
the form; "Fill the blanks with training medians" fills only empty fields. Predict shows the probability,
class and actual finish, the SHAP chart beside the explanation, and expanders for LIME, the graph facts and
the prompt; a refused row shows only its messages.

**How it works underneath.** Streamlit runs `app/streamlit_app.py` from top to bottom again on every click
and message, so whatever must survive lives in `st.session_state`: `chat` (the conversation, a plain dict from
`new_session()`), `view`, `form`, `form_values`, `outcome` and `session_id`. The file only **draws**; every
decision is a plain function in `app/session.py`, `trace.py`, `turn_log.py` or `prediction_form.py`, tested
without a browser. One line does the chat's work: `turn = run_turn(chat, message, model_a, model_b)` (line 212).

## A4. One question through the code

The turn "And in 2020?", typed after "How many points did Lewis Hamilton score in 2018?" (408.0 points),
logged by the app on 7 Dec [R 1.1]. Open the files and follow the calls; the numbers are line numbers.

```
app/streamlit_app.py  212  run_turn(chat, message, model_a, model_b)
app/session.py        442  run_turn: understand, then answer_turn
                      370    understand
nlu/classify.py        21      classify          -> classify_llm (Groq); the rules if the call fails
nlu/entities.py       408      extract_entities  -> only what the message names
app/session.py        109      merge_entities    -> a follow-up merged into the cache
                      303      next_step         -> ask, open the prediction view, or retrieve
retrieval/retrieve.py 232        retrieve        -> choose_template, run_template
llm/contract.py        65        build_ctx       -> the ctx dict for the language model
app/session.py        432    answer_turn         (only a turn of kind "answer")
llm/answer.py          82      compare_models    -> precheck, build_messages, call_model twice
app/turn_log.py        50  turn_records, then append_log (93): logs/turns.jsonl
app/trace.py           94  trace_view: what the "Retrieval trace" expander draws
```

| Step (owner) | Hands over (the real values of this turn) |
|---|---|
| `classify` (1) | `{"intent": "none", "method": "llm"}`: no new question type (1,039 tokens in, 0.49 s) |
| `extract_entities` (1), told the cached intent `driver_performance` | `{"season": 2020, "missing": ["driver"], "ambiguous": []}` |
| `understand` (4), with the cache `{drivers: [Lewis Hamilton (1)], season: 2018}` | entities `{"drivers": [{"id": 1, "name": "Lewis Hamilton"}], "season": 2020}`; intent kept; `from_cache: ["drivers"]` |
| `retrieve` (2) | template `driver_record`, params `{"driver_id": 1, "year_from": 2020, "year_to": 2020, "circuit_id": null}`, one row (16 starts, 11 wins, 14 podiums, 347.0 points, average finish 1.88) and the scope note |
| `compare_models` (3), given the ctx (question, intent, entities, template, Cypher, params, rows, scope) | two results from one identical prompt; qwen3.8-27b: "Lewis Hamilton had a dominant 2020 season, recording 11 wins and 14 podiums from 16 starts ..." |
| chat view and log (4) | two columns headed by model id, the trace, the sidebar cache, two log lines (one per model) |

**Where a question can stop early** (Member 4's part reads `understand` line by line). Out of scope stops
right after `classify`, before extraction, so the cache cannot change. `unsure`, or a follow-up with nothing
cached, gives "rephrase"; a race the data does not hold, `no_race`. An ambiguous name or a missing entity makes
`next_step` store a **pending** question (it waits one message) and ask; `podium_prediction` makes it fill
`turn["prediction"]`. No rows gives `no_data` (with a trace, no model call); a failed model call, "API
connection error" and a reading of the rows; Neo4j down anywhere, `db_down`, with the cache, intent and any
pending question restored.

**Say it out loud.** Follow "What was the fastest pit stop at the 2005 Australian Grand Prix?" through the
tree: where does it stop, what does the user see, and is there a trace? (Answer at the end of Part A.)

## A5. One prediction through the code

"Predict Norris at the 2024 Miami Grand Prix starting from P5". Every value was printed by the code on 8 Dec.

```
app/session.py         318  next_step: podium_prediction ->
                              turn["prediction"] = {driver, race, given}
prediction/given.py     32    read_given: "starting from P5" -> {"grid_pos": 5.0}
app/streamlit_app.py   216  load_form(form_from_chat(...)); the view becomes "Prediction"
app/prediction_form.py  40    form_from_chat -> prefill (prediction/predict.py 113)
           --- the user checks the 19 fields and presses Predict ---
app/prediction_form.py 120  run_prediction
prediction/predict.py  153    input_problems  -> any message: stop, no probability
                       189    predict         -> probability, class at 0.171, actual finish
                       237    explain_local   -> SHAP (live) and LIME
prediction/explain.py   53    prerace_facts   -> 3 templates on races before this one
                       185    explain         -> the prompt, Groq, or a reading of the numbers
app/turn_log.py         66  prediction_record, then append_log
```

| Step | Value |
|---|---|
| extract, `read_given` | driver 846 (Lando Norris), race 1126; `{"grid_pos": 5.0}` (the number must follow a cue such as "starting from", "grid" or "qualified", so 2024 is never a position) |
| `prefill(846, 1126, given)` | 19 values: 1 `user` (grid 5), 18 `table` (his pre-race row); constructor 1 (McLaren) |
| `predict` | probability 0.333, so podium (0.333 ≥ 0.171); actual finish P1 |
| `explain_local` | SHAP base value −3.91 log-odds, this row −0.69. Up: grid 5 +0.83 (without it 17.9%), qualifying 5 +0.64 (20.9%), team average best finish 4.4 +0.55 (22.5%). Down: team retirement rate 0.10 −0.16 (37.1%). LIME: R² 0.46, local prediction 0.21, a loose fit, so the text quotes SHAP |
| `prerace_facts` | Norris at Miami before: 2 starts, best finish 17. 2024 so far: 5 starts, 55.0 points, 2 podiums. McLaren 2024 so far: 10 of 10 entries classified, 91.0 points |
| `explain` (gpt-oss-20b) | "... The biggest boosts come from his grid position of 5 (raising the chance from about 17.9% to 33.3%) ... This estimate is based on patterns seen in past races, not a guarantee." |

<img src="figures/app-prediction.png" style="width: 10cm" />

**Four sentences everyone must be able to say.** (1) The model is **loaded** from `models/ms1_bundle.joblib`,
never trained in the app, and its class uses MS1's threshold, 0.171. (2) A SHAP value says what the model
**relies on** for this row, never what caused a podium. (3) The graph facts come from races strictly before
this one (the date filter sits inside each template); they are background for the text, not model inputs.
(4) The prediction needs no database: with Neo4j down it still scores and explains, without graph facts.

"Without it, 17.9%" is `sigmoid(log-odds − contribution)`: for this linear model, the probability with that
one feature at its training average. One number per push answers the brief's "by roughly how much".

## A6. The brief, requirement by requirement

Where each requirement lives in the code and the report, and what to show in the app.

| Brief: requirement | Code | Report | Show it |
|---|---|---|---|
| 1.a two classifiers, accuracy, confusion matrix, the deployed one | `nlu/rule_classifier.py`, `nlu/llm_classifier.py`, `nlu/classify.py` | 3 | trace: "classifier: llm" |
| 1.a a follow-up keeps the cached intent | `app/session.py` (`none` → `state["intent"]`) | 1.2 | "And in 2020?" |
| 1.b entities and aliases; ask when missing or ambiguous | `nlu/entities.py`, `next_step` | 3.6, 1.2 | "How many podiums did Schumacher get?" |
| 1.b entity cache, one slot replaced, shown; an out-of-domain question keeps it | `merge_entities`, `cache_rows`, `understand` | 1.2 | the sidebar during the follow-ups |
| 2.a 10+ intents, 3+ with 2+ hops, 2+ multi-entity, 6 new, out of scope, prediction | `nlu/intents.py`, `retrieval/templates.py` | 2.1, 2.2 | any question type |
| 2.b parameters only, LIMIT or aggregation, no rows → the fixed message | `retrieval/retrieve.py` | 2.3 | the 2005 Australian GP pit stop |
| 3.a persona, context, task; only the context | `llm/prompts.py` | 4 | trace: "Prompt sent to both models" |
| 3.a three models; zero- versus few-shot | `llm/config.py`, `eval/llm_eval.py` | 4, 8 | the Model A and B lists |
| 3.a a failed call → only "API connection error", rows read out | `call_model`, `llm/fallback.py` | 1.3 | the app with no key |
| 3.b two models side by side, labelled; every turn logged | `answer_turn`, `app/turn_log.py` | 1.4 | "Download the turn log" |
| 4.a chat mode: prefilled, defaults gray, editable; manual mode: refused, no probability | `app/prediction_form.py`, `input_problems` | 1.5, 6.1 | the Norris prediction; a blank manual entry |
| 4.b saved model, MS1 threshold, live SHAP and LIME, actual finish | `prediction/predict.py` | 6.2 | the three metrics |
| 4.c up and down, roughly how much, no cause, graph facts before the race | `prediction/explain.py` | 6.3 | the explanation beside the plot |
| 5 chat view: thread, two models, trace (drawing, tables, statements), refusal without trace, cache | `app/streamlit_app.py`, `app/trace.py` | 1.3-1.5 | the 2019 German GP trace |
| 5 prediction view; no upload, photo, voice or chart path | `prediction_view`, `st.chat_input` (text only) | 1.5 | the Prediction view |
| 6 report sections; test sets: 56 QA items, 6 explanation cases, 66 labelled intents | `docs/report/report.md`, `eval/*.csv` | 1-11 | |
| Submission: branch `Milestone3`, README (run, pre-race features, schema, refusals), private until the evaluation | `README.md` | | |

## A7. The evaluation day

**Before the day.**
1. `Milestone3` holds the final submission (commit e8796fa when this guide was built), and `member4` equals it. Check with
   `git fetch`, then `git rev-parse origin/Milestone3 origin/member4`: the same hash twice. Submit the form
   with the branch `Milestone3`.
2. **Copy this PDF somewhere outside the repository**: step 3 deletes the folder it lives in.
3. **Delete the `pit-wall` branch** (the guides and ledgers must not become public). From the repo root:
   `git worktree remove ..\pit-wall`, `git branch -D pit-wall`, `git push origin --delete pit-wall`. Then
   `git branch -r` must not list it: every branch it lists becomes public with the repository.
4. On the demo laptop: `git pull`, Neo4j, `config.txt`, `pytest -q` (449), `check_bundle.py`, the app once.

**The first 5 minutes.** Make the repository public in front of the TA: GitHub → the repository → Settings →
General → Danger Zone → Change repository visibility → Public.

**The demo** (about 10 minutes; one person drives, the owner of each part speaks):

| # | Type or do | Point at | Who |
|---|---|---|---|
| 1 | Start the app | the sidebar: two models, the empty cache, "Neo4j: connected" | 4 |
| 2 | "Who won the 2019 German Grand Prix?", open Retrieval trace | two columns with model ids; intent and entities; subgraph, node and edge tables, statements; Cypher, parameters; the prompt | 1, 2, 3 |
| 3 | "How many points did Lewis Hamilton score in 2018?" → "And in 2020?" → "What about Norris?" → "2021?" → "What is the capital of France?" → "How many points did he score in 2019?" | the sidebar after each: 408.0, 347.0, 97.0, 160.0, the refusal (cache kept), 49.0; the last trace: drivers "cache", season "this message" | 4, and 1 for `none` |
| 4 | "How many podiums did Schumacher get?", click Michael | the question and three buttons; 155 podiums | 1, 4 |
| 5 | "What was the fastest pit stop at the 2005 Australian Grand Prix?" | the fixed message, no model columns, the trace kept | 2 |
| 6 | "Predict Norris at the 2024 Miami Grand Prix starting from P5", Predict, then edit one field | the switch, grid 5 normal and 18 gray; 33.3%, Podium, P1, SHAP beside the text; the edited field turns normal and the app says the values changed | 2, 4 |
| 7 | "Start a manual entry" → Predict; then "Fill the blanks with training medians", grid 30, Predict | 19 "... is missing." messages, no probability; then "Grid position must be from 1 to 24." | 4 |
| 8 | "Download the turn log" | one line per model answer with the brief's fields | 4, 3 |

**If Groq fails** (rate limit, network, key): both columns show only "API connection error" and the rows read
out, which is the brief's required behaviour: say so and go on. The classifier falls back to the rules (the
trace says `rules_fallback`); the explanation shows the message and a reading of the numbers. Pace the demo:
8,000 tokens a minute per model, and a turn spends roughly 2,000-2,500 on gpt-oss-20b: about three a minute.

**If Neo4j fails:** the sidebar says "not reachable" and a question gets "The knowledge graph (Neo4j) cannot be
reached ..."; the cache is kept. Restart the database and ask again; the sidebar status is cached for 30 s,
so it may lag. Do not press "New conversation": it empties the cache and does not refresh the status. The
prediction view still works, without graph facts.

**If an answer looks wrong:** open the trace and name the stage: intent, entity, query, misread (right rows,
wrong reading) or hallucination (a figure not in the rows). When a reason is not documented, say so, then
show what you can.

**Questions anyone may get.**

| If they ask | Answer |
|---|---|
| Why not let the language model answer from what it knows? | It can invent numbers; the brief makes the graph and the podium model the only sources. Ours sees only the rows: in the whole-pipeline run all 123 written answers were faithful. |
| Could the language model write the Cypher? | No. The templates are fixed strings with `$parameters`, and only ids and years go in (`to_params`); queries run read-only. |
| Where is the API key? | In `config.txt`, git-ignored, read by `shared/config.py`; an environment variable with the same name wins. It never enters git. |
| Why is the graph schema unchanged? | The brief forbids new labels or relationships; pre-race standings come from MS1's CSVs with MS1's leakage rules. |
| How do you know the saved model is MS1's? | `ms1_export/check_bundle.py` reproduces 16 numbers printed in MS1's notebook. |
| What is logged? | `logs/turns.jsonl`: one line per model answer with message, intent, entities, template, Cypher, rows, prompt, answer, model, latency and tokens. |

**Answer to A4's exercise.** `pit_stops`, the 2005 Australian GP, `race_pit_stops`: pit stops start in 2011,
so no rows come back: `no_data`, the fixed message, no model, and a trace (the query ran).

## A8. Words everyone should be able to define

If you cannot say one of these in a sentence, read it twice.

| Word | Meaning here |
|---|---|
| Graph-RAG | Retrieval-augmented generation over a graph: retrieve facts first, then a model words only those. |
| Intent, entity | A family of questions (`driver_performance`); a driver, team, circuit, race or year, as a graph id. |
| Entity cache, pending question | The last entities, reused by a follow-up; a clarifying question waiting one message. |
| Template, parameter, hop | A fixed Cypher query; a value (`$driver_id`) sent apart from it; one relationship crossed. |
| Scope note | One sentence per template on what its figures cover and leave out (Grand Prix points only, pit-lane times). |
| Gold rows, answer key | The correct template's rows on the live graph; the values each test question asks for. |
| Correctness, faithfulness | The share of the answer key an answer states; no number or F1 name that is not in the context. |
| Misread, hallucination | The right rows but a wrong number or name in the answer; a count or name that is not in the rows. |
| Zero-shot, few-shot; v1, v2 | A prompt without or with worked examples; the first and the improved task rules. |
| Token, reasoning model | The unit a model reads and writes; a model that reasons in hidden tokens first (gpt-oss). |
| Fallback | What runs when a step fails: the rules for the intent, a reading of the rows for the answer. |
| SHAP, LIME | SHAP splits one prediction into a contribution per feature; LIME fits a simple model around the row. |
| Log-odds, sigmoid, threshold | log(p / (1 − p)), where SHAP adds up; log-odds back to a probability; 0.171, MS1's podium cut. |
| Kappa | Two raters' agreement beyond chance (1 perfect, 0 chance); quadratic weights shrink near misses. |

<pdf:nextpage />

# Part B: Member 1, `nlu/` (intent classification and entity extraction)

## B1. Your slice in one minute

"I turn a message into two things the rest of the system can trust: a label and a set of graph ids. There are
11 labels: the 9 question types, out of scope and podium prediction; the classifiers can also answer `none`
(a follow-up that names no new question type) and `unsure`. I compared two classifiers on 66 labelled
questions: rules 48, the LLM 64, so the LLM is deployed with the rules as fallback. The extractor matches the
graph's own names, so every id is real, and returns only what the message names, plus what is missing or
ambiguous, so the app can ask instead of guessing."

## B2. The map of your folder

| File | Lines | What it holds | Called by |
|---|---|---|---|
| `nlu/intents.py` | 143 | `INTENTS`: each label's description, 4-5 examples, `needs` | both classifiers, the extractor, the session, the prompt |
| `nlu/classify.py` | 25 | `DEPLOYED = "llm"`, `classify(message)` | `app/session.py` |
| `nlu/llm_classifier.py` | 100 | the prompt, the Groq call, `parse_label`, the fallback | `classify` |
| `nlu/rule_classifier.py` | 148 | 13 ordered rules; `PRONOUNS`, `FOLLOW_UP_CUE` | the fallback; `is_follow_up` |
| `nlu/entities.py` | 476 | `extract_entities`, `still_missing`, `circuit_to_race`, `mentions` | the session, the rules |
| `nlu/names.py` | 99 | `normalise`, the aliases, four name tables read once from the graph | the extractor, the rules |
| `eval/intent_eval.py` | 231 | both classifiers on 66 labelled and 53 held-out questions | you |

`needs` lists alternatives (`[["race"], ["driver"]]`: a race, or a driver). The 9 retrieval labels are the
keys `retrieve()` picks templates by.

**What you hand over.** `classify` → `{"intent", "method" (llm, rules, rules_fallback), "raw",
"input_tokens", "output_tokens", "latency_s"}`. `extract_entities(message, intent)` → only the keys the message
names, in Member 2's names (`drivers` as a list, `constructor`, `circuit`, `race` as `{id, name, year}`,
`season`, `year_from`, `year_to`, and `no_race` for a race the data does not hold), always with `missing` and
`ambiguous`:

```
extract_entities("How many podiums did Schumacher get?", "driver_performance")
  {"missing": [], "ambiguous": [{"text": "Schumacher", "candidates": [
     {"id": 23, "name": "Ralf Schumacher", "years": "1997-2007"},
     {"id": 30, "name": "Michael Schumacher", "years": "1991-2012"},
     {"id": 854, "name": "Mick Schumacher", "years": "2021-2022"}]}]}
```

`missing` is empty here: an ambiguous driver counts as present, because the app asks about it separately.

## B3. Stop 1: `classify_llm` (`nlu/llm_classifier.py`, line 81)

The deployed classifier: one Groq call, with the rules as its safety net.

```
 84      if normalise(message) == "":   # "", "   ", "?": no request is spent on it
 85          return {"intent": "unsure", "method": "llm", "raw": "empty message, not sent", ...}
 87      try:
 88          reply = call(build_prompt(message), model)
 89      except Exception as error:     # any failure: the rules still answer
 90          try:
 91              result = classify_rules(message)
 92          except Exception as rules_error:   # the rules need the name tables (Neo4j)
 93              return {"intent": "unsure", "method": "rules_fallback", "raw": ...}
 95          result["method"] = "rules_fallback"
 97          return result
 98      return {"intent": parse_label(reply["text"]), "method": "llm", "raw": reply["text"], ...}
```

- **88.** `call_groq` (line 36): langchain-groq, temperature 0 (the least random setting), reasoning effort
  "low", a 20 s timeout, one retry. A missing key raises inside it, like any failure.
- **89-97.** Any failure → the rules (`rules_fallback`); if they fail too (no name tables without Neo4j),
  `unsure`, and the app then reports the database down.
- **98.** `parse_label` (line 72) strips spaces, quotes, backticks and a full stop and lower-cases the reply;
  anything not exactly a label, `none` or `unsure` becomes `unsure`. The model cannot invent a label.

**The prompt** (`build_prompt`, line 51): a line on what the data covers; two lines from the improvement
rounds, "Choose the label by what is asked, not by which names appear ... (sprint races, weather, tyres, lap
times, money) is out_of_scope" and "You see only the latest message; the app keeps the previous question ...
'he', 'she' or 'they' means the driver or team of that previous question"; every label with its description
and **two** examples (about 1,000 tokens a call, so about seven calls a minute fit the free plan's 8,000
tokens), then `none` and `unsure`; the message; "Answer with exactly one label from this list and nothing
else."

## B4. Stop 2: `classify_rules`, where the order is the design (line 83)

The first matching rule wins, so each rule sits where it cannot steal another's question (reasons in the
file, lines 14-26). Rules 8-13 use `mentions(message)`: which kinds of entity the message names.

| # | Fires on → label | Why it sits here |
|---|---|---|
| 2 | a year after 2024; weather, tyres, sprints, salary, "capital of" ... → `out_of_scope` | before any F1 word can claim the message |
| 3 | predict, chances, odds; "will/could/would ... podium", not past tense → `podium_prediction` | before 8: "will he get a podium" is a prediction |
| 4 | vs, compare, ahead, against, teammates, out-qualify → `head_to_head` | before 11: "who scored more points, A or B" |
| 5-7 | pit, stops / pole, qualifying, grid, Q3 / retire, DNF, "did not finish" → their intents | specific words that also use "race", "points" |
| 8 | a result word and a race (Grand Prix, or circuit and year) → `race_result` | before 9-11, which share "won", "wins" |
| 9-10 | circuit words and a circuit → `circuit_info`; season words, no driver or team → `season_history` | a named driver or team makes it their record |
| 11 | a record word and a driver or "he"/"she" → `driver_performance`; a team → `constructor_performance` | no one named goes on |
| 12 | a cue ("and", "what about") within 6 words, or at most 3 words, naming an entity or pronoun → `none` | "How did Verstappen do in 2023?" is new |
| 1, 13 | nothing to read → `unsure`; at the end, an F1 word or entity → `unsure`, else `out_of_scope` | the catch-alls |

The brief's **paraphrase patterns** are the alternatives inside a pattern: "fail to finish", "did not
finish" and "dnf" all fire rule 7.

## B5. Stop 3: `extract_entities` (`nlu/entities.py`, line 408)

Each step blanks out (with `#`) the words it used, so a later step cannot read them again.

```
412      race, years, names, no_race = find_all(message, tables, first_names=True)
414      entities = dict(years)                # + "race", "no_race" when found
420      window = year_window(entities)
421      names = teams_as_drivers(names, drivers_wanted(needs, entities), tables, window)
427      for slot, rows, text in names:
428          active = narrow(slot, rows, window, circuit_years)
431          one_name = normalise(text) in surnames or normalise(text) in first_names
432          guessed = slot == "driver" and one_name and window != NO_YEARS and active == []
433          rows = active or rows
434          if len(rows) > 1 or guessed:
435              ambiguous.append((slot, {"text": text, "candidates": [...]}))
437              continue
438          value = {"id": rows[0]["id"], "name": rows[0]["name"]}   # then put in its slot
449      if (needs_race and "circuit" in entities and "season" in entities
                 and "race" not in entities):
450          circuit_to_race(entities, ambiguous, tables)
452      entities["missing"] = find_missing(needs, entities, ambiguous)
```

- **412.** `find_all` normalises the text (lower case, no accents: "Pérez's" → "perez s"), finds a race ("2019
  German Grand Prix", "German GP 2019"), the years, then names in **one longest-first pass** over teams,
  circuits, full driver names and aliases ("redbull", "checo"), then surnames, then capitalised first names.
  Longest first is why "Red Bull Ring" is the circuit, not the team "Red Bull".
- **420-421.** The year window: the race's year, the season or the range. A team name that is a surname
  becomes the driver when only the driver raced then: "Hill in 1996" is Damon Hill, not Embassy Hill (1975).
- **428-437.** `narrow` keeps the candidates active in the window. More than one → ambiguous, and the app
  asks. A single name whose drivers all raced in other years ("Alonso in 1990") is asked about too; a full name
  is taken as written.
- **449-450.** When the intent needs a race, a circuit plus one season becomes the race ("Monza in 2021");
  two races that year (Red Bull Ring, 2020) → ambiguous; none → `no_race`.
- **452.** `missing` covers this message only; after the merge the app calls `still_missing` (line 386).

**Years** (`YEAR_RULES`, line 32): "between 2014 and 2021" or "2014-2021" → a range; "before 2020" →
`year_to` 2019; "since 2016" or "after 2015" → `year_from` 2016; one year alone → `season`.

> **What others changed in your files** (8 Dec, after a code review, each with a failing test first). A
> surname that is also a first name ("Lewis": Jackie Lewis or Lewis Hamilton) now means either driver,
> narrowed by the years. A first name written with a capital after the first word now names its drivers
> ("What about Max?" asks which of four), but not in lower case or as the opening word ("Will" is also a
> word). On the 122 test questions 0 and 1 extractions changed, no label: your accuracies stand.

## B6. The decisions you defend

Each row: what we chose, the alternative, why we chose it, and what it would cost if we were wrong.

| We chose | Instead of | Why | If we were wrong |
|---|---|---|---|
| Deploy the LLM | the rules | 64 vs 48 of 66; 0% vs 18.2% "please rephrase"; the rule "higher accuracy wins, a tie goes to the rules (no API)" was fixed before measuring | 0.5 s and ~1,000 tokens per message, and Groq must answer; the rules stay as fallback |
| An LLM as the neural approach | embedding similarity | the LLM reads the label descriptions and can say `unsure`, so out of scope is decided by meaning (the brief forbids it "by similarity alone") | why not also try embeddings: reason not documented; honest answer: the brief asks for one, and the time went into the improvement rounds |
| The LLM returns one label, never entities | let it extract names | every id must be a real graph id; matching the graph's names is deterministic and testable | wording the tables lack ("US GP") is not read |
| `none` and `unsure` besides the 11 labels | force a label | `none` is the brief's follow-up that keeps the cached intent; `unsure` is its "ask to rephrase instead of guessing" | `none` can reuse an old intent silently, so a record question naming nobody became `unsure` |
| Prompt lines that name a failure class | more examples, or fixes for single questions | each line fixed a pattern seen on both sets; a third line was reverted (it made "Tell me something about F1" `none`); res-6 left alone, to avoid tuning on a test question | the after-numbers are an upper estimate: quote 48/50 |
| One longest-first pass, then surnames | one pass per entity type | "Red Bull Ring" must beat "Red Bull", "Damon Hill" the team "Hill" | a surname that is a team needs `teams_as_drivers` |
| A shared or out-of-years name is asked about | pick the famous or latest driver; drop the name | brief 1.b: "ask the user instead of guessing"; dropping loses what the user typed | one extra question |
| Only the keys named, plus `missing`; `still_missing` after the merge | return every slot | the session can replace exactly the slot a follow-up names | a caller that forgets `still_missing` asks for a cached driver |
| The labelled set written before tuning; tests: no example repeated | write it from the examples | an honest rules-versus-LLM comparison | the rules look worse (72.7%): the honest baseline |
| 4 different questions + 2 paraphrases per label | the brief's minimum of 4 | the brief wants different questions and reworded ones; why exactly two: reason not documented | one question is 1.5 points |

## B7. Your numbers, traps and questions

| | Rules | LLM (deployed) |
|---|---|---|
| Labelled set, 66 | 48 (72.7%) | 64 (97.0%) |
| Held-out QA questions, 53 (before the prompt fix: 50) | 51 (96.2%) (48/50) | 53 (100%) (48/50) |
| Asks to rephrase; mean time per message | 18.2%; 0.07 s | 0%; 0.53 s, about 1,000 input tokens |

- **Improvement rounds** [R 3.5]: labelled 62 → 64 and held out 48/50 → 50/50; "How many points did he score
  in 2019?" went from `unsure` 5 of 5 calls to `driver_performance` 5 of 5.
- **The LLM's misses:** h2h-4 (Leclerc or Vettel, points) → `driver_performance`; res-6 ("quickest lap") →
  `out_of_scope`. **The rules':** 5 of 6 circuit questions `unsure`, "drop out" → `driver_performance`.
- **Extraction against retrieval:** 44 questions: 41 ran the expected template, 3 asked about an ambiguous
  name, 0 ran a wrong one [R 3.6]. Your tests: 182.

> **Trap.** *What people say:* the LLM extracts the entities and resolves "he"; 97% is near perfect. *What is
> true:* it returns one label; the session fills "he" from the cache; one question is 1.5 points (quote 48/50).

| If they ask | Answer |
|---|---|
| Groq is down? | The rules answer (`rules_fallback`). With Neo4j down too, they give `unsure`, and the app then reports the database down, not "rephrase". |
| Two Verstappens, no year? | Jos (50) and Max (830): ambiguous, so the app asks; "in 2023" leaves Max. |

## B8. Quiz

1. What does the classifier return for "And in 2020?", and what does the app do with it?
2. Why is "What was the fastest tyre change at the 2021 Bahrain GP?" a trap for the rules?
3. "Predict Verstappen at the Red Bull Ring in 2020": what does `extract_entities` return?
4. "How many points did Alonso score in 1990?": what comes back, and why?

**Answers.** (1) `none`: the app keeps the cached intent and merges in the season. (2) "Tyre" fires rule 2,
but a tyre change is a pit stop. (3) Max (830), and the race as ambiguous (Austrian and Styrian GP, 2020).
(4) One candidate, Fernando Alonso (2001-2024): he did not race in 1990, so the app asks.

<pdf:nextpage />

# Part C: Member 2, retrieval and prediction

## C1. Your slice in one minute

"I own the graph side and the prediction. 13 parameterised Cypher templates answer the 9 question types, and
the language model never writes Cypher. `retrieve` keeps only ids and years, picks the first template whose
parameters are present and runs it read-only; every template ends with LIMIT or an aggregation, and no rows
means a fixed message with no model call. For the prediction I load the saved MS1 model, score one row at
MS1's threshold, and compute SHAP and LIME live; the explanation prompt gets the values, the pushes, and graph
facts from earlier races only. I also wrote the 56-question test set and the error analysis: 166 of 168 runs
right."

## C2. The map of your folders

| File | What it holds |
|---|---|
| `retrieval/templates.py` | `TEMPLATES`: 13 question templates and 3 fact templates (intent, needs, optional, hops, cypher, graph_cypher, scope); `INTENT_TEMPLATES`, the order each intent tries them |
| `retrieval/retrieve.py` | `retrieve`, `to_params`, `choose_template`, `run_template`; `run_query` (a read transaction), `run_graph` (the subgraph) |
| `prediction/given.py`, `predict.py`, `explain.py` | `read_given`; `prefill`, `input_problems`, `predict`, `explain_local`, `shap_plot`; `prerace_facts`, `build_prompt`, `explain` |
| `models/`, `data/prerace_features.csv` | the bundle (model, medians, means, standard deviations, threshold, SHAP background, LIME setup); `feature_specs.json` (label, unit, help, kind, range); 8,939 starters, 2003-2024 |
| `ms1_export/check_bundle.py` | 16 checks against MS1's printed numbers; `prepare` and `podium_chance`, the one copy of MS1's preprocessing and scoring |
| `eval/qa_test_set.csv`, `qa_gold.py`, `explanation_cases.*`, `error_analysis.py` | the test sets, the gold rows, the 6 cases, the analysis by stage |

**What you hand over.** `retrieve(intent, entities)` → `{"template", "cypher", "params", "rows", "scope",
"graph", "missing"}`. Member 4 reads `rows` (`[]` → the fixed message), `missing` (→ a clarifying question) and
`graph` (`{"nodes", "edges"}`, each edge with `source`, `target`, `type` and a `statement` such as
`(Result P1)-[:BY_DRIVER]->(Driver Max Verstappen)`); Member 3's `build_ctx` copies the rest into the prompt.

## C3. Stop 1: the anatomy of a template (`retrieval/templates.py`, line 37)

`driver_record`, the template behind `driver_performance`, shows every convention the templates share.

```
43  MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(race:Race)
                                                         -[:AT_CIRCUIT]->(c:Circuit)
44  WHERE ($year_from IS NULL OR race.year >= $year_from)
45    AND ($year_to IS NULL OR race.year <= $year_to)
46    AND ($circuit_id IS NULL OR c.circuitId = $circuit_id)
47  MATCH (r)-[:HAS_STATUS]->(s:Status)
48  WHERE NOT s.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew']
49  RETURN d.forename + ' ' + d.surname AS driver,
50         count(DISTINCT race) AS starts,
51         count(DISTINCT CASE WHEN r.position = 1 THEN race END) AS wins,
53         sum(r.points) AS points,
54         round(toFloat(sum(r.positionOrder)) / count(r), 2) AS average_finish, ...
```

- **43.** The arrows follow MS2's directions: a Result points to its Driver (`BY_DRIVER`) and its Race
  (`FOR_RACE`), the Race to its Circuit: 3 hops. `$driver_id` is a **parameter**: the Neo4j driver sends its
  value apart from the query text, so user text can never become Cypher.
- **44-46.** An optional filter switches itself off when its parameter is `None`: one template serves "in
  2018", "before 2020", "at Silverstone" and the whole career.
- **48.** Starts leave out non-starters, as MS2's queries did.
- **50-51.** `DISTINCT race`: in the 1950s two drivers could share a car, giving one driver two Results in a
  race; a start, win or podium counts once per race. **54.** `toFloat`: integer / integer is an integer in
  Cypher.
- **49 as a whole.** The driver's name is the only grouping key. **Pause and predict:** what does a driver with
  no result in 2026 give? No row, which becomes "no data". An ungrouped `RETURN count(race)` would return
  `[{races: 0}]`, a row of zeros that hides it.

## C4. Stop 2: `retrieve` (`retrieval/retrieve.py`, line 232)

From the entities to the rows, in four steps.

```
236      all_params = to_params(entities)
239      if needs_race_from_circuit(intent, all_params):     # "at Monza in 2021"
240          races = run(RACE_AT_CIRCUIT_IN_YEAR, {"circuit_id": ..., "year": ...})
242          if len(races) == 1:
243              all_params["race_id"] = races[0]["race_id"]
244          if len(races) > 1:
248              return nothing_ran("which race: " + " or ".join(names))
250      name = choose_template(intent, all_params)
251      if name is None:
253          return nothing_ran(MISSING_TEXT[intent])
254      return run_template(name, all_params, run, run_graph_query)
```

- **236.** `to_params` (line 146) fills the 8 parameters (`driver_id`, `driver_2_id`, `constructor_id`,
  `circuit_id`, `race_id`, `season`, `year_from`, `year_to`), `None` when absent. It keeps **only ids and
  years**, casts them to integers (the text "1" would match no driver and look like "no data"), and turns a
  season into a one-year range and back.
- **239-248.** A race named by circuit and year is looked up with a parameterised query; two races (the Red
  Bull Ring, 2020) → ask which.
- **250.** The intent's first template whose `needs` are all present. `INTENT_TEMPLATES` (line 562) puts a race
  before a driver or team (more specific) and one season before two.
- **254.** `run_template` sends only the template's own parameters, runs it in a read transaction (a write is
  refused with `Neo.ClientError.Statement.AccessMode`), and runs the subgraph query only when rows came back.

| Intent | Template(s): needs (optional) | Hops | Example → result [R 2.1] |
|---|---|---|---|
| `driver_performance` | `driver_record`: driver (years, circuit) | 3 | Hamilton at Silverstone before 2020 → 13 starts, 6 wins |
| `constructor_performance` | `constructor_record`: team (years) | 2 | Williams 2014-2021 → 266 of 320 entries classified, 0.831 |
| `head_to_head` | `teammate_head_to_head`: 2 drivers (team, years) | 4 | Norris v Ricciardo at McLaren → 44 races, 32-12 |
| `race_result` | `race_classification`: race; draws a subgraph | 2 | 2019 German GP → Verstappen P1 from grid 2 |
| `circuit_info` | `circuit_facts`: circuit (years) | 3 | Monaco → 70 GPs; Senna 6 wins |
| `qualifying_grid` | `race_grid`: race (driver); `driver_qualifying`: driver (years) | 4 | Verstappen 2023 → 13 fastest in qualifying, 12 from pole |
| `pit_stops` | `race_pit_stops`: race (driver); `team_pit_stops`: team (years) | 2, 4 | 2023 Qatar GP → Piastri 27.489 s pit-lane time |
| `season_history` | `season_summary`: season; `team_changes`: two seasons | 3 | 2020 → 2021: 4 changes, 2 renamed teams |
| `retirements` | `driver_retirements`: driver; `constructor_retirements`: team | 2 | Leclerc 2022 → 3 of 22 not classified |

Hops are counted by hand into each template's `hops` field; the 3 fact templates serve only the explanation.

## C5. Stop 3: the prediction (`prediction/predict.py`, line 237; `explain.py`, line 96)

`predict` (line 189) refuses a bad row itself, scores it with MS1's `podium_chance` (blanks → training
medians, standardise, logistic regression) and applies the bundle's threshold, 0.171. The actual finish (table,
or the graph before 2003) is shown, never used as a feature.

```
248      shap_row = explainer.shap_values(prepare_row(raw))[0]
249      base_value = float(explainer.expected_value)
250      logit = base_value + float(shap_row.sum())
254          contribution = float(shap_row[index])
256          ... "without_probability": sigmoid(logit - contribution)
257      contributions.sort(key=lambda item: abs(item["shap"]), reverse=True)
259      lime = run_lime(raw)
```

- **248.** MS1's setup: a `LinearExplainer` over the 6,804 training rows, built once. For a linear model SHAP is
  exact.
- **250.** SHAP values add up in **log-odds**, log(p / (1 − p)): base value −3.91 plus the contributions gives
  the row's log-odds.
- **256.** "Without this push": the sigmoid turns log-odds back into a probability; a test checks that it
  equals the probability with that feature at its training mean.
- **259.** LIME is built fresh for each row with MS1's seed: a reused explainer moves its random numbers on, and
  the same row would get a different explanation.

`build_prompt` writes PERSONA (an analyst speaking to fans who are not technical), CONTEXT (the 19 values,
each default marked "training median, not known for this driver" and each typed value "given by the user";
the 3 strongest pushes up and down with their "without" probabilities; MS1's global SHAP order; the graph
facts) and TASK (only the context; up, down and roughly how much; "the model relies on ...", never a cause; no
"SHAP" or "log-odds"; end with "an estimate, not a certainty"). `explain` sends it to gpt-oss-20b; on a failure
or an empty reply the text is read from the numbers and the screen shows only "API connection error".

## C6. The decisions you defend

Each row: what we chose, the alternative, why we chose it, and what it would cost if we were wrong.

| We chose | Instead of | Why | If we were wrong |
|---|---|---|---|
| One summary template per set of entities | a template per sub-question | the extractor gives intent and entities, not the sub-question; one small row answers all 4 questions | the model must pick the column: the "poles" misread |
| Every aggregation grouped by an entity | plain aggregations | no data gives no rows, never a row of zeros; retirements group by status first, so "0" is a real row | none |
| Leave out pit stops of 120 s or more | keep them | 481 red-flag "stops" in 29 races, up to 51 minutes; none lies between 109.3 s and 123.1 s | stop counts in those races are lower than the raw data |
| Only `race_classification` draws a subgraph | draw every result | the others are counts and lists; their subgraphs would need dozens of Result nodes | one more `graph_cypher` to add |
| Both "fastest in qualifying" and "started from pole" | one pole column | they differ after a grid penalty (13 v 12) | one more column to choose from |
| A renamed team = one team stops, another starts that season | count every new constructor id | Racing Point → Aston Martin is no move; 2023 → 2024 had given 5 "changes", all renames | a mid-season rename is missed |
| Read transactions; retries capped at 5 s | defaults | writes are impossible; with Neo4j down a probe fell from about 43 s to 14 s | a slow database fails sooner |
| Load the bundle; one copy of MS1's preprocessing | refit, or copy the code | the brief forbids retraining; 16 of 16 numbers reproduced | none |
| Threshold 0.171 | 0.5 | MS1's, stored in the bundle. How MS1 chose it: reason not documented here; say "selected in Milestone 1, loaded unchanged" | none in the app |
| Defaults: the driver's pre-race row, else the training median | zeros, or demand all 19 | the median is what the model itself fills for a blank | marked gray, and "not known" in the prompt |
| Valid range = the range observed 2003-2024 | wider limits | the model never saw values outside it | a rare real value is refused |
| Quote SHAP, show LIME | explain with LIME | LIME fits loosely (R² 0.46; 0.21 against 0.333 for Norris) | none |
| Three pushes up and three down | all 19 | reason not documented; the brief asks for "the strongest", and recall@3 checks the top three | a fourth push is never named |
| The date filter inside each fact template | filter in Python | no caller can forget it; a test matches MS1's leakage-safe `circuit_podium_rate` | none |
| Gold = the correct template's rows, now; a failure counted at its first stage | hand-written numbers; every stage | the brief says so; later stages only inherit the first mistake | none |

## C7. Your numbers, traps and questions

- **QA set** (56): 38 normal, 3 follow-ups, 7 out of scope, 3 ambiguous names, 3 empty, 2 predictions; the
  expected entities are graph ids; the gold rows come from `eval.qa_gold`.
- **Error analysis** [R 7]: intent 0, entity 0, query 0, misread 2, hallucination 0; 166 of 168. Both misreads
  are the "poles" question (the key asks for 13 and 12; 20b said 13, 120b twelve). Examples for the empty
  stages come from other evaluations: h2h-4, the `carry_over` replay (44 of 46), Qwen's "12 engine failures".
- **MS1 reproduced:** Norris Abu Dhabi 2024 0.691, Doohan 0.005, Norris without qualifying 0.330, Verstappen
  Belgium 2023 0.76; SHAP base −3.91; LIME R² 0.47, local 0.22.
- **6 explanation cases** [R 6.4]: 4 podium, 2 not; 2 misses of the model (Leclerc, Abu Dhabi 2024: 0.065,
  finished P3 from 19th; Verstappen, Australia 2024: 0.868, retired, P19).

> **Trap.** *What people say:* pole = qualifying P1. *What is true:* Verstappen was fastest in 13 sessions in
> 2023 but started from pole 12 times (a grid penalty); the template returns both.

> **Trap.** *What people say:* a team retirement rate pushing *down* means reliability hurts. *What is true:*
> the team-form features overlap, and this linear model splits their weight with opposite signs: the model's
> bookkeeping, not a racing fact.

- The points leader is not always the champion (no sprints, no dropped scores: 1988, Prost 105, Senna 94).
  Pit-stop time is pit-lane time, entry to exit. Renamed teams are separate ids (Renault 4, Alpine 214).

| If they ask | Answer |
|---|---|
| Can user text reach Cypher? | No: `to_params` keeps ids and years, parameters travel apart from the query, queries are read-only; a test feeds a name that looks like Cypher. |
| 2+ hops, 2+ entities? | All 9 retrieval intents cross 2 or more hops; 4 take two or more entity parameters (driver + circuit, 2 drivers + team, race + driver twice). |
| How do you know the counts are right? | Live tests compare with a pandas count on MS1's CSVs (Hamilton, Silverstone, before 2020: 13 starts, 6 wins). |

## C8. Quiz

1. What does `retrieve` return when no template can run?
2. Why does "0 retirements" not become "no data"?
3. Norris at Miami, "starting from P5": where do his 19 values come from?
4. What does "without it, 17.9%" mean, and how is it computed?

**Answers.** (1) `rows: []` and `missing` (what to ask for): nothing ran. (2) They group by
status first, so no retirement gives a row with 0. (3) 1 `user` (grid 5) and 18 `table`. (4) Without that
push: `sigmoid(log-odds − contribution)`.

<pdf:nextpage />

# Part D: Member 3, `llm/` (the language-model layer)

## D1. Your slice in one minute

"I own the step that turns rows into sentences. The prompt has the brief's three parts: a persona (the data
analyst on a team's pit wall, whose every figure can be traced), the context (question, intent, entities,
scope, rows) and the task (only the rows, numbers copied exactly, no new figure, say what is missing, one
scope sentence). No model is called when the answer is fixed: refusals, empty results, clarifications,
predictions. A failed call shows only 'API connection error' and a reading of the rows. Of three Groq
models, gpt-oss-20b is deployed: it never added a figure and was the fastest."

## D2. The map of your folder

| File | What it holds |
|---|---|
| `llm/contract.py` | the **ctx** dict (`build_ctx`), the fixed texts, `LLMResult` |
| `llm/answer.py` | `precheck`, `call_model`, `answer`, `compare_models`, `explain_call` |
| `llm/prompts.py` | `PERSONA`, `TASK_V1`, `TASK_V2`, 3 `FEW_SHOT` examples, `build_messages` |
| `llm/config.py`, `llm/providers.py` | the models and defaults (zero-shot, v2, gpt-oss-20b, temperature 0); one client for every OpenAI-compatible API, with retries, a free-model guard and a `FakeProvider` for tests |
| `llm/fallback.py`, `llm/metrics.py`; `eval/llm_*.py` | `read_rows`; the metrics; the comparison, its tables, the rating sheet and figures, the whole-pipeline run |

**What you receive and hand over.** `build_ctx(question, intent, entities, retrieval)` makes the ctx:
`{"question", "intent", "entities", "template", "cypher", "params", "rows", "scope", "missing"}`, JSON-safe.
`compare_models(ctx, a, b)` returns two `LLMResult`s; `to_log()` gives the brief's log fields (`answer`,
`model_id` such as "groq:openai/gpt-oss-20b", `prompt`, `latency_s`, `input_tokens`, `output_tokens`, `error`)
plus `error_detail` (log only) and `outcome` (llm, fallback, refusal, no_data, clarify, prediction_route).

## D3. Stop 1: `precheck` and `compare_models` (`llm/answer.py`, lines 39 and 82)

What decides whether a model is called at all, and how two models get the same prompt.

```
41      if ctx["intent"] == INTENT_OUT_OF_SCOPE:
42          return no_call(spec, REFUSAL_TEXT, "refusal", style, version)
43      if ctx["intent"] == INTENT_PODIUM_PREDICTION:
44          return no_call(spec, PREDICTION_ROUTE_TEXT, "prediction_route", style, version)
45      if ctx["missing"]:
46          return no_call(spec, clarify_text(ctx["missing"]), "clarify", style, version)
47      if not ctx["rows"]:
48          return no_call(spec, NO_DATA_TEXT, "no_data", style, version)

 91      early_a = precheck(c, spec_a, style, version)
 92      if early_a:
 93          return early_a, precheck(c, spec_b, style, version)
 94      messages = build_messages(c, style=style, version=version)
 95      fallback_text = read_rows(c)
101          with ThreadPoolExecutor(max_workers=2) as pool:
102              first, second = pool.submit(run, spec_a), pool.submit(run, spec_b)
```

- **41-48.** The brief's rules come before any call (the session routes these too; `precheck` keeps the layer
  safe on its own).
- **94.** The prompt is built **once**; both models get identical messages, so the comparison changes only the
  model (brief 3.b). **101-102.** The two calls run at once; each keeps its own latency.

`call_model` (line 52) **never raises**: a failure returns `answer = fallback_text` and `error = "API
connection error"` (the detail only in `error_detail`). `read_rows` (`llm/fallback.py`) names each column and
copies each value as stored (291.0 stays 291.0), then the scope: no model, so nothing can be invented.

## D4. Stop 2: the prompt (`llm/prompts.py`, `build_messages`, line 152)

The system message is the persona; the user message is the context, the task, then "Answer:". For the
Hamilton 2020 turn the context reads:

```
### Context
Question: And in 2020?
Detected intent: driver_performance (A driver's starts, wins, podiums, points or average finish ...)
Entities: drivers = Lewis Hamilton; season = 2020
Scope: Grand Prix results 1950-2024 (sprint races are not in the graph). ...
Retrieved rows (1 row from template `driver_record`):
{"driver": "Lewis Hamilton", "starts": 16, "wins": 11, "podiums": 14, "points": 347.0, ...}
```

- **Persona:** "the data analyst on a Formula 1 team's pit wall ... every figure you give can be traced to the
  records in front of you, and you say plainly when the records do not cover something": the two habits we
  need, as the brief's "meaningful persona".
- **Rows as JSON lines** (`ensure_ascii=False`): exact values, accents kept (Pérez, Räikkönen).
- **Task v1** states the brief's rules once. **v2** keeps them and adds rules aimed at the first run's
  failures: no outside knowledge even when sure; copy numbers exactly (a share may also be a percentage with
  one decimal); never create a figure (totals, differences, averages, rankings, row counts); copy names with
  accents and name no one absent from the context; answer the part the rows cover and say which part is
  missing; one scope sentence; 2-4 plain sentences.
- **Few-shot** adds 3 worked examples (a partial answer, a share as a percentage, a points leader).

## D5. Stop 3: the provider and the metrics

**`providers.py`** speaks the OpenAI chat-completions protocol (Groq, OpenRouter, Ollama). It retries HTTP 429
(too many requests) and server errors but never a daily quota, refuses a model that is not free, and treats an
empty completion as an error: a reasoning model can spend its whole token limit thinking, so gpt-oss gets
reasoning effort "low" and 1,200 tokens.

**`metrics.py`:** **correctness**, the share of the question's answer-key values (`eval/llm_answer_key.json`,
each checked against the gold rows) that the answer states, exactly, rounded or as a percentage of a share;
**faithfulness**, 1 when no number and no F1 name in the answer is missing from the context; **refusal**, each
out-of-scope question sent with no rows; **explanation fidelity**, recall@3 (the share of the 3 largest SHAP
contributions named) and precision (the share of named features among the listed pushes), found by labels or
feature-specific paraphrases; **causal hints**, a word list that only points the raters at a sentence.

> **What others changed in your files** (nothing in `llm/`). `eval/llm_qa_runs.py` runs each question through
> the app's `understand` (the old `carry_over` gave 44 of 46 questions stale entities; now 0); `llm_ratings.py`
> is new; the scores are merged into the sheet, so never re-run `eval.llm_qual_sheet`.

## D6. The decisions you defend

Each row: what we chose, the alternative, why we chose it, and what it would cost if we were wrong.

| We chose | Instead of | Why | If we were wrong |
|---|---|---|---|
| Read the rows as the fallback | an error page, or retrying | the brief's "direct reading of the retrieved results"; it cannot invent | it reads stiffly |
| gpt-oss-20b, qwen3.8-27b, gpt-oss-120b | Llama on Groq; OpenRouter | two families, three sizes, one free key; the Llama models answered 404 on 5 Dec; OpenRouter's free tier allows about 50 requests a day | two families, not three |
| Deploy gpt-oss-20b | Qwen (best on the app prompt) or 120b (most fluent) | 0 unfaithful of 164; best correctness over all four prompts (0.988 v 0.985 and 0.948); fastest (0.72 s); also the classifier's and explanation's model | the least fluent (3.70): it pastes the scope note |
| Zero-shot in the app | few-shot | few-shot added about 900 tokens and no accuracy; gpt-oss-120b ignored the context in 7 of 82 few-shot answers | the examples may help wording |
| Task v2 | keep v1 | the weakest metric, correctness 0.969, rose to 0.979 | none found |
| An answer key per question | count every column | "How many podiums did Leclerc get in 2022?" lost points for not repeating his starts; full rows are scored apart, as coverage | a key could miss a value (tested against the gold rows) |
| A second Groq client in `llm/` (requests), while `nlu/` and `prediction/` use langchain-groq | one shared client | each layer was written in its owner's lane; `explain_call` lets the explanation use this one; why never unified: not documented beyond "outside my lane" | two code paths to one API |

## D7. Your numbers, traps and questions

| Model (Groq, free) | Correctness: app prompt / all 4 | Faithfulness: app / all 4 | Latency | Tokens in / out |
|---|---|---|---|---|
| gpt-oss-20b (21B, mixture of experts) | 0.988 / 0.988 | 1.0 / 1.0 (0 of 164) | 0.72 s | 1159 / 120 |
| qwen3.8-27b (27B) | 1.0 / 0.985 | 1.0 / 0.982 (3 of 164) | 5.75 s | 1207 / 67 |
| gpt-oss-120b (117B, mixture of experts) | 0.988 / 0.948 | 1.0 / 0.994 (1 of 164) | 1.56 s | 1159 / 117 |

"App prompt" is zero-shot v2; "all 4" is zero/few-shot × v1/v2 on 41 questions; latency and tokens are means
over all four. A **mixture of experts** runs part of its weights per token; the size is the total. Each
refused 28 of 28 out-of-scope prompts. Fidelity (recall@3 / precision / causal): 20b 1.0 / 0.76 / 0 of
6; Qwen 0.94 / 0.96 / 1; 120b 1.0 / 0.90 / 1. **Zero v few-shot, mean of 3 models** [R 8]: correctness v1
0.985 v 0.953, v2 0.992 v 0.965; input tokens 842 (zero, v2) v 1727 (few, v2). **Raters** [R 5]: fluency
4.46 / 4.41 / 3.70 (120b / Qwen / 20b); the same score on 72 of 120, never more than one point apart;
quadratic-weighted kappa 0.61 (raters blind to the model, separate forms, answers shuffled); 3 answers
flagged causal. 7 of the 16 misreads on the gold rows were the "poles" question.

> **Trap.** *What people say:* the deployed model is the best writer. *What is true:* gpt-oss-20b is the least
> fluent (3.70). It is deployed because it never added a figure, has the best correctness over all four
> prompts and is the fastest. Fluency is the price.

> **Trap.** *What people say:* the comparison measured the whole system. *What is true:* it measured the answer
> step alone, on the gold rows; the whole system is `eval.llm_qa_runs` [R 7].

| If they ask | Answer |
|---|---|
| Why did few-shot not help? | It cost about 900 tokens and gained nothing: 20b unchanged, Qwen's faithfulness fell (1.0 → 0.951, v1), 120b's correctness fell (0.988 → 0.89, v1) because 7 of 82 answers ignored the context ("I'm ready to help ..."). |
| What is kappa? | Agreement beyond chance (1 perfect, 0 chance); quadratic weights make 4 v 5 count far less than 1 v 5. 0.61 is the low edge of "substantial", and both raters put 20b last. |

## D8. Quiz

1. Name the three parts of the prompt and what goes in the context.
2. What does the user see when the Groq key is missing?
3. Which model is deployed? Three reasons, and its price.
4. What makes an answer unfaithful, and what can the check not catch?

**Answers.** (1) Persona; Context (question, intent, entities, scope, rows as JSON); Task (the rules, v2). (2) In each column "API connection error", then the rows read out.
(3) gpt-oss-20b: 0 unfaithful in 164, best correctness over all four prompts, fastest; the price is the lowest
fluency. (4) A number or an F1 name not in the context; other invented words, such as a wrong country.

<pdf:nextpage />

# Part E: Member 4, `app/` (session state and integration)

## E1. Your slice in one minute

"I connect the stages into one working system. The session keeps an entity cache: a follow-up replaces only
the slot it names, a complete new question replaces the cache, and an out-of-scope question changes nothing.
When a name is ambiguous or an entity missing, the app asks, with one button per candidate. Every message
becomes one of eight kinds of turn, and only an answer calls the two models. The trace shows the intent, the
entities and where each came from, the subgraph, the Cypher and the rows; the log keeps one line per model
answer. The Streamlit file only draws: every decision is a plain function with tests."

## E2. The map of your folder

| File | Lines | What it decides | Tests |
|---|---|---|---|
| `app/session.py` | 448 | the cache, follow-ups, clarifying questions, the kind of turn, the two answers | 48 + 4 live |
| `app/trace.py` | 110 | the trace: entities and their source, the DOT drawing, tables, statements, or the value | 9 |
| `app/turn_log.py` | 100 | one JSON line per model answer, no-model turn or prediction | 11 |
| `app/prediction_form.py` | 151 | prefill from the chat, the blank form, medians, gray defaults, validation, the prediction | 11 |
| `app/streamlit_app.py` | 374 | only draws: sidebar, chat view, prediction view | the smoke test |

Stage functions are keyword arguments with the real ones as defaults (`understand(state, message,
classify=classify, extract=extract_entities, retrieve=retrieve)`): tests pass fakes, and
`eval/llm_qa_runs.py` reuses the very same `understand`.

**Your two dicts.** The state, one per browser session (`new_session()`, in `st.session_state["chat"]`):
`{"intent", "entities" (the cache: drivers, constructor, circuit, race, season, year_from, year_to),
"pending" (a question waiting one message: question, items, drivers), "history", "turns"}`. The turn, one per
message: `{"id", "message", "question" (what the models see), "kind", "intent", "method", "classifier",
"entities", "from_cache", "from_both", "retrieval", "ctx", "text", "candidates", "prediction", "answers"}`.

## E3. Stop 1: `understand` (`app/session.py`, line 370)

One message in, one turn dict out; no model is called here.

```
381  state["pending"] = None   # a clarifying question waits for one message only
382  saved = (dict(state["entities"]), state["intent"], pending)
383  try:
384      if pending is not None and len(pending["items"]) > 0:
385          choice = pick_candidate(message, pending["items"][0]["candidates"])
386          if choice is not None:
387              return answer_the_pick(state, turn, pending, choice, retrieve, tables)
389      result = classify(message)
392      label = result["intent"]
393      if label == "unsure" and turn["method"] == "rules_fallback":
396          get_tables()      # with Neo4j down this raises: db_down, not "rephrase"
400      replies = pending is not None and label in ["none", "unsure", state["intent"]]
401      if not replies and (label == "unsure" or (label == "none" and state["intent"] is None)):
402          return finish(turn, "rephrase", REPHRASE_TEXT)
403      if label == INTENT_OUT_OF_SCOPE:
405          return finish(turn, "refusal", REFUSAL_TEXT)   # no retrieval, no trace, cache kept
407      intent = label
408      if label == "none" or replies:
409          intent = state["intent"]  # brief 1.a: a follow-up keeps the cached intent
411      named = extract(message, intent)
412      if named.get("no_race"):
413          return finish(turn, "no_race", no_race_text(named["no_race"]))
414      named = race_as_circuit_and_year(named, intent, tables)
416      if replies or is_follow_up(label, named, message):
417          entities, ambiguous = merge_entities(state["entities"], named, intent, tables)
418          if pending is not None:
419              turn["question"] = clarified_question(pending, message)
420      else:
421          entities, ambiguous = merge_entities({}, named, intent, tables)
422      return update_cache(state, turn, intent, named, entities,
                            ambiguous + ambiguous_items(named, tables), retrieve)
423  except (Neo4jError, DriverError):
426      state["entities"], state["intent"], state["pending"] = saved
427      return finish(turn, "db_down", DB_DOWN_TEXT)
```

- **381-382.** A pending question lives one message; everything is saved first, so a database failure can
  undo the turn (426).
- **384-387.** A reply naming a candidate of a waiting "which one?" skips the classifier.
- **393-396.** After a failed Groq call, the fallback rules also say `unsure` when they cannot read the name
  tables; `get_tables()` then raises with Neo4j down, and the user hears the database is down.
- **400.** `replies`: a question is waiting and the message brings no new question (`none`, `unsure` or the
  waiting intent): "Max Verstappen" after "To answer that I need a driver" continues it. Another intent is a
  new question.
- **401-405.** `unsure`, or `none` with nothing cached → rephrase. Out of scope stops before extraction, so the
  cache cannot change.
- **411-414.** The extractor is told the intent (what is "missing" depends on it). For an intent whose
  templates take no race id (a driver's or team's record), a named race becomes its circuit and season:
  "Lewis Hamilton at the 2019 German Grand Prix" is Hockenheim, 2019.
- **416-421.** A follow-up or a reply merges into the cache, and the models see "original question (reply)"; a
  complete new question starts from an empty one.
- **422.** `update_cache` marks each slot the message did not name "cache" (same value) or "cache and this
  message" (changed), stores cache and intent, and calls `next_step`.

## E4. Stop 2: follow-ups and the slot rules (`is_follow_up` 51, `merge_entities` 109)

Which messages build on the conversation, and how they change the cache.

```
60      if intent_label == "none":
61          return True
62      if len(named.get("missing", [])) == 0:
63          return False
64      text = normalise(message)
66      return PRONOUNS.search(text) is not None or FOLLOW_UP_CUE.search(text) is not None
```

A follow-up is a message labelled `none`, or one that leaves an entity missing **and** points back with a
pronoun ("he", "they") or an opening ("And ...", "What about ..."), Member 1's patterns. Missing alone is not
enough: "How many points did Verstapen score in 2021?" (misspelt) names no driver we know, and the cached
Hamilton must not answer for him, so the app asks. A pronoun rule alone is not enough either: the classifier
labels "And how many podiums?" `driver_performance`, not `none`.

**The slot rules** of `merge_entities`, each forced by a case seen on the live graph:
- a named slot replaces the cached one, the others stay ("What about Norris?" keeps 2020);
- the years are one slot: after "before 2020", "And in 2014?" must drop `year_to`, or the range wins in Cypher;
- a named race drops the cached circuit and years ("And at the 2019 German Grand Prix?" must not keep 2018);
- a cached race goes with its circuit and year: after the 2019 German GP, "And in 2018?" becomes Hockenheim +
  2018, and Member 1's `circuit_to_race` finds the 2018 German GP (two races that year → ask; none → `no_race`);
- for retirements a driver and a team are one slot: "What about Ferrari?" after a Leclerc question drops
  Leclerc, or the driver template, tried first, would answer about him again;
- a head-to-head follow-up naming one driver keeps the cached other one ("How did he do against Bottas?").

| Message (the brief's chain, smoke test 7-8 Dec) | Classifier | Cache after it | Points |
|---|---|---|---|
| How many points did Lewis Hamilton score in 2018? | `driver_performance` | Lewis Hamilton (1), 2018 | 408.0 |
| And in 2020? | `none` | Lewis Hamilton (1), **2020** | 347.0 |
| What about Norris? | `none` | **Lando Norris (846)**, 2020 | 97.0 |
| 2021? | `none` | Lando Norris (846), **2021** | 160.0 |
| What is the capital of France? | `out_of_scope` | unchanged | the refusal |
| How many points did he score in 2019? | `driver_performance` | Lando Norris (846), **2019** | 49.0 |

## E5. Stop 3: clarifying questions (`next_step` 303, `pick_candidate` 236)

`next_step` asks about the first ambiguous name (storing `pending` with the other items and the drivers this
message named), else asks for what `still_missing` reports, else opens the prediction view, else runs
`retrieve`: `missing` → ask; no rows → `no_data`; rows → `answer`. A candidate button sends the candidate's
full name as the user's reply, exactly as if typed: buttons and typing share one code path.

`pick_candidate(reply, candidates)`: "yes" accepts a single candidate; a reply equal to a full name picks it
**first** (else the "Las Vegas Street Circuit" button would also match "Las Vegas Strip Street Circuit"); then
every word of the reply must be in exactly one candidate's name ("Michael" → Michael Schumacher). The pick
joins only the drivers the asking message named, so it replaces a cached driver ("What about Verstappen?" →
Max gives Max's 2018, 249.0 points) or joins the cached other driver of a head-to-head.

## E6. Stop 4: the Streamlit side, the form, the trace and the log

**The chat** (`chat_view`, line 199) draws the history, takes the text box or a queued button reply, calls
`run_turn`, logs the turn, and for a prediction loads the form and sets `view` to "Prediction"; then
`st.rerun()`. **The view is a plain session value:** `st.tabs` set from code was undone by the next button
press (the browser sent its old tab back, so Predict brought back the Chat tab); a segmented control did the
same in 1 of 3 runs. Two buttons and the chat now set `st.session_state["view"]`: 3 of 3 runs kept it.

```
126      problems = input_problems(values)            # app/prediction_form.py, run_prediction
127      if len(problems) > 0:
128          return {"problems": problems}
129      result = predict(values, form["driver_id"], form["race_id"])
130      local = explain_local(values)
133      if form["mode"] == "chat":
135              facts = facts_fn(form["driver_id"], form["race_id"], form["constructor_id"])
136          except (Neo4jError, DriverError):
138              facts_note = FACTS_DOWN_NOTE
139      explanation = explain_fn(values, local, facts, ..., source=sources)
```

- **126-128.** Member 2's `input_problems` checks the 19 values against `models/feature_specs.json` (missing,
  outside the range observed in 2003-2024, not a whole number for places and flags). Any problem returns the
  messages and nothing else: no probability for a refused row (brief 4.a).
- **133-138.** Graph facts only for a chat prediction; a database failure drops only them. **139.**
  `current_sources` makes a changed value `user`: it turns normal, and the prompt says "given by the user".

**No minimum or maximum in the number fields, on purpose:** a Streamlit number field with limits silently
replaces an out-of-range number, so the user would never see "Grid position must be from 1 to 24."; the range
is in the help text. **Gray defaults:** each input has the CSS class `st-key-<key>`, so `gray_css` writes
`.st-key-feature_quali_pos input { color: #8c8c8c; }` per default. Values survive a view switch in
`st.session_state["form_values"]`, because Streamlit drops the state of widgets not drawn in a run.

**Trace and log.** `trace_view(turn)` is None except for `answer` and `no_data` (brief 5.4: no trace for a
refusal); for a graph it builds a DOT string for `st.graphviz_chart` (no extra package), the node and edge
tables and the statements, otherwise the rows. `turn_records` writes one line per model answer, or one per
no-model turn, to `logs/turns.jsonl`: the brief's fields plus the classifier's method, tokens and latency and
`from_cache`. A prediction line adds the 19 values and sources, the probability or refusal, the graph facts'
templates, Cypher and rows, and the explanation's prompt, model, latency and tokens.

## E7. The decisions you defend

Each row: what we chose, the alternative, why we chose it, and what it would cost if we were wrong.

| We chose | Instead of | Why | If we were wrong |
|---|---|---|---|
| The Streamlit file only draws; stages as keyword arguments | logic in the app file | every rule testable without a browser and explainable line by line; the QA run reuses `understand` | one extra argument per call |
| A follow-up merges; a complete new question replaces the cache | merge every message (`carry_over`) | measured: merging gave 44 of 46 test questions stale entities ("How reliable was Williams ...?" inherited driver 1 and circuit 9); the rule gives 0 | a complete question meant as a follow-up loses optional cached slots |
| Missing entity + pronoun or opening | missing alone; a pronoun alone | missing alone let "Verstapen" take Hamilton's rows; a pronoun alone breaks "And how many podiums?" | a cue-less follow-up is asked for its entity |
| The slot rules of E4 | blind slot-by-slot replacement | each fixes a case seen live (2018 kept, Leclerc answered again, the 2019 race again) | a race at another circuit that year reads as no race (German GP 2011) |
| One ambiguity at a time; buttons send the name as a reply | a dropdown or form | one code path for buttons and typing | "the first one" is read as a new question |
| A reply continues when labelled `none`, `unsure` or the waiting intent | always, or never | the LLM labels replies `none`, the fallback rules a bare race `unsure`; another intent is new | a full new question of the same type merges into the waiting one |
| Out of scope, unsure, `no_race`, a database failure change nothing | reset the conversation | brief 1.b: "an out-of-domain question does not clear the cache" | none found |
| The view as a session value set by buttons | `st.tabs`, a segmented control | both sent an old choice back from the browser | the views look like buttons |
| No min or max in the number fields | widget limits | limits clamp silently, so "refused with a clear message" could never show | any number can be typed (then refused) |
| The subgraph as a DOT string | networkx or pyvis | no new dependency | none |
| JSON lines, one per model answer, git-ignored | a database; one line per turn | each line holds one model's prompt, answer, latency and tokens; nothing private enters git | one local file, never rotated |
| Only the Neo4j status in the sidebar | a Groq status too | the brief allows only "API connection error" for a failed call | a missing key shows only through that message |
| The explanation uses the deployed model | the chat's two models | the report describes gpt-oss-20b, and the view needs one text | the chat's choice does not reach it |
| Neo4j status cached 30 s; name tables read once, only when Neo4j is up | check on every rerun | Streamlit reruns on every click; a down database cost 5 s each time | the status can lag 30 s |

## E8. Your numbers, traps and questions

- The brief's chain: 408.0 → 347.0 → 97.0 → 160.0 → refusal (cache kept) → 49.0. Schumacher → Michael → 155
  podiums. "What about Max?" → four buttons → Max Verstappen → 249.0 (2018).
- `carry_over` 44 of 46 in-scope questions with stale entities, the session rule 0; in the real run 0 entity
  failures and the 3 follow-ups right. 12 code-review findings on 8 Dec, each confirmed on the live graph and
  fixed test first; the 56 QA items give the same results before and after. Tests in `app/`: 83 (449 in all).
- Norris Miami 0.333, Podium, P1 in 3 of 3 runs; a blank manual row → 19 messages; grid 30 → "Grid position
  must be from 1 to 24.".

> **Trap.** *What people say:* an out-of-scope question resets the conversation; any message with a missing
> entity is a follow-up. *What is true:* the brief says out of scope must **not** clear the cache (after
> "What is the capital of France?", "he" is still Norris); and only "he"/"they" or "and"/"what about" make a
> missing entity a follow-up, since a misspelt name leaves the driver missing too.

> **Trap.** *What people say:* the log is the chat history. *What is true:* the history lives in the session
> and is gone on reload; the log is `logs/turns.jsonl`, git-ignored, one line per model answer.

| If they ask | Answer |
|---|---|
| Where is the cache shown? | The sidebar (intent and each slot with its graph id) and each trace ("this message", "cache", "cache and this message"). |
| What does `still_missing` add? | The extractor's `missing` sees one message; `still_missing(merged, intent)` sees the merge, so "And in 2020?" asks for nothing. |
| Neo4j down? | The db_down message; cache, intent and pending question restored. With Groq down too, the app checks the database before "rephrase". A prediction still works, without graph facts. |
| No Groq key? | Checked in the app: the rules classified, both columns showed "API connection error" with the rows read out, and the explanation was read from the numbers. |
| The same model in both columns? | Impossible: Model B's list leaves out Model A's choice. |

## E9. Quiz

1. Walk through "How many points did he score in 2019?" after an out-of-scope question.
2. Name the eight kinds of turn. Which one calls the models?
3. Why does the reply "Max Verstappen" to "To answer that I need a driver" keep the waiting question's 2019?
4. "And in 2018?" after "Who won the 2019 German Grand Prix?": what runs, and what does the trace say?

**Answers.** (1) The classifier says `driver_performance`; the extractor gives `season: 2019, missing:
["driver"]`; the message says "he", so it is a follow-up: the cached Norris stays, the season is replaced,
`driver_record` returns 49.0; the trace marks the driver "cache" and the season "this message". (2) answer,
no_data, clarify, rephrase, refusal, no_race, prediction, db_down; only answer. (3) A question is pending and
the reply is labelled `none` (or `unsure`, or the waiting intent), so it continues it: it merges into the cache,
and the models see "How many points did he score in 2019? (Max Verstappen)". (4) The cached race splits into
its circuit and the new year, `circuit_to_race` finds the 2018 German GP, `race_classification` runs, and the
trace marks the race "cache and this message".
