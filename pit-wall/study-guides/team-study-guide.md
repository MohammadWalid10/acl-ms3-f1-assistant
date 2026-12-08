# Formula 1 Graph-RAG assistant: team study guide

ACL Milestone 3, Team 53, all four members. For the 50-minute evaluation (December 2026). After reading it,
each of us can explain how a question and a prediction flow through the whole system, run the demo, and answer
deep questions on our own part. It stands alone, and it reuses and condenses the member 1 and member 2 guides.

**The task.** We built a Formula 1 assistant in Streamlit with two capabilities.
1. **Grounded question answering.**
   - A question is classified into an **intent** (a family of questions, e.g. `driver_performance`).
   - Its **entities** (drivers, teams, circuits, races, years) are extracted.
   - A fixed, parameterised **Cypher template** runs on the Milestone 2 **knowledge graph** (Neo4j).
   - Two chosen language models turn only the returned rows into sentences, side by side.
2. **Podium prediction.**
   - The saved Milestone 1 model scores one driver in one race.
   - **SHAP** and **LIME** explain the score live.
   - A language model words that explanation for a fan, with facts from the graph about earlier races.

**The key rules (from the brief).**
- The graph and the podium model supply every fact; the language model only words them.
- The language model never writes Cypher. Templates are fixed and take **parameters** only (`$driver_id`).
- No rows → "The knowledge graph has no data for that question." and no model call.
- Out of scope → a fixed refusal, no retrieval trace, and the entity cache is not cleared.
- A missing or ambiguous entity → ask, do not guess.
- A failed call or a missing key → only "API connection error" on screen, then the rows read out.
- The podium model is loaded from file, never retrained. An explanation never calls a feature a **cause**.

**The data.**
- **The Milestone 2 graph:** 51,113 nodes and 163,510 relationships.
  - Labels: Driver (861), Constructor (212), Circuit (77), Season (75), Race (1,125), Status, Result,
    Qualifying, PitStop.
  - Relationships point from a fact to an entity, e.g. `(Result)-[:BY_DRIVER]->(Driver)`.
  - Results cover 1950-2024, qualifying 1994-2024, pit stops 2011-2024.
- **The Milestone 1 model:** a logistic regression on 19 pre-race features, saved with its preprocessing in
  `models/ms1_bundle.joblib`. Its threshold is 0.171.
- **The pre-race table** `data/prerace_features.csv`: 8,939 starters, 2003-2024.

**The story in one paragraph.**
- Member 2 defined 11 intents and wrote 13 question templates plus 3 for explanations.
- Member 1 built two intent classifiers: rules, 48 of 66; an LLM, 64 of 66, deployed. Member 1 also built
  an entity extractor that returns only what a message names, plus what is missing or ambiguous.
- Member 3 wrote the grounded prompt (persona, context, task) and compared three Groq models, with zero- and
  few-shot styles and two task versions. gpt-oss-20b is deployed.
- Member 4 connected everything: an entity cache with follow-up rules, clarifying questions, the turn log,
  the retrieval trace and the two-view Streamlit app with a validated prediction form.
- The whole pipeline ran on the 56-question test set: 166 of 168 runs were right; the two misreads were
  on one question. Two people rated 120 answers blind to the model (kappa 0.61).
- **Tests:** 449 pass.

**How to read this.**
- "Where to look" gives the files and the report section (`docs/report/report.md`).
- **Bold** words are defined where they first appear.
- Amber boxes are traps: what people often say, and what is true.
- Each section ends with an "If they ask..." table. Sections 11-14 hold each member's deep questions, traps
  and quiz.
- Every number comes from a run (a test, a script, the app's log) or a named file.

| Member | Part (the brief, page 8) | Folders |
|---|---|---|
| 1 | Intent classification and entity extraction | `nlu/`, `eval/intent_*` |
| 2 | Graph retrieval; podium prediction and explanation; QA test set; error analysis | `retrieval/`, `prediction/`, `models/`, `data/`, `ms1_export/`, `eval/qa_*`, `eval/error_analysis.py` |
| 3 | LLM layer: prompt, model comparison, zero/few-shot, metrics, before-and-after | `llm/`, `eval/llm_*` |
| 4 | Session state and integration: cache, follow-ups, clarifications, log, trace, the Streamlit app, validation of the manual input | `app/` |

![The system](figures/architecture.png)

---

## 1. The repository and how to run everything

*Where to look:* `README.md` · report section 12 (the map of the brief)

**What it is and why it matters.** At the evaluation the TA may ask you to run something, or ask where a
requirement lives. Know the folders by heart. Every step below is a command you can type.

| Folder | What it holds |
|---|---|
| `nlu/` | `classify.py` (the deployed classifier), `rule_classifier.py`, `llm_classifier.py`, `entities.py`, `names.py` (name tables from the graph), `intents.py` (the 11 labels) |
| `retrieval/` | `templates.py` (every Cypher template), `retrieve.py` (`retrieve()`, the Neo4j connection, the subgraph) |
| `prediction/` | `given.py` (values typed in a message), `predict.py` (prefill, predict, SHAP, LIME, the plot), `explain.py` (the explanation prompt) |
| `llm/` | `contract.py` (the ctx and `LLMResult`), `answer.py`, `prompts.py`, `config.py` (the models), `fallback.py` (rows read out), `metrics.py`, `providers.py` |
| `app/` | `session.py`, `trace.py`, `turn_log.py`, `prediction_form.py`, `streamlit_app.py` (only draws) |
| `eval/` | the test sets (`qa_test_set.csv`, `intent_test_set.csv`, `explanation_cases.csv`) and every evaluation script; output in `eval/results/` |
| `tests/` | 449 tests (`pytest -q`) |
| `docs/report/` | `report.md` and `figures/` |

**Run it** (from the repo root, with `config.txt` filled in and Neo4j started):

```bash
.venv/Scripts/python -m pytest -q                                # 449 passed
.venv/Scripts/python ms1_export/check_bundle.py                  # ALL CHECKS PASSED: the model reproduces MS1
.venv/Scripts/python -m streamlit run app/streamlit_app.py       # http://localhost:8501
```

- `config.txt` holds `NEO4J_URI` (use `neo4j://127.0.0.1:7687`), `NEO4J_USERNAME`, `NEO4J_PASSWORD` and
  `GROQ_API_KEY`. It is in `.gitignore`. Never show it on screen.
- The evaluation commands, each writing to `eval/results/`, are `eval.intent_eval`, `eval.qa_gold`,
  `eval.explanation_cases`, `eval.llm_eval` and `eval.llm_report`, `eval.llm_qual_sheet` and `eval.llm_ratings`,
  `eval.llm_qa_runs`, and `eval.error_analysis`. The README table says which report section each one feeds.

| If they ask... | Answer |
|---|---|
| Where is the API key? | In `config.txt`, which is git-ignored; `shared/config.py` reads it, and an environment variable with the same name wins. |
| How do you know the saved model is the MS1 model? | `ms1_export/check_bundle.py` re-scores MS1's own examples and compares 16 printed numbers: all match. |
| Which Python packages? | `requirements.txt` pins them; scikit-learn must stay 1.7.2 because the bundle was saved with it. |

---

## 2. One question end to end, with a clarification

*Where to look:* `app/session.py` `understand()` · `app/streamlit_app.py` `chat_view()` · report 1.1-1.4

**What it is and why it matters.** Every member must be able to tell this story. A message goes through seven
steps, and each step hands the next a **plain dict**.

1. **Classify** (Member 1): one of 11 labels, or `none` (no new question type: keep the cached intent), or
   `unsure` (ask to rephrase).
2. **Extract** (Member 1): only the entities the message names, plus `missing` and `ambiguous`.
3. **Session** (Member 4): a follow-up merges into the **entity cache**; a new question replaces it; a reply
   to a clarifying question continues the waiting question. Then ask if a name is ambiguous or an entity is
   missing.
4. **Template** (Member 2): `to_params` turns the entities into the 8 Cypher parameters; `choose_template`
   picks the first template of the intent whose required parameters are present.
5. **Rows** (Member 2): the template runs read-only. No rows → the fixed message, no model call.
6. **Two models** (Member 3): one prompt (persona, context, task), the same for both chosen models.
7. **Interface and log** (Member 4): two columns headed by model id, the retrieval trace, the cache, one log
   line per model.

**A real turn** (logged by the app on 7 Dec 2026, right after "How many points did Lewis Hamilton score in
2018?", which answered 408.0 points):

| Step | Value |
|---|---|
| Message | "And in 2020?" |
| Classify | `{"intent": "none", "method": "llm"}`, 1,039 tokens in, 0.49 s |
| Extract | `{"season": 2020, "missing": ["driver"], "ambiguous": []}` |
| Session | follow-up: cache `{drivers: [Lewis Hamilton 1], season: 2018}` → `{"drivers": [{"id": 1, "name": "Lewis Hamilton"}], "season": 2020}`; intent kept: `driver_performance`; `from_cache: ["drivers"]` |
| Template | `driver_record`, `{"driver_id": 1, "year_from": 2020, "year_to": 2020, "circuit_id": null}` |
| Rows | Lewis Hamilton: 16 starts, 11 wins, 14 podiums, 347.0 points, average finish 1.88 |
| Answers | gpt-oss-20b: "Lewis Hamilton started 16 races in 2020, won 11 of them, finished on the podium 14 times, scored 347.0 points ..."; qwen3.8-27b: "Lewis Hamilton had a dominant 2020 season, recording 11 wins and 14 podiums from 16 starts ..." |
| Log | two lines (one per model), 30 fields each |

**The heart of `understand`, read line by line** (`app/session.py`):

```python
result = classify(message)
label = result["intent"]
if label == "unsure" and turn["method"] == "rules_fallback":
    get_tables()   # with Neo4j down this raises, and the turn says the database is down
replies = pending is not None and label in ["none", "unsure", state["intent"]]
if not replies and (label == "unsure" or (label == "none" and state["intent"] is None)):
    return finish(turn, "rephrase", REPHRASE_TEXT)
if label == INTENT_OUT_OF_SCOPE:
    return finish(turn, "refusal", REFUSAL_TEXT)  # no retrieval, no trace, the cache is kept
intent = label
if label == "none" or replies:
    intent = state["intent"]   # brief 1.a: a follow-up that names no new intent keeps the cached one
named = extract(message, intent)
named = race_as_circuit_and_year(named, intent, tables)
if replies or is_follow_up(label, named, message):
    entities, ambiguous = merge_entities(state["entities"], named, intent, tables)
else:
    entities, ambiguous = merge_entities({}, named, intent, tables)
```

(Left out here: the "which one?" pick before the classifier, the "no such race" check after `extract`, and
the turn bookkeeping. The whole function is in `app/session.py`.)

- Line 1-2: the deployed classifier (Member 1) gives a label.
- Line 3-4: when the Groq call failed, the fallback rules also say `unsure` if they cannot read the name
  tables. `get_tables()` then raises with Neo4j down, and the user is told the database is down, not
  "rephrase".
- Line 5: `replies` is True when a clarifying question is waiting and the message has no new question in it
  (`none`, `unsure`, or the waiting question's own intent): "Max Verstappen" after "To answer that I need a
  driver" continues that question. Any other intent is a new question.
- Line 6-7: `unsure`, or a follow-up with nothing cached, means we cannot know the question: ask to rephrase.
- Line 8-9: out of scope stops here, before any extraction, so the cache cannot change.
- Line 10-12: `none`, or a reply, takes the cached intent.
- Line 13: the extractor is told the intent, because what is "missing" depends on it.
- Line 14: for an intent whose templates take no race id (a driver's or a team's record), a named race
  becomes its circuit and season: "Lewis Hamilton at the 2019 German Grand Prix" is Hockenheim, 2019.
- Line 15-18: a follow-up or a reply merges into the cache; a complete new question starts from an empty one
  (section 3).
- Then `next_step` asks about an ambiguous name, asks for a missing entity, opens the prediction view, or
  calls `retrieve`.

**A clarification: "How many podiums did Schumacher get?"**
1. The extractor returns no driver, but `"ambiguous": [{"text": "Schumacher", "candidates": [Ralf 23 (1997-2007),
   Michael 30 (1991-2012), Mick 854 (2021-2022)]}]`.
2. The session stores a **pending question** and shows "Schumacher matches more than one driver: Ralf
   Schumacher (1997-2007), Michael Schumacher (1991-2012), Mick Schumacher (2021-2022). Which one do you
   mean?", with one button per candidate.
3. The button sends "Michael Schumacher" as the reply, exactly as if typed. `pick_candidate` first looks for
   the candidate whose full name is the reply, then for the one candidate whose name holds every word of the
   reply. Typing just "Michael" works too. The full-name check comes first because "Las Vegas Street
   Circuit" sits inside "Las Vegas Strip Street Circuit": by words alone, that button would match both.
4. The pick goes into the cache, `retrieve` runs, and both models answer "155 podiums". The models see the
   question "How many podiums did Schumacher get? (Michael Schumacher)".
5. The waiting question keeps the drivers its own message named, and the pick joins only those. So the pick
   replaces a cached driver: "How many points did Lewis Hamilton score in 2018?" → "What about Verstappen?"
   → Max gives Max's 2018 (249.0 points). In a head-to-head it joins the cached other driver ("How did he do
   against Schumacher?" → Michael gives Hamilton v Michael).

![The clarifying question](figures/app-clarification.png)

> **Trap.** *What people say:* the language model resolves "Schumacher" or "he". *What is true:* no model
> sees an unresolved name. The extractor reports the ambiguity, the session asks the user, and only ids reach
> Cypher. "He" is filled from the cache before retrieval; the model only words rows about a known driver.

> **Trap.** *What people say:* a refusal still shows what was searched. *What is true:* an out-of-scope
> question stops before extraction: no retrieval, no trace, no model call (brief 5.4).

![The chat view](figures/app-chat.png)

| If they ask... | Answer |
|---|---|
| What exactly does each stage hand over? | Plain dicts: the classifier `{"intent", "method", ...}`; the extractor `{"drivers", ..., "missing", "ambiguous"}`; `retrieve` `{"template", "cypher", "params", "rows", "scope", "graph", "missing"}`; the answer step two `LLMResult.to_log()` dicts. |
| Where does the trace come from? | `app/trace.py` `trace_view(turn)`: None for a refusal or a clarification; otherwise the intent, the entities (this message, cache, or both), the subgraph or the value, the scope, the Cypher and parameters. |
| Why are both models given the same prompt? | `compare_models` builds it once and sends the identical messages, so the comparison changes only the model (brief 3.b). |
| What if the user types a new question while "which one?" is pending? | The pending question lasts one message. A reply that picks no candidate goes to the classifier: labelled `none`, `unsure` or the waiting intent, it continues the waiting question; any other intent makes it a new question. A database failure keeps the pending question for the next try. |

---

## 3. Follow-ups and the entity cache

*Where to look:* `app/session.py` `is_follow_up`, `merge_entities` · `tests/test_app_session.py`,
`tests/test_app_live.py` · report 1.2

**What it is and why it matters.** The brief (1.b) asks for "an entity cache for the session". A follow-up
reuses it and "replaces only the slot the new message names". This is Member 4's core, and the brief tests it
with four exact examples.

**The brief's examples, as the app ran them** (smoke test, 7 Dec):

| Message | Classifier | Cache after it | Answer (points) |
|---|---|---|---|
| How many points did Lewis Hamilton score in 2018? | `driver_performance` | Lewis Hamilton (1), 2018 | 408.0 |
| And in 2020? | `none` | Lewis Hamilton (1), **2020** | 347.0 |
| What about Norris? | `none` | **Lando Norris (846)**, 2020 | 97.0 |
| 2021? | `none` | Lando Norris (846), **2021** | 160.0 |
| What is the capital of France? | `out_of_scope` | unchanged | fixed refusal |
| How many points did he score in 2019? | `driver_performance` | Lando Norris (846), **2019** | 49.0 |

**Which messages are follow-ups** (read line by line):

```python
def is_follow_up(intent_label, named, message):
    if intent_label == "none":
        return True
    if len(named.get("missing", [])) == 0:
        return False
    text = normalise(message)
    return PRONOUNS.search(text) is not None or FOLLOW_UP_CUE.search(text) is not None
```

- Line 2-3: the classifier found no new question type (`none`): "And in 2020?", "What about Norris?",
  "2021?".
- Line 4-5: nothing missing means the message stands on its own: a **complete new question**, whose
  entities replace the cache.
- Line 6-7: something is missing, and the message points back to the conversation: a pronoun ("How many
  points did he score in 2019?" is `driver_performance`, but "he" names nobody) or a follow-up opening ("And
  how many podiums?", which the deployed classifier labels `driver_performance`). Both patterns are Member
  1's, from `nlu/rule_classifier.py`; `normalise` lower-cases the message and drops punctuation first.
- A missing entity alone is not enough. "How many points did Verstapen score in 2021?" (misspelt) names no
  driver the extractor knows. Without line 6-7 it would count as a follow-up, and Hamilton's 2021 rows
  would answer a question about Verstappen. Now it is a new question, and the app asks for the driver.

**The slot rules** (`merge_entities`):

```python
if "race" in named:
    for slot in ["circuit"] + YEAR_SLOTS:
        entities.pop(slot, None)       # a race fixes its circuit and its year
if takes_driver_or_team(intent):       # retirements: a driver or a team
    if "drivers" in named:
        entities.pop("constructor", None)
    if "constructor" in named:
        entities.pop("drivers", None)
names_years = False
for slot in YEAR_SLOTS:                # season, year_from, year_to
    if slot in named:
        names_years = True
if names_years:
    for slot in YEAR_SLOTS:
        entities.pop(slot, None)       # the years are one slot
...
for slot in SLOTS:
    if slot in named:
        entities[slot] = named[slot]   # a named slot replaces the cached one
```

- A race the message names replaces the cached circuit and years. "And at the 2019 German Grand Prix?" after
  a 2018 question must not keep 2018. (For a driver's record, the race has already become Hockenheim plus
  2019, see section 2.)
- For retirements, the only intent that takes a driver *or* a team, the two are one slot. "What about
  Ferrari?" after "How many times did Leclerc fail to finish in 2022?" drops Leclerc. Otherwise the driver
  template, which `retrieve` tries first, would answer about Leclerc again.
- The years are one slot: after "before 2020" (`year_to: 2019`), "And in 2014?" must not keep `year_to`, or
  the range would win in Cypher.
- A cached race goes with its circuit and year. After "Who won the 2019 German Grand Prix?", "And in 2018?"
  becomes the 2018 race at the same circuit. The live test checks it on the graph: "2018 German Grand Prix".
- A circuit plus one season becomes a race when the intent needs one, through Member 1's
  `circuit_to_race`. "Who won at the Red Bull Ring?" then "2020" gives two races (Austrian and Styrian), and
  the app asks which one.
- A head-to-head follow-up naming one driver keeps the cached other driver.
- Out of scope, unsure, a race the data does not hold, and a database failure change nothing.

![A follow-up's trace: the driver came from the cache](figures/app-follow-up-trace.png)

> **Trap.** *What people say:* a follow-up is any message after the first, so merge everything. *What is
> true:* that is what the first QA-run script did (`carry_over`). Replayed with the gold intents, it gave 44 of
> the 46 in-scope questions the wrong entities. "How reliable was Williams between 2014 and 2021?" inherited
> driver 1 and circuit 9 from the Hamilton question before it. With the session rule (a complete new question
> replaces the cache) it is 0 of 46.

> **Trap.** *What people say:* an out-of-scope question resets the conversation. *What is true:* the brief
> says it must **not** clear the cache. After "What is the capital of France?", "he" is still Norris.

> **Trap.** *What people say:* "he" is resolved by the language model. *What is true:* the classifier gives
> `driver_performance`, the extractor reports `missing: ["driver"]`, and the session fills the driver from the
> cache before any query or prompt.

> **Trap.** *What people say:* a message with a missing entity is always a follow-up. *What is true:* only
> when it says "he"/"they" or opens with "and"/"what about". A misspelt or unknown name leaves the driver
> missing too, and taking the cached driver then would answer the wrong person's question. So the app asks.

| If they ask... | Answer |
|---|---|
| Where is the cache shown? | In the sidebar (intent and every slot with its graph id), and in each trace, where each entity says "this message", "cache", or "cache and this message" (a value built from both: after "And in 2018?", the 2018 race is the cached circuit plus this message's year). A slot counts as "cache" only when its value is the cached one. |
| Is the cache per user? | Per browser session (`st.session_state`). A reload starts a new one. |
| What does `still_missing` add? | The extractor's `missing` looks at one message; `still_missing(merged, intent)` looks after the merge, so "And in 2020?" asks for nothing. |
| How is this tested? | 48 unit tests with fake stages and fake ids (`test_app_session.py`), and 4 live tests on the graph with only the classifier faked (`test_app_live.py`). |

---

## 4. Member 1: intent classification and entity extraction

*Where to look:* `nlu/` · `eval/intent_eval.py` · report section 3 · `member-1-study-guide.md` (longer)

**What it is and why it matters.** The label picks the template family, and the entities become the
parameters. A wrong label or a wrong id cannot be repaired later in the pipeline.

**The 11 labels** (`nlu/intents.py`): Member 2's 9 question types plus `out_of_scope` and `podium_prediction`.
Each label has a description, 4-5 example questions and the entities it **needs**. For example,
`qualifying_grid` needs a race **or** a driver, and `head_to_head` needs two drivers.

**Two classifiers on the same labelled set** (brief 1.a):
- **Rules** (`rule_classifier.py`): 13 keyword rules in a fixed order, and the first match wins. The order is
  the design: "data the graph lacks" comes before any F1 word; prediction words come before result words, so
  "will he get a podium" is a prediction.
- **LLM** (`llm_classifier.py`): gpt-oss-20b on Groq, temperature 0. The prompt holds every label with its
  description and two examples, plus `none` and `unsure`. A reply that is not exactly a label becomes
  `unsure`. A failed call falls back to the rules (`rules_fallback`).

| Classifier | Labelled set (66) | Held-out QA questions (53) | Asks to rephrase | Time per message |
|---|---|---|---|---|
| Rules | 48 (72.7%) | 51 (96.2%) | 18.2% | 0.07 s |
| LLM (deployed) | **64 (97.0%)** | 53 (100%); 48/50 before the prompt fix | 0% | 0.53 s |

**Entity extraction** (`entities.py`, `names.py`).
- Names are matched against tables read once from the graph (861 drivers, 212 teams, 77 circuits, 1,125
  races), after lower-casing and removing accents.
- Everything is matched in one pass, longest first, so "Red Bull Ring" (a circuit) beats "Red Bull" (a team).
- Years: "before 2020" → `year_to: 2019`; "between 2014 and 2021" → a range; one year → `season`.
- A shared surname is narrowed by the message's years ("Schumacher in 2021" is Mick); otherwise it is
  `ambiguous`.
- It returns **only the keys the message names**, which is what lets the cache replace one slot.

> **Trap.** *What people say:* the LLM classifier also extracts the entities. *What is true:* the LLM returns
> one label only. The entities come from deterministic matching against the graph's own names, so every id is
> a real graph id.

> **Trap.** *What people say:* 97% means the classifier is almost perfect. *What is true:* the set has 6
> questions per label, so one question is 1.5 points. The honest held-out figure is 48 of 50 before the
> prompt fix, because the fix was made after seeing misses in both sets.

| If they ask... | Answer |
|---|---|
| Why an LLM and not embeddings? | The brief allows either. The LLM reads the label descriptions and can answer `unsure`, so out of scope is decided by meaning, not by distance to examples. |
| What if Groq is down? | The rules answer (`rules_fallback`); with Neo4j also down, `unsure`. The app never stops on a classification error. |
| Why `none`? | It is the brief's "a follow-up that does not name a new intent keeps the cached intent": the classifier says there is no new question type, and the session keeps the old one. |

---

## 5. Member 2: retrieval, prediction, the test sets and the error analysis

*Where to look:* `retrieval/`, `prediction/`, `eval/qa_test_set.csv`, `eval/error_analysis.py` · report 2, 6, 7,
11 · `member-2-study-guide.pdf` (longer)

**What it is and why it matters.** The templates are the "graph" in Graph-RAG: every fact the assistant
states comes from one of them. The prediction module is the second capability.

**Templates.**
- `retrieve(intent, entities)` keeps only ids and years (`to_params`), picks the first template of the intent
  whose required parameters are present, and runs it read-only.
- A missing optional entity is a `None` parameter that switches its filter off (`$season IS NULL OR ...`).
- One template answers all four questions of its intent with a small summary row. Every template ends with
  `LIMIT` or an aggregation.

| Template | Example | Result on the graph |
|---|---|---|
| `driver_record` | Hamilton at Silverstone before 2020 | 13 starts, 6 wins, 9 podiums |
| `race_classification` | 2019 German GP | Verstappen P1 from grid 2, fastest lap 1:16.645; draws a subgraph |
| `driver_qualifying` | Verstappen 2023 | 13 fastest in qualifying, 12 started from pole |
| `race_pit_stops` | 2023 Qatar GP | fastest stop: Piastri, 27.489 s pit-lane time |
| `team_changes` | 2020 to 2021 | 4 drivers changed teams; 2 only followed a renamed team |

**Empty, missing, graphical.**
- No rows → `EMPTY_MESSAGE`. Aggregations are grouped by an entity, so "no data" really gives no rows, not a
  row of zeros.
- No template can run → `missing` says what to ask.
- `race_classification` also returns its subgraph: nodes, edges and statements such as
  `(Result P1)-[:BY_DRIVER]->(Driver Max Verstappen)`.

**Prediction** (section 8 follows one through).
- `prefill(driver_id, race_id, given)` fills the 19 values and the source of each: `user`, `table` or
  `median`.
- `predict` loads the saved model and returns the probability, the class at 0.171 and the actual finish.
- `explain_local` gives SHAP (exact for this linear model) and LIME.
- `explain` builds the explanation prompt with values, pushes, global SHAP and pre-race graph facts filtered
  by `race.date < target.date`.

**Test sets and error analysis.**
- The QA set has 56 items: 38 normal, 3 follow-ups, 7 out of scope, 3 ambiguous, 3 empty, 2 predictions.
  The gold answers are the correct template's rows on the live graph (`eval.qa_gold`).
- The 6 explanation cases include a podium, a non-podium and two misses of the model.
- The error analysis counts each failure once, at its first stage: intent, entity, query, misread,
  hallucination. On the real run: 0, 0, 0, 2, 0 (section 7 of the report).

> **Trap.** *What people say:* pole = qualifying position 1. *What is true:* Verstappen was fastest in 13
> sessions in 2023 but started from pole 12 times (a grid penalty at Spa). The template returns both, and this
> very question is the system's only remaining misread.

> **Trap.** *What people say:* pit-stop time is the time the car stood still. *What is true:* it is pit-lane
> time, entry to exit. Stops over 120 s (red flags) are left out of every figure.

> **Trap.** *What people say:* the points leader is the champion. *What is true:* the graph has Grand Prix
> points only: no sprints, no dropped-score rules. In 1988 it gives Prost 105 and Senna 94, but Senna won.

| If they ask... | Answer |
|---|---|
| Can user text reach Cypher? | No. `to_params` keeps only ids and years, the driver sends parameters separately, and queries run in read transactions (a write is refused with `Neo.ClientError.Statement.AccessMode`). |
| Why is the schema unchanged? | The brief forbids new labels or relationships. Standings come from MS1's CSVs with MS1's leakage rules (`data/prerace_features.csv`), not from the graph. |
| Why is "0 retirements" not "no data"? | The retirement templates group by status first, so Hamilton 2019 still returns a row with 0. |

---

## 6. Member 3: the LLM layer

*Where to look:* `llm/contract.py`, `llm/answer.py`, `llm/prompts.py`, `llm/config.py`, `llm/fallback.py`,
`llm/metrics.py` · `eval/llm_*.py` · report 4, 5, 8 · README "LLM layer"

**What it is and why it matters.** This is where a hallucination could enter, so the prompt and the rules
before any call carry the brief's grounding requirement.

**The hand-over.** `build_ctx(question, intent, entities, retrieval)` makes one **ctx** dict: question,
intent, entities, template, Cypher, parameters, rows, scope and missing. `compare_models(ctx, a, b)` returns
two `LLMResult`s from the identical prompt. Each holds the answer, model id, prompt, latency, tokens, error and
outcome.

**No call at all** (`precheck`):
- out of scope → the fixed refusal;
- podium prediction → the routing note;
- a missing entity → a clarifying question;
- no rows → "The knowledge graph has no data for that question.".

**The prompt** (brief 3.a: persona, context, task).
- **Persona:** "You are the data analyst on a Formula 1 team's pit wall ... every figure you give can be
  traced to the records in front of you, and you say plainly when the records do not cover something."
- **Context:** the question, the intent with its description, the entities, the scope note and the rows as
  JSON.
- **Task, v2** (the app's default): use only the rows, never your own F1 knowledge; copy numbers and names
  exactly; never create a figure (no totals, averages, rankings); answer the part the rows cover and say
  what is missing; end with one scope sentence; 2-4 plain sentences.
- **Fallback** (`fallback.py`): when a call fails, `read_rows` names each column and copies each value.
  Nothing can be invented, and the screen shows only "API connection error" above it.

**The comparison** (3 Groq models × zero/few-shot × v1/v2, on the gold rows):

| Model | Correctness (app prompt) | Faithfulness | Latency | Tokens in / out |
|---|---|---|---|---|
| gpt-oss-20b (deployed) | 0.988 | 1.0 (0 of 164 unfaithful) | 0.72 s | 1159 / 120 |
| qwen3.8-27b | 1.0 | 0.982 (3 of 164) | 5.75 s | 1207 / 67 |
| gpt-oss-120b | 0.988 | 0.994 (1 of 164) | 1.56 s | 1159 / 117 |

- **Zero-shot vs few-shot:** few-shot added about 900 input tokens and no accuracy, and it made gpt-oss-120b
  ignore the context 7 times. So the app uses zero-shot.
- **Before-and-after:** the weakest metric of v1 was correctness, 0.969. Task v2 raised it to 0.979, and
  faithfulness from 0.988 to 0.996.
- **The human ratings** (blind to the model, 120 answers): mean fluency gpt-oss-120b 4.46, qwen 4.41,
  gpt-oss-20b 3.70. The raters agreed exactly on 60% of answers and were never more than one point apart;
  weighted kappa 0.61. 3 answers were flagged as causal.

> **Trap.** *What people say:* the deployed model is the best writer. *What is true:* gpt-oss-20b is the
> least fluent (3.70: it pastes the scope note verbatim). It is deployed because it never added a figure and
> ties on correctness, and it is the fastest. Fluency is the price.

> **Trap.** *What people say:* the model comparison measured the whole system. *What is true:* it measured the
> answer step alone, on the gold rows. The whole system is measured by `eval.llm_qa_runs` (report 7).

| If they ask... | Answer |
|---|---|
| How is faithfulness measured? | Every number and every F1 name in the answer must appear in the ctx; one extra makes the answer unfaithful. It cannot catch a wrong country, which section 10 says. |
| How is "API connection error" shown? | `call_model` catches any failure and returns `error = "API connection error"` with `answer = read_rows(ctx)`. The detail goes only to the log. |
| Why temperature 0? | The same rows should give the same answer; it is still not fully deterministic, so the evaluation caches every reply. |

---

## 7. Member 4: session, interface, log and validation

*Where to look:* `app/` · `tests/test_app_*.py` (83 tests) · report 1, 9, 10 · `handover/member-4-handover.md`

**What it is and why it matters.** The brief gives Member 4 "connecting the stages into one working system".
That means the cache and follow-ups, clarification turns, the log and retrieval trace, the Streamlit app, and
validation of the manual input. The rule that kept it explainable: **the Streamlit file only draws**. Every
decision is a plain function that the tests call without Streamlit.

| File | What it decides | Tests |
|---|---|---|
| `app/session.py` | the cache, follow-ups, clarifying questions, which kind of turn, the two answers | 48 unit + 4 live |
| `app/trace.py` | what the trace shows: entities with their source, DOT drawing, node and edge tables, statements, or the value | 9 |
| `app/turn_log.py` | one JSON line per model answer, no-model turn or prediction, in `logs/turns.jsonl` | 11 (with the answer step) |
| `app/prediction_form.py` | prefill from the chat, blank manual form, medians, which values are gray, validation, the prediction | 11 |
| `app/streamlit_app.py` | only draws: sidebar, chat view, prediction view | the smoke test in the browser |

**A turn is a plain dict** with `kind` set to one of eight values: answer, no_data, clarify, rephrase,
refusal, no_race, prediction, db_down. Only `answer` calls the two models. The table in report 1.3 says what
each kind shows.

**Validation of the manual input, read line by line** (`run_prediction`):

```python
problems = input_problems(values)
if len(problems) > 0:
    return {"problems": problems}
result = predict(values, form["driver_id"], form["race_id"])
local = explain_local(values)
```

- Line 1: Member 2's `input_problems` checks each of the 19 values against `models/feature_specs.json`
  (missing, outside the observed 2003-2024 range, or not a whole number for places and flags).
- Line 2-3: any problem returns the messages and nothing else, so no probability is ever computed for a
  refused row (brief 4.a).
- Line 4-5: only a valid row is scored and explained.

**Why the number fields have no minimum or maximum.** Streamlit's number field with limits silently replaces
an out-of-range number, so the user would never see "Grid position must be from 1 to 24.". The limits are in
the help text, and the refusal comes from `input_problems`.

**Gray defaults.**
- Streamlit gives each input the CSS class `st-key-<key>`, so `gray_css` writes
  `.st-key-feature_quali_pos input { color: #8c8c8c; }` for every default.
- `current_sources` turns a value the user changed into `user`, so it turns normal and the explanation prompt
  calls it "given by the user".

**The two views.** Two buttons, Chat and Prediction, set a plain session value. The chat sets it to
Prediction for a podium question.

> **Trap.** *What people say:* the views are tabs. *What is true:* we first used `st.tabs`. A tab chosen
> from code was undone by the next button press: Predict brought back the Chat tab. A segmented control did
> the same in 1 of 3 runs, and the log showed the Predict press never ran. The view is now our own session
> value, which nothing in the browser can send back: 3 of 3 runs kept it.

> **Trap.** *What people say:* the log is the chat history. *What is true:* the history lives in the session
> and is gone on reload. The log is a file, `logs/turns.jsonl`, git-ignored. Each line holds the brief's
> fields (message, intent, entities, template, Cypher, rows, prompt, answer, model, latency, tokens) plus the
> classifier's tokens and which entities came from the cache.

| If they ask... | Answer |
|---|---|
| What happens with Neo4j down? | The sidebar says "not reachable"; a question gets "The knowledge graph (Neo4j) cannot be reached ..." and the cache, the intent and any waiting clarifying question are restored as they were. With Groq down as well, the fallback rules cannot read the name tables; the app then checks the database and gives the same message, not "rephrase". A prediction still works: it needs only the CSV and the model; the explanation goes without graph facts. |
| What happens with no Groq key? | Tested in the app with the key unset: the classifier fell back to the rules, and both columns showed "API connection error" with the rows read out. The prediction showed the same message with the explanation read from the numbers. |
| How is the same model prevented in both columns? | Model B's list leaves out Model A's choice. |
| Where is the session? | `st.session_state["chat"]`, made by `new_session()`: one per browser tab. |

---

## 8. One prediction end to end

*Where to look:* `prediction/given.py`, `prediction/predict.py`, `prediction/explain.py`,
`app/prediction_form.py` · report 6

**What it is and why it matters.** The second capability of the brief, and a favourite demo. Every value
below was printed by our code on 7-8 Dec for "Predict Norris at the 2024 Miami Grand Prix starting from P5".

| Step | Value |
|---|---|
| Classify, extract | `podium_prediction`; driver 846 (Lando Norris), race 1126 (2024 Miami Grand Prix) |
| `read_given` | `{"grid_pos": 5.0}` (the pattern needs "starting from" before the number, so 2024 is never a position) |
| `prefill(846, 1126, given)` | 19 values: 1 `user` (grid 5), 18 `table` (his pre-race row: qualifying 5, gap 0.405%, points share 0.527 ...); constructor 1 (McLaren) |
| The form | grid 5 in normal text, the other 18 in gray with "default: this driver's pre-race value" |
| `predict` | probability 0.333, podium (0.333 ≥ 0.171), actual finish P1 |
| `explain_local` (SHAP) | base value -3.91 log-odds, row -0.69. Pushes up: grid 5 +0.83 (without it 17.9%), qualifying 5 +0.64 (20.9%), team average best finish 4.4 +0.55 (22.5%). Pushes down: team retirement rate 0.10 -0.16 (37.1%), driver retirement rate 0.10 -0.09 (35.4%) |
| LIME | R2 0.46, local prediction 0.21: a rough local fit, so the explanation quotes SHAP |
| `prerace_facts` | Norris at Miami before: 2 starts, best finish 17, podium rate 0.0. 2024 so far: 5 starts, 55.0 points, 2 podiums. McLaren 2024 so far: 10 of 10 entries classified, 91.0 points |
| `explain` (gpt-oss-20b) | "The model predicts a 33.3% chance that Lando Norris will finish on the podium ... The biggest boosts come from his grid position of 5 (raising the chance from about 17.9% to 33.3%) ... The model relies most on Grid position, Qualifying position, and Team average best finish ... This estimate is based on patterns seen in past races, not a guarantee." |

![The form filled in from the chat](figures/app-prediction-form.png)

![The prediction: SHAP beside the explanation](figures/app-prediction.png)

**Without this push.** "Without it, 17.9%" is `sigmoid(log-odds - contribution)`. For this linear model that
is the probability with that one feature set to its training average. One number per push answers the
brief's "by roughly how much".

> **Trap.** *What people say:* the grid position caused his podium chance. *What is true:* a SHAP value shows
> what the model **relies on** for this row, not a cause. The prompt forbids causal wording, and the
> explanation says "the model relies most on".

> **Trap.** *What people say:* a team retirement rate of 0.10 pushing *down* means reliability hurts.
> *What is true:* the team-form features overlap, and this linear model splits their shared weight with
> opposite signs. It is the model's bookkeeping, not a racing fact.

> **Trap.** *What people say:* the graph facts are model inputs. *What is true:* they are background for the
> explanation only, from races strictly before the scored race. The model sees only the 19 values.

| If they ask... | Answer |
|---|---|
| Is 0.333 really "podium"? | Yes: the class is "podium" from MS1's threshold, 0.171, stored in the bundle and never changed in the app. Each driver is scored alone, so more or fewer than three in a race can pass it. (Why MS1 picked 0.171: reason not documented in this repository; the safest answer is "it was selected in Milestone 1 and we load it unchanged".) |
| Where does the actual finish come from? | The pre-race table's `positionOrder` for 2003-2024; for an earlier race, the graph. It is shown, never used as a feature. |
| Show me a refused row. | "Start a manual entry", then Predict: 19 messages ("Grid position is missing."), no probability. Or type 30 for the grid: "Grid position must be from 1 to 24.". |

![A refused manual row](figures/app-refused-row.png)

---

## 9. The brief, requirement by requirement

*Where to look:* report section 12 (the same map for the report and the repository)

| Requirement (brief) | Code | Report | Show it in the app |
|---|---|---|---|
| 1.a Two classifiers, accuracy, confusion matrix, deployed one | `nlu/rule_classifier.py`, `nlu/llm_classifier.py`, `nlu/classify.py` | 3 | trace: "classifier: llm" |
| 1.a A follow-up keeps the cached intent | `app/session.py` (`none` → `state["intent"]`) | 1.2 | "And in 2020?" |
| 1.b Entities, aliases, ask on missing or ambiguous | `nlu/entities.py`, `app/session.py` `next_step` | 3.6, 1.2 | "How many podiums did Schumacher get?" |
| 1.b Entity cache, slot replacement, shown in the interface | `app/session.py` `merge_entities`, `cache_rows` | 1.2 | the sidebar during the four follow-ups |
| 1.b An out-of-domain question keeps the cache | `understand` returns before extraction | 1.2 | "What is the capital of France?" in the chain |
| 2.a 10+ intents, 2+ hops, 2+ multi-entity, 6 new, out of scope, prediction | `nlu/intents.py`, `retrieval/templates.py` | 2.1, 2.2 | any question type |
| 2.b Parameterised templates, LIMIT or aggregation, no rows → fixed message | `retrieval/retrieve.py` | 2.3 | "fastest pit stop at the 2005 Australian GP" |
| 3.a Persona / context / task, only the context | `llm/prompts.py` | 4 | trace: "Prompt sent to both models" |
| 3.a Three models, zero vs few-shot | `llm/config.py`, `eval/llm_eval.py` | 4, 8 | the Model A / B lists |
| 3.a API failure → "API connection error" + rows read out | `llm/answer.py` `call_model`, `llm/fallback.py` | 1.3 | start the app with no key |
| 3.b Two models side by side, labelled; log every turn | `app/session.py` `answer_turn`, `app/turn_log.py` | 1.4 | two columns; sidebar "Download the turn log" |
| 4.a Chat mode: prefill, defaults gray, editable, Predict | `app/prediction_form.py` `form_from_chat`, `gray_css` | 1.5 | "Predict Norris at the 2024 Miami Grand Prix starting from P5" |
| 4.a Manual mode: refuse missing or out-of-range, no probability | `input_problems`, `run_prediction` | 1.5, 6.1 | "Start a manual entry" → Predict |
| 4.b Saved model, threshold, live SHAP/LIME, actual finish | `prediction/predict.py` | 6.2 | the three metrics |
| 4.c Explanation: up/down and how much, no cause, graph facts before the race | `prediction/explain.py` | 6.3 | the explanation beside the SHAP plot |
| 5 Chat view: thread with clarifications, two models, trace (drawing, node and edge tables, statements), refusal without trace, cache | `app/streamlit_app.py`, `app/trace.py` | 1.3-1.5 | "Who won the 2019 German Grand Prix?" → Retrieval trace |
| 5 Prediction view: from the chat or manual, probability, class, actual, SHAP beside the explanation | `app/streamlit_app.py` `prediction_view` | 1.5 | the Prediction view |
| 5 No upload, photo, voice or chart path | `st.chat_input` with no file or audio | 1.5 | only a text box |
| 6 Report: architecture, types, intents, LLMs, sheet, errors, before-after, improvements, limitations | `docs/report/report.md` | 1-10 | — |
| Test sets: 30+ QA items, 5+ explanation cases, 50+ labelled intents | `eval/qa_test_set.csv` (56), `eval/explanation_cases.csv` (6), `eval/intent_test_set.csv` (66) | 11 | — |
| Submission: branch `Milestone3`, README (run, pre-race features, schema, refusals), private until the evaluation | `README.md` | 12 | — |

---

## 10. The evaluation demo script

*Where to look:* this section · `README.md` "Run the app"

**The day before.**
1. `Milestone3` already holds the final submission (merged from `member4` on 8 Dec, commit 9f3a446; the
   pull request was closed instead). Submit the form with `Milestone3`.
2. **Delete the `pit-wall` branch** on GitHub and locally (`git worktree remove ..\pit-wall`, then
   `git branch -D pit-wall` and `git push origin --delete pit-wall`). It holds the study guides and the
   ledgers, which must not become public.
3. On the demo laptop: `git pull`, Neo4j Desktop started, `config.txt` written by hand, `pytest -q` (449
   passed), `ms1_export/check_bundle.py` (ALL CHECKS PASSED).

**The first 5 minutes.** Make the repository public in front of the TA: GitHub → the repository → Settings →
General → Danger Zone → Change repository visibility → Public.

**The demo** (about 10 minutes; one person drives, the owner of each part speaks):
1. **Start:** `.venv/Scripts/python -m streamlit run app/streamlit_app.py`. Point at the sidebar: the two
   models, the empty entity cache, "Knowledge graph (Neo4j): connected". *(Member 4)*
2. **"Who won the 2019 German Grand Prix?"**: two columns with model ids. Open "Retrieval trace": the intent,
   the entities, the subgraph drawing, the node and edge tables, the statements, the scope, the Cypher and
   parameters, the prompt. *(Members 1, 2 and 3 each point at their part)*
3. **The follow-ups:** "How many points did Lewis Hamilton score in 2018?" → "And in 2020?" → "What about
   Norris?" → "2021?" → "What is the capital of France?" → "How many points did he score in 2019?". After
   each, point at the sidebar. In the last trace, show "drivers: cache". *(Member 4, Member 1 for `none`)*
4. **"How many podiums did Schumacher get?"**: the clarifying question and the three buttons; click Michael.
   *(Member 1 for `ambiguous`, Member 4 for the turn)*
5. **"What was the fastest pit stop at the 2005 Australian Grand Prix?"**: the fixed message and no model
   columns; pit stops start in 2011. *(Member 2)*
6. **"Predict Norris at the 2024 Miami Grand Prix starting from P5"**: the view switches; grid 5 in black,
   the rest gray. Change one value and see it turn black. Predict: 33.3%, podium, P1, SHAP beside the
   explanation. *(Members 2 and 4)*
7. **"Start a manual entry"** → Predict: refused with 19 messages and no probability. *(Member 4)*
8. **The log:** download it from the sidebar, or open `logs/turns.jsonl`. *(Member 4)*

**If Groq fails** (rate limit, network, key):
- Both columns show only "API connection error", then the rows read out. That is the brief's required
  behaviour, so say so and continue.
- The classifier falls back to the rules (the trace says `rules_fallback`).
- The explanation shows "API connection error" and a reading of the numbers.

**If Neo4j fails:**
- The sidebar shows "not reachable", and a question gets "The knowledge graph (Neo4j) cannot be reached ...".
- Restart the database in Neo4j Desktop. Then wait up to 30 s, the time the status is cached, or press
  "New conversation".
- The prediction view still works, without graph facts.

**If a question goes wrong:** say which stage failed (section 7 of the report names them), open the trace,
and show the intent and the entities. That is exactly what the trace is for.

---

## 11. Member 1: deep questions, traps, quiz

**Deep questions.**

| Question | Answer |
|---|---|
| Why does the rule order matter? | The first match wins. "Data the graph lacks" is checked before any F1 word, so "tyre compound at Monza" is refused, not answered as a race. Prediction words come before result words. |
| How do you stop the LLM from inventing a label? | `parse_label` strips quotes and a full stop and lower-cases the reply; anything that is then not exactly a label is `unsure`. |
| Two drivers named Verstappen: what happens without a year? | Both Jos (50) and Max (830) remain, so the name is `ambiguous` and the app asks. With "in 2023", only Max raced, so it is Max. |
| How do you know "Red Bull Ring" is not the team? | One pass, longest name first; the circuit's name is longer, and matched text is blanked. |
| Is your held-out figure honest? | The honest one is 48 of 50 before the prompt fix, since the fix saw misses in both sets. The report says so. |

**Traps on one page.**
- The LLM returns one label only; entities come from matching the graph's names.
- `missing` covers one message; `still_missing` is called after the cache merge.
- A pronoun fills nothing: the cache fills it.
- "Lewis" is a surname (Jackie Lewis, 1961-62) and a first name (Lewis Hamilton): with no year the app asks
  which one; in 2020 it is Lewis Hamilton.
- 6 questions per label: one question is 1.5 points.

**Quiz.**
1. What does the classifier return for "And in 2020?", and what does the app do with it?
2. Why is "tyre change" a trap for the rules?
3. "Predict Verstappen at the Red Bull Ring in 2020": what comes back?
4. Why does the deployed classifier never ask to rephrase on the labelled set, while the rules do 18% of the time?

<details><summary>Answers</summary>

1. `none`; the session keeps the cached intent and merges the season into the cache.
2. "Tyre" triggers the out-of-scope rule (tyre data is not in the graph), but "fastest tyre change" means a pit
   stop.
3. Max (830), and the race is `ambiguous`: Austrian and Styrian GP were both held there in 2020.
4. The LLM reads meaning; the rules only know their keywords, so unseen wording ends in `unsure`.
</details>

---

## 12. Member 2: deep questions, traps, quiz

**Deep questions.**

| Question | Answer |
|---|---|
| Which templates cross 2+ hops? | All 9 retrieval intents; e.g. `driver_record`: Driver ← Result → Race → Circuit (3 hops). |
| How is the subgraph built? | A second query returns nodes and relationships (`neo4j.Result.graph`); each edge keeps its direction and becomes a statement. |
| How do you avoid leakage in the explanation facts? | Each fact template filters `race.date < target.date` inside Cypher; a test checks the podium rate at the circuit equals MS1's leakage-safe column. |
| Why median defaults? | They are what the model itself fills for a blank, so a default never moves the prediction away from what the model would do. The app marks them gray and the prompt marks them "not known for this driver". |
| What did the error analysis find? | 166 of 168 runs right; 2 misreads, both on "poles" (13 vs 12). No intent, entity, query or hallucination failure on this set. |

**Traps on one page.**
- Pole is not qualifying P1 (13 vs 12, Verstappen 2023).
- Pit-stop time is pit-lane time; red-flag stops over 120 s are left out.
- Points leader ≠ champion (Prost 105 vs Senna 94 in 1988).
- Renamed teams are separate constructor ids; `team_changes` treats a stop-start pair as a rename.
- `toFloat` is needed: integer / integer is integer division in Cypher.
- SHAP shows reliance, not cause; LIME fits loosely (R2 0.46 for Norris at Miami).

**Quiz.**
1. What does `retrieve` return when no template can run?
2. Why does "0 retirements" not become "no data"?
3. What are the 19 sources of Norris's values at Miami 2024 when he says "starting from P5"?
4. How many items does the QA set have, and how many of each kind?

<details><summary>Answers</summary>

1. `rows: []` and `missing`, e.g. "a race (Grand Prix and year)"; nothing ran.
2. The retirement templates group by status first, so a driver with no retirements still returns a row with 0.
3. 1 `user` (grid 5) and 18 `table`.
4. 56: 38 normal, 3 follow-ups, 7 out of scope, 3 ambiguous, 3 empty, 2 predictions.
</details>

---

## 13. Member 3: deep questions, traps, quiz

**Deep questions.**

| Question | Answer |
|---|---|
| Why three models from two families? | The brief asks for three, mixing families and sizes: OpenAI gpt-oss 20B and 120B, Alibaba Qwen 27B, all free on Groq. |
| What changed from v1 to v2? | Rules aimed at the first run's failures: no outside knowledge even when sure, copy numbers and names exactly, no derived figures, partial answers named, one scope sentence. Correctness 0.969 → 0.979. |
| Why did few-shot not help? | About 900 more input tokens and no accuracy gain; gpt-oss-120b ignored the context in 7 of 82 few-shot answers. |
| How is explanation fidelity measured? | The 3 largest SHAP contributions should be named in the text (recall@3), and named features should be among the listed pushes (precision), matched by their exact labels. |
| How were the raters kept fair? | Separate forms, model names hidden, the three answers of each item shuffled with a fixed seed; agreement: 60% exact, 100% within one point, kappa 0.61. |

**Traps on one page.**
- The comparison used the gold rows (the answer step alone); the full pipeline is `eval.llm_qa_runs`.
- Faithfulness checks numbers and F1 names only.
- The deployed model is the most faithful, not the most fluent.
- A failed call never shows its error detail on screen: only "API connection error".
- No model is called for refusals, clarifications, empty rows or prediction routing.

**Quiz.**
1. Name the three parts of the prompt and what goes in the context.
2. What does the user see when the Groq key is missing?
3. Which model is deployed, and give two reasons.
4. What is a quadratic-weighted kappa, in one sentence?

<details><summary>Answers</summary>

1. Persona, Context (question, intent, entities, scope, rows), Task (the grounding rules).
2. In each column, "API connection error" and then the rows read out by `read_rows`.
3. gpt-oss-20b: no unfaithful answer in 164, ties for the best correctness, fastest (0.72 s).
4. Agreement beyond chance between two raters, where a near-miss (4 vs 5) counts as less of a disagreement than
   a far one (1 vs 5).
</details>

---

## 14. Member 4: deep questions, traps, quiz

**Deep questions.**

| Question | Answer |
|---|---|
| How do you tell a follow-up from a new question? | `none` from the classifier, or a message that leaves an entity missing and points back with a pronoun ("he") or an opening ("And ...", "What about ..."). A follow-up merges into the cache; a new question replaces it. A misspelt name is not a follow-up: the app asks for the driver instead of reusing the cached one. |
| What does a reply to "To answer that I need a driver" do? | If the classifier labels it `none`, `unsure` or the waiting question's intent, it continues that question: "Max Verstappen" after "How many points did he score in 2019?" keeps 2019, and the models see "How many points did he score in 2019? (Max Verstappen)". |
| Why not always merge? | Measured: merging everything gave 44 of 46 test questions wrong entities (stale circuits and years); the rule gives 0. |
| "And in 2018?" after a race question? | A cached race is split into its circuit and year, the year is replaced, and `circuit_to_race` finds the 2018 race at that circuit; checked on the graph: "2018 German Grand Prix". |
| How does a button answer a clarifying question? | It sends the candidate's full name as the reply; `pick_candidate` takes the candidate whose full name it is, or else the one candidate whose name holds every word of the reply. One code path for buttons and typing. The picked driver replaces the cached driver (or joins the other driver of a head-to-head). |
| Why does the app file contain no logic? | Every rule must be testable without a browser and explainable line by line; 83 tests cover `app/` without Streamlit, and the smoke test checks the drawing. |
| How do you prove the prediction view is right? | The tests score Norris at Miami (0.333, podium, P1) and refuse a blank row (19 messages) and grid 30 ("Grid position must be from 1 to 24."); the smoke test shows the same in the browser. |

**Traps on one page.**
- The view is a session value set by two buttons, not `st.tabs` (a tab set from code was undone).
- Number fields have no widget limits on purpose: the refusal must show its message.
- The log is `logs/turns.jsonl`, git-ignored; the chat history is per browser tab.
- A refusal has no trace; an empty result does (the query ran).
- A prediction needs no database; only its graph facts do.

**Quiz.**
1. Walk through "How many points did he score in 2019?" after an out-of-scope question.
2. What are the eight kinds of turn, and which one calls the models?
3. How is a default shown in gray?
4. What does a prediction log line hold?

<details><summary>Answers</summary>

1. The classifier says `driver_performance`; the extractor gives `season: 2019, missing: ["driver"]`; the
   driver is missing and the message says "he", so it is a follow-up: the cached driver (Norris) is kept and
   the season replaced; `driver_record` returns 49.0 points; the trace marks the driver "cache" and the season
   "this message".
2. answer, no data, clarification, rephrase, refusal, no such race, prediction, database down; only "answer".
3. Each input has the CSS class `st-key-feature_<name>`; `gray_css` colours the inputs whose source is `table`
   or `median`.
4. The intent, driver and race, the graph facts' templates, Cypher and rows, the 19 values and their sources,
   the probability (or the refusal messages), and the explanation's prompt, model, latency and tokens.
</details>
