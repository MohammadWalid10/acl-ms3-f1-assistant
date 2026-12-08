# Graph-RAG Formula 1 assistant: Milestone 3 report (Team 53)

**Course:** ACL, Milestone 3 · **University:** German University in Cairo, Faculty of Media Engineering and
Technology · **Team:** 53 · **Branch:** `Milestone3` · **Date:** 8 December 2026

The assistant answers Formula 1 questions from the Milestone 2 (MS2) knowledge graph and explains the
Milestone 1 (MS1) podium model's predictions. The knowledge graph and the podium model supply the facts; the
language model only turns them into sentences.

Each section names its owner (the task allocation on page 8 of the brief). Every number below comes from a
script in the repository; the script is named next to the number. The last section maps each item the brief
asks the report and the repository for to the place that answers it.

**Contents**

1. [System architecture](#1-system-architecture)
2. [Question types and examples](#2-question-types-and-examples)
3. [Intent classification and entity extraction](#3-intent-classification-and-entity-extraction)
4. [LLM comparison](#4-llm-comparison)
5. [Qualitative sheet](#5-qualitative-sheet)
6. [Podium prediction and its explanation](#6-podium-prediction-and-its-explanation)
7. [Error analysis](#7-error-analysis)
8. [Before-and-after](#8-before-and-after)
9. [Improvements](#9-improvements)
10. [Remaining limitations](#10-remaining-limitations)
11. [Test sets](#11-test-sets)
12. [Where each item of the brief is answered](#12-where-each-item-of-the-brief-is-answered)

**Terms used in this report.**

| Term | Meaning |
|---|---|
| Knowledge graph | Data stored as nodes (drivers, races, results, ...) joined by typed relationships. Here it is the MS2 graph in Neo4j, a graph database. |
| Cypher | Neo4j's query language. |
| Graph-RAG | Retrieval-augmented generation over a graph: the system first retrieves facts from the graph, and a language model then words only those facts. |
| Language model (LLM) | A large language model. All models here are reached through Groq, a hosted service with a free plan. |
| Token | The unit a language model reads and writes: a short word or part of a word. Free plans limit tokens per minute. |
| Reasoning model | A model that writes hidden reasoning tokens before its answer, such as the gpt-oss models here. "Reasoning effort" sets how much it reasons. |
| Streamlit | A Python library for web apps. The interface is a Streamlit app. |
| Intent | A family of questions that is routed to one kind of retrieval, such as "a driver's record". |
| Entity | A driver, team, circuit, race or season named in a message, with its id in the graph. |
| Entity cache | The last entities of the conversation, kept so that a follow-up can reuse them. |
| Template | A fixed Cypher query that takes the entities as parameters (`$driver_id`, ...). The language model never writes Cypher. |
| Hop | One relationship crossed by a query. |
| Scope note | One sentence per template on what its figures cover and leave out (for example, Grand Prix points only). |
| Zero-shot, few-shot | A prompt without, or with, worked example answers. |
| Prompt v1, v2 | The answer prompt's task rules: v1 states the brief's rules, v2 adds the rules of section 8. |
| SHAP, LIME | Two ways to explain one prediction. SHAP splits the model's output into one contribution per feature; LIME fits a simple model around the one row. |
| Log-odds | log(p / (1 - p)) for a probability p. SHAP contributions add up on this scale. |
| Fallback | What the system does when a step fails. A failed answer call is replaced by a direct reading of the rows; a failed intent call, by the rule classifier. |

---

## 1. System architecture
*Owner: Member 4 (integration).*

![System architecture](figures/architecture.png)

*Figure 1. The pipeline. Top: a question goes through preprocessing, retrieval, the language model and the chat view. Bottom: the separate prediction path. Both paths read the one knowledge graph.*

The assistant has two paths that read **one knowledge graph**, the MS2 graph, unchanged.
- **Question path (top row of the figure).** The message is classified and its entities extracted
  (preprocessing). The session merges them with the entity cache. A parameterised Cypher template runs on the
  graph (retrieval). Two chosen language models word the returned rows (language model). The chat view shows
  both answers with the retrieval trace (interface).
- **Prediction path (bottom row).** A podium-prediction question, or a manual entry, fills the prediction
  form. The saved MS1 model scores it, and SHAP and LIME explain it. A language model then words the
  explanation from those numbers and from graph facts about earlier races.

The figure's source is `docs/report/figures/architecture.mmd`, written in Mermaid (a text format for
diagrams).

### 1.1 One question through the system, with the real hand-overs
Every stage hands the next a plain dict. Below is the turn "And in 2020?", logged by the app on 2026-12-07
(`logs/turns.jsonl`). It came straight after "How many points did Lewis Hamilton score in 2018?", which
answered 408.0 points.

| Stage (owner) | Code | What it hands over |
|---|---|---|
| Intent (Member 1) | `nlu.classify.classify` | `{"intent": "none", "method": "llm"}`: the message names no new question type (1,039 input tokens, 0.49 s) |
| Entities (Member 1) | `nlu.entities.extract_entities` | `{"season": 2020, "missing": ["driver"], "ambiguous": []}`: only what the message names |
| Session (Member 4) | `app.session.understand` | a follow-up, so it merges with the cache `{"drivers": [Lewis Hamilton, 1], "season": 2018}` → `{"drivers": [{"id": 1, "name": "Lewis Hamilton"}], "season": 2020}`, intent kept: `driver_performance`, `from_cache: ["drivers"]` |
| Retrieval (Member 2) | `retrieval.retrieve.retrieve` | template `driver_record`, parameters `{"driver_id": 1, "year_from": 2020, "year_to": 2020, "circuit_id": null}`, one row: 16 starts, 11 wins, 14 podiums, 347.0 points, average finish 1.88, and the template's scope note |
| Language model (Member 3) | `llm.answer.compare_models` | the same prompt to both chosen models. qwen3.8-27b (0.60 s, 677 tokens in, 72 out): "Lewis Hamilton had a dominant 2020 season, recording 11 wins and 14 podiums from 16 starts. He accumulated 347.0 points ..." |
| Interface and log (Member 4) | `app/streamlit_app.py`, `app/turn_log.py` | two answer columns, each headed by its model id, the retrieval trace, the entity cache in the sidebar, and one log line per model (30 fields) |

### 1.2 The session: entity cache, follow-ups and clarifying questions
`app/session.py` keeps one plain dict per browser session: the cached intent, the **entity cache** (the last
identified drivers, team, circuit, race and years) and any clarifying question waiting for its answer.
- **Follow-up or new question.** A message is a follow-up when the classifier finds no new question type
  (`none`: "And in 2020?", "What about Norris?", "2021?"), or when the message leaves an entity missing and
  points back to the conversation: a pronoun ("How many points did he score in 2019?": "he" names nobody) or
  a follow-up opening ("And how many podiums?"). A missing entity alone is not enough: "How many points did
  Verstapen score in 2021?" (misspelt) is a new question, and the driver is asked for instead of being taken
  from the cache.
  - A follow-up keeps the cached intent and replaces only the slots it names.
  - A complete new question replaces the cache, so a filter from an older question (a circuit, a year range)
    cannot leak into it. Section 9 shows what that leak did.
- **Slot rules.**
  - A season and a range are one slot: "And in 2014?" after "before 2020" drops the old range.
  - A cached race goes with its circuit and year: "And in 2018?" after "the 2019 German Grand Prix" asks
    about the 2018 race at the same circuit.
  - A circuit plus one season becomes that race when the intent needs a race. This reuses Member 1's
    `circuit_to_race`: two races that year give a clarifying question, none gives "no such race".
  - A race the message names replaces the cached circuit and years. For an intent whose templates take no
    race id (a driver's or a team's record), the race becomes its circuit and season: "And at the 2019 German
    Grand Prix?" after a 2018 question is the driver at Hockenheim in 2019.
  - For retirements, which takes a driver or a team, the two are one slot: "What about Ferrari?" after a
    Leclerc question asks about Ferrari.
  - A head-to-head follow-up that names one driver keeps the cached other driver.
- **The cache in the interface.** The sidebar shows the cached intent and slots with their graph ids. Each
  trace marks which entity came from "this message", which from the "cache", and which from both (after "And
  in 2018?", the 2018 race is the cached circuit plus this message's year). Below, "How many points did he
  score in 2019?", asked after an out-of-scope question, takes the driver from the cache.

  ![A follow-up's trace](figures/app-follow-up-trace.png)

  *Figure 2. The trace of "How many points did he score in 2019?": the driver, Lando Norris (846), comes from the cache and the season from this message. The result is not a graph, so the trace shows the row itself, the scope note and the Cypher.*
- **Clarifying questions** (brief 1.b: ask, do not guess).
  - A name that fits several entities: "Schumacher matches more than one driver: Ralf Schumacher
    (1997-2007), Michael Schumacher (1991-2012), Mick Schumacher (2021-2022). Which one do you mean?". One
    button per candidate; a button sends the full name as the reply, and typing "Michael" works too. A full
    name picks its candidate even when it sits inside another ("Las Vegas Street Circuit" and "Las Vegas Strip
    Street Circuit"). The picked driver replaces the cached one, or joins the cached other driver of a
    head-to-head.
  - A missing entity: "To answer that I need a race (Grand Prix and year). Which one do you mean?". The reply
    continues the waiting question when the classifier finds no new question in it (`none`, `unsure`, or the
    waiting question's own intent), and the models see the original question with the reply.
  - A reply with another intent is treated as a new question.
- **What changes nothing.** An out-of-scope question, an unclear one, a race the data does not hold and a
  database failure leave the cache and the cached intent as they were (brief 1.b). A database failure also
  keeps a waiting clarifying question.

### 1.3 What each kind of turn shows
| Turn | When | The user sees | Model called | Trace |
|---|---|---|---|---|
| answer | the template returned rows | both models' answers side by side | yes, the same prompt to both | yes |
| no data | the template ran and returned nothing | "The knowledge graph has no data for that question." | no (brief 2.b) | yes, with the Cypher that ran |
| clarification | an ambiguous name or a missing entity | the question, with candidate buttons | no | no |
| rephrase | the classifier is unsure, or a follow-up comes with nothing cached | "I could not tell what you are asking. Could you rephrase the question?" | no | no |
| refusal | out of scope (non-F1, or data the graph lacks) | "I don't have the knowledge to answer that. ..." | no | no (brief 5.4) |
| no such race | a race that was not held or is outside 1950-2024 | 'The knowledge graph has no race for "2020 Monaco Grand Prix": ...' | no | no |
| prediction | a podium-prediction question with a driver and a race | the prediction view opens, filled in | on Predict, for the explanation | no |
| database down | Neo4j does not answer (also when the Groq call fails and the fallback rules cannot load the names) | "The knowledge graph (Neo4j) cannot be reached ..." | no | no |

When a model call fails or no key is set, that column shows only "API connection error" and then the rows read
out directly (brief 3.a). The intent classifier then falls back to the rule classifier.

### 1.4 The retrieval trace and the log
- **The retrieval trace** (brief 5.3) is an expander under each in-domain answer. It shows:
  - the intent, with the classifier that decided it;
  - the entities, each marked as coming from this message, from the cache, or from both;
  - the scope note, the Cypher with the template's name, and its parameters;
  - the prompt sent to both models.

  For a graphical result (a race's podium), it also draws the subgraph (with Graphviz, a graph-drawing tool) and lists a node table, an
  edge table and the relationship statements, such as `(Result P1)-[:BY_DRIVER]->(Driver Max Verstappen)`.
  Otherwise the result is the value itself, shown as a table.

  ![The trace of a graphical result](figures/app-trace-subgraph.png)

  *Figure 3. The trace of "Who won the 2019 German Grand Prix?": the podium's subgraph, each edge labelled with its relationship type, above the node and edge tables.*
- **The log** (brief 3.b) is `logs/turns.jsonl` (git-ignored; downloadable from the sidebar). Each line is one
  model's answer, or one turn without a model call. Every line holds the user message, intent, entities,
  template, Cypher, parameters, rows, prompt, answer, model id, latency and input and output tokens. It also
  holds the classifier's method, tokens and latency, and which entities came from the cache. A press of
  Predict is logged with:
  - the 19 values and where each came from;
  - the probability, or the refusal messages;
  - the graph facts' templates and rows;
  - the explanation's prompt, model, latency and tokens.

### 1.5 The interface: two views
![Chat view](figures/app-chat.png)

*Figure 4. The chat view: two models answer the same question side by side, each headed by its model id, with its latency and tokens. The sidebar holds the model choice, the entity cache, the database status and the log download.*

- **Chat view.**
  - One thread holds every question, clarifying question and answer.
  - The sidebar picks Model A and Model B from the three compared models; they can never be the same.
  - Each answer column is headed by its model id, with its latency and tokens.
  - The sidebar shows the entity cache, the database status and the log download. There is no file upload,
    photo, voice or chart generation.
- **Prediction view** (`app/prediction_form.py`).
  - A podium-prediction question opens it with the driver, the race and the values the message gave
    ("starting from P5" → grid position 5).
  - The other 18 values come from the driver's pre-race row, or from the training median, and are written in
    gray with the caption "default".
  - A value the user edits turns normal and counts as given by the user in the explanation prompt.
  - "Start a manual entry" gives an empty form. "Fill the blanks with training medians" fills only the empty
    fields.

  ![The prediction form filled in from the chat](figures/app-prediction-form.png)

  *Figure 5. The prediction form filled in from the chat for Lando Norris at the 2024 Miami Grand Prix: the grid position the message gave (5) is in normal text, the defaults in gray.*
- **Validation of the manual input.** The fields have no minimum or maximum in the widget, on purpose: a
  number field with limits silently replaces an out-of-range number, so the user would never learn why.
  - Every value goes through Member 2's `input_problems` on Predict. A missing, out-of-range or fractional
    value is refused with its message ("Grid position must be from 1 to 24."), and no probability is shown.
  - Each field's help text gives its meaning, unit and valid range, taken from
    `models/feature_specs.json`.
- **Predict** shows:
  - the probability, the class at the MS1 threshold (0.171) and the actual finish when the race is
    known (Norris, 2024 Miami: 33.3%, podium, finished P1);
  - the SHAP plot beside the language model's explanation;
  - LIME, the graph facts and the explanation prompt, in expanders.

![Prediction view](figures/app-prediction.png)

*Figure 6. The result for the same row: probability 33.3%, class podium, actual finish P1, and the live SHAP plot beside the language model's explanation.*

---

## 2. Question types and examples
*Owner: Member 2.*

An **intent** is a family of questions routed to retrieval, not one sentence. Every retrieval intent is
answered by one or two **Cypher templates**: fixed queries in `retrieval/templates.py`. The extracted entities
(ids and years only, never user text) are passed to them as **parameters** (`$driver_id`, `$race_id`, ...).
`retrieval/retrieve.py` picks the template from the intent and the entities present.

### 2.1 The intents, their entities, an example and the template's result

The results are the rows each template returned on the live graph at evaluation time
(`python -m eval.qa_gold` -> `eval/results/qa_gold.json`), not hand-written numbers.

| Intent | Brief row | Entities: needed (optional) | Template(s) | Example question | Result of the template |
|---|---|---|---|---|---|
| `driver_performance` | Driver performance | driver (season or range, circuit) | `driver_record` | How many wins did Lewis Hamilton have at Silverstone before 2020? | 13 starts, 6 wins, 9 podiums, 206 points, average finish 3.46 |
| `constructor_performance` | Constructor performance | team (season or range) | `constructor_record` | How reliable was Williams between 2014 and 2021? | 266 of 320 entries classified: reliability 0.831 |
| `head_to_head` | Head-to-head | 2 drivers (team, season or range) | `teammate_head_to_head` | Who finished ahead more often, Norris or Ricciardo at McLaren? | 44 shared races (McLaren); Lando Norris ahead 32, Daniel Ricciardo ahead 12 |
| `race_result` | Race and circuit facts | race (GP + year) | `race_classification` (draws a subgraph) | Who won the 2019 German Grand Prix? | P1 Max Verstappen (Red Bull), from grid 2; he also set the fastest lap |
| `circuit_info` | Race and circuit facts | circuit (season or range) | `circuit_facts` | Who has won the most races at Monaco? | 70 GPs (1950-2024) in Monte-Carlo, Monaco; most wins: Ayrton Senna (6), Graham Hill (5), Michael Schumacher (5) |
| `qualifying_grid` | Qualifying and grid | race, **or** driver (season or range) | `race_grid`, `driver_qualifying` | Which driver gained the most places from the grid at Monza in 2021? | Valtteri Bottas: grid 19 to P3 (+16) |
| `pit_stops` | Pit stops and strategy | race (driver), **or** team (season or range) | `race_pit_stops`, `team_pit_stops` | What was the fastest pit stop at the 2023 Qatar Grand Prix? | Oscar Piastri: 27.489 s pit-lane time; 2.7 stops per starter |
| `season_history` | Season and history | season, **or** two seasons | `season_summary`, `team_changes` | Which drivers changed teams between 2020 and 2021? | 4 drivers (Sainz, Ricciardo, Vettel, Pérez); 2 more only followed a renamed team (Ocon to Alpine, Stroll to Aston Martin) |
| `retirements` | the extra intent (MS1's data question 3) | driver **or** team (season or range) | `driver_retirements`, `constructor_retirements` | Why did Charles Leclerc retire from races in 2022? | 3 of 22 starts not classified: Accident (1), Power Unit (1), Turbo (1) |
| `out_of_scope` | required | none | none: fixed refusal | What is the capital of Australia? | "does not have the knowledge" refusal; no retrieval |
| `podium_prediction` | required | driver and race | prediction path (section 6) | Predict Norris at the 2024 Miami Grand Prix | probability 0.333, class podium (threshold 0.171), actual finish P1 |

Each retrieval intent answers **4 different questions**, not 4 paraphrases (the `normal` items of
`eval/qa_test_set.csv`). For example, `driver_performance` covers:
- a season's podiums;
- career podiums;
- the average finish at a circuit;
- the wins at a circuit over a period.

### 2.2 The brief's checks

A **hop** is one relationship crossed in the query; the count is the longest chain in each template. We
counted the hops by hand and wrote them in each template's `hops` field (`retrieval/templates.py`).
`tests/test_retrieval_templates.py` checks the brief's counts from those fields, not from the Cypher itself.

| Check (brief 2.a) | Required | Ours |
|---|---|---|
| Intents | at least 10 | 11 (9 retrieval + `out_of_scope` + `podium_prediction`) |
| One intent in each row of the brief's table | 7 rows | all 7 (the race and circuit row has two intents) |
| Types crossing 2 or more hops | at least 3 | all 9 retrieval intents, e.g. `driver_record`: Driver <- Result -> Race -> Circuit (3 hops); `team_pit_stops`: Constructor <- Result -> Driver <- PitStop -> Race (4) |
| Types taking more than one entity | at least 2 | 4 with two or more entity parameters: `driver_performance` (driver + circuit), `head_to_head` (2 drivers + team), `qualifying_grid` (race + driver), `pit_stops` (race + driver) |
| New relative to MS2's five verification queries | at least 6 | 7: `race_result`, `circuit_info`, `qualifying_grid`, `pit_stops`, `retirements`, `out_of_scope`, `podium_prediction`. The brief's count of ten includes the out-of-scope and prediction intents, so we count them too; among the retrieval intents alone, 5 are new. The other four generalise MS2's queries 1-5 with parameters, and each of them also answers questions MS2 did not ask (career podiums, number of different winners, teammates' qualifying). |

### 2.3 How retrieval works

1. **Parameters, never user text.** `to_params` keeps only ids and years from the extracted entities. A
   name that looks like Cypher never reaches a query (`test_user_text_never_reaches_cypher`). Queries also
   run in read transactions: a write is refused with `Neo.ClientError.Statement.AccessMode`
   (`test_write_is_refused`).
2. **One template for each set of entities.** The entity extractor gives the intent and the entities, not the
   sub-question ("winner" or "fastest lap"). So each template returns a small summary that answers all four
   questions of its intent, and an entity that was not given is a `None` parameter that switches its filter
   off. Counts, maxima and averages are computed in Cypher, so the language model only reads them.
3. **Small, deterministic results.** Every template ends with `LIMIT` or an aggregation, returns named
   columns, and orders by a unique key, so the same question always gets the same rows.
4. **Empty results.** Aggregations are grouped by an entity, so a question with no data returns no rows (not
   a row of zeros). No rows means the fixed message "The knowledge graph has no data for that question.", and
   the language model is not called (`EMPTY_MESSAGE`).
5. **Missing entities.** When no template of the intent has its required entities, nothing runs and
   `retrieve` returns what to ask for (e.g. "a race (Grand Prix and year)"). A race named by its circuit and
   year ("at Monza in 2021", the brief's own example) is looked up by `retrieve` with a parameterised query;
   when a circuit held two races that year (e.g. the Red Bull Ring in 2020), it asks which one.
6. **Graphical results.** `race_classification` also returns its subgraph: the podium results with driver and
   team, the race, its circuit and season. Each edge has its relationship type and direction, e.g.
   `(Result P1)-[:BY_DRIVER]->(Driver Max Verstappen)`. A test checks every edge against MS2's directions.
7. **Checked against an independent count.** The live tests compare known answers with a count made with pandas (a Python data library) on
   MS1's CSVs, e.g. Hamilton at Silverstone before 2020 = 13 starts and 6 wins, Williams' 2014-2021
   classified entries, and the fastest stop in Qatar 2023 (`tests/test_retrieval_live.py`).

**Scope notes.** Each template carries a one-sentence `scope` that the answer prompt can quote:
- points are Grand Prix points only (sprints are not in the graph), so a season's points order is not
  always the official standings. In the graph, 1988 gives Prost 105 points and Senna 94, but Senna won that
  title under the dropped-scores rule;
- pit-stop times are **pit-lane** times;
- stops of 120 s or more (481 red-flag stops in 29 races) are left out. No recorded stop lies between
  109.3 s and 123.1 s, which is why the cut is there;
- qualifying data starts in 1994, Q3 times in 2006 and fastest laps in 2004;
- renamed teams are separate constructors.

---

## 3. Intent classification and entity extraction
*Owner: Member 1.*

Every number below comes from `python -m eval.intent_eval`, which writes the files in `eval/results/` named next to each number.

### 3.1 The intents

There are 11 labels (`nlu/intents.py`):
- the 9 question types answered by Cypher templates (section 2);
- `podium_prediction`, which goes to the MS1 model;
- `out_of_scope`, which gets a refusal.

Each label has a one-line description, 4–5 example questions and the entities it needs. Both classifiers are built from these. A test keeps the labels identical to the keys `retrieve()` looks templates up by.

The classifiers can also give two answers that are not labels:
- **`none`**: a follow-up that names no new question type, such as "And in 2021?" or "What about Norris?". The app keeps the previous intent and merges in the new entities.
- **`unsure`**: the app asks the user to rephrase.

### 3.2 The two classifiers

**Rule-based** (`nlu/rule_classifier.py`). It checks 13 keyword rules in a fixed order and the first match wins. The order is written above the rules with the reason for each, for example "prediction words come before result words, so *will he get a podium* is a prediction".

Some rules also use the entity types the message names, from `mentions()`. For example, a result word plus a Grand Prix and year gives `race_result`; a team with no driver gives `constructor_performance`. Its `raw` field records which rule decided and on which words.

**LLM-based** (`nlu/llm_classifier.py`). It calls `openai/gpt-oss-20b` on Groq with temperature 0 (the least random setting), low reasoning effort and a 20-second timeout. The prompt has three parts:
1. one line on what the data covers, and a rule that the question asked decides the label, not the names in it (added in 3.5);
2. every label with its description and two examples, plus `none` and `unsure`;
3. the message, then "Answer with exactly one label from this list and nothing else."

A reply that is not exactly a label becomes `unsure`. If the call fails for any reason (no key, timeout, rate limit), the rule classifier answers instead, marked `method: "rules_fallback"`. If the rules cannot run either (Neo4j is down, so the name tables cannot load), the answer is `unsure`, so a classification error never stops the app.

### 3.3 Labelled set and results

**The set** is `eval/intent_test_set.csv`: 66 questions, 6 per label.
- Each label has 4 different questions and 2 paraphrases of them.
- `out_of_scope` has 3 non-F1 questions and 3 about F1 data the graph does not hold (weather, a sprint race, the 2026 season).
- Tests check that no question repeats or contains one of the examples the classifiers are built from, and that none shares half its words with an example of its own intent. Five questions that only swapped the names in an example (such as "Who won the 2008 Brazilian Grand Prix?") were reworded this way; both classifiers answered them the same before and after.
- The questions were written before any rule was tuned to them, so some fall into keyword traps, for example "What was the fastest tyre change at the 2021 Bahrain GP?" (a pit-stop question that mentions tyres) and "Who won the 2022 FIFA World Cup?".

**Held-out check.** Member 2's 53 QA questions (`eval/qa_test_set.csv`) were also classified. Follow-ups are left out, because their gold intent is the previous turn's, which a classifier seeing one message cannot know. These questions were written separately. They count as truly held out only before the prompt fix in 3.5, because that fix was made after seeing misses in both sets. So the honest held-out result is the before-fix one: 48/50 for each classifier. The final review added three questions the check had wrongly skipped (emp-1 to emp-3: full questions whose answer is empty, such as "How many wins did Lando Norris have in 2015?"); both classifiers label all three correctly.

| Classifier | Labelled set (66) | Member 2's QA questions (53) | Asks to rephrase (labelled set) | Mean time per message |
|---|---|---|---|---|
| Rules | 48 (72.7%) | 51 (96.2%) | 18.2% | 0.07 s |
| LLM (gpt-oss-20b) | **64 (97.0%)** | 53 (100%); 48/50 (96%) before the 3.5 fix | 0% | 0.53 s |

The figures come from `intent_accuracy.csv` and `intent_held_out_accuracy.csv`. No LLM call fell back to the rules. Every reply is cached in `eval/cache/intent_llm/` on the machine that ran the evaluation, so a re-run there makes no new API call. The folder is git-ignored: a fresh clone calls the model once per question again, and the labels of the reported run are kept in `eval/results/intent_predictions.csv`.

The confusion matrices put the gold label on the rows and the predicted label on the columns:

![Rule classifier confusion matrix](../../eval/results/intent_confusion_rules.png)

*Figure 7. Rule classifier: 48 of 66 correct. Gold intent on the rows, predicted intent on the columns.*

![LLM classifier confusion matrix](../../eval/results/intent_confusion_llm.png)

*Figure 8. LLM classifier (gpt-oss-20b): 64 of 66 correct. Gold intent on the rows, predicted intent on the columns.*

**Where the rules fail** (18 of 66, all in `intent_predictions.csv` with the deciding rule):
- 5 of the 6 circuit questions came out `unsure`, because their wording ("Which country…", "last year … raced at", "Where can I find…") has no circuit keyword.
- Retirements worded as "drop out" and "not finish" became `driver_performance`, and "break down" became `unsure`.
- "fastest tyre change" hit the tyre (out-of-scope) rule.
- "Who won the 2022 FIFA World Cup?" and two other questions that name nobody became `unsure`. Before the code review they became `none`, which would have silently reused the previous intent; see 3.5.

The rules do much better on Member 2's QA questions (96%), whose wording is closer to the template names. In short, the rules are as good as their vocabulary.

**Where the LLM fails** (2 of 66):
- "Who scored more points in 2019, Leclerc or Vettel?" became `driver_performance` (gold: `head_to_head`), a pull towards `driver_performance` when drivers are named;
- "At Silverstone in 2019, who set the quickest lap of the race?" became `out_of_scope` (gold: `race_result`). The prompt lists "lap times" as data the graph lacks (3.5), and the model counted a race's fastest lap as one. It was not fixed, because the fix would be tuned on this test question.

### 3.4 Deployment decision

**Deployed: the LLM classifier** (`DEPLOYED = "llm"` in `nlu/classify.py`). It is 24 points more accurate on the labelled set and never asks the user to rephrase. On Member 2's QA questions both classifiers scored 48/50 before the 3.5 fix; the LLM now scores 53/53.

The cost is 0.5 s per message and one API call, about 1,000 input tokens (890 to 1,054 in the cached replies). The free plan's 1,000 requests a day and 8,000 tokens a minute are enough for a demo.

The rules stay in the system as the fallback. The decision rule was fixed before measuring: the higher accuracy wins, and a tie would go to the rules, since they need no API.

### 3.5 Improvement round (before and after)

**First prompt round: the label follows the question.**

**Issue.** On both sets, the LLM picked `driver_performance` for poles, teammate comparisons and circuit records whenever a driver was named. It also answered `race_result` for sprint races, which are not in the graph.

**Fix.** One line added to the prompt: choose the label by what is asked, not by which names appear, and treat questions about data the graph lacks (sprints, weather, tyres, lap times, money) as `out_of_scope` even when they name a real race. A test checks that the line is in the prompt.

| | Before | After |
|---|---|---|
| LLM, labelled set | 62/66 (93.9%) | 64/66 (97.0%) |
| LLM, held-out QA questions | 48/50 (96%) | 50/50 (100%) |

The fix corrected three labelled questions: cir-3 ("Who is the most successful driver at the Circuit Gilles Villeneuve?"), qua-5 ("How often did Senna qualify fastest in the 1988 season?") and oos-5 (the sprint race). It also introduced one new miss: qua-2 ("How many pole positions did Ayrton Senna get in 1988?") is now `driver_performance`. Both sets showed the error, so neither is fully independent of the fix; the after-numbers are best read as an upper estimate.

**Second prompt round: the brief's follow-ups.** The LLM answered `unsure` to the brief's own follow-up "How many points did he score in 2019?" in 5 of 5 calls. Its reasoning said why: "There's no previous context in this single message. So 'they' is ambiguous." One line was added to the prompt: the model sees only the latest message, the app keeps the previous question, and "he", "she" or "they" means that question's driver or team. It uses its own example, so the brief's sentence stays a fair test.

| 5 calls each | Before | After |
|---|---|---|
| "How many points did he score in 2019?" | `unsure` 5 | `driver_performance` 5 |
| "How many points did they score in 2021?" | `unsure` 5 | `constructor_performance` 5 |
| "Tell me something about F1" (should stay `unsure`) | `unsure` 4, `none` 1 | `unsure` 5 |
| "And in 2020?", "2021?", "What about Norris?" | `none` 5 each | `none` 5 each |

A second change, telling the model that a missing name is "not a reason for unsure", was tried and reverted. It turned "Tell me something about F1" into `none`, which would silently reuse the previous intent. After the round the totals were unchanged (64/66 and 50/50), but the misses moved: qua-2 (Senna's pole positions) was fixed, and res-6 (the quickest lap) became `out_of_scope`.

**Fixes from the code reviews.** Four code reviews of the extraction and the classifiers found the issues below. Each fix has a test that failed first. Rows 1 to 6 come from the first review. The fixes of the three later reviews (rows 7 to 23) changed no label on the labelled set, and the entities extracted for Member 2's 46 in-scope QA questions are identical before and after.

| # | Issue | Evidence | Fix | Result |
|---|---|---|---|---|
| 1 | A team name that is also a surname was read as the team | "Prost", "Stewart", "Hill" and 23 more | the name becomes the driver when the intent still needs a driver the message has not named | "How many wins did Prost have in 1989?" is Alain Prost; "Norris or Ricciardo at McLaren" keeps McLaren as the team |
| 2 | The rules read a question about a past podium as a prediction | "Can you tell me who was on the podium at …" | past-tense wording is excluded from the prediction rule | the question is no longer a prediction |
| 3 | A record question that names nobody became `none`, which would silently reuse the previous intent | "Who has the most wins in Formula 1 history?" | such a question is `unsure` | the user is asked to rephrase |
| 4 | The LLM classifier raised an error when Groq and Neo4j were both down | its failing test | the classifier no longer raises; with both down, the answer is `unsure` (section 3.2) | a classification error never stops the app |
| 5 | The evaluation did not record how many LLM answers were fallbacks | its failing test | the evaluation records them | 0 fallbacks in every run |
| 6 | The rules read the brief's follow-up as `unsure` | "How many points did he score in 2019?" | "he" or "she" with a record word is read as a driver question | `driver_performance` |
| 7 | A surname alone whose only drivers raced in other years was guessed | "How many points did Alonso score in 1990?" | the name is listed under `ambiguous` with its candidates | Fernando Alonso (2001-2024) is offered, so the user can say who they meant; a full name is still taken as written |
| 8 | A surname that is also another driver's first name was read as one driver only | "Lewis" is Jackie Lewis's surname (1961-62) and Lewis Hamilton's first name. With no year, "Lewis" was silently Jackie Lewis, so a follow-up about 2020 found no data | the name means either driver, narrowed by the years: with no year ("What about Lewis?") the app asks which one; in 2020 it is Lewis Hamilton, the only one racing | 14 surnames in the graph are affected (also Herbert, Warwick, Scott and others); the entities extracted for the 66 labelled and the 56 QA questions are identical before and after |
| 9 | A first name alone named nobody | "What about Max?" kept the cached driver: after a Hamilton question, Hamilton's 2018 again | a first name written with a capital after the message's first word is read as a name. The capital and the position keep everyday words out: "Will Leclerc finish …?" opens with "Will" (Will Stevens), and "max" in lower case is a word. Only the extractor reads first names; the rule classifier's `mentions` does not, so no label changed | the app asks which of the four drivers called Max is meant, and "How many points did Max score in 2021?" is Max Verstappen. Of the 122 test-set questions, one extracts differently: the labelled set's "Does Max have a shot at the podium in Zandvoort 2024?" now names Max Verstappen (that set scores labels only) |
| 10 | Everyday words were read as surnames on their own | "race pace … Leclerc or Sainz" found Carlos Pace | more such words (pace, speed, cross, force, hall and others) no longer match on their own | Leclerc and Sainz are compared; famous surnames such as Hunt and Hill still match |
| 11 | Some ranges lost their start year | "from 2000 until 2004"; "through" and "up to" between two years; "after 2015 and before 2020" | these wordings are read as ranges | a full range |
| 12 | A Grand Prix name followed by a range was split | "British Grand Prix 2014-2020" was read as the 2014 race plus a 2020 season | the range stays a range | no longer read as one race plus a season |
| 13 | An empty message reached the classifier | "" and "?" | an empty message is `unsure` | no API call |
| 14 | Two rule words were wrong | "championships" (plural) was not an F1 word; "earn" was out of scope in any sense | "championships" counts as an F1 word; "earn" is out of scope only as money ("how much … earn") | both read as meant |
| 15 | The held-out check skipped three questions | Member 2's "empty answer" questions emp-1 to emp-3 | the check now includes them | both classifiers label all three correctly (section 3.3) |
| 16 | A team name that is also a surname was read as the team even when only the driver raced in the message's years | "How many times did Hill retire in 1996?" gave the Embassy Hill team of 1975 | the name tables now hold each team's racing years, so teams are also narrowed by their own years; the rules use the same step | Damon Hill; "How many wins did Prost have in 1989?" is `driver_performance`; "McLaren in 2019" stays the team |
| 17 | A Grand Prix named without a year was dropped | "South African Grand Prix" even found a driver called South | the name means the circuits that held it; the British Grand Prix (Silverstone, Brands Hatch, Aintree) is narrowed by the message's years or asked about | "How many times has Hamilton won the Monaco Grand Prix?" gives Circuit de Monaco; "since 2000" gives Silverstone |
| 18 | Two small errors in the rules and the evaluation | "how much … learn" was read as a salary question; the evaluation stopped on a blank question | both fixed | "learn" is not a salary word; a blank question no longer stops the evaluation |
| 19 | A race the data does not hold would loop on "which race?" | "Who won the 2020 Monaco Grand Prix?" (cancelled that year), or "at Monaco in 2020" | the extractor returns `no_race: "2020 Monaco Grand Prix"` instead of asking for the race | the app says the knowledge graph has no such race (section 1.3) |
| 20 | A racing team named before the drivers was read as a driver | "Compare McLaren teammates Prost and Senna in 1989" asked "Did you mean Bruce McLaren?" | a team named before the drivers stays the team | no question about Bruce McLaren |
| 21 | Lists of years and some one-ended wordings were not read as ranges | "in 2014, 2015 and 2016"; "since the 2015 season", "till", "prior to" and "pre-2015" gave a single season | three or more years run from the first to the last; the others give one-ended ranges | ranges instead of a single season |
| 22 | The rules called "fastest lap time" out of scope | its failing test | "fastest lap time" is in scope; lap times in general are still out of scope | the LLM's res-6 miss was left alone, since changing the prompt for it would tune on a test question |
| 23 | A rate-limit wait was counted in the recorded time per message | its failing test | the wait is no longer counted | the mean time per message (section 3.3) leaves out rate-limit waits |

### 3.6 Entity extraction (brief 1.b)

`nlu/entities.py`, `extract_entities(message, intent)`, returns only the entities the message names, using Member 2's keys:
- `drivers` (in message order, two for head-to-head)
- `constructor`
- `circuit`
- `race` (`{id, name, year}`)
- `season`, `year_from`, `year_to`

It always also returns `missing` and `ambiguous`. The ids come from the graph, which is read once into name tables (`nlu/names.py`).

**Names**
- Names are compared after lower-casing, removing accents and replacing punctuation with spaces, so "perez", "PÉREZ" and "Pérez's" all find Sergio Pérez.
- Hand-written aliases cover common names the graph does not hold, such as "redbull", "merc", "interlagos", "spa", "cota" and "checo".
- Teams, circuits and full driver names are matched in one pass, longest name first, then surnames on their own. So "Red Bull Ring" is the circuit, not the team "Red Bull", and "Damon Hill" is the driver, not the team "Hill".
- Twenty-five surnames that are ordinary words (Driver, May, Brown, Pace, Speed, …) only match as a full name, so "Which driver won…" names nobody. The same goes for team names like "Era" and "March".

**Years**
- The rules turn "before 2020" into up to 2019, "since 2016" into 2016 onwards, and "between 2014 and 2021" or "2014–2021" into a range. One year alone becomes a season.

**Races**
- "2019 German Grand Prix", "German GP 2019" or "German Grand Prix in 2019" becomes race 1020.
- When the intent needs a race, a circuit plus one year also becomes a race: "Monza in 2021" is the 2021 Italian GP.

**Ambiguity**
- A shared surname (45 surnames are shared in the graph) is narrowed to the drivers who raced in the message's years. "Schumacher in 2021" is Mick.
- A surname that is also another driver's first name counts as either driver: "Lewis" is Jackie Lewis or Lewis Hamilton, narrowed by the years in the same way.
- A first name alone counts when it is written with a capital after the message's first word ("What about Max?"): all the drivers with that first name are candidates, narrowed by the years in the same way.
- If more than one driver is left, the name is reported in `ambiguous` with the candidates and their years, and the app asks the user to pick one. The same happens for a circuit with two races in one year: the Red Bull Ring in 2020 hosted both the Austrian and the Styrian GP.

**Missing entities and follow-ups**
- `missing` names what the intent still needs, such as `["race"]`, `["second driver"]` or `["race or driver"]`, so the app can ask for it. It looks at the one message only. After merging the cached entities, the app calls `still_missing(entities, intent)`, so "And in 2020?" does not ask for a driver the cache already holds.
- A pronoun ("he", "they") fills nothing: the app takes that entity from the previous turn. A follow-up like "And in 2021?" returns only `season: 2021`, and the cache keeps everything else.

**Check against retrieval.** Member 2's 46 in-scope QA questions include 2 prediction questions, which go to the model rather than to a Cypher template. Each of the other 44 was passed through `extract_entities` and then `retrieve`: 41 returned rows from the expected template, and the other 3 reported the ambiguous name to ask about. None ran a wrong template. The ambiguous ones were "Hamilton", "Schumacher" and "Verstappen" without a year. So the keys match the template parameters.

---

## 4. LLM comparison
*Owner: Member 3.*

Three free Groq models got the identical prompt and the identical rows: the gold rows of
`eval/results/qa_gold.json`, so this measures the answer step alone. Each of the 41 questions with rows was
asked in 4 prompts (zero- and few-shot, task v1 and v2; section 8): 164 answers per model. The run was on 2026-12-06,
with 594 API calls and no API error. Full tables are in `eval/results/llm_report.md`, every prompt and
answer in `eval/results/llm_responses.jsonl`, and the commands in the README.

**Metrics** (`llm/metrics.py`):
- **correctness:** the share of the values the question asks for that the answer states. The values
  per question are in `eval/llm_answer_key.json`; a test checks that each one is in the gold rows.
- **faithfulness:** 1 when the answer has no number and no F1 name missing from the context, else 0.
- **out-of-scope refusal:** each of the 7 out-of-scope questions sent to the model with no rows, as if
  the classifier had missed it. In the app no model is called: all 84 out-of-scope turns got the fixed
  refusal, and all 36 empty results got "The knowledge graph has no data for that question.".
- **explanation fidelity:** Member 2's prompt for the 6 cases of section 6.4, sent unchanged.
  - recall@3 is the share of the 3 largest contributions the text names.
  - precision is the share of named features that are among the listed pushes.
  - causal counts texts the word-list hint flags.

| Model (Groq, free) | Correctness: app prompt / all 4 | Faithfulness: app prompt / all 4 | Out-of-scope refused | Explanation recall@3 / precision / causal | Latency (s) | Tokens in / out |
|---|---|---|---|---|---|---|
| `openai/gpt-oss-20b` (21B, mixture of experts) | 0.988 / 0.988 | 1.0 / 1.0 (0 of 164 unfaithful) | 28 of 28 | 1.0 / 0.76 / 0 of 6 | 0.72 | 1159 / 120 |
| `qwen/qwen3.8-27b` (27B) | 1.0 / 0.985 | 1.0 / 0.982 (3 of 164) | 28 of 28 | 0.94 / 0.96 / 1 of 6 | 5.75 | 1207 / 67 |
| `openai/gpt-oss-120b` (117B, mixture of experts) | 0.988 / 0.948 | 1.0 / 0.994 (1 of 164) | 28 of 28 | 1.0 / 0.90 / 1 of 6 | 1.56 | 1159 / 117 |

"App prompt" is zero-shot v2 (section 8). Latency and tokens are means per question-answering call over all
4 prompts. None of the 18 explanations had a figure that is not in the prompt. A "mixture of experts" model
runs only part of its weights for each token; the size is its total number of weights.

**Deployed model: `openai/gpt-oss-20b`.**
- It was the only model with no unfaithful answer in 164.
- It ties for the best correctness over all prompts.
- It is the fastest.
- No explanation of its was flagged as causal.
- It is also `prediction/explain.py`'s default and the intent classifier's model, so the app needs one model.

Qwen scored best on the app prompt alone, but it added figures of its own in 3 answers and was the slowest
(12.9 s a call with the few-shot prompt). The two flagged explanations say the probability goes up "because
he is starting from grid position 1"; the raters decide on the sheet (section 5).

**What went wrong** (20 of 492 written answers; `eval/results/llm_scored_qa.csv`):
- **One question caused 7 of the 16 misreads.** For "How many poles did Max Verstappen take in 2023?" the
  row holds both 13 (fastest in qualifying) and 12 (started from pole), and the answer gave only one.
- **gpt-oss-120b ignored the context 7 times, all with the few-shot prompt.** It replied, for example,
  "I'm ready to help—just let me know your question!".
- **Qwen added figures 3 times.** It summed 7 "Power Unit" and 5 "Engine" retirements into "12 engine-related
  failures", and counted "the other 17 drivers".

---

## 5. Qualitative sheet
*Owner: Member 3.*

`python -m eval.llm_qual_sheet` writes `eval/results/llm_qualitative_sheet.csv` (opens in
Excel). It holds the 40 items this report fixes:
- the first 4 `normal` questions of each of the 9 retrieval intents in `eval/qa_test_set.csv`;
- `oos-1` to `oos-4`.

The brief asks for 4 questions per intent, 40 in total. That is 10 intents: the 9 question types and
out-of-scope. Podium prediction is left out because no model writes a grounded answer for it (the
prediction view opens instead); its explanations are checked in section 6.4.

Each item shows the answer of all three compared models, written with the app's prompt (zero-shot, v2, section 8), so the
sheet has 120 answers. For the out-of-scope items the sheet shows what each model wrote when the question
reached it with no rows; in the app the refusal is a fixed text. The sheet also lists the 6 podium
explanations as items 41 to 46 (rows 121 to 138). They are outside the brief's 40 items and were **not
rated**: their causal wording is checked in section 6.4 (the word list, then a reading of each flagged
sentence) and by the `heuristic_causal` column.

Two raters scored every answer on their own:

| Fluency | Meaning |
|---|---|
| 5 | reads like a fluent analyst wrote it |
| 4 | minor awkwardness |
| 3 | understandable but clumsy or repetitive |
| 2 | hard to follow |
| 1 | broken, or not an answer |

**Causal language (Y/N):** Y when the text presents a correlation or a model input as a cause, for example
"won because of his grid slot" or "the team's form caused the podium"; otherwise N. The column
`heuristic_causal` is the word-list hint from `llm/metrics.py`. It only points the raters at a sentence;
they make the call.

**How the rating was done.**
- Two team members rated by hand, each on their own spreadsheet form holding the 120 answers. They did not see
  each other's form until both were finished.
- **The raters were blind to the model.** The forms hid the model names and shuffled the three answers of each
  item (a fixed random seed). Each answer kept a hidden row number, which put its scores back on the right
  row of `eval/results/llm_qualitative_sheet.csv`.
- A blank causal cell counts as N.
- Both raters scored all 120 answers. `python -m eval.llm_ratings` computes the figures below from the sheet.

| Model (Groq) | Mean fluency, rater 1 | Mean fluency, rater 2 | Mean of both | Causal Y, rater 1 | Causal Y, rater 2 |
|---|---|---|---|---|---|
| `openai/gpt-oss-120b` | 4.42 | 4.50 | 4.46 | 0 | 2 |
| `qwen/qwen3.8-27b` | 4.22 | 4.60 | 4.41 | 1 | 1 |
| `openai/gpt-oss-20b` (deployed) | 3.62 | 3.77 | 3.70 | 0 | 0 |

Each mean is over the model's 40 answers.

**Agreement between the raters.**
- **Fluency, exact:** the same score on 72 of 120 answers (60%).
- **Fluency, close:** never more than one point apart (120 of 120).
- **Fluency, weighted kappa: 0.61.** Cohen's kappa measures agreement beyond what two raters would reach by
  chance: 1 is perfect, 0 is no better than chance. "Quadratic weights" make a 4-versus-5 disagreement count
  much less than a 1-versus-5 one, which suits a 1-5 scale. On the usual reading (Landis and Koch), 0.61-0.80
  is "substantial" agreement, so 0.61 sits at the lower edge of that band.
- **Causal flag:** the same flag on 118 of 120 answers.

**What the scores show.**
- **The deployed model reads least fluently.** gpt-oss-20b often pastes the scope note verbatim after a short
  answer. Its con-2 answer is the only answer either rater scored 2 (both did): "Ferrari scored 504.0 points
  in 2019. Grand Prix entries 1950-2024 (no sprints). Reliability is the share of entries that were
  classified ...". It stays deployed for faithfulness and correctness (section 4). Fluency is the price.
- **Out-of-scope items (37-40):** the three models answered these with no rows. Qwen's refusals read best
  (mean 4.5); both gpt-oss models averaged 3.75. In the app these questions get the fixed refusal text and no
  model is called.
- **Causal language is rare: 3 answers flagged out of 120.**
  - Both raters flagged one Qwen answer (qual-3): "he actually started from pole position in 12 of those
    races, indicating that a grid penalty moved him back on one occasion". The rows give the two counts but
    not the reason.
  - Rater 2 alone flagged two gpt-oss-120b retirement answers (ret-1, ret-2). They say the retirements were
    "caused by" an accident or a collision. The status column does record why a car stopped, so this is a
    borderline reading. These two answers are the only causal-flag disagreements.

---

## 6. Podium prediction and its explanation
*Owner: Member 2.*

### 6.1 Input
- **Manual mode:** the input type, valid range (justified from the data), unit, help text and default of all
  19 features are in `docs/report/prediction_input.md`. Each range is the observed 2003-2024 range of the
  pre-race table. `input_problems(values)` gives the form's messages (missing, outside the range, not a
  whole number), the form (Member 4) shows them and returns no probability, and `predict` refuses the
  same rows itself.
- **Chat mode:** `prefill(driver_id, race_id, given)` returns the 19 values and, for each, its source:
  - `user`: typed in the message;
  - `table`: this driver's pre-race value for that race;
  - `median`: the training median, used when there is no row or the row has a blank.

  Details typed in the message ("starting from P5", "qualified 3rd", "from the pit lane") are read by
  `prediction/given.py` into `given`, so they appear as `user` values.

  `table` and `median` values are defaults the user did not type, so the app shows them in gray.

### 6.2 Prediction
`prediction/predict.py` loads `models/ms1_bundle.joblib` and never fits a model:
- it keeps MS1's preprocessing (fill blanks with training medians, then standardise);
- it scores the row with MS1's checked scoring function;
- it returns the probability and the class at MS1's threshold (podium when the probability is at least 0.171);
- it gives the actual finish from the pre-race table, or from the graph for a race before 2003 (it is only
  displayed, never used as a feature).

The tests reproduce MS1's printed numbers:
- Norris, 2024 Abu Dhabi: 0.691;
- Doohan, same race: 0.005;
- Norris with no qualifying values: 0.330;
- Verstappen, 2023 Belgium: 0.76.

**SHAP** (a method that splits the model's output into one contribution per feature) runs live with MS1's
setup: a linear explainer over the 6,804 training rows. Its base value is -3.91 **log-odds** (log of
p / (1 - p)), and its sum for Verstappen is +5.09. **LIME** (a local approximation that fits a simple model
around one row) uses MS1's setup and reproduces R2 0.47 (how well its simple model fits, where 1 is a perfect fit) and a local prediction of 0.22. That is far from the
model's 0.76, so the explanation quotes SHAP's numbers.

### 6.3 Explanation
`prediction/explain.py` builds a three-part prompt:
- **Persona:** a Formula 1 data analyst speaking to fans who are not technical.
- **Context:**
  - the 19 feature values with their labels, each marked when it is a default (training median, not known
    for this driver) or a value given by the user;
  - the three strongest pushes up and down;
  - MS1's global SHAP order (Grid position 0.68, Qualifying position 0.52, ...);
  - pre-race facts from the graph.
- **Task:** use only the context; say what pushed the probability up and down and roughly by how much; plain
  words; never present a contribution as a cause ("the model relies on ...").

**"Roughly how much"** is said with one number per push: the probability the model would give without it,
`sigmoid(log-odds - contribution)`, where the sigmoid turns log-odds back into a probability. For this linear model that is exactly the probability with that feature
set to its training average (checked by a test).

**The pre-race facts** come from three templates that filter `race.date < target.date` inside the query:
- the driver's earlier record at this circuit;
- the driver's results earlier this season;
- the team's reliability earlier this season.

A test checks them against MS1's leakage-safe table. For every driver in the 2024 Abu Dhabi and the 2023
Belgian Grands Prix, the graph's podium rate at the circuit before the race equals MS1's
`circuit_podium_rate`.

**When the call fails** (no key, an API error or an empty reply), the screen shows only "API connection
error". The explanation is then read straight from the numbers. The turn log keeps the error's detail.

### 6.4 Explanation cases
Six driver-and-race cases, run by `python -m eval.explanation_cases` with `openai/gpt-oss-20b`; full prompts
and texts are in `eval/results/explanation_cases.json`. All six texts were written by the model (no API
error). The script flags the words "because", "cause", "due to", "led to", "results in" and "thanks to". It
flagged one text, case 5: "classifying him as 'no podium' because the probability is below 17.1%". On
reading, that sentence states the threshold rule; it does not present a feature as a cause of the result.
So a word list over-flags, and the qualitative sheet's human raters make the final call.

| Case | Driver, race | Probability | Predicted | Actual | Strongest push up (probability without it) | Strongest push down (without it) | Tokens in/out |
|---|---|---|---|---|---|---|---|
| 1 | Lando Norris, 2024 Abu Dhabi GP | 0.691 | podium | P1 | Grid position = 1 (36.2%) | Team retirement rate, last 10 races = 0 (74.9%) | 1261/262 |
| 2 | Jack Doohan, 2024 Abu Dhabi GP | 0.005 | no podium | P15 | Rookie (first race) = 1 (0.1%) | Qualifying position = 20 (1.3%) | 1204/287 |
| 3 | Max Verstappen, 2023 Belgian GP | 0.765 | podium | P1 | Driver podium rate, last 10 races = 1 (50.5%) | Team podiums per race, last 10 races = 1.5 (83.3%) | 1272/348 |
| 4 | Lando Norris, 2024 Miami GP | 0.333 | podium | P1 | Grid position = 5 (17.9%) | Team retirement rate, last 10 races = 0.1 (37.1%) | 1262/231 |
| 5 | Charles Leclerc, 2024 Abu Dhabi GP | 0.065 | no podium | P3 | Team average best finish, last 10 races = 2.6 (3.1%) | Grid position = 19 (16.4%) | 1256/334 |
| 6 | Max Verstappen, 2024 Australian GP | 0.868 | podium | P19 | Grid position = 1 (62.6%) | Team podiums per race, last 10 races = 1.2 (90.1%) | 1261/325 |

Cases 5 and 6 are misses of the model, not of the explanation:
- **Leclerc (case 5)** started from 19th and still finished third.
- **Verstappen (case 6)** started from pole and finished 19th; he retired, which the pre-race features
  cannot see.

Cases 1, 3 and 6 show a pattern worth knowing. A team retirement rate of 0, or a high team podium rate,
pushes the probability *down*. The team-form features overlap, so this linear model splits their weight with
opposite signs. These pushes describe what the model relies on; they are not facts about racing.

---

## 7. Error analysis
*Owner: Member 2.*

**Method** (`eval/error_analysis.py`, tested by `tests/test_retrieval_error_analysis.py`). Each failed
question is counted once, at the first pipeline stage that went wrong:
1. **intent:** the wrong intent, or an out-of-scope question answered;
2. **entity:** a wrong or missing entity, or an ambiguous name not asked about;
3. **query:** the right intent and entities, but another template ran;
4. **misread:** the right rows, but a wrong number or name in the answer;
5. **hallucination:** a count or name not in the rows.

**The run.** `python -m eval.llm_qa_runs` sent the 56 questions of `eval/qa_test_set.csv`, in order, through
the whole system, the same code the app runs:
- the deployed intent classifier;
- the entity extractor;
- the app's session rules (entity cache, follow-ups, clarifying questions);
- the Cypher templates;
- each of the three compared models with the app's prompt (zero-shot, v2).

It ran on 2026-12-07 and wrote `eval/results/qa_runs.csv`: 168 runs, 56 questions × 3 models.
- Every intent came from the LLM classifier (no rule fallback), and no answer call failed.
- The 3 follow-ups took their missing entities from the session's cache.
- The out-of-scope question between them (fol-4) left the cache as it was.

`python -m eval.error_analysis` then wrote `eval/results/error_analysis.csv`.

| What the system did (per model) | Questions |
|---|---|
| Answered by the model from retrieved rows | 41 (38 normal, 3 follow-ups) |
| Fixed refusal, no retrieval (out of scope) | 7 |
| Asked which driver was meant (ambiguous name) | 3 (Hamilton, Schumacher, Verstappen) |
| "The knowledge graph has no data for that question.", no model call | 3 |
| Routed to the prediction view | 2 |

| First failing stage | gpt-oss-20b | qwen3.8-27b | gpt-oss-120b | Total |
|---|---|---|---|---|
| intent | 0 | 0 | 0 | 0 |
| entity | 0 | 0 | 0 | 0 |
| query | 0 | 0 | 0 | 0 |
| misread | 1 | 0 | 1 | 2 |
| hallucination | 0 | 0 | 0 | 0 |
| **Handled correctly** | **55 of 56** | **56 of 56** | **55 of 56** | 166 of 168 |

**Examples from the final run** (`eval/results/error_analysis.csv`).
- **intent (0):** all 56 labels were right, including the 7 out-of-scope questions and the 2 predictions.
- **entity (0):**
  - The three ambiguous names were asked about, not guessed.
  - The follow-ups got the right driver and season from the cache: fol-2 "And in 2022?" kept Norris;
    fol-3 "What about Ricciardo?" kept 2022; fol-5 "How many podiums did he get in 2019?" kept Ricciardo
    after an out-of-scope question.
- **query (0):** every question with the right intent and entities ran its expected template. This includes
  qual-5, "Who started on pole at Silverstone in 2023?". There the extractor turns the circuit and the year
  into the race itself. `error_analysis.same_entities` counts that as the same race the gold row writes as
  a circuit and a year.
- **misread (2 runs, both on qual-3):** "How many poles did Max Verstappen take in 2023?" The row holds both
  `fastest_in_qualifying` 13 and `started_from_pole` 12. The answer key asks for both values, because the
  question does not say which "pole" it means.
  - gpt-oss-20b answered "Max Verstappen took 13 poles in 2023." It gave only one of the two values.
  - gpt-oss-120b answered "Max Verstappen started from pole twelve times in the 2023 season." It gave the
    other value only.
  - Qwen gave both, and both raters flagged its added reason as causal (section 5).
  - This is the same question that caused 7 of the 16 misreads in the comparison on the gold rows
    (section 4).
- **hallucination (0):** every one of the 123 model answers was faithful: no count or name outside the rows.

**Examples from the other evaluations.** In the final run only the misread stage failed. For the other
stages, the examples below come from the team's other evaluations. Each names its source.
- **intent.** *Source: Member 1's labelled set, classified by the deployed LLM classifier (section 3.3,
  `eval/results/intent_predictions.csv`).* It missed 2 of the 66 questions:
  - h2h-4, "Who scored more points in 2019, Leclerc or Vettel?", became `driver_performance` (gold:
    `head_to_head`). That intent runs `driver_record` for the first driver named, so the two drivers would
    not be compared.
  - res-6, "At Silverstone in 2019, who set the quickest lap of the race?", became `out_of_scope` (gold:
    `race_result`). The user would get the refusal, although the graph holds fastest laps from 2004.
- **entity.** *Source: a replay of the QA set with the first version of the whole-pipeline run, made before
  the session rules existed (gold intents, the real extractor, no model calls).* That version filled every
  slot a question did not name from the question before it. 44 of the 46 in-scope questions got entities
  that differ from the gold ones. For example, con-1, "How reliable was Williams between 2014 and 2021?",
  inherited driver 1 and circuit 9 from the Hamilton question before it. With the app's rule (a complete new
  question replaces the cache; only a follow-up merges into it), the count is 0 of 46 (section 9).
- **query.** None was seen in any run. The final run (168 runs) ran no wrong template, and neither did the
  extraction check of section 3.6 (44 questions passed through `extract_entities` and `retrieve`). The
  comparison of section 4 uses the gold rows, so it cannot show one.
- **hallucination.** *Source: the comparison on the gold rows (section 4, `eval/results/llm_scored_qa.csv`).*
  3 of the 492 written answers, all from Qwen with the few-shot prompt:
  - ret-4, "How many engine failures did McLaren have between 2015 and 2017?" The rows list "Power Unit (7)"
    and "Engine (5)" among McLaren's reasons. Qwen answered "McLaren recorded 12 engine-related failures
    between 2015 and 2017, comprising 7 "Power Unit" and 5 "Engine" retirements out of 119 starts." The 12
    is a sum that is not in the rows. It wrote the same sum with the v2 prompt.
  - pit-2, "How many pit stops did each driver make at the 2021 British Grand Prix?": Qwen wrote "the other
    17 drivers", a count that is not in the rows.

**What this does and does not show.** The set is small and was written by the team. Its questions are close
to the template names: the deployed classifier scored 64 of 66 on Member 1's labelled set (section 3),
against 56 of 56 here. A failure at the misread stage is the one that remains. One template returns a
summary row, and the model must pick the right column for the sub-question (section 10).

---

## 8. Before-and-after
*Owner: Member 3 (with Member 1 for entity extraction).*

Same three models, same 41 questions and rows; only
the prompt changes (`llm/prompts.py`).

**Zero-shot vs few-shot.** The few-shot prompt adds 3 worked examples with real rows that are not test
questions. Each example shows one rule: a partial answer, a share given as a percentage, and a points
leader who is not necessarily the champion.

| Mean of 3 models | Correctness | Faithfulness | Input tokens |
|---|---|---|---|
| zero-shot, v1 | 0.985 | 0.992 | 623 |
| few-shot, v1 | 0.953 | 0.984 | 1508 |
| zero-shot, v2 | 0.992 | 1.0 | 842 |
| few-shot, v2 | 0.965 | 0.992 | 1727 |

Few-shot did not help on this set:
- **gpt-oss-20b** was unchanged (0.988 correct, 1.0 faithful in both styles).
- **Qwen** lost faithfulness (1.0 to 0.951 with v1).
- **gpt-oss-120b** lost correctness (0.988 to 0.89 with v1), because 7 of its 82 few-shot answers ignored
  the context.
- **The cost** was about 850-960 more input tokens per call, and Qwen's mean latency went from 0.5 s to 5.8 s.

So the app uses zero-shot. The examples still help on wording, which the qualitative sheet can show.

**Before (v1) and after (v2).** The weakest metric on the v1 task, over all models and styles, was
**correctness, 0.969**. v2 keeps v1's rules and adds the rules aimed at the failures of a first run on
2026-12-05:
- no outside knowledge, even when the model is sure;
- copy numbers and names exactly, accents included;
- no derived totals, counts or rankings;
- answer the part the rows cover and say what is missing;
- one scope sentence.

With v2, correctness rose to **0.979** and faithfulness from 0.988 to 0.996. The largest change was
gpt-oss-120b with few-shot (0.89 to 0.927). Qwen's zero-shot correctness went from 0.98 to 1.0. Output
length moved little: down 11-18 tokens for gpt-oss-120b, up 7-16 for the others. The app uses **zero-shot
v2**. The next fix the data points to is the "poles" question (section 4): one more rule, "when two columns
can answer the question, give both", or one pole column from the template.

**How the scores were checked.** Reading the failures before writing this section showed that some were
metric errors, so these were fixed and the run was rescored without new API calls:
- "twenty-three" was read as 20 and 3;
- "accidents" did not match the key's "Accident";
- an explanation's "about 36%" did not match 36.2%, although Member 2's prompt asks for rounded figures;
- "Monaco Grand Prix" was not accepted for the Circuit de Monaco.

The answer key for sea-1 ("Which drivers changed teams?") also dropped the count 4, which the question does
not ask for. Each fix has a test.

---

## 9. Improvements
*Member 1's part* (details, with before-and-after tables, in section 3.5):

| Issue | Evidence | Fix and result |
|---|---|---|
| The LLM classifier picked `driver_performance` whenever a driver was named, and `race_result` for sprint races | 62 of 66 on the labelled set, 48 of 50 on the held-out QA questions | one prompt line: the label follows what is asked, and F1 data the graph lacks (sprints, weather, tyres, lap times, money) is out of scope. After: 64 of 66 and 50 of 50 |
| The brief's own follow-up "How many points did he score in 2019?" came back `unsure` | 5 of 5 calls; the model's reasoning said the message alone had "no previous context" | one prompt line: the app keeps the previous question, and "he", "she" or "they" means its driver or team. After: `driver_performance` in 5 of 5 |
| A first name that is another driver's surname was taken as that driver | "How many points did Lewis score in 2020?" gave Jackie Lewis (1961-62); with no year, "What about Lewis?" after a 2020 question still did, and found no data | first, a surname whose drivers all raced in other years became a question; then, after the code review, a surname that is also a first name means either driver: no year asks "Jackie Lewis or Lewis Hamilton?", 2020 gives Lewis Hamilton |
| A first name alone named nobody | "What about Max?" after "How many points did Lewis Hamilton score in 2018?" answered with Hamilton's 2018 again (live graph) | a capitalised first name after the first word is read as a name: the app asks which Max, and Max Verstappen gives 249.0 points for 2018 |
| A race the data does not hold would loop on "which race?" | "Who won the 2020 Monaco Grand Prix?" (cancelled that year) | the extractor returns `no_race`, and the app says the knowledge graph has no such race |

*Member 2's part:*

| Issue | Evidence | Fix and result |
|---|---|---|
| "Poles" counted as qualifying P1 overcounts official poles after grid penalties | Verstappen 2023: 13 qualifying P1s, 12 starts from pole | `driver_qualifying` returns both columns and its scope note explains the difference |
| An aggregation with no matching rows returns a row of zeros, which would hide "no data" | for 2026, `RETURN count(race) AS races` gives `[{races: 0}]`, while `RETURN s.year AS season, count(race) AS races` gives `[]` | every aggregation is grouped by an entity, so no data means no rows; the retirement templates group by status first, so "0 retirements" (Hamilton 2019) is still a real row |
| Red-flag periods are recorded as pit stops of up to 51 minutes | 481 stops over 120 s in 29 races; none between 109.3 s and 123.1 s | pit-stop figures leave out stops of 120 s or more, stated in the scope note |
| With the database down, every question waited for the driver's default 30 s of retries | about 43 s before a failure | retries capped at 5 s; the live tests now skip in about 14 s |
| A renamed team (Racing Point to Aston Martin) is a separate constructor, so `team_changes` counted it as a move, like MS2's query 5 did | 2020 to 2021 gave 6 "changes", 2 of them renames; 2023 to 2024 gave 5, all renames, where the real answer is none | a move from a team that stopped to a team that started in the same season is listed as a renamed team and not counted: 2020 to 2021 now gives 4 changes plus 2 renames, and 2023 to 2024 gives 0 plus 5 |
| The explanation prompt listed median defaults like real values, so a pair outside the pre-race table could be described with numbers nobody knows | `build_prompt` showed every value the same way | each default is marked "not known for this driver" and the task forbids describing it as a fact; Doohan, a rookie with no form yet, has 5 such values |
| Nine small edge cases found by the final code review | each reproduced by a failing test first | all fixed: a driver's wins and podiums count once per race (Farina had two podium results in the 1955 Argentine GP: one podium); the pit-stop average is the whole race's (Qatar 2023: 2.7 stops per starter, also with a driver filter); ids sent as text become numbers; a one-year range counts as a season; `predict` refuses out-of-range or fractional values with the form's messages; a race before 2003 gets its actual finish from the graph (Senna, 1990 United States GP: P1); the write-refusal test checks the exact error code |
| A failed explanation call left no trace of its cause | one failure while running the explanation cases | the screen still shows only "API connection error", but the turn log keeps the error detail; the evaluation script spaces its calls 15 s apart because six back-to-back calls need about 9,000 tokens against the free plan's 8,000 per minute |
| Two gaps in the error analysis, found by a code review | with Neo4j stopped it ended in a traceback at qual-5 (the race lookup needs the graph); a driver question whose run sent a race id, which `driver_record` ignores, counted as the same entities as the gold circuit and year | it checks Neo4j first and says it is needed; a circuit and a year are read as a race only for an intent that needs a race (tests first). The rerun gives the same table: 2 misreads, nothing else |

*Member 3's part:*

| Issue | Evidence | Fix and result |
|---|---|---|
| Free model names disappear | on 2026-12-05 Groq no longer served llama-3.1-8b, qwen3-32b or llama-3.3-70b (HTTP 404) | the models live in one list (`llm/config.py`), and `python -m llm.check_models` pings each one before a run |
| Reasoning models returned no answer | a reasoning model spent its whole 400-token limit thinking (finish reason "length") and sent empty text | a token limit and reasoning effort per model; an empty reply counts as a failed call, so the user sees "API connection error" and the rows read out |
| A daily quota was retried like a per-minute limit | OpenRouter's free tier allows about 50 requests a day; retries of that 429 (the HTTP code for "too many requests") spent the rest of it | a daily-quota 429 is not retried, the evaluation stops after 3 errors in a row, and a rerun continues from the cache |
| A typo in a model id could be billed | an OpenRouter id without ":free" is a paid model | any non-free model is refused before a request is sent (tested) |
| Correctness counted every column | "How many podiums did Leclerc get in 2022?" lost points for not repeating his starts and points | an answer key per question (`eval/llm_answer_key.json`, checked against the gold rows by a test); repeating the whole row is reported apart, as coverage |
| The faithfulness check flagged figures that are not facts | list numbering ("1."), "the two teammates", and the "three" in the column `top_three_by_points` | these are no longer read as figures; each case has a test |
| The causal-language hint flagged denials and threshold rules | "it does not claim they cause a podium"; "no podium because the probability is below 17.1%" (also seen in section 6.4) | negated phrases and "because" before a threshold are skipped; the raters still decide |
| Explanation fidelity confused a driver's and a team's feature | "retirement rate in the last 10 races" matched both | features are found by their labels in `models/feature_specs.json` and by paraphrases specific to one feature |

*Member 4's part:*

| Issue | Evidence | Fix and result |
|---|---|---|
| Before the session logic, the whole-pipeline run filled every slot a question did not name from the question before it | Replayed with the gold intents and the real extractor (no model calls), 44 of the 46 in-scope questions got entities that differ from the gold ones. For example, "How reliable was Williams between 2014 and 2021?" inherited driver 1 and circuit 9 from the Hamilton question before it. | Only a follow-up merges into the cache; a complete new question replaces it. Replayed again: 0 of 46. In the real run (section 7): 0 entity failures, and the 3 follow-ups right |
| The chat's switch to the prediction view did not hold | With `st.tabs` set from code, pressing Predict brought back the Chat tab. A segmented control did the same in 1 of 3 runs; the log showed the Predict press never ran | the open view is a plain session value, set by two buttons and by the chat. 3 of 3 runs kept the view, and a manual switch kept the form's values |
| After a failed call, the rows read out lost their layout | with no key, the "Scope:" line was drawn inside the last row of the list | each line of an answer is kept apart on screen (the text itself is unchanged) |
| The log of a prediction lacked fields the brief lists | a check of `logs/turns.jsonl` after the smoke test: no intent, entities, template, Cypher or rows on prediction lines | a prediction line now holds the intent, the driver and race, and the graph facts' templates, Cypher and rows (test first) |
| The error analysis counted one correct question as an entity failure | qual-5: the gold row writes Silverstone and 2023, and the extractor writes that race's id | `same_entities` treats a circuit plus one year as the race it names (test first) |
| The display of the prediction form | fractions were shown with every digit, e.g. 0.40462626517348 | three decimals on screen; the stored value is not rounded (the probability is unchanged, 33.3%) |
| A code review found follow-ups answered with the wrong entities | on the live graph: "What about Verstappen?" → Max still queried Lewis Hamilton; "How many points did Verstapen score in 2021?" (misspelt) got Hamilton's 2021; "And at the 2019 German Grand Prix?" after a 2018 question kept 2018; "What about Ferrari?" after a Leclerc retirements question answered about Leclerc again | the pick replaces the cached driver (or joins the other driver of a head-to-head); a missing entity makes a follow-up only with "he"/"they" or an opening such as "and" or "what about"; a named race drops the cached circuit and years, and a driver's or team's record takes the race's circuit and season; for retirements, a driver and a team are one slot. Each fix has a test that failed first, and the 56 QA questions give the same results before and after |
| Smaller gaps from the same review | the "Las Vegas Street Circuit" button matched both Las Vegas circuits; a reply "Max Verstappen" given its own intent dropped the waiting question's 2019; a database failure lost the waiting "which one?" question; with Groq and Neo4j both down the user was asked to rephrase; the trace called the race built from the cached circuit and a new year "cache" | a full name picks its candidate first; a reply labelled `none`, `unsure` or the waiting intent continues the question; the waiting question survives a database failure; the database message replaces "rephrase"; a third source in the trace, "cache and this message" |

---

## 10. Remaining limitations
*Member 1's part:*
- **The LLM still over-uses `driver_performance`** when drivers are named (h2h-4 of the labelled set), and it
  reads "lap" as data the graph lacks even for a race's fastest lap (res-6).
- **"They" is read as a team** (`constructor_performance`). If the previous question was about a driver, the
  user has to say "he" or the name.
- **The rule classifier depends on its vocabulary.** It fails on unseen wording such as "Where can I
  find…" or "break down", and on non-F1 questions that use F1 words ("Who won the 2022 FIFA World Cup?").
- **Entities need a surname or a full name.**
  - A first name alone is read only when written with a capital after the first word: "what about max?" in
    lower case, "Max" as the opening word, and a two-part first name are not. A country used as a place
    ("Australia in 2024") is not matched either.
  - Nicknames such as "US GP" are not known.
  - A few range wordings ("the 2010s", "2019-20") keep only one end.
- **The fallback rules have known traps.**
  - "Ferrari against Mercedes" becomes `head_to_head`, which needs two drivers.
  - A driver's record at a circuit over several years becomes `race_result`.
  - The deployed LLM handles both; the rules answer only when Groq fails.
- **No embeddings are used**, so the brief's rule against "out of scope by similarity alone" does not apply.
  Out of scope comes from explicit rules or from the model reading the label descriptions.
- **The labelled set is small** (6 questions per label): one question is 1.5 points of accuracy.

*Member 2's part:*
- **The graph has no sprints, standings, lap times, tyres or weather.** Points are Grand Prix points, so
  "points leader" is not always the champion. Such questions are refused, or answered with that scope stated.
- **One template per set of entities returns a summary.** The language model must pick the right column for
  the sub-question, which can fail at the "misread" stage.
- **Some sprint-weekend grids are not explained.** On 2021-2024 sprint weekends the grid can come from the
  sprint (e.g. Monza 2021: Bottas qualified 1st and started 19th), and the graph cannot say why.
- **Pairs outside the pre-race table get median defaults.** A driver and race before 2003, or a non-starter,
  gets a prediction from medians, which says little about that driver. The app shows every such value in gray.
- **Renames are detected by a rule.** A rename is spotted only when one team stops and the other starts in the
  same season, so a team that changes its name mid-way through a season would not be caught.
- **The prediction only sees pre-race features.** It cannot know about retirements or penalties (cases 5
  and 6).
- **The free Groq plan is limited and sometimes slow.** Its 8,000 tokens per minute limit how many
  explanations can run back to back, and single calls sometimes took about 22 s for no cause we could find.

*Member 3's part:*
- **The scores match strings.** Correctness looks for the answer key's values in the text, so a right
  answer in other words ("he never retired" for 0) can score lower. The qualitative sheet's raters
  complement it.
- **Faithfulness knows only F1 names and figures.** It flags a number or an F1 name (driver, team, circuit,
  Grand Prix) that is not in the context. Any other invented word, such as a wrong country, is not caught.
- **The comparison runs on the gold rows.** It measures the answer step with the right template's rows.
  The whole pipeline is measured by `eval/llm_qa_runs.py`, which needs Neo4j.
- **Free plans limit the comparison.** OpenRouter's free tier allows about 50 requests a day, so models
  from other families can only be run on a subset. The three compared models all run on Groq.
- **Temperature 0 is not fully deterministic.** A rerun can word an answer differently. The cache keeps
  the answers that were scored.

*Member 4's part:*
- **The conversation lives in one browser tab.** A reload, or a reconnection after a long pause, starts a new
  session with an empty cache. This was seen in testing: after a pause of several hours, "And in 2020?" got
  "Could you rephrase the question?", correctly, since nothing was cached.
- **A reply to "which one?" must name a candidate**: a word of its name, its button, or "yes" when there is
  one candidate. "The first one" is read as a new question.
- **A reply to a clarifying question is read as its answer unless it has another intent.** A full new
  question of the same type ("How many points did Lando Norris score?" while a driver is asked for) is merged
  into the waiting one.
- **A follow-up must point back to the conversation.** When the classifier gives a message its own intent and
  the message leaves an entity missing without a pronoun or an opening such as "and" or "what about", it is a
  new question, so the missing entity is asked for even when the cache holds one.
- **The session trusts the classifier's intent.** A wrong intent (sections 3.3 and 7) is kept for the follow-ups
  that come after it.
- **The explanation always uses the deployed model** (gpt-oss-20b), not the two models chosen for the chat.
- **The log is one local file**, shared by every session on the machine. It keeps every prompt and is never
  rotated.

---

## 11. Test sets
- **Question answering** (*Member 2*): `eval/qa_test_set.csv`, 56 items:
  - 38 normal questions (4 different ones per retrieval intent, the start of a follow-up chain, and one
    race named only by its circuit and year);
  - 3 follow-ups that use the entity cache ("And in 2022?", "What about Ricciardo?", "How many podiums did he
    get in 2019?"), with an out-of-scope question in between that must not clear the cache;
  - 7 out-of-scope questions (non-F1, weather, tyres, salary, a 2025 race, a sprint);
  - 3 ambiguous names (Hamilton, Schumacher, Verstappen);
  - 3 empty results;
  - 2 prediction requests.

  The expected entities are ids looked up in the graph. The gold answers are computed at evaluation time by
  `python -m eval.qa_gold`.
- **Explanation cases** (*Member 2*): `eval/explanation_cases.csv`, 6 cases (section 6.4).
- **Intent set** (*Member 1*): `eval/intent_test_set.csv`, 66 questions, 6 per label (4 different questions
  and 2 paraphrases of them). Out of scope has 3 non-F1 questions and 3 about F1 data the graph does not hold.
  None repeats or contains a classifier example (checked by tests; section 3.3).

---

## 12. Where each item of the brief is answered

**The report (brief section 6, "Your final report must include").**

| Brief item | Report section | Files |
|---|---|---|
| System architecture: the pipeline (preprocessing, retrieval, language model, interface), the separate prediction path, one knowledge graph | 1 | `docs/report/figures/architecture.png` (source `architecture.mmd`) |
| Question types and examples: the intents, the entities each needs, an example and the template's result | 2.1 | `retrieval/templates.py`, `eval/results/qa_gold.json` |
| Intent comparison: accuracy and a confusion matrix for both approaches, which one is deployed | 3.3, 3.4 | `eval/results/intent_accuracy.csv`, `intent_confusion_rules.png`, `intent_confusion_llm.png` |
| LLM comparison: at least three models, the same prompts and rows, the six metrics | 4 | `eval/results/llm_report.md`, `llm_scored_*.csv`, `llm_responses.jsonl` |
| Qualitative sheet: 1-5 fluency by two raters, a causal flag, 40 items | 5 | `eval/results/llm_qualitative_sheet.csv`, `python -m eval.llm_ratings` |
| Error analysis by stage, with examples | 7 | `eval/results/qa_runs.csv`, `error_analysis.csv`; examples also from `intent_predictions.csv` and `llm_scored_qa.csv` |
| Before-and-after: zero-shot vs few-shot, and the weakest metric improved | 8 | `eval/results/llm_report.md` |
| Improvements, with an example of an issue and its fix | 3.5, 9 | – |
| Remaining limitations | 10 | – |
| Test set: at least 30 QA items (ambiguous names, follow-ups, out of scope, empty results) | 11 | `eval/qa_test_set.csv` (56 items) |
| Test set: at least 5 explanation cases, one podium and one non-podium | 6.4, 11 | `eval/explanation_cases.csv` (6 cases), `eval/results/explanation_cases.json` |
| Labelled intent set: at least 50 questions, at least 4 per intent, out of scope included | 3.3, 11 | `eval/intent_test_set.csv` (66 questions) |

**The repository (the brief's submission guidelines).**

| The repository must contain | Where |
|---|---|
| the preprocessing | `nlu/` (intent classifiers, entity extraction), `app/session.py` (cache, follow-ups, clarifications) |
| the templates | `retrieval/templates.py`, run by `retrieval/retrieve.py` |
| the language-model layer | `llm/` |
| the prediction module | `prediction/`, with `models/ms1_bundle.joblib`, `models/feature_specs.json`, `data/prerace_features.csv` |
| the interface | `app/streamlit_app.py` |
| the evaluation scripts | `eval/*.py`; the commands are in the README |
| the test sets | `eval/qa_test_set.csv`, `eval/intent_test_set.csv`, `eval/explanation_cases.csv`; unit tests in `tests/` |
| a README that explains how to run the application and the report | `README.md`: "Run the app" and "Report" |
| a README that states how the pre-race features are computed, that the schema is unchanged, and which questions are refused | `README.md`: the three sections with those titles |
| the branch `Milestone3` | this branch; the repository stays private until the evaluation |
