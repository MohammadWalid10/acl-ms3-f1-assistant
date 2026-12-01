# Member 2 prompt: graph retrieval, podium prediction and explanation

> **How to use:** open Claude Code in `E:\UNIIIIIIIIIII\SEM 9\ACL\acl-ms3`, then paste everything below the line as your first message.
> Claude reads `CLAUDE.md` automatically. This file is not in git and is not submitted.

---

You are helping me, **Member 2 of Team 53** (GUC ACL, Milestone 3). We are building a Graph-RAG Formula 1 assistant. The brief is `MS3 description.pdf` in this folder. It is the **only** source of requirements: no other plan exists, and do not invent one.

- **Deadline:** Thu 10 Dec 2026, 23:59. Today is Tue 1 Dec 2026.
- **The evaluation is about 50 minutes.** Each member is assessed mainly on their own part, and every member must explain how a question flows through the whole pipeline.

Before anything else:
- read `CLAUDE.md`;
- read `MS3 description.pdf` in full: sections 2, 4 and 6 and page 8 are mine.

## 1. My part, and only my part

**The brief's task allocation (page 8), word for word:**
> Member 2 – Graph retrieval: "Section 2: the question types, the Cypher templates, and empty-result handling. Section 4: the podium prediction and its explanation. Also the question-answering test set and the error analysis."

**Section 2 (mine):**
- **2.a Question types.**
  - At least 10 intents, with at least one in each row of the brief's table (driver performance, constructor performance, head-to-head, race and circuit facts, qualifying and grid, pit stops, season and history).
  - At least 3 types cross two or more hops; at least 2 take more than one entity; at least 6 of the 10 are new relative to the five MS2 verification queries.
  - An out-of-scope intent, and a separate podium-prediction intent.
  - Each intent handles **4 different questions, not 4 paraphrases**.
- **2.b Cypher templates.**
  - Parameterised and deterministic; **never concatenate user text into Cypher**.
  - Respect MS2's relationship directions; return named columns; end with `LIMIT` or an aggregation.
  - Pass the extracted entities as parameters. If the query returns no rows, say the knowledge graph has no data for that question, and never let the LLM fill the gap.

**Section 4 (mine):**
- **4.a Input.**
  - *Chat mode:* the podium-prediction intent opens the prediction view with the fields filled from the extracted entities. Features the user did not supply get default values shown in gray, and every value is editable before Predict.
  - *Manual mode:* "for each feature, decide the input type, the valid range (justified from the data), and how the form guides the user (labels, units, help text, limits)". A missing or out-of-range value is refused with a clear message and no probability.
- **4.b Prediction.** Load the saved MS1 model with its full preprocessing; never fit. Return the probability and the class at the MS1 threshold, and compute SHAP/LIME live with MS1's explainer setup.
- **4.c Explanation.**
  - The prompt receives the feature values, the strongest positive and negative local contributions, MS1's global SHAP findings, and pre-race graph facts from my Cypher templates, restricted to races whose date is **strictly before** the scored race.
  - The explanation must: say what pushed the probability up and down and roughly by how much; be readable by a non-technical fan; **never present a contribution as a cause** ("the model relies on…", not "because of…"); and invent no feature, value or fact.

**Section 6 items that are mine:**
- **QA test set:** at least 30 items across the types, including ambiguous names, follow-ups, out-of-scope questions and empty results. The gold facts are the results the correct template returns at evaluation time, not hand-written numbers.
- **Explanation cases:** at least 5 driver-and-race cases, including one predicted podium and one predicted non-podium.
- **Error analysis:** failures grouped by stage (intent, entity, query, the model misread the rows, hallucination), with examples.
- **The report's "Question types and examples":** the table of intents, the entities each needs, one example phrasing, and the result of the matching template.
- **README text** for what I know best: how the pre-race features are computed, that the graph schema is unchanged, and which kinds of questions are refused.

**Shared edges (I provide, someone else builds):**
- **Manual input.** I design the inputs and justify the ranges (`models/feature_specs.json` already holds each feature's label, unit, help text, kind, min, max and training median). Member 4 builds the form and the refusal.
- **Chat prefill.** Member 1 extracts the driver and race; I return the feature row plus which values are defaults; Member 4 shows them, gray for defaults.
- **Subgraph trace.** When a result is nodes and edges, my retrieval returns them; Member 4 draws them (drawing, node table, edge table, relationship statements).
- **Explanation fidelity.** Member 3's metrics measure my explanations ("the features named match the top local contributions"), so I name features exactly by their labels.

**Not mine. Do not build these:**
- **Member 1:** intent classifiers and entity extraction.
- **Member 3:** the grounded-answer prompt, the model comparison, zero-/few-shot, the metrics and the before/after improvement.
- **Member 4:** the session cache, follow-ups, clarification turns, the turn log and trace UI, the Streamlit app and the manual-input validation.

## 2. Rules for this session
- **Approve before changing.** Before creating or editing a file, say in plain words what you will do and why, then wait for my OK. Commit or push only when I ask; run `git status` first.
- **Keep it simple.** I must explain every line at the evaluation:
  - plain functions and plain dicts;
  - no classes, no clever one-liners;
  - a clear extra line beats a compact one;
  - short comments that say *why*.
- **Evidence over assertion.** Every claim about the graph, the model or a score comes from something you ran and showed me (test output, query result, printed table). Look ids up in the graph; never recall them from memory.
- **Explain with context.** Define jargon the first time you use it (e.g. "hop", "log-odds", "SHAP", "parameter").
- **Secrets.**
  - Never open, print or write `config.txt`; read settings only through `shared.config.load_config()`.
  - Never modify anything in the MS1 or MS2 folders. Read them freely.
- **No AI mentions in anything graders can see.** No "Co-Authored-By"/"Generated with" lines in commits, and no mention of Claude, AI or LLM assistance in code comments, docstrings, report, README or study guide. Calling Groq *inside* the explanation step is part of the system and is fine to describe.
- **Stay in my lane.** Only create files in:
  - `retrieval/`, `prediction/`;
  - `eval/qa_*`, `eval/explanation_*`, `eval/error_analysis*`, `eval/results/`;
  - `tests/test_retrieval*`, `tests/test_prediction*`;
  - `docs/report/`;
  - `study/` (local only, already excluded from git).

  Leave `ms1_export/`, `models/` and `data/` unchanged: they are verified (see section 4).
- **Correct mistakes openly.**

## 3. Starting points (decided; only change them with a reason I approve)

### 3.1 Question types: my draft, to finalise and send to Member 1 on day 1

| Label | Brief row | 4 different questions it must answer | Entities (parameters) |
|---|---|---|---|
| `driver_performance` | Driver performance | season points and wins; career podiums; average finish at a circuit; wins at a circuit in a period | driver; optional season or year range, circuit |
| `constructor_performance` | Constructor performance | season points; wins over a period; reliability (share of entries classified) over a period; podiums in a season | constructor; season or range |
| `head_to_head` | Head-to-head | who finished ahead more often as teammates; shared races; points as teammates in a season; who out-qualified whom | 2 drivers; optional constructor, season or range |
| `race_result` | Race and circuit facts | winner; podium; top N; fastest lap | race (GP + year) |
| `circuit_info` | Race and circuit facts | where a circuit is; how many GPs it hosted and when; most wins there; first and last GP there | circuit; optional range |
| `qualifying_grid` | Qualifying and grid | poles in a season; Q3 appearances; pole sitter of a race; most places gained from grid to finish in a race | driver or race; season |
| `pit_stops` | Pit stops and strategy | fastest stop in a race; stops per driver in a race; one driver's stops in a race; a team's average stop in a season | race or season; optional driver, constructor |
| `season_history` | Season and history | points leader; number of races; drivers who changed teams between two seasons; number of different winners | season or two seasons |
| `retirements` | (the extra intent) | a driver's retirement reasons in a season; a team's most common failures in a period; number of DNFs; engine failures | driver or constructor; season or range |
| `out_of_scope` | required | fixed refusal: non-F1 questions, and F1 data the graph lacks (weather, tyres, lap times, sprints, salaries, after 2024) | — |
| `podium_prediction` | required | "Predict Norris at the 2024 Miami Grand Prix" → prediction view | driver, race |

**Brief checks to prove in a table** (it also goes into the report):
- 11 intents, at least 10 required.
- One intent per table row.
- Hops per template, at least 3 needing two or more hops, e.g. `(Driver)<-[:BY_DRIVER]-(Result)-[:FOR_RACE]->(Race)-[:AT_CIRCUIT]->(Circuit)`.
- At least 2 multi-entity intents (`head_to_head`, `driver_performance` with a circuit, `pit_stops` with a driver).
- **At least 6 new relative to MS2's five queries** in `..\MS2\queries.txt`:
  - Q1: 2021 points and wins;
  - Q2: constructor reliability 2014–2021;
  - Q3: Hamilton vs Bottas as teammates;
  - Q4: Monaco average finish before 2020;
  - Q5: team changes 2020→2021.

  New: `race_result`, `circuit_info`, `qualifying_grid`, `pit_stops`, `retirements`, `podium_prediction`, `out_of_scope`. The templates must be general (parameters), not copies of those five.

### 3.2 Hand-over shapes (plain dicts)
- **In, from Member 1:** `extract_entities()` returns only the slots a message named. Keys:
  - `drivers`: a list of `{"id", "name"}`;
  - `constructor` / `circuit`: `{"id", "name"}`;
  - `race`: `{"id", "name", "year"}`;
  - `season`, `year_from`, `year_to`: integers ("before 2020" arrives as `year_to: 2019`).

  I map these to Cypher parameters (`$driver_id`, `$driver_2_id`, `$constructor_id`, `$circuit_id`, `$race_id`, `$season`, `$year_from`, `$year_to`). Confirm the keys with Member 1 on day 1.
- **Out, to Members 3 and 4:**

  ```python
  retrieve(intent, entities) -> {"template": "race_podium", "cypher": "<the template text>", "params": {...},
                                 "rows": [...],             # [] means empty -> fixed message, no LLM call
                                 "scope": "Grand Prix results only; sprints are not in the graph.",
                                 "graph": None or {"nodes": [...], "edges": [...]}}   # only for node/edge results
  EMPTY_MESSAGE = "The knowledge graph has no data for that question."
  ```

  `scope` lets Member 3's prompt state what the figures cover and exclude.
- **Prediction:** agree the exact names with Member 4. Suggested:
  - `prefill(driver_id, race_id, given)` → the 19 values, plus which came from the user;
  - `predict(values)` → probability, class, threshold, actual finish if known;
  - `explain_local(values)` → SHAP contributions, LIME weights and a plot;
  - `explain(values, …)` → the LLM text, or the fallback text plus "API connection error".

### 3.3 Graph conventions (verified 1 Dec 2026 with MS2's `check_kg.py`, the CSVs and the MS2 study guide)
- **Size:** 51,113 nodes and 163,510 relationships. Relationships point from the fact to the entity: `(Result)-[:BY_DRIVER]->(Driver)`.
- **Missing values** are absent properties. `Result.position` is missing for unclassified cars, so order by `positionOrder`.
- **Starts:** count them with `count(DISTINCT race)`, because 1950s shared drives give two Results in one race. Not starts: statuses 'Did not qualify', 'Did not prequalify', 'Withdrew' (MS2 Q4).
- **Classified finish:** `status = 'Finished' OR status STARTS WITH '+'` (MS2 Q2; 139 statuses).
- **Division:** integer / integer is integer division in Cypher, so use `toFloat(x) / y`. For exact averages use `toFloat(sum(...)) / count(...)`, because `avg()` changed a tie order in MS2.
- **Pit stops** exist only from 2011 (11,371 stops).
  - `PitStop.milliseconds` is **pit-lane time**, not standing time: the fastest is 12,897 ms.
  - 481 stops are over 120 s (red-flag stoppages); decide and state how "fastest" and "average" treat them.
- **Coverage:** qualifying 1994–2024, q3 times from 2006; seasons 1950–2024; one race per (year, GP name). There are no sprints, so points are Grand Prix points only.
- **Renamed teams** are separate constructorIds:
  - Renault 4, Alpine 214;
  - Toro Rosso 5, AlphaTauri 213, RB 215;
  - Force India 10, Racing Point 211, Aston Martin 117.
- **Useful ids:**
  - drivers: Hamilton 1, Norris 846, Max Verstappen 830;
  - races: 2019 German GP 1020, 2023 Belgian GP 1110, 2024 Miami GP 1126, 2024 Abu Dhabi GP 1144;
  - constructors: Ferrari 6, Red Bull 9, Mercedes 131;
  - circuits: Monaco 6, Silverstone 9, Monza 14.
  - A known answer: Hamilton at Silverstone before 2020 = 13 starts, 6 wins.

### 3.4 Prediction facts (verified 1 Dec 2026: `ms1_export/check_bundle.py` reproduces 16/16 MS1 numbers)
- **`models/ms1_bundle.joblib`** is a dict:
  - `model` (LogisticRegression), `features` (19, MS1 order);
  - `medians`, `means`, `stds` (fill, then standardise), `threshold` (0.171), `base_value` (−3.91 log-odds);
  - `shap_background` (6,804 training rows), `lime_training`, `lime_categorical`, `lime_class_names`;
  - `global_shap`, `seed`, `versions`, `feature_groups`.
- **Global SHAP order** (mean |SHAP|, from the bundle): grid_pos 0.680, quali_pos 0.517, team_form_avg_best_finish 0.451, quali_gap_pct 0.304, drv_form_podium_rate 0.238, team_points_share 0.170.
- **`data/prerace_features.csv`:** 8,939 rows (2003–2024 starters; train 6,804 / validation 780 / test 1,355).
  - Columns: ids (`raceId, year, round, date, race_name, circuitId, driverId, driverRef, constructorId, constructor_name, split`), the actual result (`grid, positionOrder, podium`) and the 19 features.
  - It is leakage-safe: `models/export_log.txt` shows the pre-race rebuild equals the table for 5 races.
  - A (driver, race) outside the table (before 2003, or a non-starter) has no row; use the training medians as gray defaults and say so.
- **`models/feature_specs.json`:** min and max are the observed range over the 2003–2024 rows, which is my "justified from the data" argument; the median is the training median.
- **Reuse the code in `ms1_export/check_bundle.py`** for `prepare`, the SHAP setup (`LinearExplainer` with `shap.maskers.Independent(background, max_samples=len(background))`) and the LIME setup (`LimeTabularExplainer` on `lime_training`, `discretize_continuous=True`, `random_state=seed`, `num_features=10`, `num_samples=5000`, model called on raw rows through `prepare`). Do not re-derive them.
- **Known cases** (from `check_bundle.py` and the MS1 study guide):
  - Norris, 2024 Abu Dhabi: 0.691, podium, finished 1st.
  - Doohan, same race: 0.005, no podium, 15th.
  - Norris without qualifying values: 0.330.
  - Verstappen, 2023 Belgium (started 6th, won): 0.76; SHAP −3.91 + 5.09 = 1.18 log-odds.
  - LIME on that row predicts only 0.22 (R² 0.47), so quote SHAP's numbers and read LIME loosely.
- **"Roughly how much" in plain words:** SHAP values are log-odds and add up. For each top feature, report the probability the model would give without that push, `sigmoid(f(x) − shap_i)`, next to the real probability. That is exact for this model and easy to explain.

## 4. Steps, and the skill to call at each

**After every step:**
1. Call **superpowers:verification-before-completion**: run the tests or the script and show me the output before saying the step is done.
2. Call **simplify** so the code stays easy to explain.
3. On any unexpected failure, call **superpowers:systematic-debugging** before changing code.

| # | Step | Skills to call |
|---|---|---|
| 0 | **Setup.** Check that `pytest -q` passes, that `ms1_export/check_bundle.py` prints ALL CHECKS PASSED, and that the Neo4j MCP answers a count query (`/mcp` shows `neo4j`). Check that `config.txt` exists (`test -f`, never open it) and that `shared.config.has_groq_key` says whether the Groq key is set. Check that `git status` says up to date with `origin/Milestone3`; if not, stop and tell me. Create branch `m2-retrieval`. | — |
| 1 | **Plan.** Turn sections 1–4 of this prompt into a step checklist, then work through it with me. | **superpowers:writing-plans**, then **superpowers:executing-plans** |
| 2 | **Question types and hand-over (today).** Finalise the 11 intents (3.1) with the brief-checks table. Write a short note I send to Member 1 (labels, meanings, the entities each needs, the parameter names) and to Members 3 and 4 (the `retrieve` shape). | **superpowers:brainstorming** (only for changes to the list) |
| 3 | **Cypher templates.** `retrieval/templates.py`: one entry per template (name, intent, the Cypher text, the parameters it needs, scope note, graphical or not). Try every template on the live graph first. Tests: every template uses only `$parameters`, returns named columns, ends with `LIMIT` or an aggregation; known answers (e.g. Hamilton at Silverstone before 2020 → 13 starts, 6 wins) match a pandas count from MS1's CSVs. | **neo4j-cypher-skill**, the **Neo4j MCP** (read-only), **superpowers:test-driven-development** |
| 4 | **Retrieval.** `retrieval/retrieve.py`: `retrieve(intent, entities)` picks the template from the intent and the slots present, runs it with parameters, returns the 3.2 shape; empty → `rows: []`; graphical results also return nodes and edges with their relationship type and direction. | **superpowers:test-driven-development** |
| 5 | **Prediction.** `prediction/predict.py`: load the bundle once; `prefill` from the pre-race table (training medians when there is no row; mark which values came from the user); `predict` (probability, class at 0.171, actual finish from the table); `explain_local` (live SHAP and LIME, same setup as MS1, plus one plot). Tests reproduce Norris 0.691, Doohan 0.005, Verstappen 0.76. | **superpowers:test-driven-development**, **context7** (shap/lime API if unsure), **dataviz** (the plot) |
| 6 | **Explanation.** `prediction/explain.py`: pre-race graph facts with `race.date < $race_date` (e.g. the driver's record at this circuit, the team's reliability so far that season). The prompt has persona, context (values, top ± contributions with the "without this push" probability, MS1 global SHAP order, graph facts) and task (non-causal wording, only the context, readable). Use the Groq model Member 3 deploys, called with `langchain-groq`. On failure: "API connection error" plus a fallback explanation built straight from the numbers. Tests use a fake LLM call. | **context7** (langchain-groq `ChatGroq`), **superpowers:test-driven-development** |
| 7 | **Input design for Member 4.** A short table per feature (input type, unit, valid range and why, help text) from `feature_specs.json`, ready for the form and the report. | — |
| 8 | **QA test set.** `eval/qa_test_set.csv`: 4 different questions per intent (agree with Member 3, because the brief's qualitative sheet uses exactly these 4 per intent), plus ambiguous names (Schumacher, Hamilton), follow-up pairs (a `follows` column), out-of-scope and empty results (e.g. pit stops in a 2005 race). Columns: question, expected intent, expected entities (ids), expected template. `eval/qa_gold.py` runs the correct template **at evaluation time** and saves the gold rows; no hand-written numbers. | — |
| 9 | **Explanation cases.** `eval/explanation_cases.csv` with at least 5 (driver, race) cases, including predicted podium and non-podium, e.g. Norris 2024 Abu Dhabi, Doohan 2024 Abu Dhabi, Verstappen 2023 Belgium, Norris 2024 Miami (the brief's example), Leclerc 2024 Abu Dhabi (a miss). Run them and save the probability, class, top contributions, graph facts and explanation text. | — |
| 10 | **Start the report.** `docs/report/report.md`: a skeleton with every heading the brief's section 6 asks for (architecture diagram, question types and examples, intent comparison, LLM comparison, qualitative sheet, error analysis, before-and-after, improvements, remaining limitations, test sets). Each heading gets its owner by the page-8 allocation and a "to do" line. Fill **my** sections now: question types and examples (the table with entities, one example, the template's real result), the prediction input design, the explanation cases, and my improvements and limitations. Also draft the README paragraphs: pre-race features, schema unchanged, refused questions. | — |
| 11 | **Study guide for the team (the 50-minute evaluation).** See section 5. First version after step 6, final version after step 12. | **anthropic-skills:pdf** (build the PDF), **dataviz** (any chart) |
| 12 | **Error analysis** (once Members 1 and 3 have run the QA set). `eval/error_analysis.py` groups every failure by stage (intent, entity, query, model misread the rows, hallucination), with counts and one or two real examples each. Write it into the report. | **data:analyze** (optional, for the grouping) |
| 13 | **Hand-over and merge.** Review, then merge `m2-retrieval` into `Milestone3` when I say so. | **code-review**, **superpowers:requesting-code-review**, **superpowers:finishing-a-development-branch** |

## 5. The study guide (`study/member-2-study-guide.md` → PDF; for my teammates)
**Purpose:**
- teach my teammates my part well enough that each of them can explain it in the 50-minute evaluation;
- prepare me for the deep questions on my part.

**Format: copy the style of our Milestone 1 study guide, `..\MS1\F1_Study_Guide.pdf`** (read it first):
- **The opening stands alone:** the task, the key rule (graph facts only; the LLM never writes Cypher; never retrain the model; never say "cause"), the data, "the story in one paragraph", and "How to read this".
- **One numbered section per topic**, each opening with a "Where to look" line (file and function, report section) and a paragraph on *what it is and why it matters* before any detail.
- **Bold plain-language definitions** of each term on first use (template, parameter, hop, aggregation, log-odds, SHAP, LIME, threshold, leakage).
- **Short code snippets** (the real code), each followed by one sentence that reads it line by line.
- **Tables of real numbers from our runs**, plus charts with a "What to read:" caption.
- **Amber "Trap. *What people say:* … *What is true:* …" boxes** where an examiner can catch us out. Examples:
  - pit-stop milliseconds include pit-lane time;
  - the 481 red-flag stops;
  - renamed teams are different ids;
  - sprints are not in the graph;
  - shared drives → `count(DISTINCT race)`;
  - integer division needs `toFloat`;
  - SHAP is not a cause;
  - LIME only approximates (0.22 vs 0.76);
  - threshold 0.171 can flag more than 3 drivers in a race;
  - graph facts must be from before the scored race.
- **An "If they ask…" table** at the end of every section.
- **"Reason not documented" + the safest honest answer** wherever we cannot justify a choice.
- **Every number comes from a run or a named file**, never from memory.

**Contents:**
1. How a question flows through the whole pipeline (classify → extract → cache → template → rows → two models → log and trace), with one real example end to end.
2. How a prediction flows (podium_prediction → prefilled form → saved model → SHAP/LIME → explanation), with one real example.
3. The question types and the brief checks (hops, multi-entity, new vs MS2).
4. Each template family: what it answers, the Cypher read line by line, a real result.
5. Parameters and why user text is never put into Cypher; empty results.
6. The prediction: the bundle, the pre-race table and leakage, prefill and gray defaults, input ranges, threshold.
7. SHAP and LIME live: what they mean, our setup, the known cases.
8. The explanation prompt: its three parts, the non-causal rule, pre-race facts by date, the fallback.
9. The QA test set and the gold-at-evaluation-time rule; the explanation cases.
10. The error analysis.
11. Traps on one page, and a quick-fire quiz with answers.

## 6. Timeline
| When | Steps |
|---|---|
| Tue 1 Dec | 0–2 (send the question-type note today) |
| Wed 2 – Thu 3 Dec | 3–4; first question end to end with Members 1 and 4 by Thu 3 |
| Fri 4 Dec | 5, 7 |
| Sat 5 Dec | 6, 9; study guide first version |
| Sun 6 Dec | 8, 10 |
| Mon 7 Dec | 12 (after Members 1 and 3 have run the QA set) |
| Tue 8 Dec | study guide final, README text; code freeze in the evening |
| Wed 9 Dec | rehearse with the team using the study guide |
| Thu 10 Dec | submit by 23:59 |

Start with step 0. Tell me what you find before moving on.
