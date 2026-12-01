# Graph retrieval and podium prediction: study guide

ACL Milestone 3, Team 53, Member 2's part. For the 50-minute evaluation (December 2026). This guide stands alone:
it teaches every teammate enough of Member 2's part to explain it, and prepares Member 2 for deep questions.

**The task.** We built a Formula 1 assistant with two capabilities:
1. **Grounded question answering.** A question such as "How many wins did Hamilton have at Silverstone before
   2020?" is classified into an **intent** (a family of questions), its **entities** (drivers, teams, circuits,
   races, years) are extracted, a matching **Cypher template** runs on the Milestone 2 knowledge graph, and a
   language model turns only the returned rows into a sentence.
2. **Podium prediction.** The saved Milestone 1 model scores one driver in one race. A language model explains
   the score from SHAP and LIME, and from facts in the graph about races before that one.

**The key rules.**
- The graph and the model supply every fact; the language model only words them.
- The language model never writes Cypher: templates are fixed and take **parameters** only.
- No rows means "The knowledge graph has no data for that question." and no language-model call.
- The podium model is loaded, never retrained.
- An explanation never calls a feature a **cause**: "the model relies on ...", never "because of ...".

**The data.**
- **The Milestone 2 graph:** 51,113 nodes and 163,510 relationships, on Neo4j 2026.10.2.
  - Labels: Driver, Constructor, Circuit, Season, Status, Race, Result, Qualifying, PitStop.
  - Relationships point from the fact to the entity, e.g. `(Result)-[:BY_DRIVER]->(Driver)`.
  - Coverage: results 1950-2024, qualifying from 1994, pit stops from 2011.
- **The Milestone 1 model:** a logistic regression on 19 pre-race features, saved with its preprocessing in
  `models/ms1_bundle.joblib`.
- **The pre-race table** `data/prerace_features.csv`: 8,939 starters, 2003-2024.

**The story in one paragraph.**
- **Question types.** We defined 11 intents: one per row of the brief's table, plus `retirements`,
  `out_of_scope` and `podium_prediction`. Their 13 Cypher templates (plus 3 for the explanation) were each
  written and tried on the live graph first.
- **Checks.** Known answers match an independent pandas count on MS1's CSVs, e.g. Hamilton at Silverstone
  before 2020 = 13 starts, 6 wins.
- **retrieve().** It turns the extracted entities into parameters, picks the template, runs it read-only, and
  returns the rows with a trace for the app.
- **Prediction.** The saved model reproduces MS1's numbers (Norris 0.691 at Abu Dhabi 2024). SHAP and LIME run
  live with MS1's setup.
- **Explanation.** The explanation prompt gives the language model the values, the strongest pushes up and
  down, MS1's global findings and pre-race graph facts. A test proves those facts never include the predicted
  race.
- **Test sets.** A 56-item QA test set and 6 explanation cases, with gold answers computed at evaluation time.
- **Total:** 98 tests pass.

**How to read this.**
- "Where to look" gives the file and function, and the report section (`docs/report/report.md`).
- **Bold** words are defined where they first appear.
- Amber boxes are traps: what people often say, and what is true.
- Each section ends with an "If they ask..." table.
- Every number comes from a run (a test, a script or a query) or a named file.

---

## 1. How a question flows through the whole pipeline

*Where to look:* `retrieval/retrieve.py` `retrieve()` · hand-over shapes in `study/handover-note.md` · Report 2.3

Every member must be able to tell this story. The pipeline has seven steps:

1. **Classify** (Member 1). The message gets one of the 11 intent labels. A follow-up that names no new intent
   ("And in 2022?") gets `none` and keeps the cached intent.
2. **Extract** (Member 1). The entities the message names come out as a plain dict of ids:
   `{"drivers": [{"id": 1, ...}], "circuit": {"id": 9, ...}, "year_to": 2019}`. "Before 2020" becomes
   `year_to: 2019`. A race named by circuit and year ("at Monza in 2021") is looked up by `retrieve`.
   An ambiguous name (Hamilton = Lewis 1 or Duncan 708) or a missing entity is reported, not
   guessed.
3. **Cache** (Member 4). A follow-up replaces only the slot it names, and the app shows the cache. An
   out-of-scope question does not clear it.
4. **Template** (Member 2). `to_params` turns the entities into the 8 Cypher parameters, and `choose_template`
   picks the first template of the intent whose required parameters are present.
5. **Rows** (Member 2). The template runs read-only. No rows means the fixed message, and the language model is
   not called.
6. **Two models** (Member 3). The answer prompt (persona, context, task) gets the question, intent, entities,
   rows and the template's `scope` note. Two chosen models answer side by side. If a call fails, the screen
   shows only "API connection error" and the rows are read out directly.
7. **Log and trace** (Member 4). Every turn is logged: message, intent, entities, template, Cypher, rows,
   prompt, answer, model, latency and tokens. The trace shows the Cypher, its parameters and the rows, and for
   a graphical result the drawing, the node and edge tables, and the relationship statements.

**A real example, end to end** (steps 4-5 run on our graph; steps 1-3 follow the agreed hand-over):

| Step | Value |
|---|---|
| Message | "How many wins did Lewis Hamilton have at Silverstone before 2020?" |
| Intent, entities | `driver_performance`; drivers [1], circuit 9, year_to 2019 |
| Template, parameters | `driver_record`; `{driver_id: 1, year_from: None, year_to: 2019, circuit_id: 9}` |
| Rows | Lewis Hamilton: 13 starts, 6 wins, 9 podiums, 206 points, average finish 3.46, 2007-2019 |
| Scope note | "Grand Prix results 1950-2024 (sprint races are not in the graph)..." |

> **Trap.** *What people say:* "Hamilton at Silverstone" is clear. *What is true:* the graph has two Hamiltons
> (Lewis 1, 2007-2024; Duncan 708, 1951-1953), and both raced before 2020. The brief's own example is
> therefore **ambiguous**: the assistant must ask which one. Our QA set has it as item `amb-1`.

| If they ask... | Answer |
|---|---|
| Who decides the template? | `choose_template`: the first template of the intent whose required parameters are present. No language model is involved. |
| What reaches the language model? | Only the question, the intent, the entities, the rows and the scope note. Never the graph itself. |
| What if the database is down? | The driver gives up after 5 s (`max_transaction_retry_time=5`) instead of 30 s, and the app can report it. |

---

## 2. How a prediction flows

*Where to look:* `prediction/predict.py` (`prefill`, `predict`, `explain_local`, `shap_plot`) and
`prediction/explain.py` (`prerace_facts`, `explain`) · Report 6

1. "Predict Norris at the 2024 Miami Grand Prix" is classified `podium_prediction`. The extractor gives driver
   846 and race 1126.
2. `prefill(846, 1126)` returns the 19 values and each one's **source**:
   - `user`: typed in the message;
   - `table`: this driver's pre-race value for that race;
   - `median`: the training median.

   The app shows `table` and `median` values in gray, because the user did not type them. Every value can be
   edited before Predict.
3. `predict(values, 846, 1126)` gives the probability **0.333**, the class **podium** (at least 0.171) and the
   actual finish **P1**.
4. `explain_local(values)` gives SHAP's contributions (exact) and LIME's weights (approximate).
   `shap_plot(local)` draws the strongest ones.
5. `prerace_facts(846, 1126, constructor)` runs three templates on races before this one. `explain(...)` asks
   the language model, or falls back to the numbers.

![Norris, 2024 Abu Dhabi](figures/shap_norris_abu_dhabi_2024.png)

*What to read:* the model gave Norris 0.691 for the 2024 Abu Dhabi Grand Prix, which he won. Red bars pushed
the probability up, blue bars down; the numbers are log-odds. Starting first and qualifying first are the two
largest pushes. A team retirement rate of 0 pushes slightly *down* (see section 7).

| If they ask... | Answer |
|---|---|
| Why is 0.333 a "podium"? | MS1 chose 0.171 as the threshold, so podium means probability >= 0.171. Several drivers in one race can pass it. |
| Where does "actual finish" come from? | `positionOrder` in the pre-race table row for this driver and race; for a race before 2003, the driver's result in the graph (Senna, 1990 United States GP: P1). It is only displayed, never a feature. |

---

## 3. The question types and the brief's checks

*Where to look:* `retrieval/templates.py` `INTENT_TEMPLATES` · `study/handover-note.md` · Report 2.1-2.2

| Intent | Brief row | Needs (optional) | Template(s) |
|---|---|---|---|
| `driver_performance` | Driver performance | driver (season/range, circuit) | `driver_record` |
| `constructor_performance` | Constructor performance | team (season/range) | `constructor_record` |
| `head_to_head` | Head-to-head | 2 drivers (team, season/range) | `teammate_head_to_head` |
| `race_result` | Race and circuit facts | race | `race_classification` |
| `circuit_info` | Race and circuit facts | circuit (season/range) | `circuit_facts` |
| `qualifying_grid` | Qualifying and grid | race, or driver (season/range) | `race_grid`, `driver_qualifying` |
| `pit_stops` | Pit stops and strategy | race (driver), or team (season/range) | `race_pit_stops`, `team_pit_stops` |
| `season_history` | Season and history | season, or two seasons | `season_summary`, `team_changes` |
| `retirements` | extra intent (MS1's question 3) | driver or team (season/range) | `driver_retirements`, `constructor_retirements` |
| `out_of_scope` | required | none | fixed refusal |
| `podium_prediction` | required | driver and race | prediction path |

**The brief's checks:**
- **11 intents** (at least 10 required), with every row of the brief's table covered.
- **Hops.** A **hop** is one relationship crossed. The brief's example, Result to Race to Season, is 2 hops.
  All 9 retrieval intents have a template with 2 or more; at least 3 are required.
- **More than one entity.** Four intents take two or more entity parameters: `driver_performance`,
  `head_to_head`, `qualifying_grid` and `pit_stops`. At least 2 are required.
- **New intents.** Seven are new relative to MS2's five verification queries (at least 6 are required):
  `race_result`, `circuit_info`, `qualifying_grid`, `pit_stops`, `retirements`, `out_of_scope` and
  `podium_prediction`. The other four generalise MS2's queries with parameters.

> **Trap.** *What people say:* one question = one query. *What is true:* the brief says one template can
> answer many questions. The extractor sends only the intent and the entities, never the sub-question ("who
> won?" vs "who set the fastest lap?"). So each template returns a small summary that answers all four
> questions of its intent, and a missing optional entity is a `None` parameter that switches its filter off.

| If they ask... | Answer |
|---|---|
| Why `retirements`? | The brief needs one intent beyond its table. MS1's data question 3 was about mechanical retirements by team, and the graph has a `Status` for every result. |
| Why two templates for some intents? | "Pole sitter of a race" and "a driver's poles in a season" need different anchors: a race, or a driver. `choose_template` tries the race first, because it is the more specific question. |
| Is a season one entity? | The brief lists seasons and year ranges as entity types. Our "more than one entity" check counts only drivers, teams, circuits and races, to be safe. |

---

## 4. The template families

*Where to look:* `retrieval/templates.py` `TEMPLATES` · tests `tests/test_retrieval_live.py`

Every template is one fixed string with `$parameters`. Here is `driver_record`, the template behind the brief's
example question:

```
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)
      -[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit)     // one line in templates.py
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
  AND ($circuit_id IS NULL OR c.circuitId = $circuit_id)
MATCH (r)-[:HAS_STATUS]->(s:Status)
WHERE NOT s.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew']
RETURN d.forename + ' ' + d.surname AS driver,
       count(DISTINCT race) AS starts,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins, ...
```

Reading it line by line:
1. The first line walks Driver <- Result -> Race -> Circuit (3 hops), in MS2's directions.
2. The `WHERE` lines switch each filter off when its parameter is `None`.
3. The status line drops the entries that never started.
4. `count(DISTINCT race)` counts starts, because a 1950s shared drive gives one driver two results in one race.
   Wins and podiums are counted once per race the same way (Farina had two podium results in the 1955
   Argentine GP: one podium).

**One result per template family, from the live graph:**

| Template | Question | Result |
|---|---|---|
| `constructor_record` | Williams 2014-2021 reliability | 320 entries, 266 classified, reliability 0.831 |
| `teammate_head_to_head` | Norris vs Ricciardo | 44 shared races at McLaren; Norris ahead 32, Ricciardo 12; out-qualified 35 vs 9 |
| `race_classification` | 2019 German GP | Verstappen P1 from grid 2, fastest lap 1:16.645; draws a 12-node, 11-edge subgraph |
| `circuit_facts` | Monaco | 70 Grands Prix 1950-2024; most wins Senna 6, Graham Hill 5, Michael Schumacher 5 |
| `race_grid` | 2021 Italian GP | qualifying P1 Bottas, who started 19th (sprint weekend) and finished 3rd: +16 places |
| `driver_qualifying` | Verstappen 2023 | 22 sessions, 13 fastest in qualifying, 12 started from pole, 19 Q3 appearances |
| `race_pit_stops` | 2023 Qatar GP | fastest: Piastri 27.489 s pit-lane time; 2.7 stops per starter (the whole race's, even with a driver filter) |
| `team_pit_stops` | Red Bull 2023 | 88 stops, average 23.928 s, fastest 16.369 s |
| `season_summary` | 2021 | 22 races, 21 drivers, 6 different winners; Verstappen 388.5, Hamilton 385.5 (Grand Prix points) |
| `team_changes` | 2020 to 2021 | 4 drivers changed (Sainz, Ricciardo, Vettel, Pérez); 2 only followed a renamed team (Ocon, Stroll) |
| `driver_retirements` | Hamilton 2019 | 21 starts, 0 not classified: still a row, not "no data" |
| `constructor_retirements` | McLaren 2015-2017 | 41 of 119 starts not classified; Power Unit 7, Engine 5, Gearbox 5 |

> **Trap.** *What people say:* pole = qualifying position 1. *What is true:* Verstappen was fastest in 13
> qualifying sessions in 2023 but started from pole 12 times. At Spa he qualified first, took a grid penalty
> and started 6th. `driver_qualifying` returns both numbers.

> **Trap.** *What people say:* pit-stop milliseconds are the time the car stood still. *What is true:* they
> are **pit-lane** time, from entry to exit. The fastest of 11,371 stops is 12,897 ms; Qatar 2023's fastest
> was 27.489 s because its pit lane is long.

> **Trap.** *What people say:* every pit stop is a strategy stop. *What is true:* 481 stops are over 120 s,
> up to 3,069,017 ms (51 minutes): red-flag stoppages in 29 races. No stop lies between 109.3 s and 123.1 s,
> so we cut at 120 s and leave them out of every pit-stop figure.

> **Trap.** *What people say:* the points leader is the champion. *What is true:* the graph holds only Grand
> Prix points: no sprints, no standings, no old dropped-score rules. In 1988 the graph gives Prost 105 and
> Senna 94, but Senna won that title. `season_summary`'s scope note says so.

> **Trap.** *What people say:* Racing Point and Aston Martin are one team. *What is true:* in the graph,
> renamed teams are separate constructor ids (Force India 10, Racing Point 211, Aston Martin 117). MS2's
> query 5 therefore counted Stroll's "move" as a team change. `team_changes` now treats a move from a team that
> stopped to a team that started in the same season as a rename. 2020 to 2021 gives 4 real changes plus 2
> renames, and 2023 to 2024 gives 0 plus 5 (AlphaTauri to RB, Alfa Romeo to Sauber).

> **Trap.** *What people say:* `toFloat` is decoration. *What is true:* in Cypher, integer / integer is
> integer division (266 / 320 = 0). We write `toFloat(x) / y` for every ratio.

> **Trap.** *What people say:* our "starts" equal MS1's starts. *What is true:* we follow MS2's rule (leave
> out 'Did not qualify', 'Did not prequalify', 'Withdrew'). MS1 also dropped '107% Rule' and positionText
> 'F', and the graph has 12 such results (9 '107% Rule', 3 'Injury', all 0 laps) that our templates count as
> starts. That is negligible, but it is not identical.

| If they ask... | Answer |
|---|---|
| Why `positionOrder` and not `position`? | `position` is missing for unclassified cars. `positionOrder` ranks every entry. |
| How do you know a template is right? | Each one was tried on the live graph first. The live tests compare known answers with a pandas count on MS1's CSVs (Hamilton 13/6, the 2019 German GP winner, Williams' entries, Verstappen's 2023 qualifying, Qatar's fastest stop, 2021's winners). |
| Why are some templates written as a `UNION`? | `race_grid` answers three small questions about one race: the qualifying top 3, the 3 biggest gains, and the asked driver. Each part has its own `ORDER BY` and `LIMIT`. |

---

## 5. Parameters, empty results and missing entities

*Where to look:* `retrieval/retrieve.py` (`to_params`, `choose_template`, `run_template`, `retrieve`) · tests
`tests/test_retrieval_retrieve.py`

A **parameter** is a value sent to Neo4j next to the query, never inside its text. Neo4j treats it as data, so
it cannot change what the query does.

```
def to_params(entities):
    params = {}
    for name in PARAMETERS:
        params[name] = None
    drivers = entities.get("drivers") or []
    if len(drivers) >= 1:
        params["driver_id"] = drivers[0]["id"]
    ...
```

This sets all 8 parameters to `None`, then copies in only the ids and years the extractor found. A name is
never copied, so user text cannot reach Cypher. The test `test_user_text_never_reaches_cypher` sends the name
`Hamilton'}) MATCH (n) DETACH DELETE n //` and checks that the query sent is the unchanged template. There is
a second layer too: queries run in **read transactions**, and a write is refused with
`Neo.ClientError.Statement.AccessMode` ("Writing in read access mode not allowed").

**Empty results.** An **aggregation** (count, sum, ...) with no grouping key returns one row even when nothing
matched. For 2026, `RETURN count(race) AS races` gives `[{races: 0}]`, which looks like an answer. Grouped by
an entity (`RETURN s.year AS season, count(race) AS races`) it gives `[]`. Every template groups by an entity,
so no data means no rows. The app then shows "The knowledge graph has no data for that question." and calls
no language model. Examples:
- Norris in 2015;
- pit stops at the 2005 Australian GP;
- Ferrari's stops in 2010.

**Missing entities.** If no template of the intent can run, `retrieve` runs nothing and returns
`missing: "a race (Grand Prix and year)"`. The app (Member 4) turns that into a clarifying question.

> **Trap.** *What people say:* "no rows" and "zero" are the same. *What is true:* Hamilton had 0
> retirements in 2019, which is an answer, and must not become "no data". The retirement templates group by
> status first, so that case still returns a row with 0.

| If they ask... | Answer |
|---|---|
| What does `retrieve` return? | `template`, `cypher`, `params` (only the template's own), `rows`, `scope`, `graph` (or None) and `missing` (or None). |
| Why does the trace show `None` parameters? | Each one is an optional filter that was switched off, e.g. no season means the whole career. |

---

## 6. The prediction: bundle, pre-race table, prefill, input ranges, threshold

*Where to look:* `prediction/predict.py` · `models/feature_specs.json` · `docs/report/prediction_input.md` ·
Report 6.1-6.2

**The bundle** is one file holding:
- the model and its 19 features in MS1's order;
- the training medians, means and standard deviations (for **preprocessing**: fill each blank with the
  median, then standardise);
- the threshold 0.171;
- the SHAP background (6,804 training rows) and the LIME setup;
- MS1's global SHAP order.

We load it and never fit. `ms1_export/check_bundle.py` reproduces all 16 of MS1's printed numbers.

| Case (MS1 notebook cell) | MS1 printed | Our test |
|---|---|---|
| Norris, 2024 Abu Dhabi (107) | 0.691 | 0.691 |
| Doohan, 2024 Abu Dhabi (107) | 0.005 | 0.005 |
| Norris without qualifying values (107) | 0.330 | 0.330 |
| Verstappen, 2023 Belgium (100) | 0.76 | 0.76 |
| SHAP base value / Verstappen sum (97, 100) | -3.91 / +5.09 | -3.91 / +5.09 |

**Leakage** means using information that is not known before the race. The pre-race table was rebuilt in MS1
using only earlier races (`models/export_log.txt`), so prefill never sees the result.

**Input ranges.** Each range is the range observed in the 2003-2024 table; pandas confirms all 19 minimums and
maximums. The model never saw values outside them, so it would only be guessing there; the form refuses them
with a message and no probability. The defaults are the training medians, which are also what the model itself
puts in a blank.

> **Trap.** *What people say:* the form features use the last 5 races (MS1's cell 46 sets `FORM_WINDOW = 5`).
> *What is true:* cell 51 resets it to the best window from section 6.4. The data shows 10: Norris before Abu
> Dhabi 2024 has a podium rate of 0.4, which matches his last 10 races (5 races would give 0.2).

> **Trap.** *What people say:* the threshold gives exactly three podiums per race. *What is true:* each
> driver is scored alone, and any driver at 0.171 or more is "podium". In a race, more or fewer than three
> can pass.

| If they ask... | Answer |
|---|---|
| What happens for a race before 2003? | There is no row, so every value is the training median (gray); the actual finish comes from the graph instead. Tests check both (race 321, 1990). |
| What if a value is missing or out of range? | `input_problems(values)` gives the form's messages (e.g. "Grid position must be from 1 to 24."), and `predict` refuses the same rows, so no probability is returned. |
| Do you validate cross-field rules? | They appear as help text only. In the data, a rookie always has 0 career starts and a first visit (all 89 rows), and pit-lane starters have grid 18-24. |

---

## 7. SHAP and LIME, live

*Where to look:* `prediction/predict.py` `explain_local`, `run_lime` · Report 6.2

**SHAP** splits the model's output for one row into one **contribution** per feature. For this linear model
the contributions are in **log-odds** (log of p / (1 - p)) and they add up: base value + all contributions =
the row's log-odds. **LIME** fits a small simple model around the row; it only approximates.

```
shap_row = explainer.shap_values(prepare_row(raw))[0]
base_value = float(explainer.expected_value)
logit = base_value + float(shap_row.sum())
... "without_probability": sigmoid(logit - contribution)
```

These lines prepare the row as MS1 did, take SHAP's 19 contributions and the base value, and add them up to
the log-odds. For each feature, they compute the probability the model would give without that push. A test
shows this is exactly the probability with that feature set to its training average.

![Verstappen, 2023 Belgium](figures/shap_verstappen_belgium_2023.png)

*What to read:*
- Verstappen started 6th after a penalty and won; the model gave him 0.765.
- His recent podium rate, qualifying P1 and his team's recent best finishes push up.
- "Team podiums per race = 1.50" pushes *down*: see the trap below.

> **Trap.** *What people say:* SHAP shows why he won. *What is true:* SHAP shows what **the model relies
> on** for this row, not what caused the result. "Team podiums per race = 1.50" pushing down is not a racing
> fact. It overlaps with the other team-form features, and this linear model splits their shared weight with
> opposite signs. The same happens with a team retirement rate of 0 for Norris.

> **Trap.** *What people say:* LIME and SHAP agree. *What is true:* for Verstappen, LIME's local model
> predicts only 0.22 and fits with R2 0.47, while the model says 0.76. So we quote SHAP's numbers and read LIME
> loosely. LIME is rebuilt for each row so its seeded randomness always starts from MS1's seed: the same row
> always gets the same LIME answer.

| If they ask... | Answer |
|---|---|
| What is MS1's global finding? | Mean absolute SHAP: Grid position 0.68, Qualifying position 0.52, Team average best finish 0.45, Gap to the fastest qualifier 0.30, Driver podium rate 0.24, Team points share 0.17. |
| Why does a rookie flag push Doohan *up*? | A rookie has no form, so his form features are medians, and the flag offsets them. The push is about the model's bookkeeping, not about rookies doing well. |

---

## 8. The explanation prompt

*Where to look:* `prediction/explain.py` (`build_prompt`, `TASK`, `prerace_facts`, `fallback_explanation`,
`explain`) · Report 6.3

The prompt has three parts:
- **PERSONA:** a Formula 1 data analyst explaining a model to fans who are not technical.
- **CONTEXT:**
  - the driver, race, probability and class;
  - the 19 values with their labels and units;
  - the 3 strongest pushes up and down, each with "without this push the model would give about X% instead
    of Y%";
  - MS1's global SHAP order;
  - the graph facts.
- **TASK:**
  - use only the context;
  - say up and down, and roughly how much;
  - a contribution is not a cause ("the model relies on ...");
  - name features exactly as written;
  - graph facts are background, not inputs;
  - no "SHAP" or "log-odds";
  - end by saying it is an estimate.

**Pre-race facts.** These are three templates:
- the driver at this circuit before this race;
- the driver earlier this season;
- the team earlier this season.

Each filters `race.date < target.date` **inside** the query, so no caller can forget it. The test compares the
graph's podium rate at the circuit before the race with MS1's leakage-safe `circuit_podium_rate`, for every
driver in two races (2024 Abu Dhabi, 2023 Belgium): all equal. Norris won Abu Dhabi, so a leak would have
changed his rate from 0.0.

**The fallback.** No key, an API error or an empty reply shows only "API connection error". The text is then
built from the numbers, e.g. "Grid position (1) pushed the probability up: without it, the model would give
about 36.2%." The real cause goes into `error_detail` for the turn log.

**A live run** (Norris, Abu Dhabi, `openai/gpt-oss-20b`) took 1.3 s, with 1,237 input and 260 output tokens.
It said "The biggest boosts come from Grid position = 1 (without it the probability would be about 36.2%)",
with no causal word.

> **Trap.** *What people say:* the free API is unlimited. *What is true:* the headers say 8,000 tokens per
> minute for this model, and one explanation uses about 1,500. So the evaluation script spaces its calls 15 s
> apart. Some single calls took about 22 s for no cause we could pin down (not the limit, not the network):
> an honest open point.

| If they ask... | Answer |
|---|---|
| How do you stop causal wording? | The task forbids it and gives the wording to use. `CAUSAL_WORDS` checks the fallback, and the explanation cases flag any causal word. In 6 cases the word check flagged one "because", and that sentence stated the threshold rule ("no podium because the probability is below 17.1%"), not a feature as a cause. A word list over-flags, so humans make the final call. |
| What if a value is only a default? | The prompt marks it "default: training median, not known for this driver", and the task forbids describing it as a fact (Doohan, a rookie, has 5 such values). |
| How does Member 3 measure fidelity? | Features are named exactly by their `feature_specs.json` labels, so "the features named match the top local contributions" can be checked by matching strings. |

---

## 9. The QA test set, gold answers, explanation cases

*Where to look:* `eval/qa_test_set.csv`, `eval/qa_gold.py` · `eval/explanation_cases.csv`,
`eval/explanation_cases.py` · Report 11, 6.4

**The QA set** has 56 items:
- 38 normal (4 different questions per retrieval intent, the start of a follow-up chain, and one race
  named only by its circuit and year);
- 3 follow-ups, with an out-of-scope question in between that must not clear the cache;
- 7 out-of-scope;
- 3 ambiguous names (Hamilton, Schumacher, Verstappen);
- 3 empty results;
- 2 predictions.

The entities are stored as ids looked up in the graph. **Gold at evaluation time:** `python -m eval.qa_gold`
runs the correct template now and saves its rows to `eval/results/qa_gold.json`, with no hand-written
numbers. All 44 retrieval items ran their expected template; the 3 empty ones returned no rows.

**The explanation cases:**

| Case | Driver, race | Probability | Predicted | Actual |
|---|---|---|---|---|
| 1 | Norris, 2024 Abu Dhabi | 0.691 | podium | P1 |
| 2 | Doohan, 2024 Abu Dhabi | 0.005 | no podium | P15 |
| 3 | Verstappen, 2023 Belgium | 0.765 | podium | P1 |
| 4 | Norris, 2024 Miami | 0.333 | podium | P1 |
| 5 | Leclerc, 2024 Abu Dhabi | 0.065 | no podium | P3 (a miss: started 19th) |
| 6 | Verstappen, 2024 Australia | 0.868 | podium | P19 (a miss: retired) |

| If they ask... | Answer |
|---|---|
| Why not hand-write the gold numbers? | The brief says the gold is what the correct template returns at evaluation time, so a changed graph changes the gold too. |
| Why are there misses among the cases? | They show the explanation still describes the model honestly when the model is wrong. Pre-race features cannot see a retirement. |

---

## 10. The error analysis

*Where to look:* `eval/error_analysis.py` `first_failure` · tests `tests/test_retrieval_error_analysis.py` ·
Report 7

Each failure is counted once, at the **first** stage that went wrong:

1. **intent:** the wrong label (an out-of-scope question answered counts here);
2. **entity:** a wrong or missing id, or an ambiguous name not asked about;
3. **query:** another template ran;
4. **misread:** right rows, wrong number or name;
5. **hallucination:** a count or name not in the rows.

Later stages only inherit an earlier mistake, so the first one is the one to fix. A season and a one-year range
count as the same entity, because they send the same parameters.

**Measured so far:** with the correct intent and entities, the query stage has 0 failures (44 of 44). The full
counts need the pipeline's runs (`eval/results/qa_runs.csv`) from Members 1, 3 and 4.

| If they ask... | Answer |
|---|---|
| Why "first" stage? | A wrong driver makes every later step wrong too; counting it again at each stage would hide the real cause. |

---

## 11. Traps on one page, and a quick quiz

**Traps:**
- Pit-stop ms are pit-lane time.
- 481 red-flag stops are over 120 s.
- Renamed teams are different ids.
- There are no sprints, so points are not standings.
- Shared drives need `count(DISTINCT race)`.
- Integer division needs `toFloat`.
- Pole is not the same as qualifying P1.
- "Hamilton" is ambiguous.
- SHAP is not a cause.
- LIME only approximates (0.22 vs 0.76).
- More than three drivers can pass 0.171.
- Graph facts come only from races before the predicted one.
- The form window is 10, not 5.
- "0" is not "no data".

**Quiz** (answers in brackets):

1. What does the language model see for a grounded answer? [The question, intent, entities, rows and scope
   note: never the graph, never Cypher to write.]
2. Hamilton at Silverstone before 2020? [Ambiguous name first; for Lewis: 13 starts, 6 wins.]
3. Why `count(DISTINCT race)`? [1950s shared drives give two results in one race.]
4. What happens when a template returns no rows? ["The knowledge graph has no data for that question.", and
   no language-model call.]
5. How is user text kept out of Cypher? [Only ids and years become parameters; queries run read-only.]
6. Norris at Abu Dhabi 2024: probability, class, threshold? [0.691, podium, 0.171.]
7. What does "without this push: 36.2%" mean? [The probability with that feature at its training average:
   the push is worth the gap to 69.1%.]
8. Why might a 0% team retirement rate push down? [Correlated team-form features in a linear model; the
   model's bookkeeping, not a cause.]
9. How do you prove the graph facts have no leakage? [`race.date < target.date` inside the query, and a test
   matching MS1's `circuit_podium_rate` for every driver of two races.]
10. What if the Groq call fails? [Only "API connection error" on screen; the explanation is read from the
    numbers; the detail goes to the log.]
11. Which intents are new compared with MS2? [`race_result`, `circuit_info`, `qualifying_grid`, `pit_stops`,
    `retirements`, `out_of_scope`, `podium_prediction`.]
12. Why `UNION ALL` in `race_grid`? [Three small answers about one race, each with its own `ORDER BY` and
    `LIMIT`.]
