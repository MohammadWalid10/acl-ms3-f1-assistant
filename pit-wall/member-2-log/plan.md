# Member 2 (graph retrieval, podium prediction) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Member 2's part of the MS3 Graph-RAG F1 assistant: the question types, the Cypher template library and `retrieve()`, the podium prediction with live SHAP/LIME and its explanation, the QA test set, the explanation cases, the error analysis, and Member 2's report sections and study guide.

**Architecture:** `retrieval/` holds the templates as plain dicts and a `retrieve(intent, entities)` function that maps Member 1's entities to Cypher parameters, picks a template from the intent and the slots present, runs it read-only and returns a plain dict for Members 3 and 4. `prediction/` loads the saved MS1 bundle once, prefills a feature row from `data/prerace_features.csv`, scores it, explains it with SHAP/LIME and asks a Groq model to word the explanation, with a fallback built from the numbers. `eval/` holds the test sets and the scripts that compute gold rows and results at evaluation time.

**Tech Stack:** Python 3.10, neo4j 6.4.1 driver, pandas 2.3.3, scikit-learn 1.7.2, shap 0.49.1, lime 0.2.0.1, matplotlib 3.10.9, langchain-groq 1.1.3, pytest.

**Spec:** `MS3 description.pdf` (sections 2, 4, 6, page 8) and `member-2-prompt.md` (sections 1-6). `CLAUDE.md` holds the verified graph and model facts.

**Steps 0 and 1 of the prompt are done** (setup checks passed on 1 Dec 2026; this plan is step 1). Task numbers below match the prompt's step numbers.

## Global Constraints

- Graph schema frozen: no new or renamed labels, relationships or properties; read-only queries only.
- The LLM never writes Cypher. Templates are fixed strings, take `$parameters` only (never user text), return named columns (`AS name`), end with `LIMIT` or an aggregation.
- Relationship directions: `(Result|Qualifying|PitStop)-[:FOR_RACE]->(Race)`, `-[:BY_DRIVER]->(Driver)`, `(Result|Qualifying)-[:FOR_CONSTRUCTOR]->(Constructor)`, `(Result)-[:HAS_STATUS]->(Status)`, `(Race)-[:AT_CIRCUIT]->(Circuit)`, `(Race)-[:IN_SEASON]->(Season)`.
- Deterministic: every `ORDER BY` ends with a unique tie-breaker (an id or a name), so the same parameters give the same rows.
- Conventions: starts = `count(DISTINCT race)` excluding 'Did not qualify', 'Did not prequalify', 'Withdrew'; classified = `status = 'Finished' OR status STARTS WITH '+'`; order by `positionOrder`; `toFloat(x) / y` for ratios; averages as `toFloat(sum(...)) / count(...)`.
- No rows -> `rows: []`, the fixed message `"The knowledge graph has no data for that question."`, no LLM call.
- Prediction: load `models/ms1_bundle.joblib`, never fit; threshold 0.171; SHAP `LinearExplainer` + `shap.maskers.Independent(background, max_samples=len(background))`; LIME `LimeTabularExplainer(..., discretize_continuous=True, random_state=seed)`, `num_features=10`, `num_samples=5000`, model called on raw rows through `prepare`.
- Graph facts for an explanation only from races with `date < ` the scored race's date.
- Explanations never call a contribution a cause ("the model relies on...", never "because of...").
- API failure or missing key -> only "API connection error" is shown, plus a fallback built from the numbers.
- Plain functions and dicts, no classes, short comments that say why. No mention of AI assistance in anything committed.
- Only create files in `retrieval/`, `prediction/`, `eval/qa_*`, `eval/explanation_*`, `eval/error_analysis*`, `eval/results/`, `tests/test_retrieval*`, `tests/test_prediction*`, `docs/report/`, `study/`.
- Approve before each file change; commit only when asked, with no attribution lines.

## Decisions this plan makes (please confirm or change)

- **D1. One dynamic template per (intent, slot set).** Member 1 sends only the intent and the entities, never the sub-question ("winner" vs "fastest lap"). So each template returns a small summary that answers all 4 questions of its intent for those slots, and optional slots are `None` parameters that switch a filter off: `($year_from IS NULL OR race.year >= $year_from)`.
- **D2. The template computes; the LLM only reads.** Maxima, counts, averages and "who gained most" are computed in Cypher. The LLM never has to compare or add rows.
- **D3. Graphical results.** A graphical template also has a `graph_cypher` (same parameters, returns paths, capped by `LIMIT`). `retrieve` turns it into `{"nodes": [...], "edges": [...]}` with the relationship type and direction. `race_classification` is graphical for sure; `teammate_head_to_head` and `team_changes` are decided in Task 3 by size.
- **D4. Season becomes a range.** `to_params` sets `year_from = year_to = season` when a season is given and no range is, so most templates need only one year filter. `season` stays as its own parameter for `season_summary`.
- **D5. Missing entities.** If no template of the intent has all its required slots, `retrieve` runs nothing and returns `missing` naming what is needed (e.g. "a race or a driver"). Member 4 turns that into a clarifying question.
- **D6. Read-only transactions.** Queries run with `routing_=RoutingControl.READ`. Task 4 checks that a write is refused, as defence in depth on top of D1's parameters.
- **D7. Live tests skip, never fake.** Tests that need Neo4j or MS1's CSVs call `pytest.skip` with a reason when those are unreachable, so a teammate's `pytest -q` still runs. Static tests need neither.
- **D8. Red-flag pit stops** (481 stops over 120 s): decided in Task 3 from the data. The default is to exclude them from "fastest" and "average", count them as stops, and say so in `scope`.
- **D9. Prefill sources.** Each prefilled value is marked `"user"` (typed in the message), `"table"` (this driver and race's row in the pre-race table) or `"median"` (no row, or a blank in the row). Both `"table"` and `"median"` count as defaults the user did not supply, so the app shows both in gray.
- **D10. Actual finish** comes from the pre-race table (`positionOrder`, `podium`). It is `None` when the pair is not in the table (before 2003 or a non-starter), and the UI says the row uses defaults.

## Review Focus

1. **Empty result** (pit stops in a 2005 race; Norris in 2015): `rows == []`, no exception, `retrieve` still returns `template`, `cypher` and `params` for the trace. Test in Task 4.
2. **Optional slot absent**: `None` must mean "no filter", not "match nothing". `driver_record` with no season gives career totals that are at least the 2021 totals. Test in Task 3.
3. **Driver and race outside the pre-race table** (before 2003, or a non-starter): `prefill` uses training medians, marks every value `"median"`, sets `row_found` False; `predict` still runs; `actual_finish` is `None`. Test in Task 5.
4. **Leakage in graph facts**: a fact for the 2024 Abu Dhabi GP must not count that race. The graph's "podium rate at this circuit before this race" equals the table's `circuit_podium_rate` for the same driver and race. Test in Task 6.
5. **User text that looks like Cypher** ("Hamilton'; MATCH (n) DETACH DELETE n"): it never reaches a query, because only ids and integers from Member 1's dict become parameters. A static test checks that every `$name` in every template is a known parameter; a live test checks that a write in a read transaction is refused. Tests in Tasks 3 and 4.

---

## File structure

| File | Responsibility |
|---|---|
| `retrieval/templates.py` | `PARAMETERS`, `TEMPLATES` (one dict per template), `INTENT_TEMPLATES` (order tried per intent) |
| `retrieval/retrieve.py` | `EMPTY_MESSAGE`, `to_params`, `choose_template`, `run_query`, `run_graph`, `retrieve` |
| `prediction/predict.py` | `load_bundle`, `prefill`, `predict`, `explain_local`, `shap_plot` |
| `prediction/explain.py` | `prerace_facts`, `build_prompt`, `fallback_explanation`, `call_groq`, `explain` |
| `tests/test_retrieval_templates.py` | static checks on every template (no Neo4j) |
| `tests/test_retrieval_retrieve.py` | `to_params`, `choose_template`, `retrieve` with a fake runner (no Neo4j) |
| `tests/test_retrieval_live.py` | every template on the live graph; known answers against MS1 CSVs |
| `tests/test_prediction_predict.py` | MS1's known probabilities, SHAP additivity, prefill sources |
| `tests/test_prediction_explain.py` | prompt parts, fallback, fake LLM, leakage of facts |
| `eval/qa_test_set.csv`, `eval/qa_gold.py` | QA items; gold rows computed at evaluation time |
| `eval/explanation_cases.csv`, `eval/explanation_cases.py` | 5+ driver-and-race cases and their run |
| `eval/error_analysis.py` | failures grouped by stage |
| `eval/results/` | outputs of the eval scripts |
| `docs/report/report.md` | report skeleton; Member 2's sections filled |
| `study/` (local only) | this plan, the hand-over note, the study guide |

---

### Task 2: Question types and hand-over note (Tue 1 Dec)

**Files:** Create `study/handover-note.md` (local; you send it).

**Interfaces:** Produces the 11 labels and the entity keys (`drivers`, `constructor`, `circuit`, `race`, `season`, `year_from`, `year_to`) and the `retrieve` output shape below. Members 1, 3 and 4 depend on them.

- [ ] **Step 1:** Re-read MS2's `queries.txt` (done: Q1-Q5 above) and dump the MS1 notebook's data engineering questions with a short script (never Read the `.ipynb`). Note which intents they back up.
- [ ] **Step 2:** Finalise the 11 intents from prompt 3.1 with the brief-checks table: row of the brief's table, hops per template, number of entities, new vs MS2 Q1-Q5. **Hop** = one relationship traversed. Show it in the chat for approval.
- [ ] **Step 3:** Write the hand-over note: for Member 1, the labels, one-line meanings, the entities each needs (required / optional) and the parameter names; for Members 3 and 4, the `retrieve` shape, `EMPTY_MESSAGE`, `missing` and `graph`. Confirm that Member 1's prompt already uses the same keys (it does: `drivers`, `constructor`, `circuit`, `race`, `season`, `year_from`, `year_to`, plus `missing` and `ambiguous`, which `retrieve` ignores).
- [ ] **Step 3b:** Raise a gap with Member 1. Brief 4.a fills the prediction form from "pre-race information" in the message ("Predict Norris at Miami starting from P5"), but Member 1's extractor covers only drivers, teams, circuits, races and years. Agree who turns such phrases into `prefill`'s `given` dict (`{"grid_pos": 5}`), and in which feature names.
- [ ] **Step 4:** Point out to Member 3 that the qualitative sheet's "40 in total" assumes 10 intents. We have 9 retrieval intents plus `out_of_scope` = 40 if `podium_prediction` (no grounded answer) is left out. Agree it with Member 3.

```python
retrieve(intent, entities) -> {
    "template": "race_classification",       # None when nothing ran
    "cypher": "<the template text>", "params": {"race_id": 1020, ...},
    "rows": [{"position": 1, "driver": "Max Verstappen", ...}],   # [] -> EMPTY_MESSAGE, no LLM call
    "scope": "Grand Prix results only; sprints are not in the graph.",
    "graph": None or {"nodes": [{"key": "Driver:830", "label": "Driver", "name": "Max Verstappen"}],
                      "edges": [{"source": "Result:24966", "target": "Driver:830", "type": "BY_DRIVER",
                                 "statement": "(Result 24966)-[:BY_DRIVER]->(Driver Max Verstappen)"}]},
    "missing": None or "a race (Grand Prix and year)"}
```

### Task 3: Cypher templates (Wed 2 - Thu 3 Dec)

Skills: **neo4j-cypher-skill**, Neo4j MCP (read-only), **superpowers:test-driven-development**.

**Files:** Create `retrieval/__init__.py`, `retrieval/templates.py`, `tests/test_retrieval_templates.py`, `tests/test_retrieval_live.py`.

**Interfaces (produces):**
```python
PARAMETERS = ["driver_id", "driver_2_id", "constructor_id", "circuit_id", "race_id", "season", "year_from", "year_to"]
TEMPLATES = {"driver_record": {"intent": "driver_performance", "needs": ["driver_id"],
                               "optional": ["year_from", "year_to", "circuit_id"],
                               "cypher": "...", "graph_cypher": None, "scope": "..."}, ...}
INTENT_TEMPLATES = {"driver_performance": ["driver_record"], ...}   # order retrieve tries them
```

Starting catalogue (each tried on the live graph through the MCP before it is written down):

| Template | Intent | Needs | Optional | Answers |
|---|---|---|---|---|
| `driver_record` | driver_performance | driver | range, circuit | starts, wins, podiums, points, average and best finish |
| `constructor_record` | constructor_performance | constructor | range | entries, starts, wins, podiums, points, classified, reliability |
| `teammate_head_to_head` | head_to_head | 2 drivers | constructor, range | per team: shared races, finished ahead, points, out-qualified |
| `race_classification` | race_result | race | - | top 10 with team, grid, points, status; the fastest-lap holder; graphical |
| `circuit_facts` | circuit_info | circuit | range | location, country, GPs held, first and last year, most wins |
| `race_grid` | qualifying_grid | race | - | pole sitter, front row, most places gained (computed) |
| `driver_qualifying` | qualifying_grid | driver | range | qualifying entries, poles, front rows, Q3 appearances, average position |
| `race_pit_stops` | pit_stops | race | driver | fastest stop, stops per driver |
| `team_pit_stops` | pit_stops | constructor + range | - | stops, average and fastest stop (team via the driver's Result in that race) |
| `team_changes` | season_history | year_from + year_to | - | drivers who changed teams (MS2 Q5 generalised) |
| `season_summary` | season_history | season | - | races, drivers, different winners, points leader |
| `driver_retirements` | retirements | driver | range | non-classified statuses and counts |
| `constructor_retirements` | retirements | constructor | range | the same for a team |

The three pre-race fact templates for Task 6 (`driver_circuit_before`, `driver_season_before`, `team_season_before`) also go in `TEMPLATES` with `intent: "podium_prediction"`, take `race_id` and filter `earlier.date < race.date` inside the query.

- [ ] **Step 1: Write the static tests** (`tests/test_retrieval_templates.py`), no Neo4j:
  - `test_every_parameter_is_known`: every `$name` found by `re.findall(r"\$(\w+)", cypher)` is in `PARAMETERS` and in that template's `needs + optional`; every `needs` name appears in its cypher.
  - `test_every_template_ends_with_limit_or_aggregation`: the last clause matches `LIMIT \d+$` or the `RETURN` clause contains `count(`, `sum(`, `avg(`, `min(`, `max(` or `collect(`.
  - `test_every_column_is_named`: every item in the final `RETURN` has `AS name`.
  - `test_every_intent_has_templates`: the 9 retrieval intents each have at least one entry in `INTENT_TEMPLATES`, every listed name exists, and every non-fact template is listed exactly once.
  - `test_brief_checks`: at least 3 templates have 2 or more hops (counted from a `hops` field checked by hand), at least 2 intents take 2 or more entities.
- [ ] **Step 2:** Run `pytest tests/test_retrieval_templates.py -q`. Expected: FAIL (`retrieval.templates` not found).
- [ ] **Step 3:** For each template: write the Cypher in the MCP, run it on 2-3 parameter sets (including an empty one), show the rows, then add it to `templates.py` with its `scope`. Decide D8 (red-flag stops) from a query over the 481 stops.
- [ ] **Step 4:** Run the static tests. Expected: PASS.
- [ ] **Step 5: Live tests** (`tests/test_retrieval_live.py`, skip if Neo4j or `../MS1/acl-ms1-f1-podium-prediction/f1_dataset/` is missing):
  - `test_hamilton_silverstone_before_2020`: `driver_record` with `driver_id=1, circuit_id=9, year_to=2019` gives starts 13 and wins 6, and the same two numbers from a pandas count on `results.csv`, `races.csv` and `status.csv`.
  - `test_known_answers_match_pandas`: 3-4 more cross-checks: 2019 German GP winner (race 1020); Williams reliability 2014-2021; poles in a season; fastest stop of a 2023 race.
  - `test_optional_slot_off_means_no_filter`: career wins of driver 1 are at least his 2021 wins.
  - `test_every_template_runs`: each template, with one sample parameter set, returns at least 1 row whose keys are the named columns.
  - `test_same_parameters_same_rows`: two runs of each template are equal.
- [ ] **Step 6:** Run `pytest -q`. Expected: all pass, live tests pass (not skipped) on this PC.
- [ ] **Step 7:** simplify; verification; ask before committing.

### Task 4: `retrieve()` (Thu 3 Dec; first question end to end with Members 1 and 4)

Skill: **superpowers:test-driven-development**.

**Files:** Create `retrieval/retrieve.py`, `tests/test_retrieval_retrieve.py`; extend `tests/test_retrieval_live.py`.

**Interfaces:**
- Consumes: `PARAMETERS`, `TEMPLATES`, `INTENT_TEMPLATES` (Task 3); Member 1's entities dict.
- Produces:
```python
EMPTY_MESSAGE = "The knowledge graph has no data for that question."
to_params(entities: dict) -> dict            # every name in PARAMETERS; None when absent (D4)
choose_template(intent: str, params: dict) -> str or None
run_query(cypher: str, params: dict) -> list of dict          # read transaction (D6)
run_graph(cypher: str, params: dict) -> {"nodes": [...], "edges": [...]}
retrieve(intent: str, entities: dict, run=run_query) -> dict  # the Task 2 shape
```

- [ ] **Step 1: Write the failing tests** (fake runner, no Neo4j):
  - `test_to_params_maps_every_slot`: `{"drivers": [{"id": 1}, {"id": 822}], "race": {"id": 1020, "name": "German Grand Prix", "year": 2019}, "season": 2021}` gives `driver_id 1, driver_2_id 822, race_id 1020, season 2021, year_from 2021, year_to 2021`, the rest `None`.
  - `test_ignores_missing_and_ambiguous_keys`: Member 1's `missing` and `ambiguous` never become parameters.
  - `test_choose_template_prefers_race_then_driver`: `qualifying_grid` with `race_id` gives `race_grid`; with only `driver_id`, `driver_qualifying`; with neither, `None`.
  - `test_missing_returns_what_is_needed`: `retrieve("race_result", {})` gives `template None`, `rows []`, `missing "a race (Grand Prix and year)"`, and the fake runner is never called.
  - `test_empty_rows`: a fake runner returning `[]` gives `rows == []` with `template`, `cypher` and `params` filled.
  - `test_no_template_intents_raise`: `retrieve("out_of_scope", {})` and `retrieve("podium_prediction", {...})` raise `ValueError` (the app routes them elsewhere).
- [ ] **Step 2:** Run them. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement. `run_graph` uses the driver's `result_transformer_=neo4j.Result.graph` and builds node keys `"Label:id"` from each label's id property, and statements from `rel.start_node`, `rel.type`, `rel.end_node`. One `GraphDatabase.driver` is created on first use from `shared.config.load_config()`.
- [ ] **Step 4:** Live additions: `test_write_is_refused` (a `CREATE` through `run_query` raises); `test_pit_stops_2005_is_empty` (`race_pit_stops` for a 2005 race id looked up in the graph gives `[]`); `test_race_classification_graph` (edges only of MS2 types, directions as in Global Constraints).
- [ ] **Step 5:** Run `pytest -q`. Expected: all pass.
- [ ] **Step 6:** simplify; verification; show Members 1 and 4 a real call; ask before committing.

### Task 5: Prediction (Fri 4 Dec)

Skills: **superpowers:test-driven-development**, **context7** (shap/lime if unsure), **dataviz** (the plot).

**Files:** Create `prediction/__init__.py`, `prediction/predict.py`, `tests/test_prediction_predict.py`.

**Interfaces:**
- Consumes: `models/ms1_bundle.joblib`, `data/prerace_features.csv`, `models/feature_specs.json`; `prepare` imported from `ms1_export.check_bundle` (not copied, so there is one copy of MS1's preprocessing).
- Produces:
```python
load_bundle() -> dict                                   # loaded once, kept in a module variable
prefill(driver_id: int, race_id: int, given: dict or None = None) -> {
    "values": {feature: float}, "source": {feature: "user" | "table" | "median"},   # D9
    "row_found": bool, "constructor_id": int or None, "circuit_id": int or None,
    "race_name": str or None, "race_date": str or None}
predict(values: dict, driver_id=None, race_id=None) -> {
    "probability": float, "podium": bool, "threshold": 0.171,
    "actual_finish": int or None, "actual_podium": bool or None}                   # D10
explain_local(values: dict) -> {
    "base_value": float, "logit": float, "probability": float,
    "contributions": [{"feature", "label", "value", "shap", "without_probability"}],  # sorted by |shap|, all 19
    "lime": [{"rule": str, "weight": float}], "lime_r2": float, "lime_local_prediction": float}
shap_plot(local: dict, top: int = 8) -> matplotlib Figure
```
`without_probability = sigmoid(logit - shap)`: the probability the model would give without that one push (exact, because SHAP values of this linear model add up in log-odds; **log-odds** = log(p / (1 - p))).

- [ ] **Step 1: Write the failing tests:**
  - `test_norris_abu_dhabi_2024`: `prefill(846, 1144)` then `predict` gives `round(p, 3) == 0.691`, `podium True`, `actual_finish 1`.
  - `test_doohan_abu_dhabi_2024`: probability rounds to 0.005, `podium False`. (Doohan's driverId looked up in the graph, not recalled.)
  - `test_verstappen_belgium_2023`: `prefill(830, 1110)` gives `round(p, 2) == 0.76`; `explain_local` gives `round(base_value, 2) == -3.91` and `round(sum of shap, 2) == 5.09`.
  - `test_shap_adds_up_to_logit`: `base_value + sum(shap) == logit` within 1e-6, and `sigmoid(logit) == probability`.
  - `test_without_probability`: for the top contribution, `without_probability == sigmoid(logit - shap)`.
  - `test_user_values_win_and_are_marked`: `prefill(846, 1144, {"grid_pos": 5})` gives `values["grid_pos"] == 5`, `source["grid_pos"] == "user"`, other sources `"table"`.
  - `test_blank_in_row_becomes_median`: a row with a blank `quali_pos` (looked up in the table) gives the training median and source `"median"`.
  - `test_pair_not_in_table`: a pre-2003 pair gives `row_found False`, every source `"median"`; `predict` runs; `actual_finish None`.
  - `test_lime_matches_ms1`: Verstappen 2023 Belgium gives `round(lime_r2, 2) == 0.47` and `round(lime_local_prediction, 2) == 0.22`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement with the exact explainer setup in Global Constraints. Build the explainers once, then reuse them. `shap_plot`: horizontal bars of the top contributions, labelled with `feature_specs` labels and values, up and down in two colours.
- [ ] **Step 4:** Run `pytest -q`. Expected: all pass; check_bundle still prints ALL CHECKS PASSED.
- [ ] **Step 5:** Agree the names with Member 4; simplify; verification; ask before committing.

### Task 6: Explanation (Sat 5 Dec)

Skills: **context7** (`ChatGroq`), **superpowers:test-driven-development**.

**Files:** Create `prediction/explain.py`, `tests/test_prediction_explain.py`.

**Interfaces:**
- Consumes: Task 5's `prefill`, `explain_local`; Task 4's `run_query`; the fact templates from Task 3; `bundle["global_shap"]`.
- Produces:
```python
prerace_facts(driver_id: int, race_id: int, constructor_id: int or None) -> [{"template", "cypher", "params", "rows"}]
build_prompt(values: dict, local: dict, facts: list, driver_name=None, race_name=None) -> str
fallback_explanation(local: dict) -> str
call_groq(prompt: str, model: str) -> {"text": str, "input_tokens": int, "output_tokens": int}
explain(values, local, facts, model=DEFAULT_MODEL, call=call_groq, driver_name=None, race_name=None) -> {
    "text": str, "prompt": str, "model": str, "error": None or "API connection error",
    "latency_s": float, "input_tokens": int or None, "output_tokens": int or None}
```
`DEFAULT_MODEL` is the Groq model Member 3 deploys (agreed in this task).

- [ ] **Step 1: Write the failing tests:**
  - `test_prompt_has_three_parts`: the prompt contains a persona line, a context block (feature values with labels, top 3 up and top 3 down contributions with their "without this push" probability, MS1's global SHAP order, the graph facts) and the task rules (only the context; no cause; plain words; say roughly how much).
  - `test_features_named_by_label`: every feature the prompt names uses its `feature_specs.json` label (explanation fidelity is measured on these).
  - `test_api_failure_falls_back`: a fake `call` that raises gives `error == "API connection error"` and `text == fallback_explanation(local)`.
  - `test_fallback_has_no_causal_words`: the fallback contains none of "because", "caused", "due to", "led to", "results in".
  - `test_fake_llm_is_used`: a fake `call` returning `"ok"` gives `text "ok"` and the token counts it returned.
  - Live (skip without Neo4j): `test_facts_exclude_the_scored_race`: Norris at the 2024 Abu Dhabi GP; the circuit fact's podium rate equals the table's `circuit_podium_rate` for (846, 1144), and its starts equal a pandas count of his earlier Yas Marina races.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement; check the current `ChatGroq` usage with context7. Read the key only through `load_config()`; a missing key counts as an API failure. Long timeout (gpt-oss-120b once took over 30 s).
- [ ] **Step 4:** Run `pytest -q`; then one live call for Norris 2024 Abu Dhabi and show the text. Expected: tests pass; the text names only features in the context and uses no causal wording.
- [ ] **Step 5:** simplify; verification; ask before committing.

### Task 7: Input design for Member 4 (Fri 4 Dec)

**Files:** Create `docs/report/prediction_input.md`.

- [ ] **Step 1:** With pandas, print each feature's observed min, max, share of blanks and training median from `data/prerace_features.csv`, and check that they match `models/feature_specs.json`.
- [ ] **Step 2:** Write the table: feature, label, input type (number, integer or 0/1 switch), unit, valid range and why (the observed 2003-2024 range), help text, default (training median). Add the cross-field notes for help text only (rookie means 0 career starts and a first visit; a pit-lane start means the back of the grid). Show it, then send it to Member 4.

### Task 8: QA test set and gold (Sun 6 Dec)

**Files:** Create `eval/qa_test_set.csv`, `eval/qa_gold.py`, output `eval/results/qa_gold.json`.

- [ ] **Step 1:** Write the CSV with columns `id, question, intent, entities` (JSON of ids, looked up in the graph), `template, kind, follows`. Include 4 different questions for each of the 9 retrieval intents (agreed with Member 3), 4 `out_of_scope` (non-F1 and F1 data the graph lacks), 2 `podium_prediction`, ambiguous names (Schumacher, Hamilton), 3 follow-up pairs (`follows` = id of the earlier item), and 2 or more empty results (pit stops in a 2005 race). At least 30 items in total.
- [ ] **Step 2:** `eval/qa_gold.py` runs `retrieve(intent, entities)` for every retrieval row at evaluation time and saves template, params and rows. No hand-written numbers. Run it, show the counts per kind and the empty ones.

### Task 9: Explanation cases (Sat 5 Dec)

**Files:** Create `eval/explanation_cases.csv`, `eval/explanation_cases.py`, output `eval/results/explanation_cases.json`.

- [ ] **Step 1:** Cases (ids looked up in the graph): Norris 2024 Abu Dhabi, Doohan 2024 Abu Dhabi, Verstappen 2023 Belgium, Norris 2024 Miami, Leclerc 2024 Abu Dhabi. Include at least one predicted podium and one predicted non-podium.
- [ ] **Step 2:** The script runs prefill, predict, explain_local, prerace_facts and explain, caches each Groq reply, and saves the probability, class, actual finish, top contributions, facts, prompt and text. Run it and show the table.

### Task 10: Report skeleton and README text (Sun 6 Dec)

**Files:** Create `docs/report/report.md`.

- [ ] **Step 1:** Write every section 6 heading with its owner (page 8) and a "to do" line.
- [ ] **Step 2:** Fill Member 2's sections: question types and examples (the table with entities, one example and the template's real result from `qa_gold.json`), prediction input design (Task 7), explanation cases (Task 9), and my improvements and limitations.
- [ ] **Step 3:** Draft the README paragraphs (pre-race features, schema unchanged, refused questions) in the report for Member 4 to merge into `README.md`.

### Task 11: Study guide (first version after Task 6, final after Task 12)

Skills: **anthropic-skills:pdf**, **dataviz**.

**Files:** Create `study/member-2-study-guide.md` and the PDF.

- [ ] **Step 1:** Read `../MS1/F1_Study_Guide.pdf` with pypdf for its style.
- [ ] **Step 2:** Write the 11 sections of prompt section 5, every number from a run or a named file; build the PDF; show it.

### Task 12: Error analysis (Mon 7 Dec, after Members 1 and 3 have run the QA set)

**Files:** Create `eval/error_analysis.py`, output `eval/results/error_analysis.csv`.

- [ ] **Step 1:** Agree the input files with Members 1 and 3 (their predictions and answers per QA id).
- [ ] **Step 2:** For each QA item, assign the first stage that failed: intent, entity, query, the model misread the rows, hallucination. Print counts per stage and 1-2 real examples each; write them into the report.

### Task 13: Hand-over and merge

Skills: **code-review**, **superpowers:requesting-code-review**, **superpowers:finishing-a-development-branch**.

- [ ] **Step 1:** `pytest -q`, `check_bundle.py`, review; fix what is real.
- [ ] **Step 2:** When you say so: `git status`, then merge `m2-retrieval` into `Milestone3`.
