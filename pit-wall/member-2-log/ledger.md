# SDD ledger — plan: study/member-2-plan.md

Ruling: ledger kept in study/ instead of .superpowers/sdd/ — the session's lane rule allows new files only in the listed folders, and study/ is local-only — cost if wrong: none (bookkeeping only).
Ruling: execution pauses at every approval point the plan names (and before every commit) — the user's "approve before changing" rule overrides the skill's continuous execution — cost if wrong: slower progress.

## Pre-flight (shared interfaces)
| Producer -> consumer | Produced | Consumed | Finding |
|---|---|---|---|
| T3 -> T4 | PARAMETERS, TEMPLATES, INTENT_TEMPLATES | same names | consistent |
| T4 -> T4 tests | retrieve(intent, entities, run=run_query) | fake runner for rows | graphical templates also call run_graph; Ruling: retrieve also takes run_graph_query=run_graph so tests can fake both — cost if wrong: one extra keyword argument |
| T5 -> T6 | prefill(...)["constructor_id"], explain_local(...) | prerace_facts(driver_id, race_id, constructor_id) | consistent |
| T3/T4 -> T6 | fact templates take race_id, driver_id, constructor_id; run_query | prerace_facts | consistent; circuit and date come from the race inside the query |
| T6 test vs MS1 | graph "podium rate at this circuit before this race" | table circuit_podium_rate | MS1's exact definition (circuit id? podium = positionOrder <= 3?) to be checked in T6 before asserting equality |
| T4 -> T8 | retrieve | qa_gold.py | consistent |
| T5/T6 -> T9 | prefill, predict, explain_local, prerace_facts, explain | explanation_cases.py | consistent |

Task 0: complete (setup checks, 1 Dec 2026: pytest 15 passed; check_bundle ALL CHECKS PASSED; graph 51,113 nodes / 163,510 rels; branch m2-retrieval)
Task 1: complete (plan written and approved, 1 Dec 2026)
Task 2: complete (intent table + hand-over note in study/handover-note.md; user said "finish the whole of member 2 tasks", 1 Dec)
Task 3: Ruling: run_query (the Neo4j connection) is built in Task 3, not Task 4 - the live template tests need it - cost if wrong: none.
Task 3: Ruling: D8 red-flag stops - every pit-stop figure leaves out stops >= 120 s (data: no stop between 109.3 s and 123.1 s; 481 stops in 29 races above) - one rule is simpler to explain than "count but don't average" - cost if wrong: stop counts in those 29 races are lower than the raw data.
Task 3: Ruling: D3 only race_classification is graphical - head_to_head and team_changes answers are numbers/lists; their subgraphs would need dozens of Result nodes - cost if wrong: one more graph_cypher to add.
Task 3: Ruling: templates whose final RETURN does not aggregate end with LIMIT 1 (circuit_facts, season_summary, retirements) - the brief says "end with LIMIT or an aggregation" - cost if wrong: none.
Task 3: Ruling: no CYPHER 25 prefix; plain Cypher that also runs on Neo4j 5 - teammates may run older Neo4j - cost if wrong: none (server runs 2026.10, both languages).
Task 3: Ruling: driver_qualifying returns both fastest_in_qualifying (quali P1) and started_from_pole (grid 1) - Verstappen 2023: 13 vs 12; they differ after grid penalties - cost if wrong: one extra column.
Task 3: Ruling: race_grid has an optional driver_id ("asked driver" part) - a race + driver qualifying question is natural - cost if wrong: one UNION part.
Task 3: Ruling: simplify is run once per module (retrieval after T4, prediction after T6, eval after T12) instead of after every step - fewer passes over the same code - cost if wrong: none.
Task 3: complete (tests: pytest tests/test_retrieval_templates.py tests/test_retrieval_live.py -> 7 + 14 passed, live tests not skipped)
Task 4: Ruling: retrieve() also takes run_graph_query=run_graph (pre-flight row) and sends/shows only the template's own parameters, not all 8 - a shorter trace - cost if wrong: none.
Task 4: note: run_graph was written before its live test (its unit tests need Neo4j); the live test checks every edge against MS2's directions.
Task 4: verified: a write in run_query raises Neo.ClientError.Statement.AccessMode ("Writing in read access mode not allowed").
Task 4: complete (tests: pytest -q -> 48 passed; live retrieve tests not skipped)
Task 5: Ruling: LIME explainer is built fresh for every explanation (SHAP explainer is built once) - LIME's random generator advances with each call, so a reused explainer gives a different answer the second time; MS1's numbers (R2 0.47, local 0.22) need a fresh seeded one - cost if wrong: ~0.1 s per explanation.
Task 5: Ruling: chart colours red = pushed up, blue = pushed down (SHAP convention, as in MS1); palette validated (CVD dE 23.1, contrast >= 3:1); legend under the chart after the first render showed it covering a label - cost if wrong: none.
Task 5: note for the study guide: Verstappen 2023 Belgium, "Team podiums per race, last 10 races = 1.50" pushes DOWN (-0.43) - correlated team-form features in a linear model, not a racing fact.
Task 5: complete (tests: pytest tests/test_prediction_predict.py -> 15 passed: Norris 0.691, Doohan 0.005, no-quali 0.330, Verstappen 0.76, base -3.91, sum +5.09, LIME 0.47/0.22)
Simplify (retrieval): applied - run_template() split out of retrieve(); unknown_parameters() helper shared by two tests; brief multi-entity count uses entity parameters only; MISSING_TEXT keys tested; live tests send the app's exact parameters via run_template + to_params; removed test_same_parameters_same_rows (could not fail; Ruling: determinism rests on the ORDER BY tie-breakers - cost if wrong: none); tightened named-column check; ORDER BY comment corrected. Skipped: "asks_for" per template (a test now guards MISSING_TEXT instead); removing the static RETURN parser (keeps an offline check). Suite 66 passed.
Task 6: Ruling: DEFAULT_MODEL = "openai/gpt-oss-20b" until Member 3 names the deployed model - one constant to change - cost if wrong: none.
Task 6: Ruling: gpt-oss models are called with reasoning_effort="low"; an empty reply (a reasoning model that used its tokens on reasoning) counts as a failed call -> "API connection error" + fallback - cost if wrong: a rare fallback where a retry might have worked.
Task 6: Ruling: template_ready() helper in retrieve.py, shared by choose_template and prerace_facts (reuse) - cost if wrong: none.
Task 6: verified live: Norris 2024 Abu Dhabi, gpt-oss-20b, 1.3 s, 1237 in / 260 out tokens, no causal wording; leakage test: graph podium rate at circuit before race == MS1 circuit_podium_rate for every driver of races 1144 and 1110.
Task 6: complete (tests: pytest tests/test_prediction_explain.py -> 13 passed, live tests not skipped)
Efficiency (retrieval): applied max_transaction_retry_time=5 - with Neo4j down, live tests now skip in ~14 s instead of ~43 s per probe. Not applied (outside lane): config.example.txt uses localhost, which costs ~2 s per new connection on Windows (IPv6 tried first); 127.0.0.1 measured 0.05 s - to tell the user.
Task 7: complete (docs/report/prediction_input.md; evidence: every spec min/max equals the observed 2003-2024 range, bundle medians == training medians; form window is 10 races - Norris 1144 podium rate 0.4 = last 10, not 0.2 = last 5; FORM_WINDOW = 5 in cell 46 is reset to 10 in cell 51)
Task 8: Ruling: entities are stored as id columns (driver_ids "846;817", race_id, ...) instead of JSON in a CSV cell - readable in Excel, no quoting - cost if wrong: none.
Task 8: complete (eval/qa_test_set.csv 55 items: normal 37, follow_up 3, out_of_scope 7, prediction 2, ambiguous 3, empty 3; eval/qa_gold.py -> eval/results/qa_gold.json, every expected template ran, 3 empty; tests/test_retrieval_qa_set.py 7 passed)
Simplify (prediction): applied - predict() uses check_bundle.podium_chance; prepare_row() helper; is_podium() shared by predict and the prompt; dead shap-version branches removed; fallback_sentence() helper; REASONING_EFFORT dict; is_reachable() in retrieve.py shared by the live test files; two tautological tests replaced by independent ones (sigmoid(SHAP sum) == predict_proba; feature at its training mean == without_probability); fact tests check returned rows (first race of a season has no season facts) instead of Cypher text. Skipped: a shared llm/ call_groq with Member 3 (outside my lane - raise with Member 3); efficiency items (each turn ~240 ms; nothing worth changing). Suite 88 passed; check_bundle ALL CHECKS PASSED.
Task 9: debugging record (systematic-debugging). Symptom: first run, case 6 -> "API connection error" (cause not recorded: explain() swallowed it); later runs: intermittent calls of ~21.9 s, all HTTP 200, no retries logged.
  Evidence: case 6 prompt alone OK (1.4 s); rate-limit headers: 8,000 tokens/min, ~1,500 per explanation; DNS -> 2 IPv4 addresses, both connect in 0.08 s; Groq server timings 0.4 s (queue <= 0.22 s) on a fast run; a full run with httpcore phase logging: all calls 0.7-1.6 s.
  Hypotheses: (1) tokens-per-minute limit -> NOT confirmed (stalls also happened at ~4,500 tokens/min, all 200 OK); (2) unreachable address / TCP timeout -> NOT confirmed (both addresses fine). Root cause of the stalls: NOT FOUND (intermittent, external, not reproduced with phase logging).
  Handling: explain() now returns error_detail (exception type + message) for the turn log - test RED->GREEN; eval pacing 15 s between real calls kept as a precaution (6 calls back to back ~9,000 tokens > 8,000/min); comment states only the arithmetic.
Task 9: complete (eval/explanation_cases.csv 6 cases: 4 predicted podium, 2 not; 2 misses (Leclerc 1144 p=0.065 finished 3rd; Verstappen 1123 p=0.868 finished 19th); eval/results/explanation_cases.json: 6/6 model explanations, no causal words)
Task 12: Ruling: built and tested now, before Members 1 and 3 have pipeline runs - eval/error_analysis.py assigns each failure to its FIRST failing stage from eval/results/qa_runs.csv (format in its docstring; to agree with Members 1, 3, 4); prints "does not exist yet" until then. Measured now: with gold intent+entities, 43/43 retrieval items ran the expected template (query stage: 0 failures). Tests 9 passed. Cost if wrong: the input format may need one rename when agreed.
Task 10: complete (docs/report/report.md: all section-6 headings with owners; Member 2 sections filled from qa_gold.json / explanation_cases.json; README paragraphs drafted in the appendix; prediction_input.md linked). Corrected one unevidenced claim before finishing ("2026 returned zeros" -> verified: ungrouped count gives [{races: 0}], grouped gives []).
Task 11: complete (study/member-2-study-guide.md -> .pdf, 11 pages, built by study/build_study_guide.py with markdown + xhtml2pdf + pypdfium2 installed in .venv only; pages 1 and 4 rendered and checked; list rendering fixed in the builder; every number from a run in this session).
Task 11: note: 12 results in the graph ('107% Rule' 9, 'Injury' 3; positionText F, 0 laps) count as starts under MS2's rule but not under MS1's took_the_start - documented as a trap, templates keep MS2's convention.
Final review: fresh reviewer (opus), resumed once after a usage-limit stop. Verdict "with fixes"; 0 critical; Review Focus 1-5 all pass.
Final: fixed I2 (defaults shown as facts in the explanation prompt) - test_defaults_are_marked_as_not_known RED->GREEN; explain/build_prompt take prefill's source; TASK rule added; 6 cases rerun (Doohan: 5 defaults marked).
Final: fixed I3 (team_changes counted renamed teams) - test_renamed_teams_are_not_team_changes RED->GREEN; 2020->2021: 4 changes + 2 renames; 2023->2024: 0 + 5; qa_gold recomputed; suite 100/100.
Final: Ruling: I1 (circuit + year -> race id) stays with Member 1 (their prompt, step 4, already says so); written into the hand-over note and report 2.3 - retrieve gets a race id - cost if wrong: the race intents ask the user for a race instead of answering.
Final: fixed report wording (graded Important: misinforms graders): hops are hand-counted and the test checks the field; out-of-range refusal is the form's (predict refuses missing values); "new intents" counts out_of_scope and podium_prediction as the brief does, 5 among retrieval intents alone.
Final: note: case 5 explanation flagged "because" - on reading it states the threshold rule, not a feature as a cause; reported as a word-list false positive.
Final: minor (deferred): M1 shared-drive wins/podiums counted per result (1950s only; now in report limitations).
Final: minor (deferred): M2 constructor_record reliability counts DNQ/Withdrew entries; constructor_retirements does not.
Final: minor (deferred): M3 to_params does not cast ids to int ("1" gives [] silently).
Final: minor (deferred): M4 average_stops_per_driver with a driver filter is that driver's own count; drivers with no stop are not in the average.
Final: minor (deferred): M5 test_write_is_refused accepts any exception; assert AccessMode.
Final: minor (deferred): M6 predict() does not check feature_specs min/max (the form does).
Final: minor (deferred): M7 explanation_cases.py race label fails for a pair outside the table (race_date None).
Final: minor (deferred): M8 actual finish is None before 2003 although the graph has it.
Final: minor (deferred): M9 team_changes with year_from == year_to returns [] ("no data").
Final: minor (deferred): M10 (fixed in the report wording instead).
Task 13: review done; NOT committed, NOT merged - waiting for the user (rule: commit only when asked).
Hand-over (user: "Member 1 isn't going to agree; do what's needed"): Ruling: I1 now handled in retrieve - a circuit + one year becomes the race id via RACE_AT_CIRCUIT_IN_YEAR (parameterised); two races -> missing "which race: A or B" - tests RED->GREEN (3 unit, 1 live); QA item qual-5 added (circuit + year only); gold recomputed, 56 items.
Hand-over: Ruling: brief 4.a chat prefill - prediction/given.py read_given(message) reads grid position, qualifying position and pit-lane start ("starting from P5", "qualified 3rd", "from the pit lane"); years are never read; out-of-range values dropped - 6 tests RED->GREEN - cost if wrong: an unusual phrasing is not read and the value stays a gray default.
Hand-over: study/handover-note.md rewritten as a final reference (no open questions). Suite 110 passed; check_bundle ALL CHECKS PASSED.
Final minors (user: "fix all the issues before I commit"): all fixed, each with a test that failed first:
  M1 driver wins/podiums once per race (count(DISTINCT CASE ... race END)) - test_shared_drive_podium_counts_once_per_race (Farina 642, 1955 Argentine GP, pandas cross-check).
  M2 Ruling: kept MS2's reliability definition (every entry; Williams 2014-2021 has 1 non-start, so aligning would move the brief's example from 0.831 to 0.834) and stated the difference in both scope notes - cost if wrong: one figure differs by 0.003.
  M3 to_params casts ids and years to int - test_ids_and_years_sent_as_text_become_integers.
  M4 race_pit_stops: average_stops_per_starter = whole race's stops / starters, driver filter applied after it - test_pit_stop_average_is_for_the_whole_race (Qatar 2023 now 2.7, was 3.0 per stopping driver).
  M5 test_write_is_refused asserts code Neo.ClientError.Statement.AccessMode.
  M6 input_problems(values) + predict refuses missing / out-of-range / fractional values - test_out_of_range_and_fractional_values_are_refused; the mean-identity test now scores with check_bundle.podium_chance directly.
  M7 explanation_cases uses driver_name_of / race_name_of from the graph - test_names_for_display.
  M8 actual finish before 2003 from the graph (DRIVER_RACE_FINISH, display only) - test_actual_finish_before_2003_comes_from_the_graph (Senna 102, race 321: P1).
  M9 a one-year range is also a season - test_a_one_year_range_is_a_season.
  Gold recomputed (56 items, no warnings); explanation cases reused from cache (prompts unchanged); suite 118 passed; check_bundle ALL CHECKS PASSED; report, input design, study guide and hand-over note updated.
