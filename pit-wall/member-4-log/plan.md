# Member 4 (and Member 2 remainder): integration, app, QA run, report, study guide — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (chosen, see D1), with
> superpowers:test-driven-development, superpowers:systematic-debugging, superpowers:verification-before-completion.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Connect Members 1–3's stages into one working Streamlit assistant (session cache, follow-ups,
clarifications, log, retrieval trace, prediction view with validated manual input), run the whole pipeline on
the QA set for the error analysis, finish the report and README, merge the human ratings when they exist, and
write the team study guide.

**Architecture:** Plain-function session logic in `app/session.py` turns one message into a plain "turn" dict
(stage functions are keyword arguments whose defaults are the real ones, the project's existing idiom, e.g.
`retrieve(..., run=run_query)`). `app/trace.py`, `app/turn_log.py` and `app/prediction_form.py` hold the
trace, log and form logic. `app/streamlit_app.py` only draws. `eval/llm_qa_runs.py` reuses
`app.session.understand` so the QA run follows the real follow-up rules.

**Tech Stack:** Python 3.10, Streamlit 1.65.0 (`st.tabs(key=, on_change="rerun")`, `st.graphviz_chart` with a
DOT string, `st-key-<key>` CSS classes — all checked in the installed source), Neo4j driver, Groq through
Members 1–3's code, scikit-learn 1.7.2 (weighted kappa), Playwright MCP (smoke test, diagram render),
Markdown + xhtml2pdf (study guide, pit-wall only).

**Spec:** `MS3 description.pdf` (the only source of requirements; text extracted 7 Dec 2026) and the session
prompt pasted on 7 Dec 2026 (copy in `pit-wall/pit-wall/claude-setup/prompts/prompt-member-4.md`).

## Context (why)
`app/` does not exist; Members 1–3 merged into `Milestone3` (dc1fddb) and will not answer. Member 4 owns
section 5 of the brief and the session/clarification/log parts of 1.b and 3.b; the user is also Member 2 and
owes the whole-pipeline run (`qa_runs.csv`) and report section 7. The report still has "To do"s (sections 1,
3, 5, 7, 9, 10, 11) and the README is "work in progress". The evaluation (≈50 min) asks every member to explain
the whole pipeline, hence the team study guide. Deadline Thu 10 Dec 2026, 23:59.

## Verified facts this plan builds on (7 Dec 2026)
- `pytest -q`: **354 passed** (Neo4j up). `ms1_export/check_bundle.py`: ALL CHECKS PASSED.
- Claude scan: only `docs/report/member2_report.pdf` matches; `git log Milestone3..member4` is empty.
  `.claude/settings.json` has `"attribution": {"commit": "", "pr": "", "sessionUrl": false}`.
- Rating forms `pit-wall/ratings/rater-{1,2}.xlsx`: 120 rows each (brief's 40 items × 3 models), columns
  `item, question, answer, hint, Fluency (1-5), Causal (Y or blank), row` (row hidden), **0 rows scored**.
  The sheet CSV has 138 rows (rows 121–138 = 6 explanations, not rated).
- Live probes: `extract_entities("How many podiums did Schumacher get?")` → ambiguous 23/30/854 with no slot
  in the output; "Who won at the Red Bull Ring in 2020?" → ambiguous races 1031/1032; "Who won the 2020 Monaco
  Grand Prix?" → `no_race` + `season: 2020`; "Michael" → nothing (first names are not matched); "Predict Norris"
  → missing `['race']`; "How did he do against Bottas?" → one driver, missing `['second driver']`.
  `classify` gives `none` for "Lewis Hamilton", "the 2021 British Grand Prix", "Michael Schumacher",
  "Styrian Grand Prix", "yes".
- `eval/llm_qa_runs.carry_over` fills every unnamed slot from the cache, so con-1 (Williams) would inherit
  drv-4's driver 1 and circuit 9 and be scored an "entity" failure by `error_analysis.same_entities`.
- Only `race_classification` has a `graph_cypher`. `st.graphviz_chart` takes a DOT `str` without the
  `graphviz` package; networkx is not needed (requirements unchanged).

## Decisions (made for the user; each goes into the ledger with reason and cost)
- **D1 Execution:** executing-plans (native), TDD per task — interfaces are tightly coupled; the user runs an
  xhigh review at the end. Cost if wrong: no per-task independent review.
- **D2 Session state:** one plain dict per browser session (`new_session()`); stage functions injected as
  keyword arguments with real defaults.
- **D3 Follow-up rule:** a message is a follow-up when the classifier says `none` **or** the message alone
  leaves something missing (`extract_entities(...)["missing"]` non-empty, e.g. "he"). A follow-up merges into
  the cache slot by slot; a complete new question **replaces** the cache. Reason: all four brief follow-ups
  pass, and stale optional slots (a Silverstone filter, a 2019 race) cannot leak into a new question.
- **D4 Merge rules** (`merge_entities`): years are one slot; a named slot replaces the cached one; a cached
  **race is split into its circuit and year** when the message names a circuit or a year ("2019 German GP" →
  "And in 2018?" asks about the 2018 race at the same circuit); a circuit plus one season becomes a race
  when the intent needs one, reusing `nlu.entities.circuit_to_race` (two races → ambiguous, none →
  `no_race`); `head_to_head` naming one driver keeps the cached other driver first.
- **D5 Clarification:** ambiguous names → a pending question with candidates, asked one at a time; the reply
  picks a candidate by clicking a button (which submits the candidate's name) or typing (every word of the
  reply in exactly one candidate's name; "yes" when there is one candidate). Missing entities → ask with
  `still_missing`'s slots; the reply runs through the normal follow-up path. The text sent to the models
  after a clarification is `original question + " (" + reply + ")"`. A reply that matches nothing is handled
  as a new message (the pending question is dropped; it lives for one message only).
- **D6 Cache:** holds only identified slots (`drivers, constructor, circuit, race, season, year_from,
  year_to`). The intent is cached for the 9 retrieval intents and `podium_prediction`. `out_of_scope`,
  `unsure`, `no_race` and a Neo4j failure leave cache and intent unchanged.
- **D7 Views:** `st.tabs(["Chat", "Prediction"], key="view", on_change="rerun")`; a prediction turn sets
  `switch_to` and calls `st.rerun()`; the top of the script sets `st.session_state.view` **before** the tabs
  are drawn (Streamlit refuses a widget-state change after the widget is drawn). Only the open tab is drawn.
- **D8 Graph drawing:** DOT text → `st.graphviz_chart`; node table, edge table, statements beside it.
- **D9 Form:** 19 `st.number_input`s **without** min/max (so an out-of-range value reaches `input_problems` and
  is refused with its message rather than clamped silently); unit and range in the label/help; defaults gray
  through CSS on `.st-key-feature_<name> input`; a value the user changes becomes `user` (normal colour, and
  "given by the user" in the explanation prompt). Manual mode starts blank, with "Fill the blanks with
  training medians".
- **D10 Explanation model:** `prediction.explain.explain` with its default (`openai/gpt-oss-20b`, deployed).
- **D11 Log:** `logs/turns.jsonl` (already gitignored), one JSON line per model answer and one per no-model
  turn or prediction; a sidebar download button.
- **D12 Failures:** a Neo4j driver error during a turn → "The knowledge graph (Neo4j) cannot be reached …"
  (distinct from "API connection error"); the sidebar shows Neo4j status only (no Groq status, since the
  brief allows only "API connection error" for a failed call).
- **D13 QA run:** `run_pipeline` calls `app.session.understand` (carry_over removed), drops any pending
  clarification before each item (the set never answers one), adds `--pause` (default 20 s) and columns
  `intent_method`, `outcome`, and prints fallback counts. Smallest change to Member 3's file that makes the
  error analysis measure the real system; test first.
- **D14 Error analysis:** a representation mismatch between gold and run (e.g. qual-5 gold = circuit 9 +
  2023, run = the race id) is fixed in `eval/error_analysis.py`'s comparison, test first — only if the run
  shows it.
- **D15 Ratings:** merge script in `pit-wall/ratings/merge_ratings.py` (system `py -3`, openpyxl); summary in
  the repo, `eval/llm_ratings.py` (new file in Member 3's prefix, listed as outside my lanes) with
  `tests/test_llm_ratings.py` on synthetic sheets in `tmp_path` only. Quadratic-weighted Cohen's kappa from
  scikit-learn.
- **D16 Diagram:** Mermaid source `docs/report/figures/architecture.mmd`, rendered to `architecture.png` in
  the Playwright browser; the PNG goes in report section 1 and the study guide.
- **D17 Member 1's text:** copied into report sections 3, 9, 10, 11 with numbers checked against
  `eval/results/intent_*.csv`; `docs/report/intent_classification.md` is left as Member 1 wrote it.
- **D18 README:** the report appendix's three paragraphs move into README.md; the appendix is removed.
- **D19 Code-review command:** check the accepted targets of `/code-review` (claude-code-guide agent or the
  docs) before giving the command.

## Global Constraints
- Fixed texts, reused from `llm.contract`: `REFUSAL_TEXT`, `NO_DATA_TEXT` ("The knowledge graph has no data
  for that question."), `API_ERROR_TEXT` ("API connection error"), `PREDICTION_ROUTE_TEXT`.
- Out-of-scope: fixed refusal, no trace, no model call, cache unchanged. No rows: no model call.
- Threshold 0.171 from the bundle; the model is never retrained; SHAP/LIME via `prediction.predict`.
- No screenshot upload, photo, voice or generated-chart path (`st.chat_input` keeps `accept_file=False`,
  `accept_audio=False`).
- Plain functions and dicts, no classes; short "why" comments; `app/streamlit_app.py` only draws.
- Writes only in `app/`, `tests/test_app_*.py`, `docs/report/`, `README.md`, `.gitignore`,
  `requirements.txt`, `retrieval/`, `prediction/`, `eval/qa_*`, `eval/error_analysis*`, the pit-wall; in
  `nlu/`, `llm/`, `eval/intent_*`, `eval/llm_*` only the smallest needed fix, test first, ledgered.
- No mention of Claude, Claude Code, Anthropic or AI assistance in the repo. Skill output →
  `pit-wall/pit-wall/member-4-log/`. Screenshots show only the app.
- Never `git commit/push/merge/rebase` on `member4`; print commands after `git status` + `git add --dry-run`
  and the scan. Pit-wall: commit and push after each finished task, no attribution line.
- Never open `config.txt`; use `load_config()` / `has_groq_key()`. Never touch MS1/MS2 folders.
- Groq free plan: 8,000 tokens/minute per model; pace batch runs.
- Ids in assertions come from the graph (live tests assert names via `driver_name_of`/`race_name_of`);
  unit tests use clearly fake ids (9001…).

## Review Focus
1. Neo4j stops mid-session → the turn says the database cannot be reached; no crash; cache unchanged
   (test in Task 2).
2. No Groq key → classifier falls back to rules; both answer columns show "API connection error" and the
   rows read out (test in Task 3; checked again in the smoke test).
3. A brand-new question typed while a "which one?" question is pending → answered as a new question
   (test in Task 2).
4. The user clears a pre-filled field, or types 30 for the grid → refused with the field's message and no
   probability (test in Task 5).
5. Rows holding Neo4j/`datetime` dates reach the trace and the log → JSON-safe (test in Task 3).

---

### Task 0: Set up the logs and the baseline
**Files:** Create `pit-wall/pit-wall/member-4-log/plan.md` (this plan), `member-4-log/ledger.md`.
- [ ] Copy this plan to `member-4-log/plan.md` (its Context and Decisions sections are the brainstorming
  design; no separate spec file, since skill output stays in the pit-wall); write the ledger header, D1–D19 as
  "Ruling: … — reason — cost if wrong", and the baseline line (354 passed; check_bundle passed; scan clean;
  forms 0/120 scored).
- [ ] Commit and push the pit-wall: `git -C "<pit-wall>" add pit-wall/member-4-log` → commit
  "Pit wall: Member 4 plan and ledger" → `push origin pit-wall`.

### Task 1: The entity cache (`app/session.py`, part 1)
**Files:** Create `app/__init__.py`, `app/session.py`; Test `tests/test_app_session.py`.
**Interfaces — Produces:**
- `SLOTS = ["drivers", "constructor", "circuit", "race", "season", "year_from", "year_to"]`,
  `YEAR_SLOTS = ["season", "year_from", "year_to"]`
- `new_session() -> {"intent": None, "entities": {}, "pending": None, "history": [], "turns": 0}`
- `is_follow_up(intent_label: str, named: dict) -> bool`
- `merge_entities(cache: dict, named: dict, intent: str, tables=None) -> (entities: dict, ambiguous: list)`
  — `ambiguous` holds `{"slot", "text", "candidates"}` items; `entities` may hold `no_race`.
- `cache_rows(state) -> list[{"slot", "value"}]` (names plus ids, for the sidebar).
- [ ] **Failing tests** (fake tables with fake ids): `test_and_in_2020_keeps_the_driver_and_replaces_the_season`,
  `test_what_about_norris_keeps_the_season`, `test_a_year_replaces_a_range` (cache `year_to: 2019`, named
  `season: 2014` → no `year_to`), `test_a_complete_new_question_is_not_a_follow_up`
  (`is_follow_up("driver_performance", {"drivers": [...], "missing": []}) is False`),
  `test_a_pronoun_question_is_a_follow_up` (`missing: ["driver"]` → True), `test_a_cached_race_moves_to_the_new_year`
  (race 9001 "German Grand Prix" 2019 at circuit 9101 + `season: 2018` → race 9002),
  `test_a_cached_race_moves_to_a_named_circuit`, `test_circuit_and_year_with_two_races_is_ambiguous`
  (→ one item, slot "race", 2 candidates), `test_circuit_and_year_with_no_race_gives_no_race`,
  `test_head_to_head_keeps_the_cached_other_driver`, `test_merge_keeps_only_slots` (no `missing`,
  `ambiguous` in the result).
- [ ] Run `.venv/Scripts/python -m pytest tests/test_app_session.py -q` → fails (module missing).
- [ ] Implement; `tables=None` means `nlu.names.get_tables()`, loaded only when a race or circuit is involved.
- [ ] Run → pass. Ledger status line with the test count; commit and push the pit-wall.

### Task 2: One message → one turn (`app/session.py`, part 2)
**Interfaces — Produces:**
- `KINDS = ["answer", "no_data", "clarify", "rephrase", "refusal", "no_race", "prediction", "db_down"]`
- Texts: `REPHRASE_TEXT = "I could not tell what you are asking. Could you rephrase the question?"`,
  `DB_DOWN_TEXT = "The knowledge graph (Neo4j) cannot be reached, so I cannot answer now. Start the database
  and ask again."`, `no_race_text(name) -> 'The knowledge graph has no race for "<name>": it was not held, or
  it is outside 1950-2024.'`, `ambiguous_text(item)` ("Schumacher matches more than one driver: Ralf
  Schumacher (1997-2007), … Which one do you mean?"; one candidate: "Did you mean Jackie Lewis
  (1961-1962)?"), `missing_text(slots)` (via `llm.answer.clarify_text`, slot words "a driver", "a second
  driver", "a team", "a circuit", "a race (Grand Prix and year)", "a season or a range of years").
- `slot_of(candidate, tables) -> "driver" | "team" | "circuit" | "race"` (match on id **and** name).
- `pick_candidate(reply, candidates) -> dict | None`.
- `understand(state, message, classify=classify, extract=extract_entities, retrieve=retrieve, tables=None)
  -> turn` with turn keys `id, message, question, kind, intent, method, classifier, entities, from_cache,
  retrieval, ctx, text, candidates, prediction, answers`. `ctx` is `llm.contract.build_ctx(...)` for
  `answer`/`no_data`; `prediction` is `{"driver", "race", "given": read_given(question)}`. `missing` and
  `ambiguous` are read with `.get(..., [])`, because the existing QA-run test's fakes omit them.
- [ ] **Failing tests** with fake stages: the brief's chain (`How many points did Lewis Hamilton score in
  2018?` → `And in 2020?` → `What about Norris?` → `2021?` → `What is the capital of France?` → `How many
  points did he score in 2019?`) asserting entities, `from_cache`, refusal with `retrieval is None` and cache
  unchanged; `test_schumacher_asks_and_a_typed_first_name_picks` ("Michael" → driver 30, retrieve called
  once, question "… (Michael)"); `test_yes_picks_the_only_candidate`; `test_a_new_question_drops_the_pending_one`;
  `test_missing_race_is_asked_then_answered_from_the_reply`; `test_double_header_reached_by_a_follow_up_is_asked`;
  `test_no_race_does_not_call_retrieve_or_cache`; `test_none_without_a_cached_intent_asks_to_rephrase`;
  `test_unsure_asks_to_rephrase_and_keeps_the_cache`; `test_empty_rows_give_no_data_and_a_ctx`;
  `test_prediction_routes_with_given_values` ("… starting from P5" → `given == {"grid_pos": 5.0}`, retrieve not
  called); `test_neo4j_failure_gives_db_down_and_keeps_the_cache` (fake extract raises
  `neo4j.exceptions.ServiceUnavailable`).
- [ ] Run → fail; implement; run → pass.
- [ ] Live test `tests/test_app_live.py` (skips when `is_reachable()` is False): the brief's chain with the
  real `extract_entities` and `retrieve` and a dict-backed fake classifier (no API), asserting
  `driver_name_of(params["driver_id"])` and the years; Schumacher candidates' names come from the graph.
- [ ] Run the full suite; ledger; commit and push the pit-wall.

### Task 3: Answers and the turn log (`app/session.py` part 3, `app/turn_log.py`)
**Interfaces — Produces:**
- `answer_turn(turn, model_a, model_b, compare=compare_models) -> turn` — fills `turn["answers"] =
  [left.to_log(), right.to_log()]` only for kind `answer`.
- `run_turn(state, message, model_a, model_b, **stages) -> turn` — understand, answer, append to history.
- `app/turn_log.py`: `LOG_PATH` (`<repo>/logs/turns.jsonl`), `turn_records(turn, session_id) -> list[dict]`,
  `prediction_record(form, values, sources, outcome, session_id) -> dict`, `append_log(records, path=LOG_PATH)`.
- [ ] **Failing tests** (`tests/test_app_answer_log.py`, `FakeProvider` from `llm.providers`):
  `test_two_models_get_the_same_prompt`; `test_failed_call_shows_api_error_and_the_rows`
  (`error == "API connection error"`, answer == `read_rows(ctx)`); `test_no_model_kinds_never_call_compare`;
  `test_a_record_has_the_briefs_fields` (`user_message, intent, entities, template, cypher, rows, prompt,
  answer, model_id, latency_s, input_tokens, output_tokens`); `test_dates_in_rows_are_logged_as_text`;
  `test_append_log_writes_one_line_per_record` (tmp_path).
- [ ] Run → fail; implement (records reuse `llm.contract.jsonable`); run → pass; ledger; pit-wall commit.

### Task 4: The QA run uses the real session (Member 3's `eval/llm_qa_runs.py`, smallest change)
**Files:** Modify `eval/llm_qa_runs.py`; Test `tests/test_llm_eval.py` (add one test, keep the existing one).
- [ ] **Failing test** `test_pipeline_does_not_carry_slots_into_a_new_question`: a drv-4-like item (driver,
  circuit, `year_to`) then a con-1-like item (team, range) → the second row has `driver_ids == ""` and
  `circuit_id == ""`. Run → fails with `carry_over`.
- [ ] Change `run_pipeline(items, models, classify, extract_entities, retrieve, answer_key, provider=None,
  pause_s=0, sleep=time.sleep)` to call `understand(state, question, classify, extract_entities, retrieve)`
  after `state["pending"] = None`; asked = kind in (`clarify`, `rephrase`); answer with `llm.answer.answer`
  on `turn["ctx"]` for kind `answer`; add columns `intent_method`, `outcome`; `--pause` (default 20); print
  counts of `rules_fallback` and `fallback`. Remove `carry_over`; update the docstring.
- [ ] Both tests pass; full suite passes.
- [ ] Evidence for report section 9: a scratchpad script (not committed) replays the QA set with gold intents
  and the real extractor through `carry_over` and through `understand`, and prints how many in-scope items
  get parameters different from the gold ones under each. Record both numbers in the ledger.
- [ ] Launch `.venv/Scripts/python -m eval.llm_qa_runs` in the background (≈20–25 min; unit-test work
  continues meanwhile, no other Groq use until it ends). Ledger; pit-wall commit.

### Task 5: The prediction form logic (`app/prediction_form.py`)
**Interfaces — Produces:** `feature_names()`, `widget_key(feature) -> "feature_" + feature`,
`form_from_chat(request) -> form`, `blank_form() -> form`, `fill_medians(form) -> form`,
`current_sources(form, values) -> dict`, `gray_features(sources) -> list`, `gray_css(features) -> str`,
`field_label(feature) -> str`, `field_help(feature) -> str` (help + "Valid range: min to max."),
`run_prediction(values, form, sources, facts_fn=prerace_facts, explain_fn=explain) -> dict`
(`{"problems": [...]}` or `{"problems": [], "result", "local", "facts", "explanation"}`),
`finish_text(result) -> str` ("P1 (podium)", "P15 (no podium)", "unknown (race not in the data)").
form = `{"mode": "chat"|"manual", "driver_id", "race_id", "driver_name", "race_name", "constructor_id",
"values", "source"}`.
- [ ] **Failing tests** (`tests/test_app_prediction.py`; bundle and CSV only, fakes for facts/explanation):
  `test_chat_form_marks_the_typed_grid_as_user` (Norris 846 / race 1126, `given {"grid_pos": 5.0}` →
  `source["grid_pos"] == "user"`, every other source table/median, `gray_features` excludes grid_pos);
  `test_an_edited_value_becomes_user`; `test_blank_form_is_refused_with_19_messages_and_no_probability`;
  `test_grid_30_is_refused_with_the_range_message` ("Grid position must be from 1 to 24.");
  `test_a_cleared_field_is_refused_as_missing`; `test_valid_chat_row_gives_probability_class_and_actual`
  (Norris, 2024 Miami: probability 0.333 to 3 dp, podium True, `finish_text` "P1 (podium)");
  `test_gray_css_targets_the_widget_keys`.
- [ ] Run → fail; implement; run → pass; ledger; pit-wall commit.

### Task 6: The retrieval trace (`app/trace.py`)
**Interfaces — Produces:** `graph_to_dot(graph) -> str`, `node_table(graph) -> list[{"key","label","name"}]`,
`edge_table(graph) -> list[{"source","type","target"}]`, `statements(graph) -> list[str]`,
`entity_rows(turn) -> list[{"slot","value","from"}]` ("this message" / "cache"),
`trace_view(turn) -> dict | None` (None for refusal, rephrase, db_down, no_race, clarify, prediction).
- [ ] **Failing tests** (`tests/test_app_trace.py`): `test_refusal_has_no_trace`; `test_graph_trace_has_drawing_tables_and_statements`
  (a 3-node fake graph → DOT has `->` per edge and the `type` labels; tables have 3 and 2 rows; statements
  copied); `test_quotes_in_names_are_escaped_in_dot`; `test_non_graphical_trace_shows_the_value`
  (`graph is None` → `trace["value"] == rows`); `test_entity_rows_mark_cached_slots`.
- [ ] Run → fail; implement; run → pass; ledger; pit-wall commit.

### Task 7: The Streamlit app (`app/streamlit_app.py`, draw only)
**Files:** Create `app/streamlit_app.py` (puts the repo root on `sys.path`, explained in a comment).
- [ ] Sidebar: "Model A"/"Model B" selectboxes over `llm.config.COMPARE` (B excludes A; defaults
  `gpt-oss-20b`, `qwen3.8-27b`); **Entity cache** table (`cache_rows`) with the cached intent; Neo4j status
  (`is_reachable`, cached briefly); "New conversation"; turn-log download; name tables warmed once with
  `st.cache_resource`.
- [ ] Chat tab: history in one thread (`st.chat_message`); answer turns → two columns headed by
  `model_id`, each showing `st.error("API connection error")` when `error` and the answer; the "Retrieval
  trace" expander from `trace_view` (intent + classifier method, entity table with source, graph: graphviz
  drawing + node table + edge table + statements, else the value; Cypher + parameters; raw rows; the prompt);
  clarify turns → the question plus candidate buttons on the pending one (button submits the name);
  `st.chat_input` processed in the main run with `st.spinner`; every turn written with `append_log`.
- [ ] Prediction tab: header (driver, race, "from the chat" / "manual entry"); "Start a manual entry" and
  "Fill the blanks with training medians"; 19 number inputs in 3 columns (keys `widget_key`, labels/help
  from Task 5, gray CSS via `st.html(gray_css(...))`, a "default" caption under gray fields); **Predict** →
  problems as `st.error` lines and no probability, or metrics (probability, class at 0.171, actual finish)
  then two columns: `st.pyplot(shap_plot(local))` beside the explanation (+ "API connection error" when
  `error`); expanders for LIME, graph facts, explanation prompt; `prediction_record` logged.
- [ ] `run-app` skill quick check: app starts, one question renders. Ledger; pit-wall commit.
- [ ] **simplify** skill over `app/`; rerun `pytest -q`.

### Task 8: Smoke test in the real app (run-app + Playwright), then checkpoint 1
Wait for the background QA run to finish first (shared Groq quota).
- [ ] Script, each with a screenshot under `pit-wall/pit-wall/member-4-log/screenshots/`: "Who won the 2019
  German Grand Prix?" (two columns, trace with drawing/tables/statements); "How many podiums did Leclerc get
  in 2022?" (value trace); the four follow-ups after "How many points did Lewis Hamilton score in 2018?" with
  the sidebar cache visibly changing, an out-of-scope question in between (refusal, no trace, cache kept);
  "How many podiums did Schumacher get?" → click "Michael Schumacher"; "What was the fastest pit stop at the
  2005 Australian Grand Prix?" (no data, no model columns); "Predict Norris at the 2024 Miami Grand Prix
  starting from P5" → Prediction tab opens, grid normal, others gray (check computed colour), Predict →
  probability/class/actual P1, SHAP beside explanation; manual entry with Grid position 30 → refused, no
  probability.
- [ ] Failures → systematic-debugging, test first, fix, rerun.
- [ ] Copy the best screenshots to `pit-wall/pit-wall/study-guides/figures/` and `docs/report/figures/`.
- [ ] Checkpoint 1: `git status`, `git add --dry-run app tests docs eval README.md`, the scan, then print the
  PowerShell commit commands (message without attribution). Ledger; pit-wall commit.

### Task 9: Error analysis and report section 7
- [ ] Read the run's printed fallback counts; if any classifier `rules_fallback` or answer `fallback`, rerun
  with `--pause 40`.
- [ ] `.venv/Scripts/python -m eval.error_analysis`. If a failure is only a representation mismatch (D14),
  write the failing test in `tests/test_retrieval_error_analysis.py`, fix `same_entities`, rerun.
- [ ] Write section 7: counts per stage per model (from the printed table and
  `eval/results/error_analysis.csv`), one or two real examples per stage with the question, what happened and
  the answer text from `qa_runs.csv`; stages with no failure say so. Ledger; pit-wall commit.

### Task 10: Report and README
- [ ] Diagram: write `docs/report/figures/architecture.mmd` (preprocessing: classify → extract → session
  cache; retrieval: templates on the MS2 graph; LLM layer: two models / fallback; interface: chat view and
  trace, log; prediction path: chat or manual → prefill → saved MS1 model → SHAP/LIME → graph facts →
  explanation; both paths on one graph); render it to `architecture.png` in the Playwright browser.
- [ ] Section 1: diagram, a paragraph per stage, the hand-over dicts, the session rules (D3–D6), routing
  table (kind → what the user sees → model called?), log fields, the two views with 2 app screenshots.
- [ ] Section 3 from Member 1's 3.1–3.6 (numbers checked against `intent_accuracy.csv` 48/66 0.727,
  64/66 0.97 and `intent_held_out_accuracy.csv` 51/53, 53/53; confusion matrix images); Member 1's
  improvements into section 9 and limitations into section 10; section 11 intent set (66 questions, 6 per
  label).
- [ ] Member 4's rows in 9 (the Task 4 carry_over numbers; issues found in Tasks 1–8, each with evidence) and
  10 (session lives in one browser tab; a reply must name a candidate; "they" is read as a team; the
  explanation uses the deployed model only; the log is a local file).
- [ ] Section 5: method text now; numbers marked "waiting for the two raters" until Task 11.
- [ ] Remove every "To do"; end with a table mapping each brief section 6 bullet, each test-set bullet and
  each submission-guideline item to a report section or file.
- [ ] README: what it is, setup, **run the app** (command, the two views, `logs/turns.jsonl`), the three
  appendix paragraphs (then delete the appendix from the report), evaluation commands table (command →
  output → report section), tests, folder map; keep Member 3's section; remove "Work in progress".
- [ ] Verify: `git grep -n -i "to do" docs/report/report.md README.md` prints nothing; scan clean. Ledger;
  pit-wall commit.

### Task 11: Ratings (report section 5)
**Files:** Create `eval/llm_ratings.py`, `tests/test_llm_ratings.py`, `pit-wall/pit-wall/ratings/merge_ratings.py`.
- `summarise(sheet_rows) -> {"by_model": {model_id: {"mean_fluency_r1", "mean_fluency_r2", "y_r1", "y_r2"}},
  "fluency_exact_agreement", "fluency_weighted_kappa", "causal_exact_agreement", "n"}` over rows 1–120 that
  both raters scored; `main()` prints it from the CSV.
- [ ] **Failing tests** on synthetic rows in `tmp_path`: identical raters → agreement 1.0, kappa 1.0; a known
  small table → the kappa `cohen_kappa_score(..., weights="quadratic")` gives; rows 121–138 ignored; only
  one rater filled → no agreement figures. Run → fail; implement; pass.
- [ ] `merge_ratings.py`: reads each form's "Rate" sheet, puts `Fluency (1-5)` and `Causal (Y or blank)` into
  `rater<N>_*` of CSV row `row` (blank causal → `N` only when fluency is filled), writes `utf-8-sig`.
  Never rerun `eval.llm_qual_sheet`.
- [ ] **Only when the user says "the rating forms are filled"**: merge, `python -m eval.llm_ratings`, write
  section 5 (mean fluency per model, exact agreement and weighted kappa explained in plain words, Y count per
  model, raters blind to models, rows 121–138 not rated and why). One form only → that rater, no agreement.
  None back when everything else is done → leave "waiting" and tell the user.

### Task 12: Team study guide and hand-over
- [ ] Capture real hand-over dicts with a scratchpad script (one question end to end, the Schumacher
  clarification, the four follow-ups, one prediction) and paste the printed output.
- [ ] Write `pit-wall/pit-wall/study-guides/team-study-guide.md` in the member-2 guide's style (opening that
  stands alone; numbered sections with "Where to look"; bold definitions; snippets read line by line; real
  numbers and screenshots; amber Trap boxes; "If they ask…" tables; "Reason not documented" where needed):
  repo map and how to run everything; one question end to end with a clarification; follow-ups and the
  cache; each member's part (condensing the member-1 and member-2 guides; Member 3 from `llm/`, the README,
  report 4, 5, 8); one prediction end to end; the brief compliance map (requirement → code → report section →
  how to show it in the app); the demo script (Groq down, Neo4j down, making the repo public, deleting the
  pit-wall branch first); per member deep questions, traps on one page, a quiz with answers.
- [ ] Build: `.venv/Scripts/python pit-wall/pit-wall/study-guides/build_study_guide.py <md> <pdf>` (needs
  `markdown`, `xhtml2pdf` in the venv; else system `py -3`); check the PDF with the pdf skill (page count,
  images present).
- [ ] `pit-wall/pit-wall/handover/member-4-handover.md` (how to run the app, what the session logic does, the
  turn dict, where the log goes); update the pit-wall README table. Ledger; pit-wall commit.

### Task 13: Final verification and hand-off for the user's review
- [ ] `pytest -q`, `ms1_export/check_bundle.py`, smoke test re-run (Task 8 script), the scan over files and
  `git log Milestone3..member4` — show the output.
- [ ] finishing-a-development-branch (commands only): `git status`, `git add --dry-run`, print the member4
  commit and push commands and the PR step for the user.
- [ ] Check `/code-review`'s accepted targets (D19) and give the exact xhigh command covering `app/ nlu/
  retrieval/ prediction/ llm/ eval/ shared/ ms1_export/ tests/`.
- [ ] revise-claude-md for the local `CLAUDE.md` and `pit-wall/pit-wall/claude-setup/CLAUDE.md` (app facts,
  commands). Final summary to the user (section 8 of the prompt).
- [ ] After the user's review: receiving-code-review — verify each finding, fix test first, rerun the tests
  and the smoke test, print new commit commands.

## Verification (end to end)
- `.venv/Scripts/python -m pytest -q` → all pass (354 + the new app/eval tests).
- `.venv/Scripts/python -m streamlit run app/streamlit_app.py` + the Task 8 Playwright script → screenshots
  of every brief item; the refused manual row shows no probability.
- `eval/results/qa_runs.csv` and `error_analysis.csv` exist; report section 7 quotes their counts.
- Report and README: no "To do"; the mapping table covers brief section 6 and the submission guidelines.
- The scan prints only `docs/report/member2_report.pdf`; `git log --format=%B Milestone3..member4` is clean.
