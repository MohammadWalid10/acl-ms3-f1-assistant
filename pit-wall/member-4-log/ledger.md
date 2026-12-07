# Ledger — plan: pit-wall/member-4-log/plan.md (Member 4, and Member 2's remainder)

One line per decision ("Ruling: ... — reason — cost if wrong") and one status line per finished task with its
evidence. Plan approved by the user on Mon 7 Dec 2026.

## Execution rulings
Ruling: ledger kept here, not in the skill's .superpowers/sdd workspace — the user's prompt puts skill output in pit-wall/member-4-log/ — cost if wrong: none (bookkeeping only).
Ruling: no commits on member4; "commit" steps become pit-wall commits, and member4 commit commands are printed for the user at checkpoints — the user commits member4 personally — cost if wrong: none.
Ruling: the plan's final whole-branch review is the user's own /code-review at xhigh, not a subagent reviewer — the user's prompt says they run it — cost if wrong: no independent read before the user's review.

## Design rulings (plan D1-D19)
Ruling: D1 executing-plans inline with TDD per task — tightly coupled interfaces; the user reviews at xhigh at the end — cost if wrong: no per-task independent review.
Ruling: D2 one plain dict per browser session; stage functions passed as keyword arguments with the real ones as defaults (the project's idiom, e.g. retrieve(..., run=run_query)) — tests and the QA run reuse the same code — cost if wrong: one extra argument per call.
Ruling: D3 a follow-up is a message the classifier labels `none`, or one whose own entities leave something missing; a follow-up merges into the cache slot by slot, a complete new question replaces it — the brief's four follow-ups pass and stale optional slots cannot leak into a new question — cost if wrong: a complete question meant as a follow-up loses optional cached slots.
Ruling: D4 merge: years are one slot; a named slot replaces the cached one; a cached race is split into its circuit and year when the message names a circuit or a year; circuit + one season becomes a race via nlu.entities.circuit_to_race when the intent needs one; head_to_head naming one driver keeps the cached other driver — "And in 2018?" after a race question must not answer the 2019 race again — cost if wrong: a race held at another circuit that year (German GP 2011) reads as no race.
Ruling: D5 clarification: ambiguous names asked one at a time with candidate buttons (a button submits the candidate's name) or a typed reply (all words in one candidate's name; "yes" for one candidate); missing entities asked and the reply goes through the follow-up path; the models get "original question (reply)" — a typed first name ("Michael") matches no driver in the extractor; the classifier labels clarification replies `none` (probe, 7 Dec) — cost if wrong: a reply that is really a new question naming the asked slot is read as the answer.
Ruling: D6 the cache holds only identified slots; the intent is cached for the 9 retrieval intents and podium_prediction; out_of_scope, unsure, no_race and a Neo4j failure change nothing — brief 1.b "an out-of-domain question does not clear the cache" — cost if wrong: none found.
Ruling: D7 views are st.tabs(key="view", on_change="rerun"); a prediction turn sets switch_to and reruns; the top of the script sets the tab before it is drawn — Streamlit 1.65 refuses a widget-state change after the widget is drawn (checked in the installed source) — cost if wrong: the switch needs one extra rerun.
Ruling: D8 the subgraph is drawn from a DOT string with st.graphviz_chart — no new dependency (networkx stays out of requirements.txt) — cost if wrong: none.
Ruling: D9 the 19 number inputs have no min/max; the range is in the help text and input_problems refuses out-of-range values with a message; defaults are gray via CSS on .st-key-feature_<name>; an edited value becomes "user" — a widget with min/max clamps silently, so the brief's "refused with a clear message, no probability" could never show — cost if wrong: the user can type any number (then it is refused).
Ruling: D10 the explanation uses prediction.explain's default model (openai/gpt-oss-20b, the deployed one) — report sections 4 and 6 already describe it — cost if wrong: the two chat models are not used for the explanation.
Ruling: D11 the log is logs/turns.jsonl (already in .gitignore), one JSON line per model answer and one per no-model turn or prediction, downloadable from the sidebar — cost if wrong: none.
Ruling: D12 a Neo4j driver error in a turn gives "The knowledge graph (Neo4j) cannot be reached ..."; the sidebar shows Neo4j status only, no Groq status — the brief allows only "API connection error" for a failed call — cost if wrong: a missing key is noticed only through that message.
Ruling: D13 eval/llm_qa_runs.py (Member 3's) uses app.session.understand instead of carry_over, drops a pending clarification before each item, gets --pause (default 20 s) and columns intent_method and outcome — carry_over fills every unnamed slot, so con-1 would inherit drv-4's driver 1 and circuit 9 and be scored an entity failure — cost if wrong: a small change in Member 3's file, ledgered and tested.
Ruling: D14 a gold/run representation mismatch in the error analysis is fixed in the comparison, test first, only if the run shows one — cost if wrong: none.
Ruling: D15 ratings: merge in pit-wall/ratings/merge_ratings.py (system py -3, openpyxl); summary in eval/llm_ratings.py with tests/test_llm_ratings.py on synthetic sheets only (new files in Member 3's eval/llm_ prefix, outside my lanes) — the report's numbers must be reproducible from the repo — cost if wrong: two new files in Member 3's area.
Ruling: D16 the architecture diagram is a Mermaid source rendered to PNG in the Playwright browser — one image for the report and the study guide PDF — cost if wrong: none.
Ruling: D17 Member 1's text is copied into report sections 3, 9, 10, 11 with numbers checked against eval/results/intent_*.csv; docs/report/intent_classification.md is left as written — no destructive change to a member's file — cost if wrong: the text exists twice.
Ruling: D18 the report appendix's three paragraphs move into README.md and the appendix is removed — the appendix was marked as a draft for the README — cost if wrong: none.
Ruling: D19 the /code-review targets are checked before the command is given — cost if wrong: none.

## Pre-flight (shared interfaces)
| Producer -> consumer | Produced | Consumed | Finding |
|---|---|---|---|
| T1 -> T2 | merge_entities(cache, named, intent, tables) -> (entities, ambiguous) | understand | consistent |
| T2 -> T3 | turn dict (kind, ctx, answers) | answer_turn, turn_records | consistent |
| T2 -> T4 | understand(state, message, classify, extract, retrieve) | run_pipeline (positional fakes) | consistent: understand's 3rd-5th parameters are positional |
| T2/T5 -> T7 | turn["prediction"] {driver, race, given} | form_from_chat(request) | consistent |
| T3/T5/T6 -> T7 | answer dicts (LLMResult.to_log()), trace_view, form | streamlit_app | consistent |

## Status
Task 0: baseline (7 Dec 2026): pytest 354 passed (Neo4j up); ms1_export/check_bundle.py ALL CHECKS PASSED; scan clean except docs/report/member2_report.pdf; git log Milestone3..member4 empty; .claude/settings.json attribution off; rating forms 0 of 120 rows scored.
Task 0: complete (plan and ledger saved here).
Task 1: complete (app/session.py cache part: new_session, is_follow_up, merge_entities, cache_rows; tests: pytest tests/test_app_session.py -> 14 passed after a collection failure "No module named 'app'").
Task 2: Ruling: a Neo4j failure during retrieval also restores the cache and intent (saved before the turn) — D6 says a database failure changes nothing, and retrieval runs after the cache update — cost if wrong: none.
Task 2: Ruling: an ambiguous item with no candidates (the QA-run test's fake) is treated as a driver without reading the name tables — keeps the fake-stage tests free of Neo4j — cost if wrong: none (the real extractor always lists candidates).
Task 2: complete (understand, pick_candidate, slot_of, clarification texts; tests: pytest tests/test_app_session.py -> 32 passed after ImportError for DB_DOWN_TEXT; tests/test_app_live.py -> 4 passed on the graph: brief chain Lewis Hamilton 2018/2020, Lando Norris 2020/2021/2019, refusal without retrieval; Schumacher -> Michael Schumacher; "And in 2018?" -> 2018 German Grand Prix; Red Bull Ring 2020 -> 2020 Styrian Grand Prix; full suite 390 passed).
Task 3: Ruling: a clarification or rephrase row of qa_runs.csv keeps answer "" (as before), other no-model rows get their fixed text — the existing Member 3 test asserts "" for the ambiguous item — cost if wrong: none.
Task 3: complete (answer_turn, run_turn, app/turn_log.py; tests: pytest tests/test_app_answer_log.py -> 11 passed after ImportError for answer_turn; includes missing key -> both columns "API connection error" + rows read out, dates logged as "2019-07-28").
Task 4: evidence: QA set replayed with gold intents and the real extractor (no API): carry_over gives 44 of 46 in-scope items entities that differ from the gold ones (e.g. con-1 inherits driver 1 and circuit 9); app.session.understand gives 1 (qual-5), then 0 after the D14 fix.
Task 4: Ruling (D14 triggered): eval/error_analysis.same_entities treats a circuit plus one year as the race it names (lookup with retrieval's RACE_AT_CIRCUIT_IN_YEAR, injectable for tests) — qual-5's gold writes Silverstone + 2023, the extractor writes the race id; both name the same race — cost if wrong: one Neo4j query per mismatching row.
Task 4: complete (eval/llm_qa_runs.py through app.session.understand, --pause, intent_method/outcome columns, fallback counts; tests: test_pipeline_does_not_carry_slots_into_a_new_question failed with driver_ids '1', then passed; test_a_circuit_and_year_match_the_race_they_name failed with TypeError, then passed; full suite 402 passed before the D14 test). QA run launched in the background with --pause 20.
