# Member 1 (intent classification, entity extraction) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Member 1's part of the MS3 Graph-RAG F1 assistant: two intent classifiers (rules, Groq LLM), entity extraction with missing/ambiguous detection, the labelled intent set, its evaluation (accuracy + confusion matrices), one improvement round and the report section.

**Architecture:** `nlu/` holds plain functions and dicts. `names.py` loads four name tables from Neo4j once; `entities.py` turns a message into Member 2's entities dict; `rule_classifier.py` and `llm_classifier.py` each return one label (or `none` / `unsure`); `classify.py` exposes the deployed one to Member 4. `eval/intent_eval.py` scores both classifiers on `eval/intent_test_set.csv`, caching every LLM reply.

**Tech Stack:** Python 3.10 (`.venv/bin/python`), neo4j 6.4.1 driver (through `retrieval.retrieve.run_query`), langchain-groq 1.1.3 (`ChatGroq`, called directly inside `nlu/`), pandas, matplotlib, pytest. No new dependencies.

**Spec:** `pit-wall/claude-setup/prompts/prompt-member-1.md` (approved as the design, 2 Dec 2026), the brief `MS3/GUC_573_70_74713_2026-11-19T18_49_33.pdf` §1.a, §1.b, §6, p. 8, and Member 2's interface `pit-wall/handover/member-2-handover.md` (wins over the prompt's draft intent table: `pit_stops` = race **or team**; `qualifying_grid` = race, or driver with optional season/range).

## Global Constraints

- Only create files in `nlu/`, `eval/intent_*`, `eval/results/intent_*`, `tests/test_nlu_*`, `docs/report/intent_classification.md`. (The prompt's `eval/eval_intents.py` is renamed `eval/intent_eval.py` to stay inside `eval/intent_*`.) Never edit Member 2's `retrieval/`, `prediction/`, `eval/qa_*`.
- Labels exactly: `driver_performance, constructor_performance, head_to_head, race_result, circuit_info, qualifying_grid, pit_stops, season_history, retirements, out_of_scope, podium_prediction`; plus the non-labels `none` (follow-up naming no new intent) and `unsure` (ask to rephrase).
- Entity keys exactly: `drivers` (list of `{"id","name"}`), `constructor`, `circuit` (`{"id","name"}`), `race` (`{"id","name","year"}`), `season`, `year_from`, `year_to` (ints), plus `missing` (list of str) and `ambiguous` (list of `{"text","candidates":[{"id","name","years"}]}`). Only keys the message names are present; `missing` and `ambiguous` are always present.
- A pronoun ("he", "his", "they") fills nothing; Member 4 fills it from the cache.
- Names compared after `normalise`: lower-case, accents removed (`unicodedata` NFKD), every non-alphanumeric run → one space, trimmed.
- Ids come from the graph, never from memory. Seasons 1950–2024; a year outside is kept (retrieve then says "no data").
- LLM classifier: Groq `openai/gpt-oss-20b`, temperature 0, low reasoning effort, called directly with `langchain-groq` inside `nlu/` (prompt decision 1: keeps Member 1 independent; a short timeout suits a classifier that runs on every message). Key read only through `shared.config.load_config()` / `has_groq_key`. Missing key or any failure → the rule classifier's label with `method: "rules_fallback"`.
- Free-plan limits for gpt-oss-20b: 1,000 requests/day, 8,000 tokens/minute. Cache every reply; on HTTP 429 wait 60 s and retry once.
- Plain functions and dicts, no classes, short comments that say why. Approve before each file change; commit only when the user asks, `git status` first. No AI/Claude mentions and no `Co-Authored-By`/"Generated with" lines anywhere committed.
- **After every task** (prompt §5): superpowers:verification-before-completion (run the tests, show the output), then **simplify**; on any unexpected failure superpowers:systematic-debugging before changing code. Code steps follow superpowers:test-driven-development. Define jargon on first use when explaining to the user.
- Tests run with `.venv/bin/python -m pytest -q`; tests needing Neo4j or a Groq key `pytest.skip` with a reason (Member 2's pattern in `tests/test_retrieval_live.py`).

## Review Focus

1. **Surnames that are ordinary words.** The graph has drivers surnamed Driver, May, Miles, Love, Mass, Green, Brown, Rose, Bell, Ward, Reed, Brooks, Oliver, Parsons. "Which driver won the most races at Monza?" must give no driver. → Task 4 test `test_common_word_surnames_need_full_name`.
2. **Accents, case, possessives.** "perez", "PÉREZ", "Pérez's" must all find Sergio Pérez. → Task 2 `test_normalise`, Task 4 `test_driver_accent_and_possessive`.
3. **A circuit with two races in one year.** "Predict Verstappen at the Red Bull Ring in 2020" → `race` not set, one `ambiguous` item listing the 2020 Austrian and Styrian GPs. → Task 4 `test_two_races_at_one_circuit_in_a_year_is_ambiguous`.
4. **A year after 2024.** "Who won the 2025 Monaco Grand Prix?" → rules give `out_of_scope`; entities keep `season: 2025` and no `race`. → Task 5 `test_year_after_2024_is_out_of_scope`, Task 4 `test_race_in_a_year_without_data`.
5. **Empty or junk input.** `""`, `"   "`, `"?"` must not raise: classifiers return `unsure`, `extract_entities` returns only `missing`/`ambiguous`. → Task 4 `test_empty_message`, Task 5 `test_empty_message_is_unsure`.

---

### Task 1: Intents and the hand-over note

**Files:**
- Create: `nlu/__init__.py` (empty), `nlu/intents.py`
- Test: `tests/test_nlu_intents.py`
- Notes (pit-wall worktree, not the work branch): `pit-wall/member-1-log/handover-note.md`

**Interfaces:**
- Produces: `LABELS` (list of the 11 labels, in the order above); `INTENTS` dict label → `{"description": str, "examples": [str, ...] (4–5), "needs": [[slot, ...], ...]}`. Slots: `"driver"`, `"second driver"`, `"team"`, `"circuit"`, `"race"`, `"season"`. `needs` is a list of alternatives; any one fully present satisfies the intent.

`needs` values (from the handover): driver_performance `[["driver"]]`; constructor_performance `[["team"]]`; head_to_head `[["driver","second driver"]]`; race_result `[["race"]]`; circuit_info `[["circuit"]]`; qualifying_grid `[["race"],["driver"]]`; pit_stops `[["race"],["team"]]`; season_history `[["season"]]`; retirements `[["driver"],["team"]]`; out_of_scope `[]`; podium_prediction `[["driver","race"]]`.

- [ ] **Step 1: Write the failing tests** — `test_labels_match_retrieval`: `set(LABELS) - {"out_of_scope","podium_prediction"} == set(retrieval.templates.INTENT_TEMPLATES)`; `test_every_intent_has_description_examples_needs`: description non-empty, 4 ≤ len(examples) ≤ 5, every slot in `needs` is one of the six; `test_examples_are_unique`: no example appears under two labels.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_nlu_intents.py -q` → FAIL (`nlu.intents` not found).
- [ ] **Step 3: Write `nlu/intents.py`.** Examples are *different questions*, not paraphrases; out_of_scope examples mix non-F1 ("Best pizza in Cairo?") and F1 data the graph lacks (weather, tyres, lap times, sprints, standings tables, salaries, after 2024).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Hand-over note** (≤ 10 lines) in the pit-wall notes: output shapes of `classify`, `extract_entities`, the `none`/`unsure` meaning, and that a pronoun fills nothing. Show it to the user to send to Members 2 and 4.
- [ ] **Step 6:** Ask before committing; then `git add nlu/__init__.py nlu/intents.py tests/test_nlu_intents.py && git commit -m "Add intent labels, descriptions, examples and required entities"`.

### Task 2: Name tables and `normalise`

**Files:**
- Create: `nlu/names.py`
- Test: `tests/test_nlu_names.py`

**Interfaces:**
- Consumes: `retrieval.retrieve.run_query(cypher, params) -> list[dict]`.
- Produces:
  - `normalise(text: str) -> str`.
  - `load_tables(run=run_query) -> dict` with keys `drivers` (`{"id","name","forename","surname","first","last"}`, years from Results), `constructors` (`{"id","name","ref"}`), `circuits` (`{"id","name","city","country","ref"}`), `races` (`{"id","name","year","circuit_id"}`).
  - `get_tables() -> dict`: loads once into module variable `TABLES`, then reuses it.
  - `TEAM_ALIASES`, `CIRCUIT_ALIASES`, `DRIVER_ALIASES`: dicts normalised alias → id.

Aliases to include (each id checked in the graph by a live test): teams — "redbull", "red bull racing" → 9; "mercedes amg", "merc", "amg" → 131; "scuderia ferrari" → 6; "alpine" → 214; "haas" → 210; "racing bulls", "visa cash app rb" → 215; "kick sauber" → 15. Circuits — "spa", "spa francorchamps" → 13; "interlagos" → 18; "cota" → 69; "yas marina" → 24; "losail" → 78; "monaco", "monte carlo" → 6; "barcelona", "catalunya" → 4 (city "Barcelona" otherwise matches two old circuits). Drivers — "checo" → Pérez's id (look it up).

- [ ] **Step 1: Write the failing tests** (fake `run` returning a tiny table, no Neo4j): `test_normalise`: `normalise("Pérez's") == "perez s"`, `normalise("  São-Paulo!! ") == "sao paulo"`, `normalise("NÜRBURGRING") == "nurburgring"`; `test_load_tables_shapes` (fake run → four lists with the keys above); `test_get_tables_loads_once` (a counting fake run is called 4 times across two `get_tables` calls). Live (skip if Neo4j down): `test_tables_counts` → 861 drivers, 212 constructors, 77 circuits, 1,125 races; `test_alias_ids_exist` → every alias id is in its table.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_nlu_names.py -q` → FAIL.
- [ ] **Step 3: Implement** (use the **neo4j-cypher-skill** for the queries). Four read-only Cypher queries with named columns and an aggregation or `LIMIT`; `get_tables(run=run_query)` accepts the fake for tests.
- [ ] **Step 4: Run** → PASS (live tests pass, not skipped, on this machine).
- [ ] **Step 5:** Ask before committing; commit `nlu/names.py tests/test_nlu_names.py`.

### Task 3: Years and ranges

**Files:**
- Create: `nlu/entities.py` (first part)
- Test: `tests/test_nlu_entities.py`

**Interfaces:**
- Produces: `extract_years(text: str) -> dict` with any of `season`, `year_from`, `year_to` (ints), and `consumed` (list of the matched year strings, so a race's year is not read twice).

Rules (first matching rule wins; years are `19xx`/`20xx` 4-digit tokens):
| Text | Result |
|---|---|
| "between 2014 and 2021", "from 2014 to 2021", "2014-2021", "2014–2021", "2014 to 2021" | `year_from 2014, year_to 2021` |
| "before 2020" | `year_to 2019` |
| "until/up to/through 2020" | `year_to 2020` |
| "since 2016", "from 2016" (no "to") | `year_from 2016` |
| "after 2015" | `year_from 2016` |
| two separate years ("in 2020 and 2021") | `year_from` = smaller, `year_to` = larger |
| one year | `season` |

- [ ] **Step 1: Write the failing tests**, one per row, plus `test_no_year` → no year keys, `test_follow_up_year_only`: `extract_years("2021?")` → `season 2021`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** with one regex per row, in the table's order.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5:** Ask before committing.

### Task 4: `extract_entities`

**Files:**
- Modify: `nlu/entities.py`
- Test: `tests/test_nlu_entities.py`

**Interfaces:**
- Consumes: `get_tables`, `normalise`, aliases (Task 2); `extract_years` (Task 3); `INTENTS[...]["needs"]` (Task 1).
- Produces: `extract_entities(message: str, intent: str, tables: dict | None = None) -> dict` (shape in Global Constraints; `tables=None` → `get_tables()`). Also `mentions(message, tables=None) -> set[str]` of slot types present (`"driver"`, `"team"`, `"circuit"`, `"race"`, `"year"`), used by the rule classifier.

Order of work inside `extract_entities` (each step removes its matched text so a later step cannot reuse it):
1. **Races:** a GP name from `tables["races"]` ("German Grand Prix" / "German GP") plus a year next to it, either side ("2019 German Grand Prix", "German GP 2019", "German Grand Prix in 2019") → `race` from (name, year). A GP name with a year that has no such race → no `race`, the year stays as `season`.
2. **Years:** `extract_years` on the rest.
3. **Teams:** longest whole-phrase match over constructor names, refs (underscore → space) and `TEAM_ALIASES`.
4. **Circuits:** longest whole-phrase match over circuit names, cities, refs and `CIRCUIT_ALIASES`; an alias wins over a city.
5. **Drivers:** full name first, then `DRIVER_ALIASES`, then surname alone, in message order (two for `head_to_head`). A surname in `COMMON_WORD_SURNAMES = {"driver","may","miles","love","mass","green","brown","rose","bell","ward","reed","brooks","oliver","parsons"}` matches only as a full name. Several candidates → keep those whose `first..last` overlaps the message's season/range; one left → use it; else → `ambiguous` (candidates with `"years": "first-last"`).
6. **Circuit + one year → race** when the intent's `needs` contain `"race"`: one race → `race`; two → `ambiguous` with both races; none → nothing.
7. **Missing:** slot present = filled or ambiguous; `"season"` is satisfied by `season` or by `year_from`+`year_to`. If any `needs` alternative is satisfied → `[]`. Else, with one alternative → its absent slots; with several → `[" or ".join(alt[0] for alt in needs)]`.

- [ ] **Step 1: Write the failing tests** with a hand-made `tables` fixture (Hamiltons 1/708, Schumachers 23/30/854, Verstappens 50/830, Norris 846, Ricciardo 817, Pérez, Paddy Driver; teams 1, 6, 9, 131, 214; circuits 6, 9, 14, 18, Red Bull Ring; races 1020 2019 German GP, the two 2020 races at the Red Bull Ring, 2024 Miami). Assertions:
  - `test_brief_example`: "How many wins did Hamilton have at Silverstone before 2020?" + driver_performance → `circuit {"id":9,...}`, `year_to 2019`, `ambiguous[0]["text"]=="Hamilton"` with ids {1,708}, `missing==[]`.
  - `test_schumacher_three_candidates` / `test_schumacher_in_2021_is_mick` (→ `drivers[0]["id"]==854`).
  - `test_follow_up_season_only`: "And in 2020?" → keys exactly `{"season","missing","ambiguous"}`; `test_follow_up_driver_only`: "What about Norris?" → only `drivers`.
  - `test_pronoun_fills_nothing`: "How many points did he score in 2019?" → no `drivers`, `season 2019`.
  - `test_head_to_head_two_drivers_in_order`: "Norris or Ricciardo at McLaren?" → ids [846, 817], `constructor` 1.
  - `test_race_by_name_and_year` (three phrasings → race 1020), `test_gp_city_not_a_circuit`: "2024 Miami Grand Prix" → `race` set, no `circuit`.
  - `test_team_alias`: "redbull" → 9, "mercedes amg" → 131.
  - `test_circuit_by_city_and_alias`: "Sao Paulo" → 18, "Interlagos" → 18.
  - `test_circuit_plus_year_becomes_race_for_prediction` (podium_prediction, "Norris at Miami in 2024" → race id).
  - `test_missing_entities`: race_result "Who won?" → `["race"]`; qualifying_grid "Who got pole?" → `["race or driver"]`; head_to_head "Was Norris faster?" → `["second driver"]`.
  - Review Focus 1, 2, 3, 4, 5 tests (named above).
  - Live (skip if Neo4j down): `test_live_brief_example` with real tables, same assertions as `test_brief_example`.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_nlu_entities.py -q` → FAIL.
- [ ] **Step 3: Implement** the seven steps as separate small functions called in order by `extract_entities`.
- [ ] **Step 4: Run** → PASS, then the full suite → the existing 118 plus the new tests, all pass.
- [ ] **Step 5:** Ask before committing.

### Task 5: Rule classifier

**Files:**
- Create: `nlu/rule_classifier.py`
- Test: `tests/test_nlu_rule_classifier.py`

**Interfaces:**
- Consumes: `mentions` (Task 4), `INTENTS` (Task 1).
- Produces: `classify_rules(message: str, tables=None) -> {"intent": str, "method": "rules", "raw": str}` (`raw` = the pattern that matched, or the reason).

Ordered rules, first match wins (order written as a comment above the list, with why):
1. empty / no letters → `unsure`.
2. a year > 2024, or out-of-scope keywords (weather, rain, tyre/tire, compound, lap time, sprint, salary, contract, standings table, plus clearly non-F1 words) → `out_of_scope`.
3. predict/chance/odds/likely/will … podium → `podium_prediction` (before 4–11 so "podium" alone does not win).
4. vs/versus/compared/head to head/ahead of/beat/teammate → `head_to_head`.
5. pit/stop(s) → `pit_stops`.
6. pole/qualif/grid/front row/q3/places gained → `qualifying_grid`.
7. retire/dnf/did not finish/mechanical/failure/crash → `retirements`.
8. who won / winner / podium / top 10 / fastest lap **and** a race mention (GP or circuit+year) → `race_result`.
9. where is / located / held / hosted / host / most wins at / first race at **and** a circuit → `circuit_info`.
10. champion / points leader / led the championship / how many races / drivers in / changed teams / different winners / season → `season_history`.
11. performance words (wins, podiums, points, starts, average finish, reliable/reliability): a team and no driver → `constructor_performance`; a driver → `driver_performance`; neither → `none`.
12. message ≤ 6 words naming only entities, years or a pronoun → `none`.
13. an F1 entity or F1 word present → `unsure`; otherwise → `out_of_scope`.

- [ ] **Step 1: Write the failing tests:** every example in `INTENTS` → its label (parametrised); `test_follow_ups_are_none` ("And in 2020?", "What about Norris?", "2021?"); `test_non_f1_is_out_of_scope` (3 messages); `test_predict_beats_podium` ("Will Norris get a podium at the 2024 Miami GP?" → podium_prediction); `test_team_vs_driver_points` ("How many points did Ferrari score in 2019?" → constructor_performance; same with Leclerc → driver_performance); Review Focus 4 and 5 tests.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** as a list of `(intent, compiled_regex)` plus the entity-type checks in 8, 9, 11, 12, 13.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5:** Ask before committing.

### Task 6: LLM classifier and `classify`

**Prerequisite:** the user provides the Groq key; it goes into `config.txt` (never printed, never committed).

**Files:**
- Create: `nlu/llm_classifier.py`, `nlu/classify.py`
- Test: `tests/test_nlu_llm_classifier.py`

**Interfaces:**
- Consumes: `langchain_groq.ChatGroq` (check current usage with **context7** first); `shared.config.load_config`, `has_groq_key`; `classify_rules`; `INTENTS`.
- Produces:
  - `call_groq(prompt: str, model: str) -> {"text","input_tokens","output_tokens"}`: `ChatGroq(model, api_key, temperature=0, reasoning_effort="low", timeout=20, max_retries=1)`; raises on any failure, including a missing key.
  - `build_prompt(message: str) -> str`: each label with its description and 2–3 of its examples, plus `none` and `unsure` with one line each, then the message, ending "Answer with exactly one label from this list and nothing else."
  - `parse_label(text: str) -> str`: strip spaces, quotes, backticks and a final full stop, lower-case; not one of the 11 labels or `none`/`unsure` → `unsure`.
  - `classify_llm(message, call=call_groq, model="openai/gpt-oss-20b") -> {"intent","method":"llm","raw": <model text>,"input_tokens","output_tokens","latency_s"}`; on any exception → `classify_rules(message)` with `method "rules_fallback"` and `raw` = the error class name.
  - `nlu/classify.py`: `DEPLOYED = "llm"` (set from Task 8's numbers) and `classify(message) -> dict` that calls the deployed classifier. Member 4 calls only this and `extract_entities`.

- [ ] **Step 1: Write the failing tests** with fake `call` functions: `test_parse_label` (`" 'Race_Result'. "` → `race_result`; `"I think race_result"` → `unsure`; `"none"` → `none`); `test_prompt_lists_every_label`; `test_off_list_reply_is_unsure`; `test_failure_falls_back_to_rules` (fake raises → `method "rules_fallback"`, intent equals `classify_rules`'s); `test_classify_uses_deployed`. Live (skip without key): the brief's five example questions → print the labels.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS; show the live labels to the user.
- [ ] **Step 5:** Ask before committing.

### Task 7: Labelled intent set

**Files:**
- Create: `eval/intent_test_set.csv` (columns `id,question,intent,kind`), `tests/test_nlu_intent_set.py`

66 rows (prompt step 7): 6 per label, at least 4 *different* questions per label; `kind` ∈ `normal`, `paraphrase`, `oos_non_f1`, `oos_missing_data`. Out-of-scope rows: 3 non-F1, 3 F1-data-not-in-graph. Follow-ups (`none`) are covered by unit tests (Tasks 5, 6), not by this set, so the confusion matrix stays on the 11 labels.

- [ ] **Step 1: Write the failing test:** `test_counts` (exactly 6 per label, 66 rows, labels valid); `test_no_overlap_with_examples` (no question equals or contains, after `normalise`, any `INTENTS` example, and vice versa); `test_ids_unique`. Print the count per intent.
- [ ] **Step 2: Run** → FAIL (no CSV).
- [ ] **Step 3: Write the CSV.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5:** Ask before committing.

### Task 8: Evaluation and the deployment decision

**Files:**
- Create: `eval/intent_eval.py`; outputs `eval/results/intent_predictions.csv` (id, question, gold, rules, llm, llm_method), `eval/results/intent_accuracy.csv` (method, accuracy, correct, total, rephrase_rate), `eval/results/intent_confusion_rules.png`, `eval/results/intent_confusion_llm.png`
- Test: `tests/test_nlu_intent_eval.py`

**Interfaces:**
- Consumes: `classify_rules`, `classify_llm`, `eval/intent_test_set.csv`.
- Produces: `cached_llm(message, cache_dir="eval/cache/intent_llm") -> dict` (cache file name = SHA-1 of model + prompt; hit → no API call); `accuracy(gold: list, predicted: list) -> float` (`unsure` counts as wrong); `confusion(gold, predicted, labels) -> list[list[int]]` with labels = 11 + `none` + `unsure`.

- [ ] **Step 1: Write the failing tests** (fake classifiers): `test_accuracy_counts_unsure_as_wrong`; `test_confusion_shape_and_sum`; `test_cache_hit_makes_no_call` (second run with a fake that raises still returns the cached reply).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** Pace live calls under 8,000 tokens/minute (sleep between calls from the reported token counts); on 429 wait 60 s and retry once. Confusion matrices: readable labels, counts in cells (use the **dataviz** skill).
- [ ] **Step 4: Run** tests → PASS; then `.venv/bin/python -m eval.intent_eval` → show the accuracy table and both PNGs.
- [ ] **Step 5:** State the deployment decision with the numbers (higher accuracy wins; a tie → rules, since they need no API). Set `DEPLOYED` in `nlu/classify.py` accordingly.
- [ ] **Step 6:** Ask before committing (results files included; `eval/cache/` is already gitignored).

### Task 9: Improvement round, report, hand-over

**Files:**
- Modify: whichever `nlu/` file holds the weakest case
- Create: `docs/report/intent_classification.md`

- [ ] **Step 1:** From Task 8, pick the weakest result (the most-confused label pair, or an entity case failing on the QA set's `amb-*`/`fol-*` questions in `eval/qa_test_set.csv`). Write a failing test for it, fix it, rerun `eval.intent_eval`, record before/after numbers and one line "issue → fix".
- [ ] **Step 2: Report section:** both approaches, the accuracy table, both confusion matrices, the deployment decision and why, follow-ups (`none`) and ambiguity handling, the before/after, limitations; state that the "not out of scope by similarity alone" rule applies to embeddings, which this system does not use.
- [ ] **Step 3: Hand-over check:** run `retrieve(intent, extract_entities(q, intent))` on the QA set's normal questions and show that each returns rows or the expected `missing` (proves the keys match Member 2's parameters). Show Member 4 a `classify` + `extract_entities` call.
- [ ] **Step 4:** Full suite + `ms1_export/check_bundle.py`; show output. Code review (code-review skill), then ask before committing and before pushing `git push -u origin Ahmedhass349`.

### Task 10: Rehearse (prompt step 12, Wed 9 Dec)

No code. Help the user explain, without notes, how a question flows through the whole pipeline (classify → extract → cache → template → rows → two models → log/trace) and how a prediction flows (podium_prediction → prefilled form → saved model → SHAP/LIME → explanation), using Member 2's study guide §1–2 and this part's report section.
