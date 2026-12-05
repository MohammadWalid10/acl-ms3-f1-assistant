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

