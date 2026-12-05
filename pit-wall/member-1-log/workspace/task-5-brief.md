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

