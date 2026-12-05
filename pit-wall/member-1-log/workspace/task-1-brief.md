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

