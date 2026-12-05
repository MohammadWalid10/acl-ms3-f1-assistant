### Task 7: Labelled intent set

**Files:**
- Create: `eval/intent_test_set.csv` (columns `id,question,intent,kind`), `tests/test_nlu_intent_set.py`

66 rows (prompt step 7): 6 per label, at least 4 *different* questions per label; `kind` ∈ `normal`, `paraphrase`, `oos_non_f1`, `oos_missing_data`. Out-of-scope rows: 3 non-F1, 3 F1-data-not-in-graph. Follow-ups (`none`) are covered by unit tests (Tasks 5, 6), not by this set, so the confusion matrix stays on the 11 labels.

- [ ] **Step 1: Write the failing test:** `test_counts` (exactly 6 per label, 66 rows, labels valid); `test_no_overlap_with_examples` (no question equals or contains, after `normalise`, any `INTENTS` example, and vice versa); `test_ids_unique`. Print the count per intent.
- [ ] **Step 2: Run** → FAIL (no CSV).
- [ ] **Step 3: Write the CSV.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5:** Ask before committing.

