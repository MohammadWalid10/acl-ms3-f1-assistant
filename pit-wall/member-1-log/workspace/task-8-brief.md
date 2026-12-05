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

