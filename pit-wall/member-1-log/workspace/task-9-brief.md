### Task 9: Improvement round, report, hand-over

**Files:**
- Modify: whichever `nlu/` file holds the weakest case
- Create: `docs/report/intent_classification.md`

- [ ] **Step 1:** From Task 8, pick the weakest result (the most-confused label pair, or an entity case failing on the QA set's `amb-*`/`fol-*` questions in `eval/qa_test_set.csv`). Write a failing test for it, fix it, rerun `eval.intent_eval`, record before/after numbers and one line "issue → fix".
- [ ] **Step 2: Report section:** both approaches, the accuracy table, both confusion matrices, the deployment decision and why, follow-ups (`none`) and ambiguity handling, the before/after, limitations; state that the "not out of scope by similarity alone" rule applies to embeddings, which this system does not use.
- [ ] **Step 3: Hand-over check:** run `retrieve(intent, extract_entities(q, intent))` on the QA set's normal questions and show that each returns rows or the expected `missing` (proves the keys match Member 2's parameters). Show Member 4 a `classify` + `extract_entities` call.
- [ ] **Step 4:** Full suite + `ms1_export/check_bundle.py`; show output. Code review (code-review skill), then ask before committing and before pushing `git push -u origin Ahmedhass349`.

