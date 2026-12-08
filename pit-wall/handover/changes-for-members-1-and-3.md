# What we changed in your files (Members 1 and 3)

*Team 53, ACL Milestone 3 · 8 December 2026 · everything below is on `Milestone3` (commit 9f3a446)*

While connecting the stages and fixing what a code review found, Members 2 and 4 changed some files in your
folders. This note lists every change, why it was made, and how we checked that your reported numbers did
not move. Each code change has a test that failed before the fix and passes after it.

---

## Member 1 (`nlu/`, `eval/intent_*`)

### 1. "Lewis" means Jackie Lewis or Lewis Hamilton

*File:* `nlu/entities.py`, `surname_phrases`.

- **The problem.** "Lewis" is Jackie Lewis's surname (1961-62) and Lewis Hamilton's first name. With no year
  in the message, the extractor took Jackie Lewis. So "What about Lewis?" after "How many points did Lando
  Norris score in 2020?" answered with Jackie Lewis and found no data.
- **The change.** A surname that is also another driver's first name now lists both drivers. The year window
  then narrows them as before.
- **After** (live graph): "What about Lewis?" asks "Lewis matches more than one driver: Jackie Lewis
  (1961-1962), Lewis Hamilton (2007-2024). Which one do you mean?". "How many points did Lewis score in
  2020?" is Lewis Hamilton (347.0 points).
- **Reach.** 14 surnames in the graph are also first names: Lewis, Herbert, Warwick, Scott, James, Wilson,
  Martin, Jean, George, Gene, Bernard, Duncan, Gerard, Lucas.

### 2. A first name alone names the driver ("What about Max?")

*Files:* `nlu/entities.py`: new `first_name_phrases`; `find_names` and `find_all` take the original
message; the "asked, not guessed" rule in `extract_entities` covers first names too.

- **The problem.** "What about Max?" named nobody, so as a follow-up the app kept the cached driver: after a
  Hamilton 2018 question it answered with Hamilton's 2018 again.
- **The change.** A first name counts as a name when the message writes it **with a capital letter after
  its first word**. All drivers with that first name are candidates, narrowed by the years.
- **Why the capital and the position.** Many first names are also ordinary words: Will, Mark, Bill, Guy, Ray,
  Don. Written normally, those words are in lower case, or they open a question ("Will Leclerc finish on
  the podium?"). So "max" in lower case and "Will" as the first word stay words.
- **After** (live graph): "What about Max?" asks which of Max Jean, Max de Terra, Max Chilton and Max
  Verstappen; the Max Verstappen button gives 249.0 points for 2018. "How many points did Lando score in
  2015?" asks "Did you mean Lando Norris (2019-2024)?", like a surname from other years.
- **Your classifier is not affected.** Only `extract_entities` reads first names. `mentions()`, which the
  rule classifier uses, does not, so no label changes.

### How we checked your numbers

We ran the old and the new extractor on all 122 test-set questions (your 66 labelled questions and Member
2's 56 QA questions), comparing `extract_entities` and `mentions`:
- the "Lewis" change: 0 of 122 differ;
- the first-name change: 1 of 122 differs. Your labelled question pre-5, "Does Max have a shot at the podium
  in Zandvoort 2024?", now names Max Verstappen. The labelled set scores intent labels only, so your
  accuracies stay as reported (rules 48/66, LLM 64/66; held out 51/53 and 53/53).

### Your other files

- `eval/intent_eval.py`: one sentence in its description. The cache `eval/cache/intent_llm/` is git-ignored,
  so a fresh clone calls the model again; the reported labels stay in `eval/results/intent_predictions.csv`.
  The code did not change.
- `tests/test_nlu_entities.py`:
  - the "asked, not guessed" test now uses "Alonso in 1990" (it used "Lewis in 2020", which is now Lewis
    Hamilton);
  - new tests: `test_a_surname_that_is_also_a_first_name_means_either_driver`,
    `test_a_capitalised_first_name_names_the_driver`, `test_first_names_that_are_everyday_words_stay_words`;
  - the small fake table gained Will Stevens (id 829), to test "Will" as a word.
- `docs/report/intent_classification.md` was removed. Its text is report section 3, and its limitations are
  in section 10 (checked line by line; only heading levels differed).
- Report: section 3 describes both new rules; section 9 (your improvements table) has a row for each; section
  10 no longer lists "Lewis" as a limitation and now says which first names are still not read (lower case,
  the opening word, two-part first names).

> **Trap.** *If they ask:* "So the extractor guesses first names?" *What is true:* it reads a first name only
> when the user writes it like a name. If more than one driver fits, the app asks; it never picks one.

---

## Member 3 (`llm/`, `eval/llm_*`)

**Nothing in `llm/` changed.** Your prompts, providers, metrics, fallback and model list are as you left them.

### 1. `eval/llm_qa_runs.py` runs each question through the app's session

- **The problem.** Its `carry_over` filled every slot a question did not name from the question before it.
  Replayed with the gold intents and the real extractor, 44 of the 46 in-scope questions got entities that
  differ from the gold ones (report section 7). For example, "How reliable was Williams between 2014 and
  2021?" inherited driver 1 and circuit 9 from the Hamilton question before it.
- **The change.** `run_pipeline` now calls the app's own `app.session.understand`, so only a real follow-up
  reuses the cache. Replayed again: 0 of 46. It also gained `--pause` (20 s between questions, for the
  free plan's limits) and two columns, `intent_method` and `outcome`.
- **Test.** `test_pipeline_does_not_carry_slots_into_a_new_question` in `tests/test_llm_eval.py`.
- **Result.** The final run (168 rows, 56 questions × 3 models) is `eval/results/qa_runs.csv`: 0 entity
  failures.

### 2. The qualitative sheet and its figures

- `eval/results/llm_qualitative_sheet.csv`: the two raters' scores were merged in (120 of 120 answers
  scored). **Never re-run `python -m eval.llm_qual_sheet` now:** it rewrites the sheet and blanks the scores.
- `eval/llm_ratings.py` (new, with `tests/test_llm_ratings.py`) computes report section 5 from the sheet:
  mean fluency per model and rater, causal flags, agreement (72 of 120 exact) and the weighted kappa (0.61).
- Report section 5 was written from those figures: gpt-oss-120b 4.46, qwen3.8-27b 4.41, gpt-oss-20b 3.70
  (mean of both raters).

> **Trap.** *If they ask:* "Why does the deployed model have the lowest fluency?" *What is true:*
> gpt-oss-20b often pastes the scope note after a short answer. It stays deployed for faithfulness and
> correctness (report section 4); fluency is the price.

---

## To re-check any of this

```
.venv/Scripts/python -m pytest -q tests/test_nlu_entities.py tests/test_llm_eval.py tests/test_llm_ratings.py
.venv/Scripts/python -m eval.llm_ratings
```
