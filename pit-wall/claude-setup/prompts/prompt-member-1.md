# Member 1 prompt: intent classification and entity extraction

> **How to use:** open Claude Code in your clone of the repo (with `CLAUDE.md`, `config.txt` and the brief PDF in it), then paste everything below the line as your first message.
> Claude reads `CLAUDE.md` automatically. This file is gitignored and is not submitted.

---

You are helping me, **Member 1 of Team 53** (GUC ACL, Milestone 3). We are building a Graph-RAG Formula 1 assistant. The brief is `MS3 description.pdf` in this folder. It is the **only** source of requirements: no other plan exists, and do not invent one.

The deadline is **Thu 10 Dec 2026, 23:59**. Today is Tue 1 Dec 2026.

Before anything else:
- read `CLAUDE.md`;
- read pages 2–3 and 8 of `MS3 description.pdf`.

## 1. My part, and only my part

**The brief's task allocation (page 8), word for word:**
> Member 1 – Intent classification and entity extraction: "Section 1.a and the extraction part of 1.b: both intent classifiers, the labelled intent set, its confusion matrix and accuracy, and entity extraction, including missing or ambiguous entities."

**Section 1.a (all of it is mine):**
> Classify what the user wants to ask, so the message can be routed to the right Cypher template. Implement two approaches and compare them on the same label set.
> - Rule-based classification: keyword and pattern matching, including paraphrase patterns, so a reworded question still maps to one of your predefined question types.
> - Neural approach: [...] LLM intent classification: prompt a language model with your intent labels, a short description of each, and a few example phrasings, and have it return exactly one label from that list. If the output is not one of your labels, or the model indicates it is unsure, ask the user to rephrase instead of guessing.
>
> Handle follow-ups: a follow-up that does not name a new intent keeps the cached intent. [...]
> Build a labelled set of at least 50 questions, at least 4 per intent, including out-of-scope questions. Phrase them differently from the examples used to build the classifiers. Report accuracy and a confusion matrix for each approach, and justify which one you deploy.
> The intent set is your question types from Section 2, plus an out-of-scope intent and a podium-prediction intent.

**Section 1.b, the extraction part (mine):**
> Extract the entities needed by the chosen template. These are the values passed into the Cypher query. Entity types: drivers, constructors, circuits, races (by Grand Prix name and year), and seasons or year ranges.
> Accept a full name or surname, a constructor short name or compact alias (for example "redbull" or "mercedes amg"), and a circuit name or city. If a required entity is missing, or a name matches more than one driver (e.g. "Schumacher"), ask the user instead of guessing.

**Not mine. Do not build these; only agree the hand-over with their owner:**
- **Member 2:**
  - Cypher templates and empty results;
  - the list of question types (the brief gives it to Member 2; they send it to me);
  - the QA test set and the error analysis;
  - prediction and its explanation.
- **Member 3:** the answer prompt, the model comparison and the LLM metrics.
- **Member 4:**
  - the entity cache and merging a follow-up into it;
  - asking the clarifying question and reading my answer to it;
  - the turn log, the retrieval trace, the Streamlit app and the manual-input validation.

  I **detect** missing and ambiguous entities and the "no new intent" case; Member 4 **acts** on them.

## 2. Rules for this session
- **Approve before changing.** Before creating or editing a file, say in plain words what you will do and why, then wait for my OK. Commit or push only when I ask; run `git status` first.
- **Keep it simple.** I must explain every line at the evaluation:
  - plain functions and plain dicts;
  - no classes, no clever one-liners;
  - a clear extra line beats a compact one;
  - short comments that say *why*.
- **Evidence over assertion.** Every claim about the data, the graph or a score comes from something you ran and showed me (test output, query result, printed table). Look ids up in the graph; never recall them from memory.
- **Explain with context.** Define jargon the first time you use it (e.g. "regex", "confusion matrix", "temperature").
- **Secrets.**
  - Never write, open or print `config.txt`.
  - Read settings only through `shared.config.load_config()`, and never print a value.
  - Never modify anything in the MS1 or MS2 folders.
- **Stay in my lane.** Only create files in `nlu/`, `eval/intent_*`, `eval/results/intent_*`, `tests/test_nlu_*` and `docs/report/intent_classification.md`.
- **Correct mistakes openly.** If something you said earlier was wrong, say so.
- **No AI mentions in anything graders can see.** No "Co-Authored-By"/"Generated with" lines in commit messages, and no mention of Claude, AI or LLM assistance in code comments, docstrings, the report or the README. (Calling Groq *inside* the classifier is part of the system and is fine to describe.)

## 3. Decisions already made (do not re-ask)
1. **Two classifiers.**
   - **Rule-based** (`nlu/rule_classifier.py`).
   - **LLM** (`nlu/llm_classifier.py`): Groq model `openai/gpt-oss-20b`, temperature 0, low reasoning effort, called directly with `langchain-groq` inside `nlu/`. This keeps my part independent of Member 3.
   - **Why LLM and not embeddings:**
     - several intents differ only by the *type* of entity (team vs driver), which an LLM separates and sentence embeddings blur;
     - the LLM can answer "none" (follow-up) and "unsure" directly;
     - no torch install is needed.
   - **If the Groq call fails or the key is missing,** return the rule classifier's answer with `method: "rules_fallback"`.
   - **The test-set numbers decide** which classifier is deployed. The brief's "not out of scope by similarity alone" rule applies only to embeddings; the report says so.
2. **Intent list: Member 2's.** Member 2 owns the question types (brief p. 8) and sends the final list with the entities each needs. The table below is the shared starting draft; if Member 2's list differs, use theirs. Keep the labels exactly as Member 2 writes them.

   | Label | Meaning | Entities needed | Optional |
   |---|---|---|---|
   | `driver_performance` | a driver's wins, podiums, points, starts or average finish over a season, a range, a career or at a circuit | driver | season or range, circuit |
   | `constructor_performance` | a team's points, wins, podiums or reliability over a season or a period | constructor | season or range |
   | `head_to_head` | two drivers compared in the races they shared as teammates | 2 drivers | constructor, season or range |
   | `race_result` | winner, podium or top finishers of one Grand Prix | race (GP + year) | — |
   | `circuit_info` | where a circuit is, how many GPs it hosted and when, who won most there | circuit | range |
   | `qualifying_grid` | poles, Q3 appearances, qualifying order, places gained from grid to finish | driver **or** race | season |
   | `pit_stops` | fastest stops in a race, stops per driver, a team's average stop time | race **or** season | driver, constructor |
   | `season_history` | a season's points leader, number of races, drivers or winners; team changes between seasons | season **or** range | — |
   | `retirements` | why and how often a driver or team failed to finish | driver **or** constructor | season or range |
   | `out_of_scope` | non-F1 questions, and F1 data the graph lacks (weather, tyres, lap times, sprints, salaries, after 2024) | — | — |
   | `podium_prediction` | asks to predict or estimate a podium for a driver at a race | driver and race | — |

3. **Output shapes** (plain dicts; show them to Members 2 and 4 on day 1, before building).

   ```python
   classify_rules(message)  -> {"intent": "race_result", "method": "rules", "raw": "<the pattern that matched>"}
   classify_llm(message)    -> {"intent": "race_result", "method": "llm", "raw": "<the model's exact text>"}
   # "intent" is one of the 11 labels, or "none" (the message names no new intent:
   # "And in 2020?", "What about Norris?", "2021?"), or "unsure" (off-list output or the model was unsure -> ask to rephrase).

   extract_entities("How many wins did Hamilton have at Silverstone before 2020?", "driver_performance") ->
   {"circuit": {"id": 9, "name": "Silverstone Circuit"},
    "year_to": 2019,
    "missing": [],
    "ambiguous": [{"text": "Hamilton", "candidates": [
        {"id": 1, "name": "Lewis Hamilton", "years": "2007-2024"},
        {"id": 708, "name": "Duncan Hamilton", "years": "1951-1953"}]}]}
   ```

   - The dict holds **only the entities the message named**, because Member 4's cache replaces only those:
     - `drivers`: a list, so that `head_to_head` gets two drivers;
     - `constructor`, `circuit`, `race` (with id, name, year), `season`, `year_from`, `year_to`.
   - `missing` lists the needed entities that are neither found nor ambiguous.
   - **A pronoun fills nothing.** For "he", "his" or "they", Member 4 takes the value from the cache.

## 4. Verified facts (checked 1 Dec 2026 against the graph with MS2's `check_kg.py` and against MS1's CSVs)
- **Node counts:** 861 drivers, 212 constructors, 77 circuits, 1,125 races, 75 seasons (1950–2024).
- **Name properties:**
  - Driver `driverId, forename, surname, driverRef, code`;
  - Constructor `constructorId, constructor_name, constructorRef`;
  - Circuit `circuitId, circuit_name, circuit_loc` (city), `circuit_country`;
  - Race `raceId, name, year, date`.
  - A driver's active years come from `(Result)-[:FOR_RACE]->(Race)` together with `(Result)-[:BY_DRIVER]->(Driver)`.
- **45 surnames are shared.** Race years:
  - Hamilton: 1 Lewis 2007–2024, 708 Duncan 1951–1953;
  - Schumacher: 23 Ralf 1997–2007, 30 Michael 1991–2012, 854 Mick 2021–2022;
  - Verstappen: 50 Jos 1994–2003, 830 Max 2015–2024;
  - Magnussen: 76 Jan 1995–1998, 825 Kevin 2014–2024.

  **Rule:**
  1. keep the candidates whose years overlap the message's season or range;
  2. if exactly one is left, use it;
  3. otherwise report it as ambiguous.

  Note that "Hamilton … before 2020" **stays ambiguous**: both Hamiltons raced before 2020. Driver `code` is not unique either: Michael and Mick are both `MSC`.
- **Team ids:** Ferrari 6, Red Bull 9, Mercedes 131. Renamed teams are separate ids:
  - Renault 4, Alpine 214;
  - Toro Rosso 5, AlphaTauri 213, RB 215;
  - Force India 10, Racing Point 211, Aston Martin 117.
- **Circuit ids:**
  - Monaco 6 (city Monte-Carlo); Silverstone 9; Spa 13 (city Spa); Monza 14;
  - Yas Marina 24 (city Abu Dhabi); Losail 78 (city Al Daayen); Circuit of the Americas 69 (Austin);
  - Albert Park 1 (Melbourne); Hungaroring 11 (Budapest); Suzuka 22.
  - Interlagos is **not** in the circuit name: look up how São Paulo is stored.
- **Names have accents** (Pérez, Nürburgring, São Paulo), so normalise by lower-casing and removing accents (`unicodedata` NFKD) on both sides.
- **Races:** one race per (year, GP name), e.g. 2019 German Grand Prix = raceId 1020. Seasons run 1950–2024; a year after 2024 has no data.

## 5. Steps, and the skill to call at each

**After every step:**
1. Call **superpowers:verification-before-completion**: run the tests and show me the output before saying the step is done.
2. Call **simplify** so the code stays easy to explain.
3. On any unexpected failure, call **superpowers:systematic-debugging** before changing code.

| # | Step | Skills to call |
|---|---|---|
| 0 | **Setup.** Check the venv works (`pytest -q` passes, `ms1_export/check_bundle.py` prints ALL CHECKS PASSED). Check that `config.txt` exists (`test -f`, never open it), that Neo4j is reachable and that a Groq key is present (`shared.config.has_groq_key`). Create branch `m1-nlu` from `Milestone3`. | — |
| 1 | **Plan.** Turn sections 3–5 of this prompt into a step checklist, then work through it with me. | **superpowers:writing-plans**, then **superpowers:executing-plans** |
| 2 | **Intents and hand-over.** `nlu/intents.py`: Member 2's labels, a one-line description and 4–5 example phrasings each, and the needed entities. Write a 10-line note I can send to Members 2 and 4 with the output shapes, and check with Member 2 that my entity keys match their query parameters. | **superpowers:brainstorming**, only if Member 2's list changes later |
| 3 | **Name tables.** `nlu/names.py`: four read-only Cypher queries (drivers with their first and last year, constructors, circuits, races), loaded once and kept in a module variable. Add `normalise(text)`, plus hand-written aliases ("redbull", "red bull racing", "mercedes amg", "merc", "scuderia ferrari", "spa", "interlagos", "sao paulo", "cota", "austin", "yas marina", "losail", "monte carlo", …), each id checked in the graph. Tests use a tiny hand-made table, so no Neo4j is needed. | **neo4j-cypher-skill** (queries), **superpowers:test-driven-development** |
| 4 | **Entity extraction.** `nlu/entities.py`, `extract_entities(message, intent)`: years ("in 2021", "2021?"), ranges ("between 2014 and 2021", "2014-2021", "from … to …"), "before 2020" → `year_to: 2019`, "since 2016" / "after 2015" → `year_from: 2016`; races by "2019 German Grand Prix", "German GP 2019", or circuit + year when the intent needs a race; drivers by full name or surname (two for `head_to_head`); the ambiguity rule above; teams and circuits by name, city or alias; `missing` from the intent's needed entities. One test per rule, including the brief's follow-up shapes ("And in 2020?" → only `season`; "What about Norris?" → only `drivers`), "Schumacher" → 3 candidates, "Schumacher in 2021" → Mick. | **superpowers:test-driven-development** |
| 5 | **Rule classifier.** `nlu/rule_classifier.py`: an ordered list of (intent, regex patterns), first match wins, with the order written down and explained (e.g. "predict … podium" before "podium"). Add paraphrase patterns for each intent, out-of-scope keywords, and `none` for short messages that name only an entity or a year. Tests: every example in `nlu/intents.py` → its label; 3 follow-ups → `none`; 3 non-F1 messages → `out_of_scope`. | **superpowers:test-driven-development** |
| 6 | **LLM classifier.** `nlu/llm_classifier.py`: the prompt lists each label with its description and 2–3 examples, plus `none` and `unsure`, and ends with "Answer with exactly one label from this list and nothing else." Parse by stripping spaces, quotes and a full stop, then lower-casing; off-list → `unsure`. API failure → rules with `method: "rules_fallback"`. Tests use a fake call function (no API). Then a live check: classify the brief's example questions and print the labels. | **context7** (current `langchain-groq` `ChatGroq` usage), **superpowers:test-driven-development** |
| 7 | **Labelled intent set.** `eval/intent_test_set.csv` with columns `id, question, intent, kind`: **6 per intent (66 rows)**, at least 4 *different* questions per intent (not paraphrases of one), phrased unlike the examples in `nlu/intents.py`. Out-of-scope rows mix non-F1 questions with F1 data the graph lacks. Add a test that no question equals or contains a classifier example, and print the count per intent. | — |
| 8 | **Evaluation.** `eval/eval_intents.py` runs both classifiers on every row and caches each LLM reply in `eval/cache/` (gitignored), so a rerun makes no API calls. It writes `eval/results/intent_predictions.csv` (question, gold, rules, llm), `intent_accuracy.csv` (accuracy; the rephrase rate counted separately and as wrong) and `intent_confusion_rules.png` / `intent_confusion_llm.png`. Then state the deployment decision with the numbers. | **dataviz** (readable confusion matrices) |
| 9 | **Hand-over and merge.** Show Member 4 how to call the classifier and the extractor; check with Member 2 that my entity keys match their template parameters. Review, then merge `m1-nlu` into `Milestone3` when I say so. | **code-review**, **superpowers:requesting-code-review**, **superpowers:finishing-a-development-branch** |
| 10 | **Improve.** Pick the weakest result (an intent the matrix confuses, or an entity case that fails), fix it test-first, rerun step 8, and record before/after numbers plus a one-line "issue → fix" for the report. | **superpowers:test-driven-development** |
| 11 | **Report section.** `docs/report/intent_classification.md`: both approaches, the accuracy table, both confusion matrices, the deployment decision and why, how follow-ups ("none") and ambiguity are handled, and the limitations. | — |
| 12 | **Rehearse.** Help me explain, without notes, how a question flows through the whole pipeline (classify → extract → cache → template → rows → two models → log/trace), and how a prediction flows (podium_prediction → prefilled form → saved model → SHAP/LIME → explanation). | — |

## 6. Timeline
| When | Steps |
|---|---|
| Tue 1 Dec | 0–2 (send the hand-over note today) |
| Wed 2 Dec | 3–4 |
| Thu 3 Dec | 5–6 |
| Fri 4 Dec | 7 |
| Sat 5 Dec | 8 |
| Sun 6 – Mon 7 Dec | 9–10 |
| Tue 8 Dec | 11 |
| Wed 9 Dec | 12 |
| Thu 10 Dec | submit by 23:59 |

Start with step 0. Tell me what you find before moving on.
