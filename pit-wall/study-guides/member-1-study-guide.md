# Intent classification and entity extraction: study guide (Member 1)

For the evaluation: you are assessed mainly on your part (brief 1.a and the extraction part of 1.b), and you
must also explain how a question flows through the whole pipeline. Read sections 1-2 until you can say them
without notes, then do the quiz at the end.

**Your part in 30 seconds.** "Every message goes through two steps of mine before anything touches the graph.
First, a classifier picks one of 11 intents. I built two: a rule-based one with 13 ordered keyword rules, and
an LLM one that gets the labels, their descriptions and examples, and must answer with exactly one label. On 66
labelled questions the LLM got 64 right and the rules 48, so the LLM is deployed and the rules are its
fallback. Second, the extractor turns the names and years in the message into graph ids: drivers, teams,
circuits, races and years. When a name fits several drivers, or a needed entity is missing, it says so instead
of guessing, and the app asks the user."

---

## 1. How a question flows (real output from our code)

| Step | Owner | What happens | Real example: "How many wins did Lewis Hamilton have at Silverstone before 2020?" |
|---|---|---|---|
| 1 Classify | **you** | `classify(message)` → one of 11 labels, or `none` (follow-up) or `unsure` (rephrase) | `driver_performance`, method `llm` |
| 2 Extract | **you** | `extract_entities(message, intent)` → ids of the names and years it names, plus `missing` and `ambiguous` | drivers [1 Lewis Hamilton], circuit 9 Silverstone, `year_to: 2019` |
| 3 Cache | Member 4 | merge into the session cache; a follow-up replaces only what it names | nothing cached yet |
| 4 Template | Member 2 | `retrieve()` picks the first template of the intent whose parameters are present | `driver_record` |
| 5 Rows | Member 2 | the Cypher runs read-only; no rows → fixed message, no LLM call | 13 starts, 6 wins, 9 podiums, 206 points, 2007-2019 |
| 6 Two models | Member 3 | the answer prompt gets question, intent, entities, rows; two models answer | (not built yet) |
| 7 Log, trace | Member 4 | every turn logged; the trace shows Cypher, parameters, rows | (not built yet) |

**The same conversation continued:**

| Message | Step 1 | Step 2 | What the app does |
|---|---|---|---|
| "And in 2014?" | `none` → keep `driver_performance` | `season: 2014` only | merge: years are **one slot**, so 2014 replaces `year_to: 2019` |
| "What about Verstappen?" | `none` | `ambiguous`: Jos (1994-2003), Max (2015-2024) | ask the user which one |
| "What is the capital of France?" | `out_of_scope` | nothing | refuse; **the cache is kept** |
| "How many points did he score in 2019?" | `driver_performance` | `season: 2019` | "he" fills nothing: the driver comes from the cache |

> **Trap.** "Hamilton" alone is ambiguous: the graph has Lewis (id 1, 2007-2024) and Duncan (id 708,
> 1951-1953). In the brief's example, "Lewis Hamilton" is written in full, so it is fine; "Hamilton at
> Silverstone before 2020" is **not** (both raced before 2020), and the app must ask.

## 2. How a prediction flows

1. "Predict Norris at the 2024 Miami Grand Prix" → **you**: `podium_prediction`; drivers [846], race 1126.
   (A circuit plus a year also becomes a race: "Norris at Monza in 2021" → the 2021 Italian GP.)
2. Member 2's `prefill(846, 1126, given)` fills the 19 pre-race features: typed in the message (`given`, from
   `prediction/given.py`), else this driver's table value, else the training median, shown in gray.
3. `predict` → probability 0.333, **podium** (threshold 0.171, chosen in MS1), actual finish P1.
4. SHAP (exact contributions) and LIME (approximate weights) explain it; the LLM writes the explanation, or the
   numbers are shown if the call fails.

---

## 3. The intents (`nlu/intents.py`)

11 labels = Member 2's 9 question types + `out_of_scope` + `podium_prediction`. A test keeps them identical to
the keys `retrieve()` uses. Each has a description, examples and the entities it **needs**:

| Intent | Needs | Intent | Needs |
|---|---|---|---|
| `driver_performance` | driver | `qualifying_grid` | race **or** driver |
| `constructor_performance` | team | `pit_stops` | race **or** team |
| `head_to_head` | driver + second driver | `season_history` | season |
| `race_result` | race | `retirements` | driver **or** team |
| `circuit_info` | circuit | `podium_prediction` | driver + race |
| `out_of_scope` | nothing | | |

Plus two answers that are not labels: **`none`** (a follow-up that names no new question type: keep the cached
intent) and **`unsure`** (ask the user to rephrase).

## 4. The rule-based classifier (`nlu/rule_classifier.py`)

13 rules, checked in order; the first match wins. **The order is the design** - be ready to say why:

1. nothing readable → `unsure`
2. data the graph does not hold (weather, tyres, sprints, salaries, a year after 2024, non-F1 words) → `out_of_scope`. *Before any F1 word can claim the message.*
3. prediction words (predict, chances, "will ... podium") → `podium_prediction`. *Before rule 8, so "will he get a podium" is not a result.* Past tense ("who was on the podium") is excluded.
4-7. specific topics: two drivers compared, pit stops, qualifying/poles, retirements. *Their words are specific; they also contain "race" and "points".*
8. a result word + a race → `race_result`
9. a circuit word + a circuit → `circuit_info`
10. a season word, no driver or team → `season_history`
11. a record word + a driver (or "he"/"she") → `driver_performance`; + a team → `constructor_performance`
12. a short follow-up ("and ...", "what about ...", or 3 words or fewer) naming something → `none`
13. anything else: `unsure` if about F1, else `out_of_scope`

Rules use `mentions()` from the extractor to know *what kinds* of names the message has (driver, team, circuit,
race, year). Every answer carries `raw`: which rule fired and on which words, so a wrong answer can be traced.

## 5. The LLM classifier (`nlu/llm_classifier.py`)

- Model `openai/gpt-oss-20b` on Groq, temperature 0, 20 s timeout. One call per message, under 1,000 tokens.
- The prompt: what the data covers; **choose by what is asked, not by the names in it**; data the graph lacks
  is `out_of_scope`; **"he"/"she"/"they" means the previous question's driver or team** (the model sees only
  the latest message); then every label with its description and 2 examples, plus `none` and `unsure`; then the
  message; then "Answer with exactly one label from this list and nothing else."
- Reply not exactly a label → `unsure` (the brief: "ask the user to rephrase instead of guessing").
- Call fails (no key, timeout, rate limit) → the rules answer, `method: "rules_fallback"`. If the rules cannot run
  either (Neo4j down) → `unsure`. It never crashes the app.

## 6. The labelled set and the results (`eval/intent_test_set.csv`, `python -m eval.intent_eval`)

- 66 questions, 6 per intent (brief: at least 50, at least 4 per intent): 4 different questions + 2 paraphrases.
  `out_of_scope`: 3 not about F1, 3 about F1 data the graph lacks.
- Tests check that no question repeats or contains an example, and none shares half its words with an example
  of its own intent (the brief: "phrased differently from the examples").

| | Labelled set (66) | Member 2's QA questions (53) | Rephrase rate | Time per message |
|---|---|---|---|---|
| Rules | 48 (72.7%) | 51 (96.2%) | 18.2% | 0.07 s |
| LLM | **64 (97.0%)** | 53 (100%) | 0% | 0.53 s |

(53 = Member 2's questions minus follow-ups. Until the final review it was 50: three "empty answer" questions
such as "How many wins did Lando Norris have in 2015?" were wrongly skipped as if they were empty messages.)

- **Deployed: the LLM** (`DEPLOYED = "llm"` in `nlu/classify.py`): 24 points better, never asks to rephrase.
  The rule was fixed before measuring: higher accuracy wins; a tie goes to the rules (no API needed).
- **Confusion matrix**: rows = gold, columns = predicted; `eval/results/intent_confusion_*.png`.
- **Rules fail** on wording outside their vocabulary: 5 of 6 circuit questions → `unsure`; "drop out", "break
  down" → `driver_performance`; "fastest tyre change" → `out_of_scope` (tyre rule). Paraphrases: rules 11/20,
  LLM 19/20.
- **LLM fails** on 2: "Who scored more points in 2019, Leclerc or Vettel?" → `driver_performance`; "who set
  the quickest lap of the race?" → `out_of_scope` ("lap times" are listed as missing data).

## 7. Entity extraction (`nlu/entities.py`, `nlu/names.py`)

- **Name tables** loaded once from the graph: 861 drivers, 212 teams, 77 circuits, 1,125 races.
- **Normalising**: lower case, accents removed, punctuation to spaces: "PÉREZ", "Pérez's" → "perez".
- **Aliases** (hand-written): "redbull", "merc", "mercedes amg", "spa", "interlagos", "cota", "checo"...
  Cities come from the graph: "Melbourne", "Montreal", "Sao Paulo" → their circuits.
- **Longest name first, in one pass**: "Red Bull Ring" (circuit) beats "Red Bull" (team); "Damon Hill"
  (driver) beats "Hill" (team). Matched text is blanked so it cannot match twice.
- **Common-word surnames** (Driver, May, Brown... 14) only match as a full name, so "Which driver won" names
  nobody. Same for team names like "March", "Era".
- **Surname = team name** (Prost, Stewart, Hill: 26 in the graph): the driver if the intent still needs a
  driver the message has not named, or if only the driver was racing in the message's years ("Hill in 1996"
  = Damon Hill, not Embassy Hill of 1975); else the team ("McLaren in 2019").
- **A Grand Prix without a year** = the circuits that held it ("Monaco Grand Prix" → Circuit de Monaco;
  "British Grand Prix" → Silverstone / Brands Hatch / Aintree, narrowed by years or asked).
- **Years**: "before 2020" → `year_to: 2019`; "since 2016" → `year_from: 2016`; "between 2014 and 2021",
  "from 2000 until 2004", "after 2015 and before 2020" → range; one year → `season`. A Grand Prix name
  followed by a range ("British Grand Prix 2014-2020") is the range, not one race.
- **Races**: "2019 German Grand Prix", "German GP 2019" → race 1020; a circuit + one year → a race when the
  intent needs one (Red Bull Ring 2020 had two races → `ambiguous`).
- **Ambiguous**: 45 surnames are shared. Narrowed by the message's years ("Schumacher in 2021" = Mick); if
  more than one remains → `ambiguous` with each candidate's id, name and years. A surname alone whose only
  drivers raced in other years ("Alonso" in 1990 → Fernando Alonso, 2001-2024) is also `ambiguous`, with one
  candidate, so the app asks instead of guessing. A surname that is also another driver's first name means
  either driver: "Lewis" is Jackie Lewis (1961-62) or Lewis Hamilton, so with no year the app asks, and in
  2020 it is Lewis Hamilton. A full name is taken as written.
- **Missing**: what the intent still needs: `["race"]`, `["second driver"]`, `["race or driver"]`. It covers the
  message alone; after merging the cache, the app calls `still_missing(entities, intent)`.
- **Only the keys the message names** are returned, so a follow-up replaces only that slot. A pronoun fills
  nothing.

## 8. What you improved (the brief asks for issue → fix stories)

| Issue | How it was found | Fix | Result |
|---|---|---|---|
| LLM labelled poles and comparisons `driver_performance` whenever a driver was named; sprints as `race_result` | misses on both test sets | prompt: "choose by what is asked, not by the names" + missing data is out of scope | 62/66 → 64/66; QA 48/50 → 50/50 |
| LLM said `unsure` to the brief's "How many points did he score in 2019?" (5/5) | rehearsal trace; the model's reasoning: "no previous context in this single message" | prompt: "you see only the latest message; the app keeps the previous question" | `driver_performance` 5/5 |
| "Prost" in a driver question became the Prost team | code review | surname = team → driver when a driver is still needed | Alain Prost |
| "Can you tell me who was on the podium" was a prediction | code review | past tense excluded from the prediction rule | `race_result` |
| "And in 2020?" says `missing: driver` | checking against the brief | `still_missing` on the merged entities | nothing missing |
| 5 labelled questions only swapped the names of an example | checking against the brief | reworded + a test on word overlap | same accuracy |
| "Lewis … in 2020" silently became Jackie Lewis; "race pace" added Carlos Pace | final review, checked on the live graph | ask when no candidate raced in those years; more everyday words blocked as bare surnames | asked / Leclerc vs Sainz only |
| "What about Max?" named nobody, so the follow-up kept the cached driver (Hamilton again) | code review, 8 Dec, on the live graph | a capitalised first name after the first word is a name; only the extractor reads it, not `mentions` | asks which of the four Maxes; Max Verstappen 249.0 (2018); labels unchanged |
| "What about Lewis?" (no year) was still Jackie Lewis, so a 2020 follow-up found no data | code review, 8 Dec, on the live graph | a surname that is also a first name (14 in the graph) lists both drivers | asks Jackie Lewis or Lewis Hamilton; 2020 → Lewis Hamilton; the 122 test-set questions unchanged |
| "from 2000 until 2004" lost 2000; "British Grand Prix 2014-2020" became the 2014 race | final review | two years joined by a word are a range; a GP name followed by a range is not a race | full ranges |
| "How many points did Hamilton earn?" was out of scope (rules) | final review | "earn" is money only after "how much" | `driver_performance` |
| "Hill in 1996" was the Embassy Hill team (1975); rules called "Prost in 1989" a team question | second review | teams get their racing years; the driver wins when only he was racing then | Damon Hill / `driver_performance` |
| "Hamilton's wins at the British Grand Prix" dropped the Grand Prix | second review | a GP name without a year = its circuits, narrowed by years or asked | Silverstone |
| "2020 Monaco GP" (cancelled) asked for the race again and again | third review | `no_race: "2020 Monaco Grand Prix"`, nothing missing | the app can say "no such race" |
| "in 2014, 2015 and 2016" dropped 2014; "since the 2015 season" was one season | third review | 3+ years = first..last; "the" allowed before a year; till / prior to / pre | 2014-2016 / from 2015 |

## 9. Limitations (say them before the TA does)

- LLM: one comparison still read as `driver_performance`; the fastest lap read as missing data.
- Rules: only as good as their vocabulary (18% asks to rephrase).
- Names: a first name alone is read only when written with a capital after the first word ("What about
  Max?"); "max" in lower case, "Max" as the opening word and two-part first names are not. A country as a
  place ("Australia in 2024") is not matched; "US GP" is not known; "the 2010s", "2019-20",
  "by 2015" are not read as ranges; rare range wordings
  ("before 2015 and after 2010", "2014 to 2020 British GP") keep one end or one race.
- Fallback rules: "Ferrari against Mercedes" → `head_to_head`; a record at a circuit over years → `race_result`.
- "They" is read as a team.
- The labelled set is small: one question = 1.5 points.
- The 100% on Member 2's questions came after a fix that saw those misses: the honest held-out figure is the
  before-fix 48/50.

---

## 10. If the TA asks...

| Question | Answer |
|---|---|
| Why two classifiers? | The brief asks for a rule-based and a neural one on the same labelled set. The better one (LLM) is deployed; the rules are its fallback. |
| Why the LLM and not embeddings? | The brief allows either. The LLM can return "unsure" and reads the label descriptions, so out-of-scope is decided by meaning, not by distance to examples. |
| What if the LLM answers something else? | Anything that is not exactly a label becomes `unsure`, and the user is asked to rephrase. |
| What if Groq is down? | The rules answer (`rules_fallback`). If Neo4j is also down, `unsure`. |
| How is a follow-up handled? | The classifier says `none` → keep the cached intent. The extractor returns only the slots the message names; the cache keeps the rest. |
| Does an out-of-scope question clear the cache? | No. Nothing is extracted, nothing is merged. |
| How do you handle "Schumacher"? | Three drivers: Michael, Ralf, Mick. Narrowed by the years in the message; otherwise `ambiguous` and the app asks. |
| Why ids, not names? | The Cypher templates take parameters (`$driver_id`); ids are unique, names are not, and user text never reaches the query. |
| Where do the 64/66 come from? | `python -m eval.intent_eval`: it writes `intent_predictions.csv`, `intent_accuracy.csv` and the two matrices. Replies are cached, so a re-run gives the same table. |
| Isn't the test set tuned? | The rules and examples were written first. Two prompt fixes saw test misses, which the report says; the before-fix numbers are reported too. |

## 11. Show it live

```bash
.venv/bin/python -m pytest tests/test_nlu_* -q       # all of your part's tests
.venv/bin/python -m eval.intent_eval                 # the table and the matrices (from cache)
PYTHONPATH=. .venv/bin/python -c "
from nlu.classify import classify; from nlu.entities import extract_entities
q = 'How many wins did Schumacher have in 2021?'
i = classify(q)['intent']; print(i, extract_entities(q, i))"
```

---

## 12. Quiz (answers below)

1. Name the 7 pipeline steps and who owns each.
2. Why is rule 3 (prediction) before rule 8 (race result)?
3. What does the LLM classifier return when the model replies "I think it's race_result"?
4. "And in 2020?" after "How many wins did Hamilton have before 2019?": what do the classifier and extractor return, and what must the cache do with the years?
5. Why is "Red Bull Ring" not the team Red Bull?
6. What is the difference between `missing` and `still_missing`?
7. Give the accuracy of both classifiers and the reason for the deployment choice.
8. "Predict Verstappen at the Red Bull Ring in 2020": what comes back, and why?

<details><summary>Answers</summary>

1. Classify (1), extract (1), cache (4), template (2), rows (2), two models (3), log and trace (4).
2. "Podium" is also a result word; "will he get a podium" must be a prediction.
3. `unsure`: it is not exactly a label, so the user is asked to rephrase.
4. `none` (keep the intent) and `{"season": 2020}`. A new year replaces `season`, `year_from` and `year_to` in
   the cache, or the old range wins. (Hamilton alone is also ambiguous: ask first.)
5. All names are matched in one pass, longest first; "red bull ring" is longer than "red bull".
6. `missing` looks at one message; `still_missing` at the entities after the cache is merged.
7. LLM 64/66 (97%), rules 48/66 (73%); higher accuracy wins, the rules stay as the fallback.
8. Driver 830 (Max: "Verstappen" in 2020 can only be Max), and `ambiguous` for the race: the Red Bull Ring hosted
   both the Austrian and the Styrian GP in 2020.
</details>
