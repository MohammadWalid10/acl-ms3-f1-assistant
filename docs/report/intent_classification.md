# 3. Intent classification and entity extraction
*Owner: Member 1. For section 3 of `report.md` (Intent comparison); it also covers entity extraction (brief 1.b).*

Every number below comes from `python -m eval.intent_eval`, which writes the files in `eval/results/` named next to each number.

## 3.1 The intents

There are 11 labels (`nlu/intents.py`):
- the 9 question types answered by Cypher templates (section 2);
- `podium_prediction`, which goes to the Milestone 1 model;
- `out_of_scope`, which gets a refusal.

Each label has a one-line description, 4–5 example questions and the entities it needs. Both classifiers are built from these. A test keeps the labels identical to the keys `retrieve()` looks templates up by.

The classifiers can also give two answers that are not labels:
- **`none`**: a follow-up that names no new question type, such as "And in 2021?" or "What about Norris?". The app keeps the previous intent and merges in the new entities.
- **`unsure`**: the app asks the user to rephrase.

## 3.2 The two classifiers

**Rule-based** (`nlu/rule_classifier.py`). It checks 13 keyword rules in a fixed order and the first match wins. The order is written above the rules with the reason for each, for example "prediction words come before result words, so *will he get a podium* is a prediction".

Some rules also use the entity types the message names, from `mentions()`. For example, a result word plus a Grand Prix and year gives `race_result`; a team with no driver gives `constructor_performance`. Its `raw` field records which rule decided and on which words.

**LLM-based** (`nlu/llm_classifier.py`). It calls `openai/gpt-oss-20b` on Groq with temperature 0, low reasoning effort and a 20-second timeout. The prompt has three parts:
1. one line on what the data covers, and a rule that the question asked decides the label, not the names in it (added in 3.5);
2. every label with its description and two examples, plus `none` and `unsure`;
3. the message, then "Answer with exactly one label from this list and nothing else."

A reply that is not exactly a label becomes `unsure`. If the call fails for any reason (no key, timeout, rate limit), the rule classifier answers instead, marked `method: "rules_fallback"`. If the rules cannot run either (Neo4j is down, so the name tables cannot load), the answer is `unsure`, so a classification error never stops the app.

## 3.3 Labelled set and results

**The set** is `eval/intent_test_set.csv`: 66 questions, 6 per label.
- Each label has 4 different questions and 2 paraphrases of them.
- `out_of_scope` has 3 non-F1 questions and 3 about F1 data the graph does not hold (weather, a sprint race, the 2026 season).
- Tests check that no question repeats or contains one of the examples the classifiers are built from, and that none shares half its words with an example of its own intent. Five questions that only swapped the names in an example (such as "Who won the 2008 Brazilian Grand Prix?") were reworded this way; both classifiers answered them the same before and after.
- The questions were written before any rule was tuned to them, so some fall into keyword traps, for example "What was the fastest tyre change at the 2021 Bahrain GP?" (a pit-stop question that mentions tyres) and "Who won the 2022 FIFA World Cup?".

**Held-out check.** Member 2's 53 QA questions (`eval/qa_test_set.csv`) were also classified. Follow-ups are left out, because their gold intent is the previous turn's, which a classifier seeing one message cannot know. These questions were written separately. They count as truly held out only before the prompt fix in 3.5, because that fix was made after seeing misses in both sets. So the honest held-out result is the before-fix one: 48/50 for each classifier. The final review added three questions the check had wrongly skipped (emp-1 to emp-3: full questions whose answer is empty, such as "How many wins did Lando Norris have in 2015?"); both classifiers label all three correctly.

| Classifier | Labelled set (66) | Member 2's QA questions (53) | Asks to rephrase (labelled set) | Mean time per message |
|---|---|---|---|---|
| Rules | 48 (72.7%) | 51 (96.2%) | 18.2% | 0.07 s |
| LLM (gpt-oss-20b) | **64 (97.0%)** | 53 (100%); 48/50 (96%) before the 3.5 fix | 0% | 0.53 s |

The figures come from `intent_accuracy.csv` and `intent_held_out_accuracy.csv`. No LLM call fell back to the rules. Every reply is cached in `eval/cache/intent_llm/`, so a re-run gives the same table without calling the API.

The confusion matrices put the gold label on the rows and the predicted label on the columns:

![Rule classifier confusion matrix](../../eval/results/intent_confusion_rules.png)

![LLM classifier confusion matrix](../../eval/results/intent_confusion_llm.png)

**Where the rules fail** (18 of 66, all in `intent_predictions.csv` with the deciding rule):
- 5 of the 6 circuit questions came out `unsure`, because their wording ("Which country…", "last year … raced at", "Where can I find…") has no circuit keyword.
- Retirements worded as "drop out", "break down" and "not finish" became `driver_performance`.
- "fastest tyre change" hit the tyre (out-of-scope) rule.
- "Who won the 2022 FIFA World Cup?" and two other questions that name nobody became `unsure`. Before the code review they became `none`, which would have silently reused the previous intent; see 3.5.

The rules do much better on Member 2's QA questions (96%), whose wording is closer to the template names. In short, the rules are as good as their vocabulary.

**Where the LLM fails** (2 of 66):
- "Who scored more points in 2019, Leclerc or Vettel?" became `driver_performance` (gold: `head_to_head`), a pull towards `driver_performance` when drivers are named;
- "At Silverstone in 2019, who set the quickest lap of the race?" became `out_of_scope` (gold: `race_result`). The prompt lists "lap times" as data the graph lacks (3.5), and the model counted a race's fastest lap as one. It was not fixed, because the fix would be tuned on this test question.

## 3.4 Deployment decision

**Deployed: the LLM classifier** (`DEPLOYED = "llm"` in `nlu/classify.py`). It is 24 points more accurate on the labelled set and never asks the user to rephrase. On Member 2's QA questions both classifiers scored 48/50 before the 3.5 fix; the LLM now scores 53/53.

The cost is 0.5 s per message and one API call, about 1,000 input tokens (890 to 1,054 in the cached replies). The free plan's 1,000 requests a day and 8,000 tokens a minute are enough for a demo.

The rules stay in the system as the fallback. The decision rule was fixed before measuring: the higher accuracy wins, and a tie would go to the rules, since they need no API.

## 3.5 Improvement round (before and after)

**Issue.** On both sets, the LLM picked `driver_performance` for poles, teammate comparisons and circuit records whenever a driver was named. It also answered `race_result` for sprint races, which are not in the graph.

**Fix.** One line added to the prompt: choose the label by what is asked, not by which names appear, and treat questions about data the graph lacks (sprints, weather, tyres, lap times, money) as `out_of_scope` even when they name a real race. A test checks that the line is in the prompt.

| | Before | After |
|---|---|---|
| LLM, labelled set | 62/66 (93.9%) | 64/66 (97.0%) |
| LLM, held-out QA questions | 48/50 (96%) | 50/50 (100%) |

The fix corrected three labelled questions: cir-3 ("Who is the most successful driver at the Circuit Gilles Villeneuve?"), qua-5 ("How often did Senna qualify fastest in the 1988 season?") and oos-5 (the sprint race). It also introduced one new miss: qua-2 ("How many pole positions did Ayrton Senna get in 1988?") is now `driver_performance`. Both sets showed the error, so neither is fully independent of the fix; the after-numbers are best read as an upper estimate.

**Fixes after the code review.** Each fix has a test that failed first.
- A team name that is also a surname ("Prost", "Stewart", "Hill" and 23 more) now becomes the driver when the intent still needs a driver the message has not named: "How many wins did Prost have in 1989?" is Alain Prost. "Norris or Ricciardo at McLaren" keeps McLaren as the team.
- The rules no longer read "Can you tell me who was on the podium at …" as a prediction: past-tense wording is excluded.
- A record question that names nobody ("Who has the most wins in Formula 1 history?") is `unsure`, not `none`.
- The LLM classifier no longer raises when Groq and Neo4j are both down.
- The evaluation records how many LLM answers were fallbacks (0 in every run).
- The rules read "he" or "she" with a record word as a driver question, so the brief's follow-up "How many points did he score in 2019?" is `driver_performance`, not `unsure`.

**Fixes after the final review.** Each again has a test that failed first. None changed a label on the labelled set, and the entities extracted for Member 2's 46 in-scope QA questions are identical before and after.
- A surname alone whose only drivers raced in other years is asked about, not guessed: "How many points did Lewis score in 2020?" used to give Jackie Lewis (1961-62); it now lists him under `ambiguous` so the user can say who they meant. A full name is still taken as written.
- More everyday words are not read as surnames on their own (pace, speed, cross, force, hall and others), so "race pace … Leclerc or Sainz" compares Leclerc and Sainz, not Carlos Pace. Famous surnames such as Hunt and Hill still match.
- "from 2000 until 2004", "through" and "up to" between two years, and "after 2015 and before 2020", give a full range; before, the start year was lost.
- A Grand Prix name followed by a range ("British Grand Prix 2014-2020") is no longer read as the 2014 race plus a 2020 season.
- An empty message ("", "?") is `unsure` without an API call.
- The rules count "championships" (plural) as an F1 word; "earn" is out of scope only as money ("how much … earn").
- The held-out check now includes Member 2's three "empty answer" questions (above).

**Fixes after a second review.** Same rules: a failing test first, no label changed on either set, and the same entities for Member 2's 46 in-scope questions.
- A team name that is also a surname is the driver when only the driver was racing in the message's years: "How many times did Hill retire in 1996?" is Damon Hill, not the Embassy Hill team of 1975. The rules use the same step, so "How many wins did Prost have in 1989?" is `driver_performance`; "McLaren in 2019" stays the team. The name tables now hold each team's racing years, so teams are also narrowed by their own years.
- A Grand Prix named without a year means the circuits that held it: "How many times has Hamilton won the Monaco Grand Prix?" gives Circuit de Monaco. The British Grand Prix (Silverstone, Brands Hatch, Aintree) is narrowed by the message's years ("since 2000" → Silverstone) or asked about. Before, the name was dropped, and "South African Grand Prix" even found a driver called South.
- "how much … learn" is no longer read as a salary question, and the evaluation no longer stops on a blank question.

**Fixes after a third review.** Same rules again, and again no label or QA entity changed.
- A race the message names but the data does not hold ("Who won the 2020 Monaco Grand Prix?", cancelled that year, or "at Monaco in 2020") gives `no_race: "2020 Monaco Grand Prix"` instead of asking for the race, which would loop.
- A racing team named before the drivers stays the team: "Compare McLaren teammates Prost and Senna in 1989" no longer asks "Did you mean Bruce McLaren?".
- Three or more years ("in 2014, 2015 and 2016") run from the first to the last; "since the 2015 season", "till", "prior to" and "pre-2015" give one-ended ranges instead of a single season.
- The rules no longer call "fastest lap time" out of scope (lap times in general still are). The LLM's res-6 miss was left alone, since changing the prompt for it would tune on a test question.
- A rate-limit wait is no longer counted in the recorded time per message.

**Second prompt round: the brief's follow-ups.** The LLM answered `unsure` to the brief's own follow-up "How many points did he score in 2019?" in 5 of 5 calls. Its reasoning said why: "There's no previous context in this single message. So 'they' is ambiguous." One line was added to the prompt: the model sees only the latest message, the app keeps the previous question, and "he", "she" or "they" means that question's driver or team. It uses its own example, so the brief's sentence stays a fair test.

| 5 calls each | Before | After |
|---|---|---|
| "How many points did he score in 2019?" | `unsure` 5 | `driver_performance` 5 |
| "How many points did they score in 2021?" | `unsure` 5 | `constructor_performance` 5 |
| "Tell me something about F1" (should stay `unsure`) | `unsure` 4, `none` 1 | `unsure` 5 |
| "And in 2020?", "2021?", "What about Norris?" | `none` 5 each | `none` 5 each |

A second change, telling the model that a missing name is "not a reason for unsure", was tried and reverted. It turned "Tell me something about F1" into `none`, which would silently reuse the previous intent. After the round the totals were unchanged (64/66 and 50/50), but the misses moved: qua-2 (Senna's pole positions) was fixed, and res-6 (the quickest lap) became `out_of_scope`.

## 3.6 Entity extraction (brief 1.b)

`nlu/entities.py`, `extract_entities(message, intent)`, returns only the entities the message names, using Member 2's keys:
- `drivers` (in message order, two for head-to-head)
- `constructor`
- `circuit`
- `race` (`{id, name, year}`)
- `season`, `year_from`, `year_to`

It always also returns `missing` and `ambiguous`. The ids come from the graph, which is read once into name tables (`nlu/names.py`).

**Names**
- Names are compared after lower-casing, removing accents and replacing punctuation with spaces, so "perez", "PÉREZ" and "Pérez's" all find Sergio Pérez.
- Hand-written aliases cover common names the graph does not hold, such as "redbull", "merc", "interlagos", "spa", "cota" and "checo".
- Teams, circuits and full driver names are matched in one pass, longest name first, then surnames on their own. So "Red Bull Ring" is the circuit, not the team "Red Bull", and "Damon Hill" is the driver, not the team "Hill".
- Twenty-five surnames that are ordinary words (Driver, May, Brown, Pace, Speed, …) only match as a full name, so "Which driver won…" names nobody. The same goes for team names like "Era" and "March".

**Years**
- The rules turn "before 2020" into up to 2019, "since 2016" into 2016 onwards, and "between 2014 and 2021" or "2014–2021" into a range. One year alone becomes a season.

**Races**
- "2019 German Grand Prix", "German GP 2019" or "German Grand Prix in 2019" becomes race 1020.
- When the intent needs a race, a circuit plus one year also becomes a race: "Monza in 2021" is the 2021 Italian GP.

**Ambiguity**
- A shared surname (45 surnames are shared in the graph) is narrowed to the drivers who raced in the message's years. "Schumacher in 2021" is Mick.
- If more than one driver is left, the name is reported in `ambiguous` with the candidates and their years, and the app asks the user to pick one. The same happens for a circuit with two races in one year: the Red Bull Ring in 2020 hosted both the Austrian and the Styrian GP.

**Missing entities and follow-ups**
- `missing` names what the intent still needs, such as `["race"]`, `["second driver"]` or `["race or driver"]`, so the app can ask for it. It looks at the one message only. After merging the cached entities, the app calls `still_missing(entities, intent)`, so "And in 2020?" does not ask for a driver the cache already holds.
- A pronoun ("he", "they") fills nothing: the app takes that entity from the previous turn. A follow-up like "And in 2021?" returns only `season: 2021`, and the cache keeps everything else.

**Check against retrieval.** Member 2's 46 in-scope QA questions include 2 prediction questions, which go to the model rather than to a Cypher template. Each of the other 44 was passed through `extract_entities` and then `retrieve`: 41 returned rows from the expected template, and the other 3 reported the ambiguous name to ask about. None ran a wrong template. The ambiguous ones were "Hamilton", "Schumacher" and "Verstappen" without a year. So the keys match the template parameters.

## 3.7 Limitations

- **The LLM still over-uses `driver_performance`** when drivers are named (h2h-4), and it reads "lap" as data the graph lacks even for a race's fastest lap (res-6).
- **"They" is read as a team** (`constructor_performance`); if the previous question was about a driver, the user has to say "he" or the name.
- **The rule classifier depends on its vocabulary:** it fails on unseen wording such as "Where can I find…" or "break down", and on non-F1 questions that use F1 words ("Who won the 2022 FIFA World Cup?").
- **Entities need a surname or full name.** A first name alone ("Max") and a country used as a place ("Australia in 2024") are not matched; a first name that is another driver's surname ("Lewis" in 2020) is asked about, but with no year there is nothing to check, so "How many wins does Lewis have?" still gives Jackie Lewis. Nicknames such as "US GP" are not known, and a few range wordings ("before 2015 and after 2010", "the 2010s", "2019-20", "by 2015", a range written before a Grand Prix name) keep only one end, one season or one race.
- **The fallback rules have known traps:** "Ferrari against Mercedes" is `head_to_head` (which needs two drivers), and a driver's record at a circuit over several years is `race_result`. The deployed LLM handles both; the rules answer only when Groq fails. A bare surname that is also a team name ("Williams", "Prost") is the driver only when the intent still needs one; otherwise it is the team.
- **No embeddings are used.** The brief's rule that a question must not be called out of scope by similarity alone applies to embedding-based classifiers. Here out-of-scope comes from explicit rules (a year after 2024, data the graph lacks) or from the model reading the label descriptions.
- **The labelled set is small** (6 questions per label), so one question is 1.5 points of accuracy.
