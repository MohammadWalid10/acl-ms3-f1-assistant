# Graph-RAG Formula 1 assistant: Milestone 3 report (Team 53)

The assistant answers Formula 1 questions from the Milestone 2 knowledge graph and explains the Milestone 1
podium model's predictions. The knowledge graph and the podium model supply the facts; the language model
only turns them into sentences.

Each section names its owner (the task allocation on page 8 of the brief). "To do" marks a section that its
owner has not filled yet. Every number below comes from a script in the repository; the script is named next
to the number.

---

## 1. System architecture
*Owner: Member 4 (integration). To do:* the diagram showing preprocessing (intent and entities), the session
cache, retrieval (Cypher templates), the language model, and the interface, plus the separate prediction path
(prefill, saved model, SHAP/LIME, explanation). Both paths read the same knowledge graph.

---

## 2. Question types and examples
*Owner: Member 2.*

An **intent** is a family of questions routed to retrieval, not one sentence. Every retrieval intent is
answered by one or two **Cypher templates**: fixed queries in `retrieval/templates.py`. The extracted entities
(ids and years only, never user text) are passed to them as **parameters** (`$driver_id`, `$race_id`, ...).
`retrieval/retrieve.py` picks the template from the intent and the entities present.

### 2.1 The intents, their entities, an example and the template's result

The results are the rows each template returned on the live graph at evaluation time
(`python -m eval.qa_gold` -> `eval/results/qa_gold.json`), not hand-written numbers.

| Intent | Brief row | Entities: needed (optional) | Template(s) | Example question | Result of the template |
|---|---|---|---|---|---|
| `driver_performance` | Driver performance | driver (season or range, circuit) | `driver_record` | How many wins did Lewis Hamilton have at Silverstone before 2020? | 13 starts, 6 wins, 9 podiums, 206 points, average finish 3.46 |
| `constructor_performance` | Constructor performance | team (season or range) | `constructor_record` | How reliable was Williams between 2014 and 2021? | 266 of 320 entries classified: reliability 0.831 |
| `head_to_head` | Head-to-head | 2 drivers (team, season or range) | `teammate_head_to_head` | Who finished ahead more often, Norris or Ricciardo at McLaren? | 44 shared races (McLaren); Lando Norris ahead 32, Daniel Ricciardo ahead 12 |
| `race_result` | Race and circuit facts | race (GP + year) | `race_classification` (draws a subgraph) | Who won the 2019 German Grand Prix? | P1 Max Verstappen (Red Bull), from grid 2; he also set the fastest lap |
| `circuit_info` | Race and circuit facts | circuit (season or range) | `circuit_facts` | Who has won the most races at Monaco? | 70 GPs (1950-2024) in Monte-Carlo, Monaco; most wins: Ayrton Senna (6), Graham Hill (5), Michael Schumacher (5) |
| `qualifying_grid` | Qualifying and grid | race, **or** driver (season or range) | `race_grid`, `driver_qualifying` | Which driver gained the most places from the grid at Monza in 2021? | Valtteri Bottas: grid 19 to P3 (+16) |
| `pit_stops` | Pit stops and strategy | race (driver), **or** team (season or range) | `race_pit_stops`, `team_pit_stops` | What was the fastest pit stop at the 2023 Qatar Grand Prix? | Oscar Piastri: 27.489 s pit-lane time; 2.7 stops per starter |
| `season_history` | Season and history | season, **or** two seasons | `season_summary`, `team_changes` | Which drivers changed teams between 2020 and 2021? | 4 drivers (Sainz, Ricciardo, Vettel, Pérez); 2 more only followed a renamed team (Ocon to Alpine, Stroll to Aston Martin) |
| `retirements` | the extra intent (MS1's data question 3) | driver **or** team (season or range) | `driver_retirements`, `constructor_retirements` | Why did Charles Leclerc retire from races in 2022? | 3 of 22 starts not classified: Accident (1), Power Unit (1), Turbo (1) |
| `out_of_scope` | required | none | none: fixed refusal | What is the capital of Australia? | "does not have the knowledge" refusal; no retrieval |
| `podium_prediction` | required | driver and race | prediction path (section 6) | Predict Norris at the 2024 Miami Grand Prix | probability 0.333, class podium (threshold 0.171), actual finish P1 |

Each retrieval intent answers **4 different questions**, not 4 paraphrases (the `normal` items of
`eval/qa_test_set.csv`). For example, `driver_performance` covers:
- a season's podiums;
- career podiums;
- the average finish at a circuit;
- the wins at a circuit over a period.

### 2.2 The brief's checks

A **hop** is one relationship crossed in the query; the count is the longest chain in each template. We
counted the hops by hand and wrote them in each template's `hops` field (`retrieval/templates.py`).
`tests/test_retrieval_templates.py` checks the brief's counts from those fields, not from the Cypher itself.

| Check (brief 2.a) | Required | Ours |
|---|---|---|
| Intents | at least 10 | 11 (9 retrieval + `out_of_scope` + `podium_prediction`) |
| One intent in each row of the brief's table | 7 rows | all 7 (the race and circuit row has two intents) |
| Types crossing 2 or more hops | at least 3 | all 9 retrieval intents, e.g. `driver_record`: Driver <- Result -> Race -> Circuit (3 hops); `team_pit_stops`: Constructor <- Result -> Driver <- PitStop -> Race (4) |
| Types taking more than one entity | at least 2 | 4 with two or more entity parameters: `driver_performance` (driver + circuit), `head_to_head` (2 drivers + team), `qualifying_grid` (race + driver), `pit_stops` (race + driver) |
| New relative to MS2's five verification queries | at least 6 | 7: `race_result`, `circuit_info`, `qualifying_grid`, `pit_stops`, `retirements`, `out_of_scope`, `podium_prediction`. The brief's count of ten includes the out-of-scope and prediction intents, so we count them too; among the retrieval intents alone, 5 are new. The other four generalise MS2's queries 1-5 with parameters, and each of them also answers questions MS2 did not ask (career podiums, number of different winners, teammates' qualifying). |

### 2.3 How retrieval works

1. **Parameters, never user text.** `to_params` keeps only ids and years from the extracted entities. A
   name that looks like Cypher never reaches a query (`test_user_text_never_reaches_cypher`). Queries also
   run in read transactions: a write is refused with `Neo.ClientError.Statement.AccessMode`
   (`test_write_is_refused`).
2. **One template for each set of entities.** The entity extractor gives the intent and the entities, not the
   sub-question ("winner" or "fastest lap"). So each template returns a small summary that answers all four
   questions of its intent, and an entity that was not given is a `None` parameter that switches its filter
   off. Counts, maxima and averages are computed in Cypher, so the language model only reads them.
3. **Small, deterministic results.** Every template ends with `LIMIT` or an aggregation, returns named
   columns, and orders by a unique key, so the same question always gets the same rows.
4. **Empty results.** Aggregations are grouped by an entity, so a question with no data returns no rows (not
   a row of zeros). No rows means the fixed message "The knowledge graph has no data for that question.", and
   the language model is not called (`EMPTY_MESSAGE`).
5. **Missing entities.** When no template of the intent has its required entities, nothing runs and
   `retrieve` returns what to ask for (e.g. "a race (Grand Prix and year)"). A race named by its circuit and
   year ("at Monza in 2021", the brief's own example) is looked up by `retrieve` with a parameterised query;
   when a circuit held two races that year (e.g. the Red Bull Ring in 2020), it asks which one.
6. **Graphical results.** `race_classification` also returns its subgraph: the podium results with driver and
   team, the race, its circuit and season. Each edge has its relationship type and direction, e.g.
   `(Result P1)-[:BY_DRIVER]->(Driver Max Verstappen)`. A test checks every edge against MS2's directions.
7. **Checked against an independent count.** The live tests compare known answers with a pandas count on
   MS1's CSVs, e.g. Hamilton at Silverstone before 2020 = 13 starts and 6 wins, Williams' 2014-2021
   classified entries, and the fastest stop in Qatar 2023 (`tests/test_retrieval_live.py`).

**Scope notes.** Each template carries a one-sentence `scope` that the answer prompt can quote:
- points are Grand Prix points only (sprints are not in the graph), so a season's points order is not
  always the official standings. In the graph, 1988 gives Prost 105 points and Senna 94, but Senna won that
  title under the dropped-scores rule;
- pit-stop times are **pit-lane** times;
- stops of 120 s or more (481 red-flag stops in 29 races) are left out. No recorded stop lies between
  109.3 s and 123.1 s, which is why the cut is there;
- qualifying data starts in 1994, Q3 times in 2006 and fastest laps in 2004;
- renamed teams are separate constructors.

---

## 3. Intent comparison
*Owner: Member 1. To do:* accuracy and confusion matrix for the rule-based and the LLM classifier on the
labelled intent set, and which one is deployed.

## 4. LLM comparison
*Owner: Member 3. To do:* three or more models on the same prompts and rows. Report answer correctness,
faithfulness, out-of-scope refusal, explanation fidelity (on `eval/results/explanation_cases.json`), mean
latency and mean input/output tokens.

## 5. Qualitative sheet
*Owner: Member 3. To do:* a 1-5 fluency rubric for two raters, plus a causal-language flag. It covers 40
items: the 4 `normal` questions of each of the 9 retrieval intents in `eval/qa_test_set.csv`, plus 4
out-of-scope ones (`oos-1` to `oos-4`).

---

## 6. Podium prediction and its explanation
*Owner: Member 2.*

### 6.1 Input
- **Manual mode:** the input type, valid range (justified from the data), unit, help text and default of all
  19 features are in `docs/report/prediction_input.md`. Each range is the observed 2003-2024 range of the
  pre-race table. `input_problems(values)` gives the form's messages (missing, outside the range, not a
  whole number), the form (Member 4) shows them and returns no probability, and `predict` refuses the
  same rows itself.
- **Chat mode:** `prefill(driver_id, race_id, given)` returns the 19 values and, for each, its source:
  - `user`: typed in the message;
  - `table`: this driver's pre-race value for that race;
  - `median`: the training median, used when there is no row or the row has a blank.

  Details typed in the message ("starting from P5", "qualified 3rd", "from the pit lane") are read by
  `prediction/given.py` into `given`, so they appear as `user` values.

  `table` and `median` values are defaults the user did not type, so the app shows them in gray.

### 6.2 Prediction
`prediction/predict.py` loads `models/ms1_bundle.joblib` and never fits a model:
- it keeps MS1's preprocessing (fill blanks with training medians, then standardise);
- it scores the row with MS1's checked scoring function;
- it returns the probability and the class at MS1's threshold (podium when the probability is at least 0.171);
- it gives the actual finish from the pre-race table, or from the graph for a race before 2003 (it is only
  displayed, never used as a feature).

The tests reproduce MS1's printed numbers:
- Norris, 2024 Abu Dhabi: 0.691;
- Doohan, same race: 0.005;
- Norris with no qualifying values: 0.330;
- Verstappen, 2023 Belgium: 0.76.

**SHAP** (a method that splits the model's output into one contribution per feature) runs live with MS1's
setup: a linear explainer over the 6,804 training rows. Its base value is -3.91 **log-odds** (log of
p / (1 - p)), and its sum for Verstappen is +5.09. **LIME** (a local approximation that fits a simple model
around one row) uses MS1's setup and reproduces R2 0.47 and a local prediction of 0.22. That is far from the
model's 0.76, so the explanation quotes SHAP's numbers.

### 6.3 Explanation
`prediction/explain.py` builds a three-part prompt:
- **Persona:** a Formula 1 data analyst speaking to fans who are not technical.
- **Context:**
  - the 19 feature values with their labels, each marked when it is a default (training median, not known
    for this driver) or a value given by the user;
  - the three strongest pushes up and down;
  - MS1's global SHAP order (Grid position 0.68, Qualifying position 0.52, ...);
  - pre-race facts from the graph.
- **Task:** use only the context; say what pushed the probability up and down and roughly by how much; plain
  words; never present a contribution as a cause ("the model relies on ...").

**"Roughly how much"** is said with one number per push: the probability the model would give without it,
`sigmoid(log-odds - contribution)`. For this linear model that is exactly the probability with that feature
set to its training average (checked by a test).

**The pre-race facts** come from three templates that filter `race.date < target.date` inside the query:
- the driver's earlier record at this circuit;
- the driver's results earlier this season;
- the team's reliability earlier this season.

A test checks them against MS1's leakage-safe table. For every driver in the 2024 Abu Dhabi and the 2023
Belgian Grands Prix, the graph's podium rate at the circuit before the race equals MS1's
`circuit_podium_rate`.

**When the call fails** (no key, an API error or an empty reply), the screen shows only "API connection
error". The explanation is then read straight from the numbers. The turn log keeps the error's detail.

### 6.4 Explanation cases
Six driver-and-race cases, run by `python -m eval.explanation_cases` with `openai/gpt-oss-20b`; full prompts
and texts are in `eval/results/explanation_cases.json`. All six texts were written by the model (no API
error). The script flags the words "because", "cause", "due to", "led to", "results in" and "thanks to". It
flagged one text, case 5: "classifying him as 'no podium' because the probability is below 17.1%". On
reading, that sentence states the threshold rule; it does not present a feature as a cause of the result.
So a word list over-flags, and the qualitative sheet's human raters make the final call.

| Case | Driver, race | Probability | Predicted | Actual | Strongest push up (probability without it) | Strongest push down (without it) | Tokens in/out |
|---|---|---|---|---|---|---|---|
| 1 | Lando Norris, 2024 Abu Dhabi GP | 0.691 | podium | P1 | Grid position = 1 (36.2%) | Team retirement rate, last 10 races = 0 (74.9%) | 1261/262 |
| 2 | Jack Doohan, 2024 Abu Dhabi GP | 0.005 | no podium | P15 | Rookie (first race) = 1 (0.1%) | Qualifying position = 20 (1.3%) | 1204/287 |
| 3 | Max Verstappen, 2023 Belgian GP | 0.765 | podium | P1 | Driver podium rate, last 10 races = 1 (50.5%) | Team podiums per race, last 10 races = 1.5 (83.3%) | 1272/348 |
| 4 | Lando Norris, 2024 Miami GP | 0.333 | podium | P1 | Grid position = 5 (17.9%) | Team retirement rate, last 10 races = 0.1 (37.1%) | 1262/231 |
| 5 | Charles Leclerc, 2024 Abu Dhabi GP | 0.065 | no podium | P3 | Team average best finish, last 10 races = 2.6 (3.1%) | Grid position = 19 (16.4%) | 1256/334 |
| 6 | Max Verstappen, 2024 Australian GP | 0.868 | podium | P19 | Grid position = 1 (62.6%) | Team podiums per race, last 10 races = 1.2 (90.1%) | 1261/325 |

Cases 5 and 6 are misses of the model, not of the explanation:
- **Leclerc (case 5)** started from 19th and still finished third.
- **Verstappen (case 6)** started from pole and finished 19th; he retired, which the pre-race features
  cannot see.

Cases 1, 3 and 6 show a pattern worth knowing. A team retirement rate of 0, or a high team podium rate,
pushes the probability *down*. The team-form features overlap, so this linear model splits their weight with
opposite signs. These pushes describe what the model relies on; they are not facts about racing.

---

## 7. Error analysis
*Owner: Member 2.*

**Method** (`eval/error_analysis.py`, tested by `tests/test_retrieval_error_analysis.py`). Each failed
question is counted once, at the first pipeline stage that went wrong:
1. **intent:** the wrong intent, or an out-of-scope question answered;
2. **entity:** a wrong or missing entity, or an ambiguous name not asked about;
3. **query:** the right intent and entities, but another template ran;
4. **misread:** the right rows, but a wrong number or name in the answer;
5. **hallucination:** a count or name not in the rows.

**Measured so far:** with the correct intent and entities, every one of the 44 retrieval items in the QA set
ran its expected template, and the 3 empty-result items returned no rows. So the query stage has no failures
on this set (`python -m eval.qa_gold`).

*To do (needs the full pipeline's runs, `eval/results/qa_runs.csv`, from Members 1, 3 and 4):* the counts per
stage and one or two real examples of each.

## 8. Before-and-after
*Owner: Member 3 (with Member 1 for entity extraction). To do:* zero-shot vs few-shot on the same models and
rows; then the weakest metric, the improvement, and both numbers.

---

## 9. Improvements
*Member 2's part (others to add theirs):*

| Issue found | Evidence | What we changed |
|---|---|---|
| "Poles" counted as qualifying P1 overcounts official poles after grid penalties | Verstappen 2023: 13 qualifying P1s, 12 starts from pole | `driver_qualifying` returns both columns and its scope note explains the difference |
| An aggregation with no matching rows returns a row of zeros, which would hide "no data" | for 2026, `RETURN count(race) AS races` gives `[{races: 0}]`, while `RETURN s.year AS season, count(race) AS races` gives `[]` | every aggregation is grouped by an entity, so no data means no rows; the retirement templates group by status first, so "0 retirements" (Hamilton 2019) is still a real row |
| Red-flag periods are recorded as pit stops of up to 51 minutes | 481 stops over 120 s in 29 races; none between 109.3 s and 123.1 s | pit-stop figures leave out stops of 120 s or more, stated in the scope note |
| With the database down, every question waited for the driver's default 30 s of retries | about 43 s before a failure | retries capped at 5 s; the live tests now skip in about 14 s |
| A renamed team (Racing Point to Aston Martin) is a separate constructor, so `team_changes` counted it as a move, like MS2's query 5 did | 2020 to 2021 gave 6 "changes", 2 of them renames; 2023 to 2024 gave 5, all renames, where the real answer is none | a move from a team that stopped to a team that started in the same season is listed as a renamed team and not counted: 2020 to 2021 now gives 4 changes plus 2 renames, and 2023 to 2024 gives 0 plus 5 |
| The explanation prompt listed median defaults like real values, so a pair outside the pre-race table could be described with numbers nobody knows | `build_prompt` showed every value the same way | each default is marked "not known for this driver" and the task forbids describing it as a fact; Doohan, a rookie with no form yet, has 5 such values |
| Nine small edge cases found by the final code review | each reproduced by a failing test first | all fixed: a driver's wins and podiums count once per race (Farina had two podium results in the 1955 Argentine GP: one podium); the pit-stop average is the whole race's (Qatar 2023: 2.7 stops per starter, also with a driver filter); ids sent as text become numbers; a one-year range counts as a season; `predict` refuses out-of-range or fractional values with the form's messages; a race before 2003 gets its actual finish from the graph (Senna, 1990 United States GP: P1); the write-refusal test checks the exact error code |
| A failed explanation call left no trace of its cause | one failure while running the explanation cases | the screen still shows only "API connection error", but the turn log keeps the error detail; the evaluation script spaces its calls 15 s apart because six back-to-back calls need about 9,000 tokens against the free plan's 8,000 per minute |

## 10. Remaining limitations
*Member 2's part (others to add theirs):*
- **The graph has no sprints, standings, lap times, tyres or weather.** Points are Grand Prix points, so
  "points leader" is not always the champion. Such questions are refused, or answered with that scope stated.
- **One template per set of entities returns a summary.** The language model must pick the right column for
  the sub-question, which can fail at the "misread" stage.
- **Some sprint-weekend grids are not explained.** On 2021-2024 sprint weekends the grid can come from the
  sprint (e.g. Monza 2021: Bottas qualified 1st and started 19th), and the graph cannot say why.
- **Pairs outside the pre-race table get median defaults.** A driver and race before 2003, or a non-starter,
  gets a prediction from medians, which says little about that driver. The app shows every such value in gray.
- **Renames are detected by a rule.** A rename is spotted only when one team stops and the other starts in the
  same season, so a team that changes its name mid-way through a season would not be caught.
- **The prediction only sees pre-race features.** It cannot know about retirements or penalties (cases 5
  and 6).
- **The free Groq plan is limited and sometimes slow.** Its 8,000 tokens per minute limit how many
  explanations can run back to back, and single calls sometimes took about 22 s for no cause we could find.

---

## 11. Test sets
- **Question answering** (*Member 2*): `eval/qa_test_set.csv`, 56 items:
  - 38 normal questions (4 different ones per retrieval intent, the start of a follow-up chain, and one
    race named only by its circuit and year);
  - 3 follow-ups that use the entity cache ("And in 2022?", "What about Ricciardo?", "How many podiums did he
    get in 2019?"), with an out-of-scope question in between that must not clear the cache;
  - 7 out-of-scope questions (non-F1, weather, tyres, salary, a 2025 race, a sprint);
  - 3 ambiguous names (Hamilton, Schumacher, Verstappen);
  - 3 empty results;
  - 2 prediction requests.

  The expected entities are ids looked up in the graph. The gold answers are computed at evaluation time by
  `python -m eval.qa_gold`.
- **Explanation cases** (*Member 2*): `eval/explanation_cases.csv`, 6 cases (section 6.4).
- **Intent set** (*Member 1*). *To do.*

---

## Appendix: README paragraphs (draft for Member 4 to merge into README.md)

**How the pre-race features are computed.** The podium model uses 19 features known before the race starts:
- grid and qualifying position, and the gap to the fastest qualifier;
- the driver's and the team's championship standing after the previous race;
- driver and team form over their previous 10 races;
- career starts;
- the driver's podium rate in earlier visits to the circuit.

They were computed in Milestone 1 from the Kaggle CSVs, using only races before the race being predicted, and
saved with the model as `data/prerace_features.csv` (8,939 starters, 2003-2024). Standings are not in the
knowledge graph, so they come from MS1's CSVs with MS1's leakage rules. The app loads the saved model and its
preprocessing (`models/ms1_bundle.joblib`) and never retrains it. `ms1_export/check_bundle.py` checks that it
reproduces MS1's numbers.

**The graph schema is unchanged.** The assistant reads the Milestone 2 graph as it is:
- the labels Driver, Constructor, Circuit, Season, Status, Race, Result, Qualifying and PitStop;
- its relationships, in their directions;
- no new or renamed label, relationship or property.

All queries are fixed Cypher templates that run in read transactions with parameters only.

**Which questions are refused.**
- *Questions outside Formula 1*, and *Formula 1 questions the graph cannot answer* (weather, tyres, lap times,
  sprint races, championship standings tables, salaries, anything after the 2024 season), get "I don't have
  the knowledge to answer that". There is no retrieval and no retrieval trace, and the entity cache is kept.
- *A question whose template finds no rows* (e.g. pit stops before 2011) gets "The knowledge graph has no data
  for that question.", with no language-model call.
- *A question missing an entity, or naming an ambiguous driver* (e.g. "Schumacher"), gets a clarifying
  question instead of a guess.
