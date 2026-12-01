# Hand-over from Member 2: graph retrieval, podium prediction, test sets

Branch `m2-retrieval`, merged into `Milestone3`. Everything below is built and tested (`pytest -q`), so you
can call it as written. Each function's docstring has an example.

**To get the code:** on your own branch, run `git pull origin Milestone3`.

## The 11 intent labels (Member 1: use exactly these)

| Label | Meaning | Needs (optional) |
|---|---|---|
| `driver_performance` | a driver's starts, wins, podiums, points, average finish (season, range, career, at a circuit) | driver (season or range, circuit) |
| `constructor_performance` | a team's points, wins, podiums, reliability | team (season or range) |
| `head_to_head` | two teammates compared: finished ahead, points, out-qualified | 2 drivers (team, season or range) |
| `race_result` | one Grand Prix: winner, podium, top 10, fastest lap | race |
| `circuit_info` | where a circuit is, GPs held, first/last year, most wins | circuit (season or range) |
| `qualifying_grid` | a race's pole, front row, places gained; or a driver's poles, front rows, Q3 appearances | race (driver), or driver (season or range) |
| `pit_stops` | a race's fastest stop and stops per driver; or a team's stop count and average | race (driver), or team (season or range) |
| `season_history` | a season's races, drivers, different winners, points leader; or team changes between two seasons | season, or two seasons |
| `retirements` | why and how often a driver or team did not finish | driver or team (season or range) |
| `out_of_scope` | non-F1, or F1 data the graph lacks (weather, tyres, lap times, sprints, standings tables, salaries, after 2024) | none |
| `podium_prediction` | predict a driver's podium at a race | driver and race |

## Input: the entities dict (Member 1 -> `retrieve`)

Send only the entities the message names:
- `drivers`: a list of `{"id", "name"}`;
- `constructor`, `circuit`: `{"id", "name"}`;
- `race`: `{"id", "name", "year"}`;
- `season`, `year_from`, `year_to`: integers ("before 2020" = `year_to: 2019`).

`missing` and `ambiguous` are ignored by `retrieve`. Only ids and years are used, never names.

**A race named by its circuit and year** ("at Monza in 2021"): you may send `circuit` plus `season` instead of
`race`. `retrieve` looks the race up itself. If the circuit held two races that year (e.g. the Red Bull Ring
in 2020), `retrieve` returns `missing: "which race: 2020 Austrian Grand Prix or 2020 Styrian Grand Prix"`.

## Output: `retrieve(intent, entities)` (-> Members 3 and 4)

```python
from retrieval.retrieve import retrieve, EMPTY_MESSAGE, is_reachable
result = retrieve("race_result", {"race": {"id": 1020, "name": "German Grand Prix", "year": 2019}})
# {"template": "race_classification", "cypher": "...", "params": {"race_id": 1020},
#  "rows": [{"race": "2019 German Grand Prix", "finish": 1, "driver": "Max Verstappen", ...}, ...],
#  "scope": "The top 10 of the Grand Prix classification ...",
#  "graph": {"nodes": [...], "edges": [{"source", "target", "type", "statement"}, ...]} or None,
#  "missing": None}
```

- **`rows == []`:** show `EMPTY_MESSAGE` ("The knowledge graph has no data for that question.") and do not call
  the LLM.
- **`missing` is not None:** nothing ran; ask the user for it (a clarification turn).
- **`graph` is not None:** draw it, show a node table and an edge table, and list each edge's `statement`, e.g.
  `(Result P1)-[:BY_DRIVER]->(Driver Max Verstappen)`. Otherwise show the rows.
- **`scope`:** quote it in the answer prompt for "state the scope of the figures".
- **`out_of_scope` and `podium_prediction`:** `retrieve` raises `ValueError` for both, so route them before
  calling it.
- **`is_reachable()`:** returns False when Neo4j is down; a down database fails after about 5 s.
- **Names for display:** `driver_name_of(102)` gives "Ayrton Senna", and `race_name_of(321)` gives
  "1990 United States Grand Prix" (both in `retrieval.retrieve`).

## Prediction (-> Member 4's prediction view)

```python
from prediction.given import read_given
from prediction.predict import prefill, predict, explain_local, shap_plot
from prediction.explain import prerace_facts, explain

# {"grid_pos": 5.0}
given = read_given("Predict Norris at the 2024 Miami Grand Prix starting from P5")
# the 19 values, and each one's source: "user" | "table" | "median"
row = prefill(846, 1126, given)
# probability, podium (>= 0.171), threshold, actual_finish, actual_podium
result = predict(row["values"], 846, 1126)
# SHAP contributions (strongest first) and LIME
local = explain_local(row["values"])
# a matplotlib Figure: st.pyplot(figure)
figure = shap_plot(local)
facts = prerace_facts(846, 1126, row["constructor_id"])
text = explain(row["values"], local, facts, driver_name="Lando Norris",
               race_name="2024 Miami Grand Prix", source=row["source"])
```

- **Gray defaults:** show a value in normal text only when its `source` is `"user"`; `"table"` and `"median"`
  values are defaults, shown in gray.
- **Edits on the form:** after the user edits values, call `predict` and `explain_local` again with the edited
  values.
- **Manual mode** (no driver or race): `predict(values)`, `explain_local(values)`, and
  `explain(values, local, [])`.
- **Form limits:** the labels, units, help text, min, max and defaults are in `models/feature_specs.json`; the
  design is in `docs/report/prediction_input.md`. `input_problems(values)` returns the refusal messages
  for the form ([] when the row is valid); `predict` raises `ValueError` for the same rows. The actual
  finish comes from the pre-race table, or from the graph for a race before 2003.
- **`explain` failures:** show `text`, and show `error` ("API connection error") when it is not None. Put
  `error_detail`, `prompt`, `model`, `latency_s`, `input_tokens` and `output_tokens` in the turn log.

## For Member 3

- **The Groq call:** `prediction.explain.call_groq(prompt, model)` returns `{"text", "input_tokens",
  "output_tokens"}` and raises on any failure, including a missing key. Reuse it, together with `API_ERROR`,
  instead of writing a second copy. Set `prediction.explain.DEFAULT_MODEL` to the model you deploy; it is
  `openai/gpt-oss-20b` now.
- **Rate limit:** the free plan allows 8,000 tokens per minute per model (response header
  `x-ratelimit-limit-tokens`). Pace evaluation runs: one explanation uses about 1,500 tokens.
- **The qualitative sheet's 40 items:** the 4 `normal` questions of each of the 9 retrieval intents in
  `eval/qa_test_set.csv`, plus `oos-1` to `oos-4`.
- **Explanation fidelity:** use `eval/results/explanation_cases.json`. Each case has the explanation text and
  its top contributions (`top_up`, `top_down`), with features named by their exact labels.

## For the error analysis (whoever runs the full pipeline on the QA set)

Write `eval/results/qa_runs.csv`, one row per (question id, model), with these columns:

`id, model, intent, template, driver_ids, constructor_id, circuit_id, race_id, season, year_from, year_to,
asked_clarification, correct, faithful`

- Write ids as in `eval/qa_test_set.csv` (two drivers as `846;817`).
- The last three columns are `1` or `0`.

Then run `.venv/Scripts/python -m eval.error_analysis`.

## Everyone

- Write `NEO4J_URI=neo4j://127.0.0.1:7687` in your own `config.txt`, not `localhost`. Here, a new connection to
  `localhost` took about 4 s (Windows tries IPv6 first); `127.0.0.1` took 0.05 s.
- Run `.venv/Scripts/python -m pytest -q`; tests that need Neo4j or the MS1 CSVs skip, with a reason, when
  those are not available.
