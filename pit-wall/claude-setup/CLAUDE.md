# CLAUDE.md

ACL Milestone 3 (GUC, Team 53): a **Graph-RAG Formula 1 assistant** in Streamlit. Deadline **Thu 10 Dec 2026, 23:59**, branch `Milestone3`, repo private until the evaluation. The brief is `MS3 description.pdf` in this folder (not in git). The brief is the only source of requirements; there is no other plan.

Two capabilities:
1. **Grounded QA:** classify intent → extract entities → run a parameterised Cypher template on the MS2 graph → an LLM words *only* the returned rows.
2. **Podium prediction:** the saved MS1 model scores one feature row; an LLM explains it from live SHAP/LIME and pre-race graph facts.

## Task allocation (the brief, page 8, word for word)
| Member | Part | Responsibilities | Folders |
|---|---|---|---|
| 1 | Intent classification and entity extraction | Section 1.a and the extraction part of 1.b: both intent classifiers, the labelled intent set, its confusion matrix and accuracy, and entity extraction, including missing or ambiguous entities. | `nlu/`, `eval/intent_*` |
| 2 | Graph retrieval | Section 2: the question types, the Cypher templates, and empty-result handling. Section 4: the podium prediction and its explanation. Also the question-answering test set and the error analysis. | `retrieval/`, `prediction/`, `ms1_export/`, `models/`, `data/`, `eval/qa_*` |
| 3 | LLM layer | Section 3: the grounded-answer prompt, the model comparison, zero-shot vs. few-shot, the evaluation metrics, and the before-and-after improvement. | `llm/`, `eval/llm_*` |
| 4 | Session state and integration | Connecting the stages into one working system: the session cache from 1.b and follow-up handling, clarification turns, the log and retrieval trace, and the Streamlit application (section 5), including validation of the manual feature input. | `app/` |

Edit another member's folder only with their agreement. Parts hand over **plain dicts**; agree a shape with the member who consumes it and show one example in the docstring.

## Working agreement
- **Approve before changing:** propose in plain words with the reason, wait for OK.
- **Git (since 8 Dec 2026):** Claude commits and pushes `member4`, `Milestone3` and `pit-wall` itself, with no attribution lines, after `git status`, `git add --dry-run` and the mention scan (`git grep -n -i -E "claude|anthropic|co-authored|generated with|superpowers|playwright-mcp|\.mcp\.json"` must print nothing; `docs/report/member2_report.pdf`, the one former match, was removed on 8 Dec 2026). `Milestone3` (the default branch, "the main") must hold the final submission: commit on `Milestone3` (or on `member4`), then fast-forward the other so both are equal (`git push origin Milestone3:member4`), and check the app; no pull requests (PR #2 was closed on 8 Dec). Never rewrite or force-push history. The repo config sets `credential.https://github.com.username MohammadWalid10`, so pushes pick that account. Submitted branches never hold files about Claude, skills or prompts; those live on the `pit-wall` branch.
- **Keep it simple:** plain functions and dicts, no clever one-liners, no classes or frameworks beyond what a library needs. Every member explains their code line by line.
- **Evidence over assertion:** claims about data, the graph or a metric come from a run (test output, query result, printed table). Ids come from the graph, never from memory.
- **Explain with context:** say what a thing is and why it matters; define jargon on first use.
- **Correct mistakes openly.** Never drop a brief requirement without asking.
- **No AI mentions in anything graders can see:** no "Co-Authored-By" or "Generated with" lines in commits, and no mention of Claude/AI/LLM assistance in code comments, docstrings, README, report or `.gitignore`. Local-only ignores (this file, `.claude/`, `.mcp.json`, prompts, `.playwright-mcp/`, `.superpowers/`, `docs/superpowers/`) live in `.git/info/exclude`. `.claude/settings.json` sets `"attribution": {"commit": "", "pr": "", "sessionUrl": false}` so Claude Code adds no attribution lines. Five Member 3 commits (6 Dec) already carry a Claude co-author trailer: accepted, never rewrite history.

## Hard rules from the brief
- Graph schema frozen: no new or renamed labels, relationships or properties; MS2 directions respected. Pre-race data not in the graph comes from MS1's CSVs with MS1's leakage rules (here: `data/prerace_features.csv`).
- The LLM never writes Cypher. Templates are deterministic, take parameters only (`$name`, never concatenated user text), return named columns, end with `LIMIT` or an aggregation.
- No rows → no LLM call; say the knowledge graph has no data for that question.
- Out-of-scope → refusal ("does not have the knowledge"), no retrieval trace, entity cache not cleared.
- Answer prompt = persona + context (question, intent, entities, rows) + task (only the context, numbers exact, say when insufficient, state the scope, no extra counts or names).
- API failure or missing key → UI shows only "API connection error"; the answer falls back to a direct reading of the rows.
- Never retrain the podium model in the app: load `models/ms1_bundle.joblib`, threshold 0.171, SHAP/LIME live with MS1's setup.
- Explanations never call a feature contribution a cause.
- Log every turn: message, intent, entities, template, Cypher, rows, prompt, answer, model, latency, token counts.
- The API key never enters git.

## Graph facts (MS2 schema; verified 1 Dec 2026 with MS2's `check_kg.py` and the CSVs)
- 51,113 nodes, 163,510 relationships. Labels: Driver (861), Constructor (212), Circuit (77), Season (75), Status, Race (1,125), Result, Qualifying, PitStop.
- Relationships point from fact to entity: `(Result|Qualifying|PitStop)-[:FOR_RACE]->(Race)`, `(Result|Qualifying|PitStop)-[:BY_DRIVER]->(Driver)`, `(Result|Qualifying)-[:FOR_CONSTRUCTOR]->(Constructor)`, `(Result)-[:HAS_STATUS]->(Status)`, `(Race)-[:AT_CIRCUIT]->(Circuit)`, `(Race)-[:IN_SEASON]->(Season)`.
- Properties: Driver `driverId, driverRef, number, code, forename, surname, dob, nationality`; Constructor `constructorId, constructorRef, constructor_name, constructor_nationality`; Circuit `circuitId, circuitRef, circuit_name, circuit_loc, circuit_country, lat, lng, alt`; Race `raceId, year, round, name, date, time`; Season `year`.
- Missing values are absent properties (test with `IS NULL`). `Race.date`, `Driver.dob` are Neo4j dates. Times (`q1`–`q3`, `duration`, `fastestLapTime`) are strings; compare stops with `PitStop.milliseconds`.
- Coverage: results 1950–2024, qualifying 1994–2024 (q3 times from 2006), pit stops 2011–2024. Last race: 2024 Abu Dhabi GP (raceId 1144). One race per (year, GP name). No sprints: points are Grand Prix points only.
- 45 surnames are shared, e.g. Hamilton (1 Lewis, 708 Duncan), Schumacher (23 Ralf, 30 Michael, 854 Mick), Verstappen (50 Jos, 830 Max), Magnussen (76 Jan, 825 Kevin).
- Renamed teams are separate constructorIds: Renault 4 / Alpine 214; Toro Rosso 5 / AlphaTauri 213 / RB 215; Force India 10 / Racing Point 211 / Aston Martin 117.
- Shared drives (1950s) can give a driver two Results in one race: count starts with `count(DISTINCT race)`.

## MS1 model facts (verified: `ms1_export/check_bundle.py` → 16/16 match the notebook's printed outputs)
Logistic regression on 19 pre-race features; blanks filled with training medians, then standardised. Threshold 0.171. Validation PR-AUC 0.726 (ROC 0.931), test PR-AUC 0.700 (ROC 0.933). SHAP `LinearExplainer`, base value −3.91 log-odds. scikit-learn pinned to 1.7.2.

## Groq models (checked 1 Dec 2026 with the models endpoint and a test call to each)
- Text models available: `openai/gpt-oss-20b` (OpenAI, 20B), `openai/gpt-oss-120b` (OpenAI, 120B), `qwen/qwen3.8-27b` (Alibaba, 27B), `allam-2-7b` (SDAIA, 7B). All four answered a test call through `langchain-groq`.
- **No longer available:** `llama-3.1-8b-instant`, `llama-3.3-70b-versatile` (404 "model not found"). Re-check `https://api.groq.com/openai/v1/models` before relying on a model.
- gpt-oss models are reasoning models: they spend output tokens on reasoning (a 2-token reply used 41 output tokens), which matters for token counts and latency.
- Each member uses their own free key (limits are per account). Free-plan limits read from the API's rate-limit headers on 1 Dec 2026: gpt-oss-20b, gpt-oss-120b and qwen3.8-27b 1,000 requests/day and 8,000 tokens/minute each; allam-2-7b 7,000 requests/day and 6,000 tokens/minute. Over a limit the API answers 429 (no charge): pace evaluation calls and cache every reply. gpt-oss-120b once took over 30 s, so use a long timeout.

## Commands (from the repo root)
```bash
.venv/Scripts/python -m pytest -q                  # tests
.venv/Scripts/python ms1_export/check_bundle.py    # saved model reproduces MS1's numbers
.venv/Scripts/python -m streamlit run app/streamlit_app.py   # the app, http://localhost:8501; turns go to logs/turns.jsonl
.venv/Scripts/python -m eval.llm_qa_runs --pause 20         # whole pipeline on the QA set (Neo4j + Groq, ~25 min), then:
.venv/Scripts/python -m eval.error_analysis                 # failures by first stage -> eval/results/error_analysis.csv
py -3 ../pit-wall/pit-wall/ratings/merge_ratings.py         # rater forms -> qualitative sheet (system Python has openpyxl, the venv does not)
.venv/Scripts/python -m eval.llm_ratings                    # section 5 figures; never rerun eval.llm_qual_sheet after a merge (it blanks the sheet)
```

## App notes (Streamlit 1.65; verified 7 Dec 2026)
- `app/streamlit_app.py` only draws. Logic is in `app/session.py` (cache, follow-ups, clarifications, turn kinds), `trace.py`, `turn_log.py`, `prediction_form.py`; stage functions are keyword arguments with the real ones as defaults, so tests pass fakes. `eval/llm_qa_runs.py` reuses `app.session.understand`.
- A widget value set from code (`st.tabs`, `st.segmented_control`) can be reverted by the browser on the next rerun: the view is a plain `st.session_state["view"]` set by buttons.
- `st.number_input` with min/max clamps silently, so the prediction form has no limits and refuses through `input_problems`. Streamlit drops the state of widgets not drawn in a run: the form keeps its values in `st.session_state["form_values"]`.
- A keyed widget gets the CSS class `st-key-<key>` (gray defaults); `st.graphviz_chart` takes a DOT string without the graphviz package.
- Playwright MCP: screenshots only under this repo (save to `.playwright-mcp/`, then copy); `file:` URLs are blocked (serve with `python -m http.server`); use a new file name per screenshot and retry a Read that says "does not exist"; the chat input is the page's only `textarea`.
- Team study guide PDF: run `build_study_guide.py <md> <pdf>` from `../pit-wall/pit-wall/study-guides/` with `PYTHONPATH` set to this repo (xhtml2pdf 0.2.29 reads local files only under its folder; the fonts come in through `extra_roots`).

## Config and secrets
- `config.txt` (gitignored, written by hand by each member; Claude never writes or prints it) holds `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, optional `NEO4J_DATABASE`, `GROQ_API_KEY`. Read it with `shared.config.load_config()`; an environment variable with the same name wins.
- The read-only Neo4j MCP (`.mcp.json`) needs `.venv/Scripts/python -m pip install mcp-neo4j-cypher==0.6.0` (local tool, deliberately not in the requirements), `setx NEO4J_PASSWORD "<password>"` and a Claude Code restart.
- `.claude/hooks/guard.py` blocks edits to secret files and to the MS1/MS2 folders, and commits that contain a Groq key.

## Milestones 1 and 2 (frozen: read, never modify)
- MS1: `..\MS1\acl-ms1-f1-podium-prediction\` (`acl-ms1-team-53.ipynb`, `f1_dataset/`). Never open `.ipynb` with Read (3–4 MB of images); dump cell text with a short script.
- MS2: `..\MS2\` (`Create_kg.py`, `queries.txt`, `check_kg.py`). Its `config.txt` holds a password: never print or copy it.

## Windows notes
Bash heredocs mangle `\\n`, also inside Python code in a heredoc (use the Write tool for scripts). PowerShell cannot `cd` into 8.3 short paths such as `C:\Users\HPZ~1\...`. In Bash, `cd` into the pit-wall worktree moves the session's working folder: use `git -C` or a subshell.
