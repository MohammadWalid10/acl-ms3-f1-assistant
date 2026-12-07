# Member 4 prompt: session state, integration, the Streamlit app, the report and the team study guide

> **How to use**
> 1. Open Claude Code in `E:\UNIIIIIIIIIII\SEM 9\ACL\acl-ms3`. Check that the branch is `member4`.
> 2. Switch to **plan mode**: press Shift+Tab until the footer says "plan mode".
> 3. Run `/add-dir "E:\UNIIIIIIIIIII\SEM 9\ACL\pit-wall"` so Claude can read and later write the pit-wall notes.
> 4. Paste everything below the line as your first message.
>
> Claude reads `CLAUDE.md` and its memory automatically. This file lives only on the `pit-wall` branch and is
> not submitted.

---

You are helping me, **Member 4 of Team 53** (GUC ACL, Milestone 3). We are building a Graph-RAG Formula 1
assistant. The brief is `MS3 description.pdf` in this folder. It is the **only** source of requirements: no
other plan exists, and do not invent one.

- **I am also Member 2** (graph retrieval, podium prediction, the QA test set and the error analysis), so
  `retrieval/`, `prediction/`, `eval/qa_*` and `eval/error_analysis*` are mine as well.
- **Members 1 and 3 have finished and merged.** They will not answer questions. Do not wait on them: build
  around what they shipped, and bring any bug in their code to me.
- **Deadline:** Thu 10 Dec 2026, 23:59. **Today is Mon 7 Dec 2026.**
- **The evaluation is about 50 minutes.** Each member is assessed mainly on their own part, and every member
  must explain how a question flows through the whole pipeline. Nobody on the team knows the whole codebase
  yet, which is why the team study guide (section 6) matters as much as the code.
- **Branch:** `member4`, created from `Milestone3` at `dc1fddb` (which already includes Members 1, 2 and 3).
  It goes back into `Milestone3` through a pull request that I open.

**Before anything else (read-only, fine in plan mode):**
- read `CLAUDE.md` and the memory index;
- read the brief in full. The Read tool cannot render this PDF here (no `pdftoppm`), so extract its text:
  `$env:PYTHONIOENCODING='utf-8'; .venv/Scripts/python -c "from pypdf import PdfReader; [print(p.extract_text()) for p in PdfReader('MS3 description.pdf').pages]"`
  Sections 1.b, 3.a–3.b, 4.a–4.b, 5 and 6 and page 8 matter most for me;
- read the pit-wall notes (`E:\UNIIIIIIIIIII\SEM 9\ACL\pit-wall\pit-wall\`): `README.md`,
  `handover/member-1-handover.md`, `handover/member-2-handover.md`;
- read Member 3's hand-over: there is no note on the pit-wall, so it is the "LLM layer (Member 3)" section of
  `README.md` plus the docstrings of `llm/contract.py` and `llm/answer.py`;
- read `docs/report/report.md` (what is done and what says "To do").

## 1. My part

**The brief's task allocation (page 8), word for word:**
> Member 4 – Session state and integration: "Connecting the stages into one working system: the session cache
> from 1.b and follow-up handling, clarification turns, the log and retrieval trace, and the Streamlit
> application (section 5), including validation of the manual feature input."

**What that means, section by section of the brief:**
- **1.a Follow-ups:** "a follow-up that does not name a new intent keeps the cached intent."
- **1.b Clarifications:** if a required entity is missing, or a name matches more than one driver
  ("Schumacher"), ask the user instead of guessing.
- **1.b Entity cache:** keep one for the session, storing the last identified entities. A follow-up reuses it
  and replaces only the slot the new message names:
  - "And in 2020?" keeps the driver or team and replaces the season;
  - "What about Norris?" keeps the season and replaces the driver;
  - "2021?" and "How many points did he score in 2019?" reuse the cached driver;
  - an out-of-domain question does not clear the cache;
  - the cache is shown in the interface, so a follow-up is traceable.
- **2.b Empty results:** no rows → "the knowledge graph has no data for that question", and the LLM is never
  asked to fill the gap.
- **3.a API failure:** the interface shows only "API connection error", and the answer falls back to a
  direct reading of the retrieved rows. The API key stays out of the repository.
- **3.b What the chat compares:** the user chooses two of the compared models and sees both answers side by
  side for the same question and the same rows. **Log every turn:** the user message, the intent, the
  entities, the template, the Cypher, the retrieved results, the prompt, the answer, the model, the latency
  and the token counts.
- **4.a Input:**
  - *Chat mode:* the podium-prediction intent switches the app to the prediction view, with each field filled
    from the message. Values the user did not supply get defaults **shown in gray**. The user can edit any
    value, then press **Predict**.
  - *Manual mode:* a value that is missing or outside the valid range is **refused with a clear message, and
    no probability is returned**. The ranges, units and help text are already designed (section 2).
- **5. User interface, two views.**
  - *Chat view:*
    1. the conversation history, clarifying questions included, in one thread;
    2. two chosen models, each answer labelled with its model id; with a missing key or a failed call, both
       columns still show the wording read from the rows, and a failure shows only "API connection error";
    3. the retrieval trace for an in-domain answer: the intent and entities; for a graphical result, **a
       drawing, a node table, an edge table and the relationship statements** (e.g.
       `(Result)-[:BY_DRIVER]->(Driver)`), not only JSON; for a non-graphical result, just the value; the
       Cypher and its parameters; the raw results;
    4. an out-of-domain refusal **with no retrieval trace**;
    5. the entity cache, so "And in 2020?" visibly uses the previous driver or team.
  - *Prediction view:*
    1. arrive from the chat with the fields pre-filled, or enter the features manually;
    2. see the podium probability, the predicted class, and the actual finish when the race is known;
    3. see a local explanation plot (SHAP) **beside** the language-model explanation.
  - **Not allowed:** no screenshot upload, no photo input, no voice, no generated-chart path.
- **6. Report:** I own section 1, "System architecture": a diagram of the pipeline (preprocessing, then
  retrieval, then the language model, then the interface) and the separate prediction path, with both paths
  sharing one knowledge graph. Member 4's rows also go into "Improvements" and "Remaining limitations".
- **Submission:** the README explains how to run the application, how the pre-race features are computed,
  that the graph schema is unchanged, and which kinds of questions are refused. Member 2 drafted three of
  those paragraphs at the end of `docs/report/report.md` for me to merge.

**The report is not finished, and assembling it is mine too.** Status on Mon 7 Dec 2026:

| Report section | Owner | Status |
|---|---|---|
| 1 System architecture | Member 4 | To do: the diagram |
| 2 Question types and examples | Member 2 | done |
| 3 Intent comparison | Member 1 | written in `docs/report/intent_classification.md`, not yet merged into `report.md` |
| 4 LLM comparison | Member 3 | done |
| 5 Qualitative sheet | Member 3 | sheet built; **two people must fill in the rater columns by hand**, then the means and agreement |
| 6 Podium prediction | Member 2 | done |
| 7 Error analysis | Member 2 (me) | blocked: needs `eval/results/qa_runs.csv` from a whole-pipeline run (not run yet) |
| 8 Before-and-after | Member 3 | done |
| 9 Improvements, 10 Limitations | all | Members 2 and 3 done; Members 1 (check `intent_classification.md`) and 4 missing |
| 11 Test sets | Members 1, 2 | intent set "To do" (from `intent_classification.md`) |
| README | Member 4 | "work in progress"; Member 2's three paragraphs wait in the report's appendix |

## 2. What already exists (verified Mon 7 Dec 2026; re-check before relying on it)

**State of the repo:** `pytest -q` gave 323 passed and 31 skipped while Neo4j was down; the skips need Neo4j.
Neo4j Desktop is running now, so expect fewer skips at step 0. The Groq key works (the live classifier tests
answered).

**The calls I connect** (each function's docstring has an example):

| Stage | Call | Gives |
|---|---|---|
| Intent (M1) | `nlu.classify.classify(message)` | `{"intent", "method", "raw", ...}`; `intent` is one of the 11 labels, or `none` (no new intent: keep the cached one), or `unsure` (ask to rephrase). `method` is `llm`, `rules` or `rules_fallback`. Never raises. |
| Entities (M1) | `nlu.entities.extract_entities(message, intent)` | **only the keys the message names**: `drivers` (list of `{"id","name"}`), `constructor`, `circuit` (`{"id","name"}`), `race` (`{"id","name","year"}`), `season`, `year_from`, `year_to`; sometimes `no_race` ("2020 Monaco Grand Prix": a race the data does not hold); always `missing` and `ambiguous` (`[{"text", "candidates": [{"id","name","years"}]}]`) |
| Still missing (M1) | `nlu.entities.still_missing(merged_entities, intent)` | what to ask for **after** merging with the cache (`missing` above covers one message only) |
| Retrieval (M2) | `retrieval.retrieve.retrieve(intent, entities)` | `{"template", "cypher", "params", "rows", "scope", "graph", "missing"}`; `graph` is `None` or `{"nodes", "edges": [{"source","target","type","statement"}]}`; raises `ValueError` for `out_of_scope` and `podium_prediction` |
| Retrieval helpers (M2) | `EMPTY_MESSAGE`, `is_reachable()`, `driver_name_of(id)`, `race_name_of(id)` | the fixed empty text; False when Neo4j is down (fails after about 5 s) |
| Answer (M3) | `llm.contract.build_ctx(message, intent, entities, retrieval)` then `llm.answer.compare_models(ctx, model_a, model_b)` | two `LLMResult`s built from the identical prompt: `.answer`, `.model_id`, `.error` (`"API connection error"` or None), `.used_fallback`, `.outcome` (`llm`, `fallback`, `refusal`, `no_data`, `clarify`, `prediction_route`), `.to_log()` |
| Log row (M3) | `llm.contract.turn_log(ctx, result)` | the brief's log fields for one model |
| Fixed texts (M3) | `REFUSAL_TEXT`, `NO_DATA_TEXT`, `API_ERROR_TEXT`, `PREDICTION_ROUTE_TEXT` in `llm/contract.py` | one wording across the app |
| Models (M3) | `llm.config.COMPARE` = `["gpt-oss-20b", "qwen3.8-27b", "gpt-oss-120b"]`, `DEFAULT_MODEL` = `"gpt-oss-20b"` | the choices for the two model pickers |
| Prediction (M2) | `prediction.given.read_given(message)`; `prediction.predict.prefill(driver_id, race_id, given)`, `input_problems(values)`, `predict(values, driver_id, race_id)`, `explain_local(values)`, `shap_plot(local)`; `prediction.explain.prerace_facts(driver_id, race_id, constructor_id)`, `explain(values, local, facts, driver_name=, race_name=, source=)` | see `handover/member-2-handover.md` "Prediction": gray when `source` is not `"user"`; manual mode is `predict(values)`, `explain_local(values)`, `explain(values, local, [])`; `explain` returns `text`, `error`, `error_detail`, `prompt`, `model`, `latency_s`, `input_tokens`, `output_tokens` |
| Form design (M2) | `models/feature_specs.json`, `docs/report/prediction_input.md` | each feature's label, unit, help text, kind, min, max, default |

**The brief's follow-up examples, run live on Mon 7 Dec 2026** (after "How many points did Lewis Hamilton
score in 2018?", which gave `driver_performance` with `season: 2018` and driver 1):

| Message | `classify` | `extract_entities` | So the cache must... |
|---|---|---|---|
| And in 2020? | `none` | `season: 2020`, missing `['driver']` | keep the intent and driver, replace the season |
| What about Norris? | `none` | driver 846 | keep the intent and season, replace the driver |
| 2021? | `none` | `season: 2021`, missing `['driver']` | keep the intent and driver |
| How many points did he score in 2019? | `driver_performance` | `season: 2019`, missing `['driver']` | fill the driver from the cache ("he" fills nothing) |

**Claude mentions already in the repository (found Mon 7 Dec 2026; see the rule in section 3):**
- Member 3's five commits `aedb826`, `7f204a4`, `c5cf319`, `7537ead` and `2f6f025` (on `Milestone3`,
  `member3-llm` and `member4`) end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. GitHub
  shows that as a co-author once the repo is public. Fixing it means rewriting those commit messages, which
  changes every later commit id and needs a force-push of `Milestone3`. **That is my decision, not yours:**
  never rewrite history or force-push yourself. At step 0, ask me what I decided. Whatever I chose, do not
  start building until `member4` is based on the `Milestone3` I want to keep.
- `docs/report/member2_report.pdf` (mine) embeds fonts named `AnthropicSerifPrint` and `AnthropicSansPrint`.
  Its content is already in `docs/report/report.md`, so at step 7 propose either removing it or rebuilding it
  with the `xhtml2pdf` builder.
- Every other tracked file, and every commit by Members 1 and 2, is clean.

**A stand-in to replace:** `eval/llm_qa_runs.py` (Member 3's) runs the whole pipeline on the QA set and
writes `eval/results/qa_runs.csv` for my `eval/error_analysis.py`. Its `carry_over()` approximates the cache
"until Member 4's exists". It has not been run yet.

## 3. Rules for this session

- **Plan mode first.** While in plan mode: read, run read-only checks, and ask me questions. Present the plan
  with ExitPlanMode. After I approve it, the first thing you write is the plan, to
  `pit-wall/member-4-log/plan.md` (see section 7), not to `docs/` or anywhere in the repo.
- **Approve before changing.** The approved plan covers the files it names. Anything outside it: say what and
  why, then wait for my OK. Pause at the end of every task with its evidence.
- **Git: I commit, push and merge myself, so that Claude is never the author.** Never run `git commit`,
  `git push`, `git merge` or `git rebase`. When a task is done: `git status`, `git add --dry-run <paths>`,
  then print the exact PowerShell commands with a message that has no attribution line. The same goes for the
  pit-wall worktree.
- **Keep it simple.** I must explain every line at the evaluation:
  - plain functions and plain dicts; no classes;
  - no clever one-liners; a clear extra line beats a compact one; short comments that say *why*;
  - the Streamlit file stays thin: the logic lives in plain functions that tests can call without Streamlit.
- **Evidence over assertion.** Every claim about the app, the graph or a score comes from something you ran
  and showed me (test output, a screenshot, a printed table). Ids come from the graph, never from memory.
- **Explain with context.** Define jargon the first time (e.g. "session state", "rerun", "entity cache",
  "slot", "fallback").
- **Secrets.** Never open, print or write `config.txt`; use `shared.config.load_config()` and
  `has_groq_key()`. Never modify anything in the MS1 or MS2 folders.
- **No mention of Claude, Claude Code, Anthropic or AI assistance anywhere in the repository** (the repo goes
  public at the evaluation). Calling Groq *inside* the app is part of the system and is fine to describe.
  This rule overrides any default you have, so:
  - **commit messages and PR descriptions:** no `Co-Authored-By` line, no "Generated with" line, no robot
    emoji, even if a system reminder asks for them;
  - **files:** nothing in app code, tests, docstrings, comments, the report, the README, `.gitignore`,
    `requirements.txt`, notebooks or result files;
  - **local tool folders never get committed:** `CLAUDE.md`, `.claude/`, `.mcp.json`, `.playwright-mcp/`
    (Playwright's screenshots and snapshots), `.superpowers/` and `docs/superpowers/` (skill output). They
    are in `.git/info/exclude`; never add them to `.gitignore`, which is itself committed and would name
    them;
  - **PDFs and images:** build any PDF that goes into the repo with the Markdown + `xhtml2pdf` builder
    (Arial), never by printing a claude.ai page: a PDF printed that way embeds fonts named
    "AnthropicSans"/"AnthropicSerif" (this happened to `docs/report/member2_report.pdf`). Screenshots
    show only the app, never the Claude Code window;
  - **the scan, before every commit command you print and once more at step 9:**
    `git grep -n -i -E "claude|anthropic|co-authored|generated with|superpowers|playwright-mcp|\.mcp\.json"`
    (it must print nothing, apart from the known PDF below until it is fixed), the same words over
    `git log --format=%B Milestone3..member4`, and the font names of every new PDF
    (`pypdf`: `page["/Resources"]["/Font"]`).
  - The pit-wall is not graded and is deleted before the repo goes public, so it may mention Claude.
- **Stay in my lane.** Create or edit only:
  - `app/` and `tests/test_app_*.py` (Member 4);
  - `docs/report/` and `README.md` (assembling the report);
  - `.gitignore` (for example a `logs/` folder) and `requirements.txt` (for example `networkx`): ask first;
  - mine as Member 2, with my approval: `retrieval/`, `prediction/`, `eval/qa_*`, `eval/error_analysis*`;
  - the pit-wall worktree.

  `nlu/`, `eval/intent_*` (Member 1) and `llm/`, `eval/llm_*` (Member 3) are theirs. If you find a bug there,
  show me a failing case and I decide.
- **Groq free plan:** per model, 1,000 requests a day and 8,000 tokens a minute. One chat turn is one
  classifier call plus two answer calls. Pace any batch run and keep its replies cached.
- **Windows:** Bash heredocs mangle `\n` (use the Write tool for scripts); PowerShell cannot `cd` into 8.3
  short paths.
- **Correct mistakes openly.** Never drop a brief requirement without asking.

## 4. Starting design (decided; change it only with a reason I approve)

### 4.1 One chat turn, in order

1. **A clarification is pending** (the last assistant turn asked something): first read the message as its
   answer. That means a pick among the candidates, or the missing slot, using `extract_entities` with the
   pending intent. If the message is instead a new question (`classify` returns a real intent), drop the
   pending question and carry on from step 2.
2. **`classify(message)`.**
   - `none`: use the cached intent. If there is none yet, ask what they want to know.
   - `unsure`: ask the user to rephrase. The cache is unchanged.
3. **`out_of_scope`:** show `REFUSAL_TEXT`. No retrieval, no trace, no model call, and the cache is unchanged.
4. **`extract_entities(message, intent)`.**
5. **`no_race`:** say the knowledge graph has no such race (name it). Do not call `retrieve` and do not
   cache it.
6. **`ambiguous`:** ask "Which ... do you mean?" and list the candidates with their years. An item with one
   candidate becomes "Did you mean Jackie Lewis?". Keep the turn pending.
7. **Merge with the cache.** Start from a copy of the cache:
   - years are one slot: if the message names any of `season`, `year_from`, `year_to`, drop all three
     cached ones;
   - every slot the message names replaces the cached one;
   - the rest are kept. A pronoun names nothing, so "he" keeps the cached driver.

   Remember which slots came from the cache, so the screen can show it.
8. **`still_missing(merged, intent)`:** ask for what it returns, and keep the turn pending.
9. **`podium_prediction`:** with a driver and a race, `read_given(message)` then `prefill(...)`, and switch to
   the prediction view. The chat shows `PREDICTION_ROUTE_TEXT`.
10. **`retrieve(intent, merged)`.**
    - `missing` (e.g. two races at the Red Bull Ring in 2020): ask, and keep the turn pending.
    - `rows == []`: show `EMPTY_MESSAGE`. No model call; the trace still shows the query.
11. **Answer:** `build_ctx(...)` then `compare_models(ctx, picked_a, picked_b)`. Show two columns labelled
    with `model_id`. When `result.error` is set, that column shows "API connection error" and
    `result.answer` (the reading of the rows).
12. **Save:** the merged entities (without `missing`, `ambiguous` or `no_race`) become the cache, and the
    intent becomes the cached intent.
13. **Log the turn:** one `turn_log(ctx, result)` per model, plus the time, the classifier's `method`, the
    cache before and after, and the outcome. Append it to a JSON-lines file and keep it in the session for
    an on-screen log panel. Prediction turns log `explain`'s prompt, model, latency, tokens and
    `error_detail`.

If Neo4j is down (`is_reachable()` False), say so plainly ("start the database"). That is not an
"API connection error", which is only for the language model.

### 4.2 Suggested files (plain functions; `app/streamlit_app.py` only draws)

- `app/session.py`: the turn logic above. It takes the stage functions as arguments, as `run_pipeline` in
  `eval/llm_qa_runs.py` does, so tests can pass fakes.
- `app/trace.py`: the subgraph drawing, the node and edge tables, and the relationship statements.
- `app/turn_log.py`: build and append log rows.
- `app/prediction_form.py`: the form's fields from `feature_specs.json`, prefill with sources (gray), and
  validation through `input_problems`.
- `app/streamlit_app.py`: the two views, the model pickers, the cache panel, the trace and the log panel.
  Run it with `.venv/Scripts/python -m streamlit run app/streamlit_app.py`.

### 4.3 Decide with me in brainstorming (one question at a time, each with your recommendation)

1. How the user picks an ambiguous candidate: buttons in the chat, a typed reply, or both.
2. How the chat switches to the prediction view. Check with **context7** whether Streamlit 1.65's `st.tabs`
   can be selected from code; if not, use a view selector stored in session state.
3. How gray defaults look on the form. Streamlit inputs have no text colour, so: a marked label, a caption,
   or CSS.
4. How to draw the subgraph. `networkx` is installed in `.venv` (3.4.2) but not listed in `requirements.txt`.
5. Where the log goes (for example a git-ignored `logs/turns.jsonl`) and how the app shows it.
6. The report's final form (`report.md` only, or also a PDF), and the architecture diagram's format (Mermaid
   renders on GitHub; a PDF needs a picture).
7. Whether `eval/llm_qa_runs.py` (Member 3's file) should use `app/session.py`'s merge instead of
   `carry_over()`, so that the error analysis measures the real cache.

## 5. Steps, and the skills to call at each

**After every task:**
1. **superpowers:verification-before-completion**: run the tests or the app, and show me the output before
   saying it is done.
2. **simplify**, so the code stays easy to explain.
3. On any unexpected failure, **superpowers:systematic-debugging** before changing code.
4. Update the pit-wall ledger, then print the commit commands for `member4` and for the pit-wall.

| # | Step | Skills to call |
|---|---|---|
| 0 | **Setup (read-only).** Ask me what I decided about the five co-authored commits (section 2), and confirm `member4` sits on the `Milestone3` we keep. Run the Claude scan from section 3 and confirm `.git/info/exclude` lists the local tool folders. `git status` (on `member4`, clean, up to date with `origin/member4`); `pytest -q`; `ms1_export/check_bundle.py` (ALL CHECKS PASSED); `is_reachable()`; `has_groq_key`; `python -m llm.check_models`; `/mcp` lists `neo4j` and a count query answers. Read the brief, the hand-overs and the entry points in section 2. Tell me what you find. | — |
| 1 | **Design, then plan** (in plan mode). Settle section 4.3 with me, then write the plan: tasks, files, tests, checkpoints. Present it with ExitPlanMode. After approval, save it to `pit-wall/member-4-log/plan.md` and start `ledger.md`. **Overrides:** brainstorming's design doc and writing-plans' plan both go to `pit-wall/member-4-log/`, never to `docs/superpowers/`, and nothing is committed by Claude. | **superpowers:brainstorming**, **superpowers:writing-plans**, **context7** (Streamlit 1.65) |
| 2 | **Session logic** (`app/session.py`), test first with fakes. The tests cover: the brief's four cache bullets; a pronoun; years as one slot; `none` and `unsure`; out-of-scope keeps the cache and has no trace; `no_race`; ambiguous then a pick then an answer; missing then the reply then an answer; the Red Bull Ring 2020 double-header; prediction routing; empty rows; an API failure falling back to the rows. | **superpowers:executing-plans**, **superpowers:test-driven-development** |
| 3 | **Trace and log** (`app/trace.py`, `app/turn_log.py`), test first. The trace for "Who won the 2019 German Grand Prix?" (`race_classification`, the graphical template) gives a drawing, a node table, an edge table and statements such as `(Result P1)-[:BY_DRIVER]->(Driver Max Verstappen)`. A log row has every brief field. | **superpowers:test-driven-development**, **dataviz** (the drawing) |
| 4 | **Chat view.** History with clarifications; two model pickers from `COMPARE`; side-by-side answers labelled with the model id; "API connection error" only; a trace expander (none for out-of-scope); the cache panel showing what was kept and what was replaced; the log panel. Check it in the real app with the brief's examples, and save screenshots for the report and the study guide. | **context7** (Streamlit), **run-app** (the project skill, with the Playwright tools) |
| 5 | **Prediction view.** Chat prefill with gray defaults, editable; manual mode from `feature_specs.json`; refusal through `input_problems` with no probability; Predict shows the probability, class, threshold and actual finish, with the SHAP plot beside the explanation; "API connection error" when the call fails. Check "Predict Norris at the 2024 Miami Grand Prix" (expect 0.333, podium, actual P1) and one invalid manual row. | **superpowers:test-driven-development** (form logic), **run-app** |
| 6 | **Whole-pipeline run and error analysis** (my Member 2 part). If I approve 4.3 item 7, wire `eval/llm_qa_runs.py` to the real merge. Run `python -m eval.llm_qa_runs` (56 items × 3 models, paced), then `python -m eval.error_analysis`, then write report section 7: counts per stage and one or two real examples each. | **data:analyze** (optional) |
| 7 | **Report and README.** Section 1's diagram; Member 4's rows in sections 9 and 10; merge Member 1's `intent_classification.md` into sections 3, 9, 10 and 11, copying their numbers and checking them against `eval/results/intent_accuracy.csv`; section 5's means and agreement once the raters are done; remove every "To do". Finish the README: how to run the app, the three appendix paragraphs, the evaluation commands. End with a table mapping every bullet of brief section 6 and the submission guidelines to a report section or file. | **dataviz** or Mermaid (the diagram), **anthropic-skills:pdf** (if we choose a PDF) |
| 8 | **Team study guide** (section 6): a first version after step 5, the final version after step 9. | **anthropic-skills:pdf**, **dataviz** |
| 9 | **Code review.** Run `/code-review high` on `member4` against `Milestone3`; then **pr-review-toolkit:silent-failure-hunter** on `app/` (fallbacks and caught exceptions); then **superpowers:receiving-code-review** to check each finding before fixing it, test first; rerun `pytest -q`; finish with one end-to-end smoke test in the real app across all four parts. Run the Claude scan (section 3) over the whole branch, its commit messages and every PDF and image in the repo. Code freeze after this. | **code-review**, **pr-review-toolkit:silent-failure-hunter**, **superpowers:receiving-code-review**, **run-app** |
| 10 | **Finish.** Print the commands: commit and push `member4`; open the pull request `member4` → `Milestone3` (I open it and merge it); after the merge, `git switch Milestone3`, `git pull`, `pytest -q` on `Milestone3`. Then update `CLAUDE.md` (local) and its pit-wall copy with what we learned. | **superpowers:finishing-a-development-branch** (commands only), **claude-md-management:revise-claude-md** |

## 6. The team study guide (`pit-wall/study-guides/team-study-guide.md` → PDF)

**Purpose:** none of the four of us knows the whole codebase. After reading this guide, each member must be
able to explain how a question and a prediction flow through the whole system, demo the app, and answer deep
questions on their own part.

**Format: copy the style of the Milestone 1 study guide, `..\MS1\F1_Study_Guide.pdf`, and of
`pit-wall/study-guides/member-2-study-guide.md`:**
- **The opening stands alone:** the task, the key rules (graph facts only; the LLM never writes Cypher; never
  retrain the model; never say "cause"), the data, "the story in one paragraph", and "How to read this".
- **One numbered section per topic**, each opening with a "Where to look" line (file and function, report
  section) and a paragraph on *what it is and why it matters* before any detail.
- **Bold plain-language definitions** on first use (intent, entity, slot, cache, template, parameter, hop,
  fallback, log-odds, SHAP, LIME, threshold, leakage, session state).
- **Short real code snippets**, each followed by one sentence that reads it line by line.
- **Real numbers and real screenshots from our runs**, never from memory.
- **Amber "Trap. *What people say:* ... *What is true:* ..." boxes** (blockquotes become amber boxes in the
  builder).
- **An "If they ask..." table** at the end of every section.
- **"Reason not documented" plus the safest honest answer** wherever a choice cannot be justified.
- **Build it** with `pit-wall/study-guides/build_study_guide.py` (Markdown plus `xhtml2pdf`, both installed
  in `.venv`); read its arguments first. Reuse and condense `member-1-study-guide.md` and
  `member-2-study-guide.md` rather than contradicting them. Member 3 has no guide, so write that part from
  `llm/`, the README and report sections 4, 5 and 8.

**Contents:**
1. **Repo map and how to run it:** every folder with its owner and entry point; setup, `config.txt`, Neo4j,
   Groq; the test, app and evaluation commands.
2. **One question end to end**, with the real dict at every hand-over (message → intent → entities → cache →
   template and parameters → rows → prompt → two answers → log and trace). Use "How many wins did Hamilton
   have at Silverstone before 2020?", including its "which Hamilton?" clarification.
3. **Follow-ups and clarifications:** the brief's four examples as a real transcript, with the cache panel
   after each.
4. **Member 1:** the 11 labels plus `none` and `unsure`; rule-based vs LLM classifier, accuracy and confusion
   matrix, and why the LLM is deployed; entity extraction: aliases, ambiguous names, missing slots,
   `no_race`, team names that are also surnames.
5. **Member 2:** the templates and `retrieve`, parameters, empty results, the subgraph; the prediction:
   bundle, pre-race table and leakage, prefill, threshold 0.171, SHAP and LIME, the explanation prompt, the
   QA set and the error analysis.
6. **Member 3:** the three-part prompt, v1 vs v2, zero- vs few-shot, the three models, the metrics, the
   fallback, the results and the deployed model.
7. **Member 4:** the session logic (section 4.1 of this prompt), the two views, the trace, the log, the
   prediction form and its validation.
8. **One prediction end to end:** "Predict Norris at the 2024 Miami Grand Prix".
9. **Brief compliance map:** every requirement → file and function → report section → how to show it in
   the app.
10. **The evaluation demo script:** what to type and what to point at; what to do if Groq or Neo4j fails;
    making the repository public in the first 5 minutes.
11. **For each member:** deep questions with answers; traps on one page; a quick-fire quiz with answers.

## 7. Keeping the pit-wall updated

- **Where it is:** the `pit-wall` branch, an orphan branch (no shared history, so it cannot be merged by
  accident), is checked out as a git worktree at `E:\UNIIIIIIIIIII\SEM 9\ACL\pit-wall`. Files go under its
  `pit-wall/` folder.
- **What goes there:**
  - `member-4-log/plan.md`: the approved plan;
  - `member-4-log/ledger.md`: one line per decision ("Ruling: ... — reason — cost if wrong") and one status
    line per task with its evidence (see `member-2-log/ledger.md` for the style);
  - `study-guides/team-study-guide.md`, its PDF and `figures/`;
  - `handover/member-4-handover.md`: a short note on how to run the app, what `app/session.py` does and
    where the log goes;
  - `README.md`: keep the "What is here" table current.
- **Commands to print after each task** (I run them):
  `git -C "../pit-wall" add pit-wall`, `git -C "../pit-wall" commit -m "Pit wall: ..."`,
  `git -C "../pit-wall" push`.
- **Never put pit-wall material on `member4` or `Milestone3`.** The branch is deleted before the repository
  goes public.

## 8. Timeline

| When | Steps |
|---|---|
| Mon 7 Dec | 0–1; start 2 |
| Tue 8 Dec | 2–5; study guide first version |
| Wed 9 Dec | 6–7, 9; code freeze in the evening; I open the pull request |
| Thu 10 Dec | merge, `pytest -q` on `Milestone3`, study guide final, rehearse with the team, submit by 23:59 |

## 9. Things only I can do (remind me at the right step)

- **Step 0:** decide on the five co-authored commits, and do the rewrite and force-push myself if I choose
  it. The merged pull request #1 keeps showing its original commits on GitHub whatever we do.

- **Step 7:** get two teammates to fill in the rater columns of `eval/results/llm_qualitative_sheet.csv`.
- **Every task:** commit and push (`member4` and the pit-wall).
- **Step 10:** open and merge the pull request.
- **Submission:** submit the form with the `Milestone3` branch.
- **Before the evaluation:** delete the pit-wall branch (`git push origin --delete pit-wall`), then make the
  repository public in the first 5 minutes of the evaluation.

Start with step 0 (read-only). Tell me what you find, then start the design questions.
