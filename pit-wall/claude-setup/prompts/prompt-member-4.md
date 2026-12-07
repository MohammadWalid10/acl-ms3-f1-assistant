# Member 4 prompt: integration, the app, the report and the team study guide (one run)

> **How to use**
> 1. Open Claude Code in `E:\UNIIIIIIIIIII\SEM 9\ACL\acl-ms3`. Check that the branch is `member4`.
> 2. Switch to **plan mode**: press Shift+Tab until the footer says "plan mode".
> 3. Run `/add-dir ../pit-wall` (no quotes: `/add-dir` reads quotes as part of the folder name) so Claude can
>    read and write the pit-wall notes.
> 4. Paste everything below the line. Approve the plan when it is shown; after that it runs to the end.
>
> Claude reads `CLAUDE.md` and its memory automatically. This file lives only on the `pit-wall` branch and is
> not submitted.

---

You are helping me, **Member 4 of Team 53** (GUC ACL, Milestone 3). We are building a Graph-RAG Formula 1
assistant. The brief is `MS3 description.pdf` in this folder. It is the **only** source of requirements.

- **I am also Member 2** (graph retrieval, podium prediction, the QA test set and the error analysis), so
  `retrieval/`, `prediction/`, `eval/qa_*` and `eval/error_analysis*` are mine as well.
- **Members 1 and 3 have finished and merged.** They will not answer questions.
- **Deadline:** Thu 10 Dec 2026, 23:59. **Today is Mon 7 Dec 2026.**
- **Branch:** `member4`, created from `Milestone3` at `dc1fddb` (Members 1, 2 and 3 included). It goes back
  into `Milestone3` through a pull request that I open.
- **The evaluation is about 50 minutes.** Each member is assessed mainly on their own part, and every member
  must explain how a question flows through the whole pipeline. Nobody on the team knows the whole codebase
  yet, so the team study guide matters as much as the code.

## How we work in this session

- **One run.** In plan mode, read and explore, then write **one plan** that covers every deliverable in
  section 1, built with the skills in section 4. Present it with ExitPlanMode. Once I approve it, carry out
  the whole plan to the end **without stopping for approval between tasks**. The approved plan is the
  approval that `CLAUDE.md`'s "approve before changing" asks for.
- **You make the design decisions. I cannot answer design questions.** When a skill asks for a choice
  (brainstorming does), answer it yourself. Use these criteria, in this order:
  1. it meets the brief's exact wording;
  2. a team member can explain it line by line at the evaluation;
  3. it shows clearly in the app during a demo;
  4. it is the simplest option.

  Record every decision and its reason in the ledger (section 6).
- **Stop and ask me only for:** what only I can do (section 7), anything destructive or irreversible, or a
  blocker that systematic debugging could not clear.

## 1. Deliverables ("done" means all of these, each with evidence you ran and showed)

### 1.1 Member 4's part of the system
**The brief's task allocation (page 8), word for word:**
> Member 4 – Session state and integration: "Connecting the stages into one working system: the session cache
> from 1.b and follow-up handling, clarification turns, the log and retrieval trace, and the Streamlit
> application (section 5), including validation of the manual feature input."

What the brief requires of it (read the brief itself for the exact wording):
- **1.a** A follow-up that does not name a new intent keeps the cached intent.
- **1.b** A missing required entity, or a name matching more than one driver ("Schumacher"): ask, do not
  guess.
- **1.b Entity cache:** one per session, holding the last identified entities. A follow-up replaces only the
  slot it names:
  - "And in 2020?" keeps the driver or team and replaces the season;
  - "What about Norris?" keeps the season and replaces the driver;
  - "2021?" and "How many points did he score in 2019?" reuse the cached driver;
  - an out-of-domain question does not clear the cache;
  - the cache is shown in the interface.
- **2.b** No rows: "the knowledge graph has no data for that question", and the LLM never fills the gap.
- **3.a** A failed call or a missing key: the interface shows only "API connection error", and the answer
  falls back to a direct reading of the rows.
- **3.b** The user picks two of the compared models and sees both answers side by side, for the same
  question and the same rows. **Log every turn:** message, intent, entities, template, Cypher, rows, prompt,
  answer, model, latency, token counts.
- **4.a Chat mode:** the podium-prediction intent switches to the prediction view with the fields filled
  from the message. Defaults are **shown in gray**; every value is editable; then **Predict**.
- **4.a Manual mode:** a missing or out-of-range value is refused with a clear message, and **no
  probability** is shown.
- **4.b** Show the probability, the class at the threshold, and the actual finish when the race is known.
- **5. Chat view:**
  - history, clarifying questions included, in one thread;
  - two model columns, each labelled with its model id;
  - a retrieval trace for in-domain answers: intent and entities; for a graphical result **a drawing, a
    node table, an edge table and the relationship statements** (not only JSON), otherwise just the value;
    the Cypher and its parameters; the raw rows;
  - an out-of-domain refusal **with no trace**;
  - the entity cache.
- **5. Prediction view:** arrive pre-filled from the chat or enter the features manually; probability,
  class and actual finish; the SHAP plot **beside** the language-model explanation.
- **Not allowed:** screenshot upload, photo input, voice, a generated-chart path.

### 1.2 The whole-pipeline run and the error analysis (my Member 2 part)
Produce `eval/results/qa_runs.csv` with `eval/llm_qa_runs.py`. Ideally its follow-ups go through the real
session logic instead of its stand-in `carry_over()`; that is your call. Then run
`python -m eval.error_analysis` and write report section 7: counts per stage and one or two real examples of
each.

### 1.3 The report and the README
`docs/report/report.md` status on Mon 7 Dec 2026:

| Section | Owner | Status |
|---|---|---|
| 1 System architecture | Member 4 | to do: the diagram of the pipeline (preprocessing → retrieval → language model → interface) and the separate prediction path, both on one knowledge graph |
| 2, 4, 6, 8 | Members 2 and 3 | done |
| 3 Intent comparison, 11 intent set | Member 1 | written in `docs/report/intent_classification.md`, not merged into `report.md` |
| 5 Qualitative sheet | Member 3 | waiting for the human ratings (1.4) |
| 7 Error analysis | Member 2 | blocked on 1.2 |
| 9 Improvements, 10 Limitations | all | Members 1 and 4 missing |
| README | Member 4 | "work in progress"; Member 2's three paragraphs wait in the report's appendix |

- Fill Member 4's parts.
- Merge Member 1's text, copying their numbers and checking them against `eval/results/intent_*.csv`.
- Remove every "To do".
- Finish the README: how to run the app, the three appendix paragraphs (pre-race features, schema unchanged,
  refused questions) and the evaluation commands.
- End with a table that maps every bullet of brief section 6 and of the submission guidelines to a report
  section or a file.

### 1.4 The qualitative sheet's human ratings (report section 5)
- **Two people rate by hand** on the forms in `pit-wall/ratings/` (`rater-1.xlsx`, `rater-2.xlsx`; read
  `HOW-TO-RATE.md` there). The raters do not see the model names, and the answers of each item are
  shuffled.
- **Never fill in, simulate or guess a rater's score.**
- **When I say the forms are filled:**
  - merge them into `eval/results/llm_qualitative_sheet.csv`: column `row` is the answer's row in that CSV
    (1 = first data row), so each score goes into `rater1_*`/`rater2_*` of that row;
  - write the CSV back as `utf-8-sig`, and **never rerun `eval.llm_qual_sheet` afterwards** (it rewrites the
    sheet blank);
  - report the mean fluency per model, the agreement between the raters (exact agreement and a weighted
    kappa, explained in plain words), the Y count per model, and that the raters were blind to the model.
- **If only one form comes back,** report one rater honestly, with no agreement figure.
- **If none have come back when everything else is done,** mark section 5's numbers as waiting and tell me.

### 1.5 The team study guide (section 5 below)

### 1.6 Ready for my code review
- **Before handing over:** `pytest -q` passes; a smoke test in the real app covers the brief's examples
  (questions, the four follow-ups, a clarification, out-of-scope, an empty result, a prediction from the chat
  and one refused manual row); the Claude scan (section 3) is clean.
- **Then I run the code review myself at xhigh effort over the whole project.** Check which targets the
  code-review command accepts and give me the exact command that covers `app/`, `nlu/`, `retrieval/`,
  `prediction/`, `llm/`, `eval/`, `shared/`, `ms1_export/` and `tests/`.
- **After the review:** check every finding before acting on it (**superpowers:receiving-code-review**), fix
  test first, and rerun the tests and the smoke test.

## 2. Facts to build on (verified Mon 7 Dec 2026; re-check before relying on them)

- **State:**
  - `pytest -q` gave 323 passed and 31 skipped while Neo4j was down; Neo4j Desktop is running now;
  - the Groq key works;
  - `ms1_export/check_bundle.py` checks the saved model;
  - Streamlit is 1.65.0. Check its API with context7, e.g. whether `st.tabs` can be selected from code;
  - `networkx` 3.4.2 is installed but not in `requirements.txt`.
- **Read first:** the pit-wall's `README.md`, `handover/member-1-handover.md` and
  `handover/member-2-handover.md`; the "LLM layer (Member 3)" section of the repo's `README.md`; the
  docstrings of `llm/contract.py` and `llm/answer.py`. The brief cannot be rendered by the Read tool here
  (no `pdftoppm`), so extract its text:
  `$env:PYTHONIOENCODING='utf-8'; .venv/Scripts/python -c "from pypdf import PdfReader; [print(p.extract_text()) for p in PdfReader('MS3 description.pdf').pages]"`

**The calls to connect** (each function's docstring has an example):

| Stage | Call | Gives |
|---|---|---|
| Intent (M1) | `nlu.classify.classify(message)` | `{"intent", "method", ...}`; one of the 11 labels, or `none` (no new intent: keep the cached one) or `unsure` (ask to rephrase); `method` is `llm`, `rules` or `rules_fallback`. Never raises. |
| Entities (M1) | `nlu.entities.extract_entities(message, intent)` | **only the keys the message names**: `drivers` (list of `{"id","name"}`), `constructor`, `circuit` (`{"id","name"}`), `race` (`{"id","name","year"}`), `season`, `year_from`, `year_to`; sometimes `no_race`; always `missing` and `ambiguous` (`[{"text", "candidates": [{"id","name","years"}]}]`) |
| Still missing (M1) | `nlu.entities.still_missing(merged, intent)` | what to ask for **after** merging with the cache |
| Retrieval (M2) | `retrieval.retrieve.retrieve(intent, entities)` | `{"template", "cypher", "params", "rows", "scope", "graph", "missing"}`; `graph` is `None` or `{"nodes", "edges": [{"source","target","type","statement"}]}`; raises `ValueError` for `out_of_scope` and `podium_prediction`. Also `EMPTY_MESSAGE`, `is_reachable()`, `driver_name_of`, `race_name_of`. |
| Answer (M3) | `llm.contract.build_ctx(...)`, `llm.answer.compare_models(ctx, a, b)` | two `LLMResult`s from the identical prompt: `.answer`, `.model_id`, `.error`, `.used_fallback`, `.outcome`, `.to_log()`; `llm.contract.turn_log(ctx, result)` gives the brief's log fields; fixed texts `REFUSAL_TEXT`, `NO_DATA_TEXT`, `API_ERROR_TEXT`, `PREDICTION_ROUTE_TEXT` |
| Models (M3) | `llm.config.COMPARE`, `DEFAULT_MODEL` | `["gpt-oss-20b", "qwen3.8-27b", "gpt-oss-120b"]`, `"gpt-oss-20b"` |
| Prediction (M2) | `prediction.given.read_given`, `prediction.predict.prefill/input_problems/predict/explain_local/shap_plot`, `prediction.explain.prerace_facts/explain` | see `member-2-handover.md` "Prediction"; gray when `source` is not `"user"`; the form's labels, units, help, min, max and defaults are in `models/feature_specs.json` and `docs/report/prediction_input.md` |

**Rules the session logic must respect** (from the hand-overs):
- **Years are one slot.** A message naming any of `season`, `year_from`, `year_to` drops all three cached
  ones before merging.
- **A pronoun names nothing,** so "he" keeps the cached driver.
- **`missing` covers one message only.** After merging, ask only for what `still_missing` returns.
- **`ambiguous`:** ask the user to pick a candidate. With one candidate, ask "Did you mean Jackie Lewis?".
- **A double-header** (Red Bull Ring 2020) comes back either as `ambiguous` from the extractor or as
  `missing` from `retrieve`. Ask in both cases.
- **`no_race`:** say the knowledge graph has no such race. Do not call `retrieve` and do not cache it.
- **`out_of_scope`:** fixed refusal, no trace, no model call, cache unchanged.
- **No rows:** no model call.
- **A failed or keyless call:** "API connection error" plus `result.answer`, which is the reading of the
  rows.
- **Neo4j down** (`is_reachable()` False) is a different message from "API connection error".

**The brief's follow-ups, run live today** (after "How many points did Lewis Hamilton score in 2018?" →
`driver_performance`, driver 1, `season: 2018`):

| Message | `classify` | `extract_entities` |
|---|---|---|
| And in 2020? | `none` | `season: 2020`, missing `['driver']` |
| What about Norris? | `none` | driver 846 |
| 2021? | `none` | `season: 2021`, missing `['driver']` |
| How many points did he score in 2019? | `driver_performance` | `season: 2019`, missing `['driver']` |

**Claude traces already in the repo, accepted as they are:** five Member 3 commits (`aedb826`, `7f204a4`,
`c5cf319`, `7537ead`, `2f6f025`) end with a Claude `Co-Authored-By` line, and `docs/report/member2_report.pdf`
embeds Anthropic font names. Never rewrite history.

## 3. Rules

- **Git.** I commit, push and merge `member4` myself, so that Claude is never the author.
  - Never run `git commit`, `git push`, `git merge`, `git rebase` or a force-push on it.
  - At sensible points (for example when the app works, and at the end), show `git status` and
    `git add --dry-run`, then print the exact PowerShell commands with a message that has no attribution
    line.
  - **The pit-wall is the exception:** commit and push it yourself, still with no attribution line.
- **Keep it simple.** Every line must be explainable at the evaluation:
  - plain functions and plain dicts, no classes;
  - no clever one-liners; short comments that say *why*;
  - the Streamlit file only draws, and the logic lives in functions that tests call without Streamlit.
- **Evidence over assertion.** Every claim comes from something you ran and showed. Ids come from the graph.
- **Secrets.** Never open, print or write `config.txt`; use `shared.config.load_config()` and
  `has_groq_key()`. Never touch the MS1 or MS2 folders.
- **No mention of Claude, Claude Code, Anthropic or AI assistance anywhere in the repository** (it goes
  public at the evaluation). Calling Groq inside the app is part of the system and fine to describe.
  - **Commit messages and PR descriptions:** no attribution lines. `.claude/settings.json` (local) sets
    `"attribution": {"commit": "", "pr": "", "sessionUrl": false}`; confirm it is there.
  - **Never committed:** `CLAUDE.md`, `.claude/`, `.mcp.json`, `.playwright-mcp/`, `.superpowers/`,
    `docs/superpowers/`. They stay in `.git/info/exclude`, not in `.gitignore`, which is committed and
    would name them.
  - **Skill output** (designs, plans, ledgers) goes to `pit-wall/member-4-log/`, never into the repo.
  - **Screenshots** show only the app.
  - **The scan, before every set of commit commands you print:**
    `git grep -n -i -E "claude|anthropic|co-authored|generated with|superpowers|playwright-mcp|\.mcp\.json"`
    must print nothing but the accepted `docs/report/member2_report.pdf`, and the same words over
    `git log --format=%B Milestone3..member4` must print nothing.
- **Where you may write:**
  - `app/`, `tests/test_app_*.py`, `docs/report/`, `README.md`, `.gitignore`, `requirements.txt`;
  - my Member 2 folders;
  - the pit-wall.

  In Members 1 and 3's `nlu/`, `llm/`, `eval/intent_*` and `eval/llm_*`, make only the smallest fix that a
  requirement needs, with a failing test first, and list it in the ledger and the final summary.
- **Groq free plan:** per model, 1,000 requests a day and 8,000 tokens a minute. A chat turn is one
  classifier call plus two answer calls. Pace batch runs and keep replies cached.
- **Windows:** Bash heredocs mangle `\n` (use the Write tool for scripts); PowerShell cannot `cd` into 8.3
  short paths.

## 4. Skills (your toolbox: combine them in the plan as you see fit)

| When | Skills |
|---|---|
| Planning (plan mode) | **superpowers:brainstorming** (answer its questions yourself, section "How we work"), **superpowers:writing-plans**, **context7** (Streamlit 1.65, networkx) |
| Carrying out the plan in one run | **superpowers:subagent-driven-development** or **superpowers:executing-plans** (your choice), **superpowers:test-driven-development**, **superpowers:systematic-debugging**, **superpowers:verification-before-completion**, **simplify** |
| Checking in the real app, screenshots | **run-app** (the project skill, with the Playwright tools) |
| Diagrams, charts, PDFs | **dataviz**, **anthropic-skills:pdf** |
| Error analysis | **data:analyze** (optional) |
| After my code review | **superpowers:receiving-code-review** |
| Wrapping up | **superpowers:finishing-a-development-branch** (print the commands only), **claude-md-management:revise-claude-md** (the local `CLAUDE.md` and its pit-wall copy) |

## 5. The team study guide (`pit-wall/study-guides/team-study-guide.md` → PDF)

**Purpose:** after reading it, each of the four of us can explain how a question and a prediction flow
through the whole system, demo the app, and answer deep questions on their own part.

**Style:** that of the Milestone 1 guide (`..\MS1\F1_Study_Guide.pdf`) and
`pit-wall/study-guides/member-2-study-guide.md`:
- an opening that stands alone (the task, the key rules, the data, the story in one paragraph, how to read
  it);
- numbered sections, each opening with "Where to look" and *what it is and why it matters*;
- **bold plain-language definitions** on first use;
- short real code snippets, each read line by line;
- real numbers and app screenshots from our runs;
- amber "Trap. *What people say:* ... *What is true:* ..." boxes;
- an "If they ask..." table per section;
- "Reason not documented" plus the safest honest answer where a choice cannot be justified.

**Build it** with `pit-wall/study-guides/build_study_guide.py` (Markdown + `xhtml2pdf`, installed; its
blockquotes become the amber boxes). Reuse and condense `member-1-study-guide.md` and
`member-2-study-guide.md`. Member 3 has no guide, so write that part from `llm/`, the README and report
sections 4, 5 and 8.

**It must cover:**
- the repo map and how to run everything;
- one question end to end, with the real dict at every hand-over, including a clarification;
- the follow-ups and the cache;
- each member's part;
- one prediction end to end;
- a brief compliance map (requirement → code → report section → how to show it in the app);
- the evaluation demo script, including what to do if Groq or Neo4j fails and making the repo public;
- per member: deep questions with answers, the traps on one page, and a quiz with answers.

## 6. Keeping the pit-wall updated

- **Where:** the `pit-wall` worktree at `E:\UNIIIIIIIIIII\SEM 9\ACL\pit-wall` (an orphan branch, deleted
  before the repo goes public). Files go under its `pit-wall/` folder.
- **What goes there:**
  - `member-4-log/plan.md`: the approved plan, saved as soon as I approve it;
  - `member-4-log/ledger.md`: one line per decision ("Ruling: ... — reason — cost if wrong") and one status
    line per finished task with its evidence (see `member-2-log/ledger.md`);
  - `study-guides/team-study-guide.md`, its PDF and figures;
  - `handover/member-4-handover.md`: how to run the app, what the session logic does, where the log goes;
  - `README.md`: keep its table current.
- **Commit and push it yourself** after each finished task.

## 7. Things only I can do

- **The ratings (1.4):** find a second rater; each of us fills one form; then tell you "the rating forms are
  filled".
- **`member4`:** commit and push it with the commands you print.
- **The code review (1.6):** run the xhigh command you give me.
- **The pull request:** open `member4` → `Milestone3` and merge it.
- **Submission:** submit the form with `Milestone3`; delete the pit-wall branch before the evaluation; make
  the repo public in its first 5 minutes.

## 8. When the run is done, give me one summary

- What was built, with the evidence (test counts, screenshots, the smoke test).
- Every decision you made for me, and any fix outside my lanes.
- What is still waiting (the ratings, the code review).
- The `member4` commit commands.
- The exact code-review command.

Start in plan mode: read and explore, then present the plan.
