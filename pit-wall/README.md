# Pit wall: team notes for Milestone 3 (temporary)

In F1, the pit wall is where the team's strategists share what they know during the race. This folder does the
same for us: hand-overs, study guides and the Claude Code setup, so every member can build their part and explain
the whole pipeline at the evaluation.

**Temporary.** This folder is not part of the submission. Delete it before the repository is made public at the
evaluation.

## What is here

| Folder | What it holds | Who it is for |
|---|---|---|
| `handover/` | `member-2-handover.md`: the 11 intent labels, the entities format, what `retrieve()` returns, and the prediction and explanation calls, with copy-paste examples. `member-1-handover.md`: `classify`, `extract_entities`, `still_missing` and the cache rules Member 4 applies. `member-4-handover.md`: how to run the app, what the session logic does, the turn dict, where the log goes. **`changes-for-members-1-and-3.pdf`** (and `.md`): every change Members 2 and 4 made in Member 1's and Member 3's files, why, and how their numbers were re-checked. Member 3's hand-over is the "LLM layer" section of the repo's `README.md` | everyone |
| `study-guides/` | **`team-study-guide.pdf`** (and its `.md` source, 24 pages): Part A for everyone (the project as a talk, running and using the app, one question and one prediction through the code, the brief map, the evaluation day with the demo and failure plan, a glossary), then one part per member (B: Member 1, C: Member 2, D: Member 3, E: Member 4), each on its own pages: a walk through the member's folders with the key functions read line by line, the decisions with their alternatives and costs, numbers, traps, questions and a quiz. `member-2-study-guide.pdf`, `member-1-study-guide.md`: the older per-member guides. `figures/`, `build_study_guide.py` (Markdown to PDF; columns sized by their content) | everyone |
| `claude-setup/` | `CLAUDE.md` (the project rules and verified facts), `dot-claude/` (skills, settings and the safety hook), `dot-mcp.json` (the read-only Neo4j server), `prompts/` (the session prompts for Members 1, 2 and 4) | members using Claude Code |
| `ratings/` | `rater-1.xlsx`, `rater-2.xlsx`: the two raters' filled, blind forms for the qualitative sheet (report section 5); `HOW-TO-RATE.md` says how; `make_rating_forms.py` built them; `merge_ratings.py` put the scores into `eval/results/llm_qualitative_sheet.csv` | the two raters |
| `member-1-log/`, `member-2-log/`, `member-4-log/` | `plan.md` (the member's step plan) and `ledger.md` (every decision made, with its reason and cost); Member 1's `workspace/` holds the task briefs and test logs; Member 4's `screenshots/` hold the smoke test of the app | anyone who wants the reasoning behind a part |

The report itself is not here, because it is part of the submission: `docs/report/report.md` (every section of the
brief, each with its owner), `docs/report/prediction_input.md`. (Member 2's early PDF of their sections and Member 1's
`intent_classification.md` were removed on 8 Dec 2026: both are inside `report.md`.) Each member adds their own sections the same way, and the final report combines them.

## Start here

1. **Get the code:** on your own branch, run `git pull origin Milestone3`.
2. **Read** `handover/member-2-handover.md` for the parts you call.
3. **Study** `study-guides/team-study-guide.pdf`: Part A (everyone; A4 and A5 are the whole-pipeline story every
   member must tell, A7 the demo script), then only your own part (B to E).
4. **Run the tests** from the repo root: `.venv/Scripts/python -m pytest -q`. Tests that need Neo4j or the
   Milestone 1 CSVs skip, with the reason shown, when those are not available.

## Using Claude Code with this project

1. Copy into the repo root, then rename:
   - `claude-setup/CLAUDE.md` → `CLAUDE.md`;
   - `claude-setup/dot-claude/` → `.claude/`;
   - `claude-setup/dot-mcp.json` → `.mcp.json`.
2. Keep those three out of git: add these lines to `.git/info/exclude` (a local ignore list that is never
   committed): `CLAUDE.md`, `.claude/`, `.mcp.json`, `member-*-prompt.md`, `study/`, `.playwright-mcp/`,
   `.superpowers/`, `docs/superpowers/`.
   `dot-claude/settings.json` sets `"attribution": {"commit": "", "pr": "", "sessionUrl": false}`, so Claude
   Code adds no "Co-Authored-By" or "Generated with" lines to commits and pull requests. Keep it: the
   repository goes public at the evaluation.
3. Write your own `config.txt` by hand, from `config.example.txt`. Never commit it, and never let Claude open it.
4. **The Neo4j MCP server** (lets Claude query the graph, read-only):
   - install it: `.venv/Scripts/python -m pip install mcp-neo4j-cypher==0.6.0`;
   - set your Neo4j password: `setx NEO4J_PASSWORD "<your password>"`;
   - restart Claude Code; `/mcp` should then list `neo4j`.
5. **The safety hook** (`.claude/hooks/guard.py`) runs with `py -3`. It blocks edits to secrets files and to the
   Milestone 1 and 2 folders, and blocks commits that contain a Groq key.
6. **Your prompt:** paste your member prompt from `claude-setup/prompts/` as the first message of a session.
   `prompt-member-4.md` also says how to start it (plan mode, `/add-dir` for this worktree).
7. **Tip:** write `NEO4J_URI=neo4j://127.0.0.1:7687` in `config.txt`. A first connection to `localhost` took
   about 4 s on Windows, and one to `127.0.0.1` took 0.05 s.

## For Claude, when a member asks you to read this folder

- **The only source of requirements** is the brief, `MS3 description.pdf`. It is in each member's repo folder
  but not in git.
- **Project rules and verified facts:** `claude-setup/CLAUDE.md`. Follow its rules even when it is not yet copied
  to the repo root.
- **Member 2's interfaces:** the shapes are in `handover/member-2-handover.md`, and the code is in `retrieval/`
  and `prediction/`. Each function's docstring has an example. Do not change Member 2's folders without that
  member's agreement.
- **Secrets:** never open, print or copy `config.txt`.
- **Before any evaluation run:** run `pytest -q` and `ms1_export/check_bundle.py`, and show their output.

## Before the evaluation

Delete this folder from the branch that is submitted. If it was ever committed to `Milestone3`, deleting it
later does not remove it from the history: anyone who opens the public repository can still browse the commit
that added it. To avoid that, keep this folder on its own branch (`pit-wall`) and delete that branch before
the repository is made public.
