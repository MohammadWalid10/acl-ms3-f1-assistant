"""prompts.py - the grounded-answer prompt: Persona, Context, Task (brief 3.a), in two styles and two versions.

zero-shot: Persona + Context + Task.
few-shot:  the same, with three worked examples before the Context.

v1 is the first task: the brief's rules said once, plainly.
v2 is the improved task for the before-and-after study (report section 8). It keeps v1's rules and adds what
v1's failures called for: no outside knowledge even when "sure", no derived figures (totals, row counts,
rankings), names copied with accents, partial answers, a scope sentence, and a format rule.

The prompt text is the same for every model, so a comparison changes only the model.
"""
import json

from llm.contract import intent_description, normalize_ctx

PROMPT_VERSIONS = ["v1", "v2"]
STYLES = ["zero", "few"]

PERSONA = (
    "You are the data analyst on a Formula 1 team's pit wall. Engineers, journalists and fans bring you "
    "questions, and you answer them from the team's knowledge graph of official race records: drivers, "
    "constructors, circuits, races, results, qualifying and pit stops. You are known for two habits: every "
    "figure you give can be traced to the records in front of you, and you say plainly when the records "
    "do not cover something. You talk like a friendly expert, not like a database."
)

TASK_V1 = """\
Answer the question in the context.
- Use only the retrieved rows in the context.
- Quote numbers exactly as they appear in the rows.
- If the rows do not contain what the question asks for, say that the context is insufficient.
- State the scope of the figures: what the data covers and what it excludes.
- Do not add a count or a name that is not in the context.
- Answer in a conversational but precise way, in 1-3 sentences."""

TASK_V2 = """\
Answer the question in the context. Follow every rule:
1. Use only the retrieved rows. Do not add anything from your own Formula 1 knowledge, even if you are sure \
it is true: the rows may use a different period or definition than you expect.
2. Copy every number exactly as it is written in the rows. Do not recompute, convert or round it. The one \
exception: a share between 0 and 1 may also be given as a percentage with one decimal (0.831 -> 83.1%).
3. Never create a new figure: no totals, differences, averages, rankings or counts of rows that are not \
already a value in the rows.
4. Copy names exactly as written, including accents (Pérez, Hülkenberg, Räikkönen). Mention only drivers, \
constructors, circuits and races that appear in the context; do not name a team-mate, rival or other race \
that is not there.
5. If the rows answer only part of the question, answer that part and say which part the knowledge graph \
did not return. If they answer none of it, say the context is insufficient. Never guess.
6. Finish with one short sentence on scope, taken from the Scope line: what the figures cover and what \
they exclude.
7. Write 2-4 plain, conversational sentences. No lists, headings or preamble such as "Based on the context". \
When the question asks for many rows (a top 10, every driver's stops), a compact sentence listing them is fine."""

TASKS = {"v1": TASK_V1, "v2": TASK_V2}

# Worked examples for the few-shot style. Their rows are real: computed from Milestone 2's CSVs with the
# same rules as the Cypher templates (the same computation reproduces the gold rows of drv-1, con-1, sea-2
# and sea-4 exactly). None of them is a test question. They show three behaviours: a partial answer, a share
# given as a percentage, and a "points leader" that is not the same thing as the champion.
FEW_SHOT = [
    {
        "question": "How many races did Sebastian Vettel win in 2013, and what was his top speed?",
        "intent": "driver_performance",
        "entities": {"drivers": [{"id": 20, "name": "Sebastian Vettel"}], "season": 2013},
        "template": "driver_record",
        "scope": ("Grand Prix results 1950-2024 (sprint races are not in the graph). Starts leave out 'Did not "
                  "qualify', 'Did not prequalify' and 'Withdrew'. Points are Grand Prix points only. A podium is "
                  "a finish in the top 3."),
        "rows": [{"driver": "Sebastian Vettel", "starts": 19, "wins": 13, "podiums": 16, "points": 397.0,
                  "average_finish": 2.63, "best_finish": 1, "first_year": 2013, "last_year": 2013}],
        "answer": ("Sebastian Vettel won 13 of his 19 starts in 2013, with 16 podiums and 397.0 points. The "
                   "knowledge graph has no speed data, so I can't tell you his top speed. These are Grand Prix "
                   "results only; sprint races are not in the graph."),
    },
    {
        "question": "How reliable were Sauber's cars from 2010 to 2012?",
        "intent": "constructor_performance",
        "entities": {"constructor": {"id": 15, "name": "Sauber"}, "year_from": 2010, "year_to": 2012},
        "template": "constructor_record",
        "scope": ("Grand Prix entries 1950-2024 (no sprints). Reliability is the share of entries that were "
                  "classified ('Finished' or '+n Laps'). Points are the sum of the team's Grand Prix points, not "
                  "the official constructors' standings."),
        "rows": [{"constructor": "Sauber", "races": 58, "entries": 116, "wins": 0, "podiums": 4, "points": 214.0,
                  "classified_entries": 81, "reliability": 0.698, "first_year": 2010, "last_year": 2012}],
        "answer": ("Sauber's cars were classified in 81 of their 116 entries from 2010 to 2012, a reliability of "
                   "0.698 (69.8%). A car counts as classified when it finished or was a few laps down. These "
                   "figures cover Grand Prix entries only, not sprints."),
    },
    {
        "question": "Who scored the most points in 2010, and was he the champion?",
        "intent": "season_history",
        "entities": {"season": 2010},
        "template": "season_summary",
        "scope": ("Grand Prix results only. 'drivers' counts every driver with a result that season. Points are "
                  "summed Grand Prix points (no sprint points, no old dropped-score rules), so the order is not "
                  "always the official championship standings."),
        "rows": [{"season": 2010, "races": 19, "drivers": 27, "different_winners": 5,
                  "top_three_by_points": ["Sebastian Vettel: 256.0 points, 5 wins",
                                          "Fernando Alonso: 252.0 points, 5 wins",
                                          "Mark Webber: 242.0 points, 4 wins"]}],
        "answer": ("Sebastian Vettel scored the most Grand Prix points in 2010, 256.0 with 5 wins, ahead of "
                   "Fernando Alonso on 252.0 and Mark Webber on 242.0. The knowledge graph has no championship "
                   "standings, so it cannot confirm the champion. The points are summed race points over the 19 "
                   "races, which is not always the official order."),
    },
]


def entity_text(value):
    """An entity as words: Member 1's {"id", "name"} dicts become their names."""
    if isinstance(value, list):
        return ", ".join(entity_text(v) for v in value)
    if isinstance(value, dict):
        return str(value.get("name") or value.get("id"))
    return str(value)


def format_entities(entities):
    shown = {k: v for k, v in entities.items() if k not in ("missing", "ambiguous") and v not in (None, [], "")}
    if not shown:
        return "(none)"
    return "; ".join(f"{k} = {entity_text(v)}" for k, v in shown.items())


def format_rows(rows):
    """One JSON object per row: exact values, accents kept."""
    if not rows:
        return "(no rows)"
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)


def context_block(ctx):
    c = normalize_ctx(ctx)
    n = len(c["rows"])
    template = f" from template `{c['template']}`" if c["template"] else ""
    return (f"Question: {c['question']}\n"
            f"Detected intent: {intent_description(c['intent'])}\n"
            f"Entities: {format_entities(c['entities'])}\n"
            f"Scope: {c['scope'] or '(not given)'}\n"
            f"Retrieved rows ({n} row{'s' if n != 1 else ''}{template}):\n"
            f"{format_rows(c['rows'])}")


def examples_block():
    parts = []
    for i, example in enumerate(FEW_SHOT, 1):
        parts.append(f"Example {i}\n{context_block(example)}\nAnswer: {example['answer']}")
    return "\n\n".join(parts)


def build_messages(ctx, style="few", version="v2"):
    """System message = Persona; user message = (worked examples) + Context + Task."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")
    if version not in TASKS:
        raise ValueError(f"version must be one of {PROMPT_VERSIONS}")
    user = []
    if style == "few":
        user.append("### Worked examples\nThese show the expected style. Their figures belong to other "
                    "questions: never reuse them.\n\n" + examples_block())
    user.append("### Context\n" + context_block(ctx))
    user.append("### Task\n" + TASKS[version])
    user.append("Answer:")
    return [{"role": "system", "content": "### Persona\n" + PERSONA},
            {"role": "user", "content": "\n\n".join(user)}]


def render_prompt(messages):
    """The exact prompt as one string, for the turn log and the evaluation cache."""
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)
