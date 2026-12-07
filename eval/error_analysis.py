"""error_analysis.py - groups the failures on the question-answering test set by pipeline stage (brief 6).

A question can go wrong at five stages, in pipeline order. Each failure is counted once, at the FIRST stage
that went wrong, because later stages only inherit that mistake:
    intent         the classifier picked the wrong intent (an out-of-scope question answered, or the reverse)
    entity         a wrong or missing driver / team / circuit / race / year, or an ambiguous name not asked about
    query          the right intent and entities, but a different template ran
    misread        the right rows reached the language model, but the answer got a number or name wrong
    hallucination  the answer added a count or a name that is not in the rows (not faithful)

Input: the gold set eval/qa_test_set.csv (mine) and the system's runs eval/results/qa_runs.csv, one row per
(question id, model), produced by running the full pipeline (Members 1, 3 and 4). Its columns:
    id, model, intent, template, driver_ids, constructor_id, circuit_id, race_id, season, year_from, year_to,
    asked_clarification (1/0), correct (1/0), faithful (1/0)
"correct" and "faithful" are the per-answer scores of the LLM comparison (Member 3's metrics).
Neo4j must be running: when the gold and the run name a race differently (a circuit and a year against the
race's id), the race is looked up in the graph.

Run from the repo root:  .venv/Scripts/python -m eval.error_analysis
It prints the counts per stage with examples and writes eval/results/error_analysis.csv.
"""
import csv
import os

from eval.qa_gold import entities_of, load_items
from nlu.entities import needs_of
from retrieval.retrieve import is_reachable, run_query, to_params
from retrieval.templates import RACE_AT_CIRCUIT_IN_YEAR
from shared.config import REPO_ROOT

RUNS_PATH = os.path.join(REPO_ROOT, "eval", "results", "qa_runs.csv")
OUTPUT_PATH = os.path.join(REPO_ROOT, "eval", "results", "error_analysis.csv")
STAGES = ["intent", "entity", "query", "misread", "hallucination"]


def races_at(circuit_id, year):
    """The ids of the races held at a circuit in one year (the query retrieve uses for "at Monza in 2021")."""
    rows = run_query(RACE_AT_CIRCUIT_IN_YEAR, {"circuit_id": circuit_id, "year": year})
    return [row["race_id"] for row in rows]


def as_race(params, intent, find_races):
    """A circuit plus one year names one race ("at Silverstone in 2023"): the parameters with that race's id
    instead, as the entity extractor writes them, for an intent that needs a race. For any other intent the
    templates take the circuit and the years, not a race id, so the parameters are returned unchanged."""
    wants_race = False
    for alternative in needs_of(intent):  # Member 1's list of the intent's needed entities
        if "race" in alternative:
            wants_race = True
    if not wants_race:
        return params
    if params["race_id"] is not None or params["circuit_id"] is None:
        return params
    if params["year_from"] is None or params["year_from"] != params["year_to"]:
        return params
    races = find_races(params["circuit_id"], params["year_from"])
    if len(races) != 1:
        return params
    named = dict(params)
    named["race_id"] = races[0]
    named["circuit_id"] = None
    named["season"] = None
    named["year_from"] = None
    named["year_to"] = None
    return named


def same_entities(gold, run, find_races=races_at):
    """Compare the parameters both would send to Cypher, so "2021" and "2021 to 2021" count as the same, and
    "Silverstone in 2023" counts as the race it names (the gold may write the circuit and year, the extractor
    the race)."""
    gold_params = to_params(entities_of(gold))
    run_params = to_params(entities_of(run))
    if gold_params["race_id"] != run_params["race_id"]:
        gold_params = as_race(gold_params, gold["intent"], find_races)
        run_params = as_race(run_params, gold["intent"], find_races)
    # The two drivers of a head-to-head may come in either order.
    gold_drivers = sorted([gold_params["driver_id"], gold_params["driver_2_id"]], key=str)
    run_drivers = sorted([run_params["driver_id"], run_params["driver_2_id"]], key=str)
    if gold_drivers != run_drivers:
        return False
    for name in ["constructor_id", "circuit_id", "race_id", "year_from", "year_to"]:
        if gold_params[name] != run_params[name]:
            return False
    return True


def first_failure(gold, run, find_races=races_at):
    """The first stage that went wrong for one question, or None when the system handled it correctly."""
    if run["intent"] != gold["intent"]:
        return "intent"
    if gold["kind"] == "out_of_scope":
        return None  # the right intent means the fixed refusal: nothing else to check
    if gold["kind"] == "ambiguous":
        if run["asked_clarification"] == "1":
            return None
        return "entity"
    if not same_entities(gold, run, find_races):
        return "entity"
    if gold["intent"] == "podium_prediction":
        return None  # the prediction path has no template or answer score
    if run["template"] != gold["template"]:
        return "query"
    if run["faithful"] == "0":
        return "hallucination"
    if run["correct"] == "0":
        return "misread"
    return None


def main():
    if not os.path.exists(RUNS_PATH):
        print(f"{RUNS_PATH} does not exist yet: run the full pipeline on eval/qa_test_set.csv first.")
        return
    if not is_reachable():
        print("Neo4j cannot be reached with config.txt: the comparison looks up the race a circuit and a year "
              "name, so start the database and run this again.")
        return
    gold_by_id = {}
    for item in load_items():
        gold_by_id[item["id"]] = item
    with open(RUNS_PATH, encoding="utf-8", newline="") as f:
        runs = list(csv.DictReader(f))

    rows = []
    for run in runs:
        gold = gold_by_id[run["id"]]
        stage = first_failure(gold, run)
        rows.append({"id": run["id"], "model": run["model"], "kind": gold["kind"], "question": gold["question"],
                     "stage": stage or "ok", "gold_intent": gold["intent"], "run_intent": run["intent"],
                     "gold_template": gold["template"], "run_template": run["template"]})

    with open(OUTPUT_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{len(rows)} runs; failures by first failing stage:")
    for stage in STAGES:
        failed = [row for row in rows if row["stage"] == stage]
        print(f"  {stage:14s} {len(failed)}")
        for row in failed[:2]:
            print(f"      e.g. {row['id']} ({row['model']}): {row['question']}")
    print(f"saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
