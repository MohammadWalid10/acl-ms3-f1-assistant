"""qa_gold.py - computes the gold answers of the question-answering test set at evaluation time (brief 6).

The gold facts are the rows the CORRECT template returns now, on the live graph, for the expected intent
and entities written in eval/qa_test_set.csv. No number in the test set is written by hand.

eval/qa_test_set.csv has one row per question:
    id, kind (normal / ambiguous / follow_up / out_of_scope / empty / prediction), follows (the id of the
    earlier question a follow-up continues), question, intent, template (the template that must answer it),
    the expected entity ids (driver_ids "846;817", constructor_id, circuit_id, race_id, season, year_from,
    year_to; for a follow-up: the entities after the cache is updated), and ambiguous_ids (the drivers an
    ambiguous name could be).

Run from the repo root:  .venv/Scripts/python -m eval.qa_gold
It writes eval/results/qa_gold.json and prints a summary.
"""
import csv
import json
import os

from prediction.predict import predict, prefill
from retrieval.retrieve import retrieve
from shared.config import REPO_ROOT

TEST_SET_PATH = os.path.join(REPO_ROOT, "eval", "qa_test_set.csv")
GOLD_PATH = os.path.join(REPO_ROOT, "eval", "results", "qa_gold.json")


def load_items(path=TEST_SET_PATH):
    """The test set as a list of dicts, one per question; empty cells are empty strings."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def ids(text):
    """'846;817' -> [846, 817]; '' -> []."""
    result = []
    for part in text.split(";"):
        if part.strip() != "":
            result.append(int(part))
    return result


def entities_of(item):
    """The expected entities in the extractor's shape. Ids are enough to run a template; names stay empty."""
    entities = {}
    drivers = []
    for driver_id in ids(item["driver_ids"]):
        drivers.append({"id": driver_id, "name": ""})
    if len(drivers) > 0:
        entities["drivers"] = drivers
    for slot in ["constructor", "circuit", "race"]:
        if item[slot + "_id"] != "":
            entities[slot] = {"id": int(item[slot + "_id"]), "name": ""}
    for slot in ["season", "year_from", "year_to"]:
        if item[slot] != "":
            entities[slot] = int(item[slot])
    return entities


def gold_for(item):
    """What the system should do for one question, with the gold rows taken from the graph now."""
    if item["kind"] == "out_of_scope":
        return {"expected": "refusal"}
    if item["kind"] == "ambiguous":
        return {"expected": "clarification", "candidates": ids(item["ambiguous_ids"])}
    if item["intent"] == "podium_prediction":
        entities = entities_of(item)
        driver_id = entities["drivers"][0]["id"]
        race_id = entities["race"]["id"]
        result = predict(prefill(driver_id, race_id)["values"], driver_id, race_id)
        return {"expected": "prediction", "probability": round(result["probability"], 3),
                "podium": result["podium"], "actual_finish": result["actual_finish"]}

    result = retrieve(item["intent"], entities_of(item))
    if len(result["rows"]) > 0:
        expected = "answer"
    else:
        expected = "no data"
    return {"expected": expected, "template": result["template"], "params": result["params"],
            "rows": result["rows"], "scope": result["scope"]}


def main():
    items = load_items()
    gold = []
    for item in items:
        record = {"id": item["id"], "kind": item["kind"], "follows": item["follows"],
                  "question": item["question"], "intent": item["intent"]}
        record.update(gold_for(item))
        gold.append(record)
        # The template that ran must be the one the test set names (a check on the set itself).
        if item["template"] != "" and record["template"] != item["template"]:
            print(f"WARNING {item['id']}: ran {record['template']}, the set says {item['template']}")

    os.makedirs(os.path.dirname(GOLD_PATH), exist_ok=True)
    with open(GOLD_PATH, "w", encoding="utf-8") as f:
        json.dump(gold, f, indent=2, ensure_ascii=False)

    counts = {}
    for record in gold:
        counts[record["kind"]] = counts.get(record["kind"], 0) + 1
    print(f"{len(gold)} items: " + ", ".join(f"{kind} {count}" for kind, count in counts.items()))
    print(f"{'id':8s} {'expected':14s} {'template':24s} rows")
    for record in gold:
        rows = len(record["rows"]) if "rows" in record else ""
        print(f"{record['id']:8s} {record['expected']:14s} {record.get('template') or '':24s} {rows}")
    print(f"saved {GOLD_PATH}")


if __name__ == "__main__":
    main()
