"""llm_qa_runs.py - the whole pipeline on the QA test set, for Member 2's error analysis (brief 6).

For each question of eval/qa_test_set.csv, in order: classify (Member 1) -> extract_entities (Member 1) ->
retrieve (Member 2) -> answer (Member 3, each compared model, few-shot v2). It writes
eval/results/qa_runs.csv with the columns eval/error_analysis.py reads:
    id, model, intent, template, driver_ids, constructor_id, circuit_id, race_id, season, year_from, year_to,
    asked_clarification, correct, faithful
plus the answer, for reading. correct and faithful are this layer's metrics (correctness = 1.0 on the answer
key, faithfulness = 1.0); they are blank when no answer was written (refusal, clarification, prediction).

Follow-ups ("And in 2022?") need the conversation's entity cache, which is Member 4's (app/). Until that
exists, carry_over() below stands in for it: an intent of "none" keeps the last intent, and every entity the
new message does not name is taken from the last question that had one. An out-of-scope turn keeps the cache.

Needs Neo4j running and GROQ_API_KEY in config.txt. Run from the repo root:
    .venv/Scripts/python -m eval.llm_qa_runs            then   .venv/Scripts/python -m eval.error_analysis
"""
import argparse
import csv
import os
import sys

from eval.llm_eval import EVAL_DIR, KEY_PATH, read_json
from llm.answer import answer
from llm.config import COMPARE
from llm.contract import INTENT_OUT_OF_SCOPE, INTENT_PODIUM_PREDICTION, build_ctx
from llm.metrics import correctness, faithfulness

RUNS_PATH = os.path.join(EVAL_DIR, "results", "qa_runs.csv")
COLUMNS = ["id", "model", "intent", "template", "driver_ids", "constructor_id", "circuit_id", "race_id", "season",
           "year_from", "year_to", "asked_clarification", "correct", "faithful", "answer"]
SLOTS = ["drivers", "constructor", "circuit", "race", "season", "year_from", "year_to"]


def carry_over(entities, cache):
    """Stand-in for Member 4's entity cache: fill the slots this message did not name from the cache."""
    merged = dict(entities)
    named_years = any(k in entities for k in ["season", "year_from", "year_to"])
    for slot in SLOTS:
        if slot in merged:
            continue
        if slot in ["season", "year_from", "year_to"] and named_years:
            continue  # "And in 2022?" replaces the years as a whole
        if slot in cache:
            merged[slot] = cache[slot]
    return merged


def entity_columns(entities):
    def ident(slot):
        value = entities.get(slot)
        return "" if not value else str(value["id"])
    return {"driver_ids": ";".join(str(d["id"]) for d in entities.get("drivers", [])),
            "constructor_id": ident("constructor"), "circuit_id": ident("circuit"), "race_id": ident("race"),
            "season": entities.get("season", ""), "year_from": entities.get("year_from", ""),
            "year_to": entities.get("year_to", "")}


def run_pipeline(items, models, classify, extract_entities, retrieve, answer_key, provider=None):
    """One row per (question, model). The functions are passed in so the tests can use fakes."""
    rows = []
    cache, last_intent = {}, None
    for item in items:
        intent = classify(item["question"])["intent"]
        if intent == "none" and last_intent is not None:
            intent = last_intent  # a follow-up keeps the last intent
        entities, retrieval = {}, None
        if intent not in [INTENT_OUT_OF_SCOPE, "unsure", "none"]:
            entities = carry_over(extract_entities(item["question"], intent), cache)
            if not entities.get("ambiguous") and intent != INTENT_PODIUM_PREDICTION:
                retrieval = retrieve(intent, entities)
            for slot in SLOTS:
                if slot in entities:
                    cache[slot] = entities[slot]
            last_intent = intent
        # The app asks the user instead of answering: an ambiguous name, a missing entity, or "unsure".
        asked = bool(entities.get("ambiguous")) or intent == "unsure" or bool((retrieval or {}).get("missing"))
        for model in models:
            row = {"id": item["id"], "model": model, "intent": intent,
                   "template": (retrieval or {}).get("template") or "", **entity_columns(entities),
                   "asked_clarification": "1" if asked else "0", "correct": "", "faithful": "", "answer": ""}
            if not asked and intent != "unsure":
                ctx = build_ctx(item["question"], intent, entities, retrieval)
                result = answer(ctx, model, provider=provider)
                row["answer"] = result.answer
                if result.outcome == "llm":
                    expected = answer_key.get(item["id"]) or []
                    row["correct"] = "1" if correctness(result.answer, expected)["score"] == 1.0 else "0"
                    row["faithful"] = "1" if faithfulness(result.answer, ctx)["score"] == 1.0 else "0"
            rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=",".join(COMPARE))
    args = parser.parse_args(argv)
    from eval.qa_gold import load_items
    from nlu.classify import classify
    from nlu.entities import extract_entities
    from retrieval.retrieve import is_reachable, retrieve
    if not is_reachable():
        print("Neo4j is not reachable: start it (config.txt) and run again.")
        return 1
    rows = run_pipeline(load_items(), args.models.split(","), classify, extract_entities, retrieve,
                        read_json(KEY_PATH))
    with open(RUNS_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} runs -> {RUNS_PATH}. Next: python -m eval.error_analysis")
    return 0


if __name__ == "__main__":
    sys.exit(main())
