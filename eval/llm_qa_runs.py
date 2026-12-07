"""llm_qa_runs.py - the whole pipeline on the QA test set, for Member 2's error analysis (brief 6).

For each question of eval/qa_test_set.csv, in order: classify (Member 1) -> extract_entities (Member 1) ->
the app's session rules (Member 4: follow-ups, entity cache, clarifications) -> retrieve (Member 2) ->
answer (Member 3, each compared model, the app's prompt: zero-shot v2). It writes eval/results/qa_runs.csv
with the columns eval/error_analysis.py reads:
    id, model, intent, template, driver_ids, constructor_id, circuit_id, race_id, season, year_from, year_to,
    asked_clarification, correct, faithful
plus intent_method (llm, rules or rules_fallback), outcome (llm, fallback, refusal, ...) and the answer, for
reading. correct and faithful are this layer's metrics (correctness = 1.0 on the answer key, faithfulness =
1.0); they are blank when no answer was written (refusal, clarification, prediction, a failed call).

Follow-ups ("And in 2022?") go through app.session.understand, the same function the chat uses, so the run
measures the real cache: a follow-up replaces only the slots it names, a complete new question starts afresh,
and an out-of-scope turn keeps the cache. The test set never answers a clarifying question, so a pending one
is dropped before each item.

Needs Neo4j running and GROQ_API_KEY in config.txt. The free plan allows 8,000 tokens a minute per model, so
the items are spaced --pause seconds apart (default 20). Run from the repo root:
    .venv/Scripts/python -m eval.llm_qa_runs            then   .venv/Scripts/python -m eval.error_analysis
"""
import argparse
import csv
import os
import sys
import time

from app.session import new_session, understand
from eval.llm_eval import EVAL_DIR, KEY_PATH, read_json
from llm.answer import answer
from llm.config import COMPARE
from llm.metrics import correctness, faithfulness

RUNS_PATH = os.path.join(EVAL_DIR, "results", "qa_runs.csv")
COLUMNS = ["id", "model", "intent", "template", "driver_ids", "constructor_id", "circuit_id", "race_id", "season",
           "year_from", "year_to", "asked_clarification", "correct", "faithful", "intent_method", "outcome",
           "answer"]


def entity_columns(entities):
    def ident(slot):
        value = entities.get(slot)
        return "" if not value else str(value["id"])
    return {"driver_ids": ";".join(str(d["id"]) for d in entities.get("drivers", [])),
            "constructor_id": ident("constructor"), "circuit_id": ident("circuit"), "race_id": ident("race"),
            "season": entities.get("season", ""), "year_from": entities.get("year_from", ""),
            "year_to": entities.get("year_to", "")}


def run_pipeline(items, models, classify, extract_entities, retrieve, answer_key, provider=None, pause_s=0,
                 sleep=time.sleep):
    """One row per (question, model). The functions are passed in so the tests can use fakes."""
    rows = []
    state = new_session()
    for number, item in enumerate(items):
        if number > 0 and pause_s > 0:
            sleep(pause_s)  # stay under the free plan's tokens per minute
        state["pending"] = None  # the test set never answers a clarifying question
        turn = understand(state, item["question"], classify, extract_entities, retrieve)
        # The app asks the user instead of answering: an ambiguous name, a missing entity, or "unsure".
        asked = turn["kind"] in ["clarify", "rephrase"]
        for model in models:
            row = {"id": item["id"], "model": model, "intent": turn["intent"] or turn["classifier"].get("intent", ""),
                   "template": (turn["retrieval"] or {}).get("template") or "", **entity_columns(turn["entities"]),
                   "asked_clarification": "1" if asked else "0", "correct": "", "faithful": "",
                   "intent_method": turn["method"], "outcome": turn["kind"], "answer": ""}
            if not asked:
                row["answer"] = turn["text"]  # the fixed text of a refusal, an empty result or prediction routing
            if turn["kind"] == "answer":
                result = answer(turn["ctx"], model, provider=provider)
                row["answer"] = result.answer
                row["outcome"] = result.outcome
                if result.outcome == "llm":
                    expected = answer_key.get(item["id"]) or []
                    row["correct"] = "1" if correctness(result.answer, expected)["score"] == 1.0 else "0"
                    row["faithful"] = "1" if faithfulness(result.answer, turn["ctx"])["score"] == 1.0 else "0"
            rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=",".join(COMPARE))
    parser.add_argument("--pause", type=float, default=20.0, help="seconds between questions (free-plan limits)")
    args = parser.parse_args(argv)
    from eval.qa_gold import load_items
    from nlu.classify import classify
    from nlu.entities import extract_entities
    from retrieval.retrieve import is_reachable, retrieve
    if not is_reachable():
        print("Neo4j is not reachable: start it (config.txt) and run again.")
        return 1
    rows = run_pipeline(load_items(), args.models.split(","), classify, extract_entities, retrieve,
                        read_json(KEY_PATH), pause_s=args.pause)
    with open(RUNS_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    # A rate limit or an outage would turn into rules-fallback intents or read-out answers: report both, so a
    # run spoiled by the API is noticed and rerun with a longer --pause.
    classifier_fallbacks = len({row["id"] for row in rows if row["intent_method"] == "rules_fallback"})
    answer_fallbacks = sum(1 for row in rows if row["outcome"] == "fallback")
    print(f"{len(rows)} runs -> {RUNS_PATH}. Classifier fallbacks: {classifier_fallbacks} questions; "
          f"answer fallbacks: {answer_fallbacks}. Next: python -m eval.error_analysis")
    return 0


if __name__ == "__main__":
    sys.exit(main())
