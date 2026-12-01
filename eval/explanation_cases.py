"""explanation_cases.py - runs the podium explanation on fixed driver-and-race cases (brief section 6).

eval/explanation_cases.csv lists the cases (driver id, race id, why the case is there). For each case the
script runs the whole prediction path: prefill -> predict -> explain_local (SHAP, LIME) -> prerace_facts
(graph, races before this one) -> explain (Groq, or the fallback).

Run from the repo root:  .venv/Scripts/python -m eval.explanation_cases   (add --refresh to ask the model again)
The results go to eval/results/explanation_cases.json. A rerun reuses a stored reply when the prompt and the
model are unchanged, so the evaluation does not spend API calls twice.
"""
import csv
import json
import os
import sys
import time

from prediction.explain import DEFAULT_MODEL, build_prompt, call_groq, explain, prerace_facts
from prediction.predict import explain_local, predict, prefill
from retrieval.retrieve import driver_name_of, race_name_of
from shared.config import REPO_ROOT

CASES_PATH = os.path.join(REPO_ROOT, "eval", "explanation_cases.csv")
RESULTS_PATH = os.path.join(REPO_ROOT, "eval", "results", "explanation_cases.json")
CAUSAL_WORDS = ["because", "cause", "due to", "led to", "leads to", "results in", "thanks to"]
# Groq's free plan allows 8,000 tokens per minute for this model (header x-ratelimit-limit-tokens), and one
# explanation uses about 1,500 (prompt + reply), so six calls back to back would need about 9,000.
# 15 s between real calls keeps a run near 6,000 tokens per minute.
PAUSE_SECONDS = 15


def load_cases():
    with open(CASES_PATH, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_previous():
    """The results of the last run, by case id (empty on the first run)."""
    previous = {}
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, encoding="utf-8") as f:
            for record in json.load(f):
                previous[record["case_id"]] = record
    return previous


def summary(item):
    return {"label": item["label"], "value": item["value"], "shap": round(item["shap"], 3),
            "without_probability": round(item["without_probability"], 3)}


def run_case(case, old, refresh):
    driver_id = int(case["driver_id"])
    race_id = int(case["race_id"])
    row = prefill(driver_id, race_id)
    prediction = predict(row["values"], driver_id, race_id)
    local = explain_local(row["values"])
    facts = prerace_facts(driver_id, race_id, row["constructor_id"])
    # Names from the graph, so a pair outside the pre-race table (before 2003) gets them too.
    name = driver_name_of(driver_id)
    race = race_name_of(race_id)
    prompt = build_prompt(row["values"], local, facts, name, race, row["source"])

    # Reuse the stored reply when nothing in the prompt changed; otherwise call the model.
    reuse = (not refresh and old is not None and old["prompt"] == prompt and old["model"] == DEFAULT_MODEL
             and old["error"] is None)

    def cached_call(prompt_text, model):
        if reuse:
            return {"text": old["explanation"], "input_tokens": old["input_tokens"],
                    "output_tokens": old["output_tokens"]}
        return call_groq(prompt_text, model)

    result = explain(row["values"], local, facts, call=cached_call, driver_name=name, race_name=race,
                     source=row["source"])
    latency = result["latency_s"]
    if reuse:
        latency = old["latency_s"]  # keep the time of the real call
    else:
        time.sleep(PAUSE_SECONDS)  # stay under the free plan's tokens-per-minute limit

    ups = []
    downs = []
    for item in local["contributions"]:
        if item["shap"] > 0 and len(ups) < 3:
            ups.append(summary(item))
        if item["shap"] < 0 and len(downs) < 3:
            downs.append(summary(item))
    found = []
    for word in CAUSAL_WORDS:
        if word in result["text"].lower():
            found.append(word)
    fact_rows = {}
    for fact in facts:
        fact_rows[fact["template"]] = fact["rows"]

    return {"case_id": case["case_id"], "driver": name, "race": race, "why": case["why"],
            "probability": round(prediction["probability"], 3), "podium": prediction["podium"],
            "actual_finish": prediction["actual_finish"], "actual_podium": prediction["actual_podium"],
            "row_found": row["row_found"], "base_value": round(local["base_value"], 3),
            "top_up": ups, "top_down": downs, "lime_r2": round(local["lime_r2"], 2), "facts": fact_rows,
            "explanation": result["text"], "error": result["error"], "error_detail": result["error_detail"],
            "model": result["model"],
            "latency_s": round(latency, 2), "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"], "causal_words_found": found, "cached": reuse,
            "prompt": result["prompt"]}


def main():
    refresh = "--refresh" in sys.argv[1:]
    previous = load_previous()
    records = []
    for case in load_cases():
        records.append(run_case(case, previous.get(case["case_id"]), refresh))

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"{'case':4s} {'driver':16s} {'race':28s} {'prob':>6s} {'class':10s} {'actual':>6s} "
          f"{'error':6s} {'in/out tokens':>13s} {'sec':>5s} causal")
    for r in records:
        predicted = "podium" if r["podium"] else "no podium"
        tokens = f"{r['input_tokens']}/{r['output_tokens']}"
        print(f"{r['case_id']:4s} {r['driver']:16s} {r['race']:28s} {r['probability']:6.3f} {predicted:10s} "
              f"{str(r['actual_finish']):>6s} {str(r['error'] is not None):6s} {tokens:>13s} "
              f"{r['latency_s']:5.1f} {r['causal_words_found']}")
    for r in records:
        print(f"\n--- case {r['case_id']}: {r['driver']}, {r['race']} ---\n{r['explanation']}")
    print(f"\nsaved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
