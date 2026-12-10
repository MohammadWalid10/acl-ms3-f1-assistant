"""llm_qual_sheet.py - the qualitative sheet (brief section 6): answers for two human raters to score.

The 40 items the report fixes (section 5): the first 4 `normal` questions of each of the 9 retrieval intents
in eval/qa_test_set.csv, plus oos-1 to oos-4. Each item shows every compared model's answer (zero-shot, v2,
the app's prompt). For oos-1 to oos-4 the sheet shows what each model wrote when the question reached it
with no rows (the app itself shows the fixed refusal). After the 40 items come the 6 podium explanations
(eval/results/explanation_cases.json, items 41-46) for reference only: they are outside the brief's 40 items,
the raters leave them blank, and eval.llm_ratings reads only the first 120 rows. Their causal wording is checked
by heuristic_causal and in report section 6.4.

Run from the repo root:  .venv/Scripts/python -m eval.llm_qual_sheet     (after eval.llm_eval)
Writes eval/results/llm_qualitative_sheet.csv (opens in Excel). Raters fill in the blank columns of the first
120 rows:

Fluency, 1 to 5:
  5 reads like a fluent analyst wrote it;   4 minor awkwardness;   3 understandable but clumsy or repetitive;
  2 hard to follow;                         1 broken, or not an answer.
Causal language (Y/N): Y when the text presents a correlation or a model input as a cause ("won because of
his grid slot", "the team's form caused the podium"), else N. "heuristic_causal" is only a hint.
"""
import argparse
import csv
import os
import sys

from eval.llm_eval import EVAL_DIR, GOLD_PATH, RESULTS_FILE, load_records, read_json
from llm.metrics import causal_hint
from nlu.intents import LABELS

PER_INTENT = 4
OOS_ITEMS = ["oos-1", "oos-2", "oos-3", "oos-4"]
HEADER = ["n", "intent", "item_id", "question", "model_id", "answer", "rater1_fluency_1to5", "rater2_fluency_1to5",
          "rater1_causal_Y_N", "rater2_causal_Y_N", "heuristic_causal"]


def chosen_items(gold):
    """The 40 items: 4 normal questions per retrieval intent, in file order, then oos-1 to oos-4."""
    chosen = []
    for intent in LABELS:
        if intent in ("out_of_scope", "podium_prediction"):
            continue
        normal = [item for item in gold if item["intent"] == intent and item["kind"] == "normal"]
        chosen += normal[:PER_INTENT]
    by_id = {item["id"]: item for item in gold}
    return chosen + [by_id[i] for i in OOS_ITEMS]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=os.path.join(EVAL_DIR, "results"))
    parser.add_argument("--style", default="zero")
    parser.add_argument("--version", default="v2")
    args = parser.parse_args(argv)
    records = list(load_records(os.path.join(args.results, RESULTS_FILE)).values())

    rows = []
    items = chosen_items(read_json(GOLD_PATH))
    for n, item in enumerate(items, 1):
        task = "oos" if item["kind"] == "out_of_scope" else "qa"
        answers = [r for r in records if r["task"] == task and r["item_id"] == item["id"]
                   and r["style"] == args.style and r["prompt_version"] == args.version]
        for r in sorted(answers, key=lambda r: r["model_alias"]):
            rows.append([n, item["intent"], item["id"], item["question"], r["model_id"],
                         r["answer"].replace("\n", " "), "", "", "", "", "Y" if causal_hint(r["answer"]) else "N"])
    n = len(items)
    explanations = sorted((r for r in records if r["task"] == "explain"),
                          key=lambda r: (r["item_id"], r["model_alias"]))
    case_numbers = {}
    for r in explanations:
        case_numbers.setdefault(r["item_id"], n + len(case_numbers) + 1)
        question = f"Explain the podium prediction: {r['case']['driver']}, {r['case']['race']}"
        rows.append([case_numbers[r["item_id"]], "podium_prediction", r["item_id"], question, r["model_id"],
                     r["answer"].replace("\n", " "), "", "", "", "", "Y" if causal_hint(r["answer"]) else "N"])

    path = os.path.join(args.results, "llm_qualitative_sheet.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig: Excel shows the accents
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)
    print(f"{n} items ({PER_INTENT} per retrieval intent and {len(OOS_ITEMS)} out-of-scope) plus "
          f"{len(case_numbers)} explanations, {len(rows)} answers -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
