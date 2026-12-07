"""llm_ratings.py - summarises the two raters' scores on the qualitative sheet (brief section 6, report section 5).

The brief: "a 1-5 fluency rubric for two raters, and a flag for causal language, covering the answers of every
compared model to the 4 questions per intent (40 in total) ... The scores are filled in by hand." With three
compared models that is the sheet's first 120 rows; rows 121-138 (the six podium explanations) are outside
the brief's 40 items and are not rated.

Reads eval/results/llm_qualitative_sheet.csv after both raters' forms were merged into it, and prints:
- the mean fluency per model, for each rater;
- the number of answers each rater flagged as causal (Y), per model;
- how often the two raters agree: exact agreement (the same score), within one point, and Cohen's kappa with
  quadratic weights. Kappa is the agreement beyond what chance alone would give (1 = perfect, 0 = no better
  than chance); the quadratic weights count a 4-versus-5 disagreement as smaller than a 1-versus-5 one.

Run from the repo root:  .venv/Scripts/python -m eval.llm_ratings
"""
import csv
import os
import sys

from sklearn.metrics import cohen_kappa_score

from shared.config import REPO_ROOT

SHEET_PATH = os.path.join(REPO_ROOT, "eval", "results", "llm_qualitative_sheet.csv")
BRIEF_ROWS = 120  # the brief's 40 items x 3 compared models
FLUENCY_SCALE = [1, 2, 3, 4, 5]


def read_sheet(path=SHEET_PATH):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def mean_or_none(numbers):
    if len(numbers) == 0:
        return None
    return round(sum(numbers) / len(numbers), 2)


def share_or_none(count, total):
    if total == 0:
        return None
    return count / total


def summarise(rows):
    """The section-5 figures from the sheet's rows (only the first 120: the brief's 40 items)."""
    rated = rows[:BRIEF_ROWS]
    by_model = {}
    for row in rated:
        model = row["model_id"]
        if model not in by_model:
            by_model[model] = {"r1": [], "r2": [], "y_r1": 0, "y_r2": 0}
        if row["rater1_fluency_1to5"] != "":
            by_model[model]["r1"].append(int(row["rater1_fluency_1to5"]))
        if row["rater2_fluency_1to5"] != "":
            by_model[model]["r2"].append(int(row["rater2_fluency_1to5"]))
        if row["rater1_causal_Y_N"] == "Y":
            by_model[model]["y_r1"] += 1
        if row["rater2_causal_Y_N"] == "Y":
            by_model[model]["y_r2"] += 1

    models = {}
    for model, scores in by_model.items():
        models[model] = {"mean_fluency_r1": mean_or_none(scores["r1"]), "mean_fluency_r2": mean_or_none(scores["r2"]),
                         "y_r1": scores["y_r1"], "y_r2": scores["y_r2"]}

    # Agreement is measured only on the answers both raters scored.
    first, second = [], []
    same_causal = 0
    for row in rated:
        if row["rater1_fluency_1to5"] != "" and row["rater2_fluency_1to5"] != "":
            first.append(int(row["rater1_fluency_1to5"]))
            second.append(int(row["rater2_fluency_1to5"]))
            if row["rater1_causal_Y_N"] == row["rater2_causal_Y_N"]:
                same_causal += 1
    exact = sum(1 for a, b in zip(first, second) if a == b)
    within_one = sum(1 for a, b in zip(first, second) if abs(a - b) <= 1)
    kappa = None
    # Kappa is not defined (0 / 0) when both raters gave one single score to every answer.
    if len(set(first + second)) > 1:
        # labels: the whole 1-5 scale, so the weights count real score distances even if a score is never used.
        kappa = float(cohen_kappa_score(first, second, labels=FLUENCY_SCALE, weights="quadratic"))
    return {"by_model": models, "both_rated": len(first), "fluency_exact_agreement": share_or_none(exact, len(first)),
            "fluency_within_one": share_or_none(within_one, len(first)), "fluency_weighted_kappa": kappa,
            "causal_exact_agreement": share_or_none(same_causal, len(first))}


def main(path=SHEET_PATH):
    summary = summarise(read_sheet(path))
    print("Model                          mean fluency r1 / r2   causal Y r1 / r2")
    for model, figures in summary["by_model"].items():
        print(f"{model:32s} {figures['mean_fluency_r1']} / {figures['mean_fluency_r2']}"
              f"              {figures['y_r1']} / {figures['y_r2']}")
    print(f"Answers both raters scored: {summary['both_rated']}")
    print(f"Fluency: exact agreement {summary['fluency_exact_agreement']}, within one point "
          f"{summary['fluency_within_one']}, quadratic-weighted kappa {summary['fluency_weighted_kappa']}")
    print(f"Causal flag: exact agreement {summary['causal_exact_agreement']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
