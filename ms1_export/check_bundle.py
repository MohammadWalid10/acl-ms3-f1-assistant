"""check_bundle.py - proves that the saved files reproduce Milestone 1's printed numbers.

It only LOADS models/ms1_bundle.joblib and data/prerace_features.csv; it never fits anything.
Every expected value below is printed in the submitted MS1 notebook (the cell is named next to it).
Run it in the app environment, on every member's PC:
  .venv/Scripts/python ms1_export/check_bundle.py
It prints one row per check and ends with ALL CHECKS PASSED (exit code 0), or lists the failures (exit code 1).
With --save it also rewrites models/bundle_check.txt (only the export owner does that).
"""
import os
import sys
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.metrics import average_precision_score, roc_auc_score

MS3_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE_PATH = os.path.join(MS3_ROOT, "models", "ms1_bundle.joblib")
TABLE_PATH = os.path.join(MS3_ROOT, "data", "prerace_features.csv")
REPORT_PATH = os.path.join(MS3_ROOT, "models", "bundle_check.txt")


def load_bundle(path=BUNDLE_PATH):
    return joblib.load(path)


def prepare(X, medians, means, stds):
    """MS1 cell 58, unchanged: fill each blank with the training median, then rescale to mean 0, std 1."""
    return (X.fillna(medians) - means) / stds


def podium_chance(bundle, raw_rows):
    """The model's podium probability for rows of raw (unprepared) feature values."""
    X = prepare(raw_rows[bundle["features"]].astype(float), bundle["medians"], bundle["means"], bundle["stds"])
    return bundle["model"].predict_proba(X)[:, 1]


def one_row(table, race_id, driver_ref):
    return table[(table["raceId"] == race_id) & (table["driverRef"] == driver_ref)]


def checks():
    """Each check as (name, expected as MS1 printed it, value got now, ok)."""
    bundle = load_bundle()
    table = pd.read_csv(TABLE_PATH)
    features = bundle["features"]
    results = []

    def add(name, expected, got):
        results.append((name, expected, got, expected == got))

    add("rows in the pre-race table (cell 40)", "8939", str(len(table)))
    for split, rows, roc, pr in [("validation", "780", "0.931", "0.726"), ("test", "1355", "0.933", "0.700")]:
        part = table[table["split"] == split]
        chance = podium_chance(bundle, part)
        add(f"{split} rows (cell 44)", rows, str(len(part)))
        add(f"{split} ROC-AUC (cell 81)", roc, f"{roc_auc_score(part['podium'], chance):.3f}")
        add(f"{split} PR-AUC (cell 81)", pr, f"{average_precision_score(part['podium'], chance):.3f}")
    add("threshold (cell 81)", "0.171", f"{bundle['threshold']:.3f}")

    # The inference demonstration on the 2024 Abu Dhabi Grand Prix (cell 107)
    norris = one_row(table, 1144, "norris")
    no_qualifying = norris.copy()
    no_qualifying[["quali_pos", "quali_gap_pct"]] = np.nan
    add("Norris, 2024 Abu Dhabi (cell 107)", "0.691", f"{podium_chance(bundle, norris)[0]:.3f}")
    add("Doohan, 2024 Abu Dhabi (cell 107)", "0.005", f"{podium_chance(bundle, one_row(table, 1144, 'doohan'))[0]:.3f}")
    add("Norris without qualifying (cell 107)", "0.330", f"{podium_chance(bundle, no_qualifying)[0]:.3f}")

    # SHAP, with the same explainer setup as cell 97
    background = bundle["shap_background"]
    explainer = shap.LinearExplainer(bundle["model"], shap.maskers.Independent(background, max_samples=len(background)))
    add("SHAP base value (cell 97)", "-3.91", f"{float(np.ravel(explainer.expected_value)[-1]):.2f}")
    verstappen = one_row(table, 1110, "max_verstappen")
    prepared = prepare(verstappen[features].astype(float), bundle["medians"], bundle["means"], bundle["stds"])
    values = explainer.shap_values(prepared)
    values = values[1] if isinstance(values, list) else values  # some shap versions return one array per class
    values = values[:, :, 1] if values.ndim == 3 else values
    add("Verstappen, 2023 Belgium (cell 100)", "0.76", f"{podium_chance(bundle, verstappen)[0]:.2f}")
    add("Verstappen SHAP sum (cell 100)", "+5.09", f"{values[0].sum():+.2f}")

    # LIME, with the same explainer setup as cell 100
    lime_explainer = LimeTabularExplainer(bundle["lime_training"], feature_names=features,
                                          class_names=bundle["lime_class_names"],
                                          categorical_features=bundle["lime_categorical"],
                                          discretize_continuous=True, mode="classification",
                                          random_state=bundle["seed"])

    def model_on_raw(array):
        raw = pd.DataFrame(array, columns=features)
        return bundle["model"].predict_proba(prepare(raw, bundle["medians"], bundle["means"], bundle["stds"]))

    case_raw = verstappen[features].astype(float).iloc[0].fillna(bundle["medians"]).to_numpy(dtype=float)
    explanation = lime_explainer.explain_instance(case_raw, model_on_raw, num_features=10, num_samples=5000)
    add("LIME fit R2, Verstappen (cell 100)", "0.47", f"{explanation.score:.2f}")
    add("LIME local prediction (cell 100)", "0.22", f"{explanation.local_pred[0]:.2f}")
    return results


def main(argv=None):
    """Print the checks. With --save, also rewrite models/bundle_check.txt (done once, by the export's owner)."""
    argv = sys.argv[1:] if argv is None else argv
    bundle_versions = load_bundle()["versions"]
    lines = [f"bundle saved with: {bundle_versions}",
             f"checked with: python {sys.version.split()[0]}, scikit-learn {version('scikit-learn')}, "
             f"shap {version('shap')}, lime {version('lime')}", ""]
    results = checks()
    width = max(len(name) for name, _, _, _ in results)
    lines.append(f"{'check'.ljust(width)}  expected  got       ok")
    for name, expected, got, ok in results:
        lines.append(f"{name.ljust(width)}  {expected.ljust(8)}  {got.ljust(8)}  {'OK' if ok else 'FAIL'}")
    failed = [name for name, _, _, ok in results if not ok]
    lines.append("")
    lines.append("ALL CHECKS PASSED" if not failed else f"{len(failed)} CHECK(S) FAILED: {', '.join(failed)}")
    text = "\n".join(lines)
    print(text)
    if "--save" in argv:  # without it the committed report stays untouched on teammates' PCs
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
