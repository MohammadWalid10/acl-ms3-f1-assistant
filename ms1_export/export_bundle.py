"""export_bundle.py - saves the Milestone 1 podium model, its preprocessing and its explainer data to files.

MS1 never saved its model, and MS3 must load it from a file (never retrain it in the app). So this script
runs the submitted Kaggle notebook (acl-ms1-team-53.ipynb) exactly as it is, and adds ONE extra cell at the
end, in memory only. That cell saves what the notebook has just built. The MS1 files are only read.

Outputs (in this repo):
  models/ms1_bundle.joblib     the model, fill/rescale numbers, threshold, SHAP and LIME data, global SHAP
  models/feature_specs.json    per feature: label, unit, help text, kind, data range and training median
  data/prerace_features.csv    the 19 pre-race features of every 2003-2024 starter (MS1's modelling table)
  models/export_log.txt        what the extra cell printed, versions, and the comparison with the Kaggle run

Run once, with the system Python 3.10 (it has torch, shap, lime and nbclient for the whole notebook):
  py -3.10 ms1_export/export_bundle.py [path to the MS1 repo folder]
It takes a few minutes, because the notebook trains all six MS1 models again on the way.
"""
import copy
import datetime
import hashlib
import os
import sys

import nbformat
from nbclient import NotebookClient

from compare_outputs import CRITICAL_CELLS, compare_outputs, text_outputs

MS3_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MS1_REPO = os.path.join(os.path.dirname(MS3_ROOT), "MS1", "acl-ms1-f1-podium-prediction")
NOTEBOOK = "acl-ms1-team-53.ipynb"  # the Kaggle-submitted notebook, not the local acl-ms1-v6.ipynb
MODELS_DIR = os.path.join(MS3_ROOT, "models")
DATA_DIR = os.path.join(MS3_ROOT, "data")
OUTPUT_FILES = [os.path.join(MODELS_DIR, "ms1_bundle.joblib"), os.path.join(MODELS_DIR, "feature_specs.json"),
                os.path.join(DATA_DIR, "prerace_features.csv")]

# Label, unit and help text for the prediction form. The help text is the "Meaning" column of
# MS1's feature table (notebook cell 46), with the form window filled in (10 races, chosen in cell 52).
FEATURE_INFO = {
    "grid_pos": ("Grid position", "grid place",
                 "Starting position; a pit-lane start counts as the back of the field."),
    "pit_lane_start": ("Pit-lane start", "flag (0 or 1)", "1 if the driver starts from the pit lane."),
    "quali_pos": ("Qualifying position", "place", "Qualifying position."),
    "quali_gap_pct": ("Gap to the fastest qualifier", "%",
                      "How much slower (%) the driver's best qualifying lap was than the fastest one, capped at 7%."),
    "drv_points_share": ("Driver points share", "fraction (0 to 1)",
                         "Driver's championship points divided by the leader's points (1 = leading), "
                         "from the standings after the previous race."),
    "drv_champ_pos": ("Driver championship position", "place",
                      "Driver's championship position after the previous race."),
    "team_points_share": ("Team points share", "fraction (0 to 1)",
                          "Team's points divided by the leading team's points, after the previous race."),
    "team_champ_pos": ("Team championship position", "place",
                       "Team's championship position after the previous race."),
    "first_race_of_season": ("First race of the season", "flag (0 or 1)",
                             "1 at round 1, where the standings are last season's final standings."),
    "drv_form_podium_rate": ("Driver podium rate, last 10 races", "fraction (0 to 1)",
                             "Share of podiums in the driver's last 10 races."),
    "drv_form_avg_finish": ("Driver average finish, last 10 races", "place",
                            "Average finishing position in the last 10 races."),
    "drv_form_dnf_rate": ("Driver retirement rate, last 10 races", "fraction (0 to 1)",
                          "Share of the last 10 races the driver did not finish."),
    "is_rookie": ("Rookie (first race)", "flag (0 or 1)", "1 for a driver's first race (no form exists yet)."),
    "team_form_podiums_per_race": ("Team podiums per race, last 10 races", "podiums per race (0 to 2)",
                                   "Podiums per race in the team's last 10 races."),
    "team_form_avg_best_finish": ("Team average best finish, last 10 races", "place",
                                  "Average finish of the team's best car in the last 10 races."),
    "team_form_dnf_rate": ("Team retirement rate, last 10 races", "fraction (0 to 1)",
                           "Share of the team's cars that did not finish in the last 10 races."),
    "career_starts": ("Career starts", "races", "Number of races the driver started before this one."),
    "circuit_podium_rate": ("Podium rate at this circuit", "fraction (0 to 1)",
                            "Driver's podium rate in all earlier visits to this circuit."),
    "first_visit_circuit": ("First visit to this circuit", "flag (0 or 1)",
                            "1 if the driver has never raced at this circuit before."),
}

# The extra cell. It runs inside the notebook after cell 109, so every MS1 variable and function exists.
SAVE_CELL = r'''
# ---- MS3 export cell: added in memory by MS3/ms1_export/export_bundle.py, never saved into the MS1 notebook ----
import json as _json
import sys as _sys
from importlib.metadata import version as _version
import joblib as _joblib

_MODELS_DIR = {models_dir!r}
_DATA_DIR = {data_dir!r}
_FEATURE_INFO = {feature_info!r}
print("python", _sys.version.split()[0], "| scikit-learn", _version("scikit-learn"), "| shap", _version("shap"),
      "| lime", _version("lime"), "| numpy", _version("numpy"), "| pandas", _version("pandas"))

# 1. Leakage check (as in cell 107): rebuild five races from pre-race data only; features must equal model_df.
def _first_race(year):
    return starts.loc[starts["year"] == year].sort_values("date")["raceId"].iloc[0]

_check_races = [1144, 1126, 1110, int(_first_race(2021)), int(_first_race(2010))]
for _race_id in _check_races:
    _rebuilt = build_table(pre_race_rows(_race_id))
    _rebuilt = _rebuilt[_rebuilt["raceId"] == _race_id].set_index("driverId")[FEATURES].sort_index()
    _scored = model_df[model_df["raceId"] == _race_id].set_index("driverId")[FEATURES].sort_index()
    pd.testing.assert_frame_equal(_rebuilt, _scored, check_dtype=False)
print("pre-race rebuild equals model_df for races", _check_races)

# 2. The pre-race feature table: ids, the actual result (shown after a prediction) and the 19 raw features.
_ID_COLUMNS = ["raceId", "year", "round", "date", "race_name", "circuitId", "driverId", "driverRef",
               "constructorId", "constructor_name", "split", "grid", "positionOrder", "podium"]
_table = model_df[_ID_COLUMNS + FEATURES].copy()
_table["date"] = _table["date"].dt.strftime("%Y-%m-%d")
_table.to_csv(os.path.join(_DATA_DIR, "prerace_features.csv"), index=False)
print("prerace_features.csv:", _table.shape[0], "rows x", _table.shape[1], "columns")

# 3. Feature specs for the input form: data range over the 2003-2024 rows, kind, training median.
_specs = {{}}
for _f in FEATURES:
    _values = model_df[_f].dropna()
    if set(_values.unique()) <= {{0, 1}}:
        _kind = "flag"
    elif (_values == _values.round()).all():
        _kind = "int"
    else:
        _kind = "float"
    _label, _unit, _help = _FEATURE_INFO[_f]
    _as_number = float if _kind == "float" else int
    _specs[_f] = {{"label": _label, "unit": _unit, "help": _help, "kind": _kind,
                  "min": _as_number(_values.min()), "max": _as_number(_values.max()),
                  "median": float(TRAIN_STATS[0][_f])}}
with open(os.path.join(_MODELS_DIR, "feature_specs.json"), "w", encoding="utf-8") as _fh:
    _json.dump(_specs, _fh, indent=2)

# 4. The bundle: the selected model with everything needed to prepare a row and explain it live.
_bundle = {{
    "model": BEST_MODEL,                                  # cell 74 / 81: the baseline logistic regression
    "model_name": BEST_NAME,
    "features": list(FEATURES),                           # the 19 features, in MS1 order
    "feature_groups": FEATURE_GROUPS,
    "medians": TRAIN_STATS[0],                            # cell 58: fill blanks with training medians
    "means": TRAIN_STATS[1],                              # cell 58: then rescale with training mean ...
    "stds": TRAIN_STATS[2],                               # ... and training standard deviation
    "threshold": float(THRESHOLDS[BEST_NAME]),            # cell 81: F1-best threshold on validation
    "shap_background": X_train,                           # cell 97: masker data (prepared training rows)
    "base_value": float(BASE_VALUE),                      # cell 97: average model output, log-odds
    "lime_training": model_df.loc[X_train.index, FEATURES].fillna(TRAIN_STATS[0]).to_numpy(dtype=float),  # cell 100
    "lime_categorical": [FEATURES.index(_f) for _f in FLAGS],  # cell 100: the 4 flags
    "lime_class_names": ["no podium", "podium"],
    "global_shap": shap_mean,                             # cell 97: mean |SHAP| on validation, largest first
    "seed": SEED,
    "versions": {{_name: _version(_name) for _name in ["scikit-learn", "shap", "lime", "numpy", "pandas"]}},
    "source_notebook": {source_notebook!r},
}}
_bundle["versions"]["python"] = _sys.version.split()[0]
_joblib.dump(_bundle, os.path.join(_MODELS_DIR, "ms1_bundle.joblib"))
print("bundle saved:", BEST_NAME, "| threshold", _bundle["threshold"], "| base value", _bundle["base_value"])
'''


def main():
    ms1_repo = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MS1_REPO
    notebook_path = os.path.join(ms1_repo, NOTEBOOK)
    with open(notebook_path, "rb") as f:  # read only: the MS1 notebook is never written
        raw = f.read()
    source = {"name": NOTEBOOK, "sha256": hashlib.sha256(raw).hexdigest()}
    stored = nbformat.reads(raw.decode("utf-8"), as_version=4)

    fresh = copy.deepcopy(stored)
    fresh.cells.append(nbformat.v4.new_code_cell(SAVE_CELL.format(
        models_dir=MODELS_DIR, data_dir=DATA_DIR, feature_info=FEATURE_INFO, source_notebook=source)))
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    print(f"Running {NOTEBOOK} ({len(stored.cells)} cells + the export cell) from {ms1_repo} ...")
    client = NotebookClient(fresh, timeout=1800, kernel_name="python3", resources={"metadata": {"path": ms1_repo}})
    client.execute()  # stops with an error if any cell fails

    export_output = text_outputs(fresh.cells[-1])
    failures, warnings = compare_outputs(stored.cells, fresh.cells[:len(stored.cells)], CRITICAL_CELLS)

    log = [f"MS1 export, {datetime.datetime.now():%Y-%m-%d %H:%M}",
           f"notebook: {notebook_path}", f"sha256: {source['sha256']}", "", "export cell printed:"]
    log += ["    " + line for line in export_output]
    log += ["", f"comparison with the Kaggle outputs: failures {len(failures)}, warnings {len(warnings)}"]
    log += ["FAILURE " + message for message in failures] + ["WARNING " + message for message in warnings]
    with open(os.path.join(MODELS_DIR, "export_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))

    if failures:
        for path in OUTPUT_FILES:  # do not leave a bundle from a run that does not match MS1
            if os.path.exists(path):
                os.remove(path)
        print("EXPORT FAILED: a cell the bundle depends on printed something different from the Kaggle run.")
        sys.exit(1)
    print("EXPORT OK")


if __name__ == "__main__":
    main()
