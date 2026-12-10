"""predict.py - scores one pre-race feature row with the saved Milestone 1 model and explains it (brief 4.a, 4.b).

The model is LOADED from models/ms1_bundle.joblib, never fitted here. Its preprocessing (fill each blank
with the training median, then rescale to mean 0 and standard deviation 1) is MS1's `prepare`, imported from
ms1_export/check_bundle.py so there is only one copy of it. SHAP and LIME use MS1's explainer setup.

Hand-over to the app (Member 4), as plain dicts:
    prefill(846, 1144) ->            # Lando Norris, 2024 Abu Dhabi Grand Prix
        {"values": {"grid_pos": 1.0, ...19 features}, "source": {"grid_pos": "table", ...},
         "row_found": True, "constructor_id": 1, "circuit_id": 24,
         "race_name": "Abu Dhabi Grand Prix", "race_date": "2024-12-08"}
    predict(values, 846, 1144) -> {"probability": 0.691, "podium": True, "threshold": 0.171,
                                   "actual_finish": 1, "actual_podium": True}
    explain_local(values) -> {"base_value", "logit", "probability", "contributions": [...], "lime": [...], ...}
    shap_plot(local) -> a matplotlib Figure for st.pyplot
"""
import json
import math
import os

import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from ms1_export import check_bundle
from retrieval.retrieve import run_query
from retrieval.templates import DRIVER_RACE_FINISH

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPECS_PATH = os.path.join(REPO_ROOT, "models", "feature_specs.json")

# Chart colours (a validated blue/red pair). Red = pushes the podium probability up, blue = pushes it down:
# SHAP's own convention, which MS1's plots used too.
UP_COLOUR = "#ec4647"
DOWN_COLOUR = "#257de0"
INK = "#191919"
SECONDARY_INK = "#666666"
GRIDLINE = "#e7e7e7"
BASELINE = "#c2c2c2"

# The model, the pre-race table, the feature specs and the SHAP explainer are loaded once, then reused.
CACHE = {}


def load_bundle():
    if "bundle" not in CACHE:
        CACHE["bundle"] = check_bundle.load_bundle()
    return CACHE["bundle"]


def load_table():
    if "table" not in CACHE:
        CACHE["table"] = pd.read_csv(check_bundle.TABLE_PATH)
    return CACHE["table"]


def load_specs():
    """Each feature's label, unit, help text, kind, min, max and median (models/feature_specs.json)."""
    if "specs" not in CACHE:
        with open(SPECS_PATH, encoding="utf-8") as f:
            CACHE["specs"] = json.load(f)
    return CACHE["specs"]


def load_shap_explainer():
    """SHAP with MS1's setup (cell 97): a linear explainer over the 6,804 training rows."""
    if "shap" not in CACHE:
        bundle = load_bundle()
        background = bundle["shap_background"]
        masker = shap.maskers.Independent(background, max_samples=len(background))
        CACHE["shap"] = shap.LinearExplainer(bundle["model"], masker)
    return CACHE["shap"]


def sigmoid(log_odds):
    """Turn log-odds back into a probability: log-odds = log(p / (1 - p))."""
    return 1.0 / (1.0 + math.exp(-log_odds))


def is_podium(probability):
    """MS1's decision rule: podium when the probability reaches the threshold chosen in MS1 (0.171)."""
    return probability >= float(load_bundle()["threshold"])


def prepare_row(frame):
    """MS1's preprocessing (fill blanks with training medians, then standardise), as saved in the bundle."""
    bundle = load_bundle()
    return check_bundle.prepare(frame, bundle["medians"], bundle["means"], bundle["stds"])


def to_frame(values):
    """One row in the model's feature order. A missing feature is refused: no probability without a full row."""
    bundle = load_bundle()
    row = {}
    for feature in bundle["features"]:
        if feature not in values:
            raise ValueError("missing value for '" + feature + "': no probability is returned")
        row[feature] = [float(values[feature])]
    return pd.DataFrame(row, columns=bundle["features"])


def find_row(driver_id, race_id):
    """This driver's row for this race in the pre-race table, or None (before 2003, or a non-starter)."""
    table = load_table()
    rows = table[(table["raceId"] == race_id) & (table["driverId"] == driver_id)]
    if len(rows) == 0:
        return None
    return rows.iloc[0]


def field_size(race_id):
    """How many drivers started the race (its rows in the pre-race table); the largest grid when the table does not
    hold the race."""
    table = load_table()
    starters = int((table["raceId"] == race_id).sum())
    if starters == 0:
        return load_specs()["grid_pos"]["max"]
    return starters


def prefill(driver_id, race_id, given=None):
    """The 19 values for the prediction form, and where each came from.

    source "user"   - the user gave it in the chat message (shown in normal text); a pit-lane start also sets
                      grid_pos to the back of the field;
    source "table"  - this driver's pre-race value for this race, from data/prerace_features.csv;
    source "median" - no row, or a blank in the row: the training median, which is also what the model
                      itself fills in for a blank.
    "table" and "median" values are defaults the user did not supply, so the app shows them in gray.
    """
    bundle = load_bundle()
    if given is None:
        given = {}
    for feature in given:
        if feature not in bundle["features"]:
            raise ValueError("'" + feature + "' is not one of the model's features")

    # A pit-lane start counts as the back of the field (in the pre-race table every pit-lane starter's grid_pos is
    # the number of starters in that race), unless the user gave a grid place.
    if given.get("pit_lane_start") == 1 and "grid_pos" not in given:
        given = dict(given)
        given["grid_pos"] = float(field_size(race_id))

    row = find_row(driver_id, race_id)
    values = {}
    source = {}
    for feature in bundle["features"]:
        if feature in given:
            values[feature] = float(given[feature])
            source[feature] = "user"
        elif row is not None and not pd.isna(row[feature]):
            values[feature] = float(row[feature])
            source[feature] = "table"
        else:
            values[feature] = float(bundle["medians"][feature])
            source[feature] = "median"

    result = {"values": values, "source": source, "row_found": row is not None, "constructor_id": None,
              "circuit_id": None, "race_name": None, "race_date": None}
    if row is not None:
        result["constructor_id"] = int(row["constructorId"])
        result["circuit_id"] = int(row["circuitId"])
        result["race_name"] = row["race_name"]
        result["race_date"] = row["date"]
    return result


def input_problems(values):
    """What is wrong with a feature row, as messages for the form; [] when the row can be scored (brief 4.a).

    The limits are models/feature_specs.json's: the range observed in 2003-2024, and whole numbers for places
    and flags. The model never saw values outside them, so it is not asked to guess there.
    """
    bundle = load_bundle()
    specs = load_specs()
    problems = []
    for feature in bundle["features"]:
        spec = specs[feature]
        value = values.get(feature)
        if value is None or math.isnan(float(value)):
            problems.append(f"{spec['label']} is missing.")
            continue
        number = float(value)
        if number < spec["min"] or number > spec["max"]:
            problems.append(f"{spec['label']} must be from {spec['min']:g} to {spec['max']:g}.")
        elif spec["kind"] in ["int", "flag"] and number != int(number):
            problems.append(f"{spec['label']} must be a whole number.")
    return problems


def finish_from_graph(driver_id, race_id):
    """The driver's finishing place in a race outside the pre-race table (before 2003), read from the graph.
    It is only shown next to the prediction, never used as a feature. None when there is no result or the
    graph cannot be reached (the prediction itself does not need the database)."""
    try:
        rows = run_query(DRIVER_RACE_FINISH, {"driver_id": int(driver_id), "race_id": int(race_id)})
    except Exception:
        return None
    if len(rows) == 0:
        return None
    return int(rows[0]["finish"])


def predict(values, driver_id=None, race_id=None):
    """The podium probability and the class at MS1's threshold (podium when probability >= threshold).
    A row with a missing, out-of-range or fractional value is refused (ValueError): no probability."""
    problems = input_problems(values)
    if len(problems) > 0:
        raise ValueError(" ".join(problems))
    bundle = load_bundle()
    # The same scoring function that ms1_export/check_bundle.py checks against MS1's printed numbers.
    probability = float(check_bundle.podium_chance(bundle, to_frame(values))[0])
    result = {"probability": probability, "podium": is_podium(probability), "threshold": float(bundle["threshold"]),
              "actual_finish": None, "actual_podium": None}
    # The actual finish, when the race is known: from the pre-race table, or else from the graph.
    if driver_id is not None and race_id is not None:
        row = find_row(driver_id, race_id)
        if row is not None:
            result["actual_finish"] = int(row["positionOrder"])
            result["actual_podium"] = bool(row["podium"] == 1)
        else:
            finish = finish_from_graph(driver_id, race_id)
            if finish is not None:
                result["actual_finish"] = finish
                result["actual_podium"] = finish <= 3
    return result


def run_lime(raw):
    """LIME with MS1's setup (cell 100). A new explainer each time, so its random numbers always start from
    the same seed and the same row always gets the same explanation."""
    bundle = load_bundle()
    explainer = LimeTabularExplainer(bundle["lime_training"], feature_names=bundle["features"],
                                     class_names=bundle["lime_class_names"],
                                     categorical_features=bundle["lime_categorical"],
                                     discretize_continuous=True, mode="classification",
                                     random_state=bundle["seed"])

    def model_on_raw(array):
        # LIME sends raw (unprepared) rows; the model needs them prepared first, as in MS1.
        frame = pd.DataFrame(array, columns=bundle["features"])
        return bundle["model"].predict_proba(prepare_row(frame))

    case = raw.iloc[0].to_numpy(dtype=float)
    explanation = explainer.explain_instance(case, model_on_raw, num_features=10, num_samples=5000)
    weights = []
    for rule, weight in explanation.as_list():
        weights.append({"rule": rule, "weight": float(weight)})
    return {"weights": weights, "r2": float(explanation.score), "local_prediction": float(explanation.local_pred[0])}


def explain_local(values):
    """SHAP contributions (exact for this model) and LIME weights (an approximation) for one row.

    SHAP values are in log-odds and add up: base_value + sum of all contributions = the row's log-odds.
    "without_probability" is the probability the model would give without that one push.
    """
    bundle = load_bundle()
    specs = load_specs()
    raw = to_frame(values)
    explainer = load_shap_explainer()
    # shap 0.49.1 (pinned) returns one row of 19 values in log-odds, and the base value as one number.
    shap_row = explainer.shap_values(prepare_row(raw))[0]
    base_value = float(explainer.expected_value)
    logit = base_value + float(shap_row.sum())

    contributions = []
    for index, feature in enumerate(bundle["features"]):
        contribution = float(shap_row[index])
        contributions.append({"feature": feature, "label": specs[feature]["label"], "value": float(values[feature]),
                              "shap": contribution, "without_probability": sigmoid(logit - contribution)})
    contributions.sort(key=lambda item: abs(item["shap"]), reverse=True)  # strongest push first

    lime = run_lime(raw)
    return {"base_value": base_value, "logit": logit, "probability": sigmoid(logit),
            "contributions": contributions, "lime": lime["weights"], "lime_r2": lime["r2"],
            "lime_local_prediction": lime["local_prediction"]}


def format_value(feature, value):
    """A feature value as the form shows it: whole numbers for places and flags, 2 decimals otherwise."""
    if load_specs()[feature]["kind"] in ["int", "flag"]:
        return str(int(round(value)))
    return f"{value:.2f}"


def shap_plot(local, top=8):
    """Horizontal bars of the strongest SHAP contributions: red pushed the probability up, blue down."""
    items = local["contributions"][:top]
    items = list(reversed(items))  # barh draws from the bottom up, so the strongest bar ends on top
    names = []
    sizes = []
    colours = []
    for item in items:
        names.append(item["label"] + " = " + format_value(item["feature"], item["value"]))
        sizes.append(item["shap"])
        if item["shap"] > 0:
            colours.append(UP_COLOUR)
        else:
            colours.append(DOWN_COLOUR)

    figure = Figure(figsize=(7.5, 0.45 * len(items) + 1.6))
    axis = figure.subplots()
    positions = list(range(len(items)))
    axis.barh(positions, sizes, color=colours, height=0.7)
    for position, size in zip(positions, sizes):
        if size > 0:
            axis.text(size, position, f" {size:+.2f}", va="center", ha="left", fontsize=9, color=INK)
        else:
            axis.text(size, position, f"{size:+.2f} ", va="center", ha="right", fontsize=9, color=INK)

    axis.set_yticks(positions)
    axis.set_yticklabels(names, fontsize=9, color=INK)
    axis.axvline(0, color=BASELINE, linewidth=1)
    axis.grid(axis="x", color=GRIDLINE, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(BASELINE)
    axis.tick_params(axis="x", colors=SECONDARY_INK, labelsize=8)
    axis.tick_params(axis="y", length=0)
    low = min(sizes + [0.0])
    high = max(sizes + [0.0])
    margin = 0.25 * (high - low) + 0.1  # room for the value labels at the bar ends
    axis.set_xlim(low - margin, high + margin)
    axis.set_xlabel("contribution to the model's log-odds (SHAP)", fontsize=9, color=SECONDARY_INK)
    axis.set_title(f"What the model relied on most (probability {local['probability']:.3f})",
                   fontsize=11, color=INK, loc="left")
    legend_items = [Patch(color=UP_COLOUR, label="pushed the probability up"),
                    Patch(color=DOWN_COLOUR, label="pushed the probability down")]
    # The legend sits under the chart, where it cannot cover a bar or its value label.
    figure.legend(handles=legend_items, fontsize=8, frameon=False, loc="lower center", ncol=2)
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    return figure
