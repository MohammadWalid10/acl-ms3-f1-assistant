"""The saved MS1 model, loaded (never fitted), reproduces MS1's printed numbers (brief 4.b).

Expected values come from the MS1 notebook (cells named next to them), as in ms1_export/check_bundle.py.
Ids: Norris 846, Max Verstappen 830 (checked in the graph); the 2024 Abu Dhabi GP is race 1144 and the
2023 Belgian GP is race 1110. Other ids are looked up in the pre-race table by driverRef.
"""
import math

import pandas as pd
import pytest

from ms1_export.check_bundle import TABLE_PATH, podium_chance
from prediction.predict import explain_local, input_problems, load_bundle, predict, prefill, shap_plot
from retrieval.retrieve import is_reachable

TABLE = pd.read_csv(TABLE_PATH)


def driver_id_of(driver_ref):
    return int(TABLE[TABLE.driverRef == driver_ref].driverId.iloc[0])


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def test_norris_abu_dhabi_2024():                       # MS1 cell 107
    row = prefill(846, 1144)
    result = predict(row["values"], 846, 1144)
    assert round(result["probability"], 3) == 0.691
    assert result["podium"] is True
    assert result["threshold"] == pytest.approx(0.171, abs=0.0005)
    assert result["actual_finish"] == 1
    assert result["actual_podium"] is True


def test_doohan_abu_dhabi_2024():                       # MS1 cell 107
    doohan = driver_id_of("doohan")
    result = predict(prefill(doohan, 1144)["values"], doohan, 1144)
    assert round(result["probability"], 3) == 0.005
    assert result["podium"] is False


def test_norris_without_qualifying():                   # MS1 cell 107: qualifying values blank -> medians
    values = prefill(846, 1144)["values"]
    bundle = load_bundle()
    values["quali_pos"] = float(bundle["medians"]["quali_pos"])
    values["quali_gap_pct"] = float(bundle["medians"]["quali_gap_pct"])
    assert round(predict(values)["probability"], 3) == 0.330


def test_verstappen_belgium_2023_shap():                # MS1 cells 97 and 100
    values = prefill(830, 1110)["values"]
    assert round(predict(values)["probability"], 2) == 0.76
    local = explain_local(values)
    shap_sum = 0.0
    for item in local["contributions"]:
        shap_sum += item["shap"]
    assert round(local["base_value"], 2) == -3.91
    assert round(shap_sum, 2) == 5.09


def test_lime_matches_ms1():                            # MS1 cell 100: LIME fit R2 0.47, local prediction 0.22
    local = explain_local(prefill(830, 1110)["values"])
    assert round(local["lime_r2"], 2) == 0.47
    assert round(local["lime_local_prediction"], 2) == 0.22
    assert len(local["lime"]) == 10


def test_lime_is_the_same_every_time():
    values = prefill(830, 1110)["values"]
    assert explain_local(values)["lime"] == explain_local(values)["lime"]


def test_shap_log_odds_give_the_models_probability():
    """SHAP's base value plus all contributions, turned back into a probability, is exactly what the model
    itself returns (two independent routes: SHAP's sum and the model's predict_proba)."""
    values = prefill(846, 1144)["values"]
    local = explain_local(values)
    assert sigmoid(local["logit"]) == pytest.approx(predict(values)["probability"], abs=1e-9)


def test_without_this_push_means_the_feature_at_its_training_average():
    """For this linear model, removing one push = setting that feature to its training average.
    Re-scoring the row that way with the model gives the same probability as 'without_probability'."""
    values = prefill(846, 1144)["values"]
    top = explain_local(values)["contributions"][0]
    bundle = load_bundle()
    values[top["feature"]] = float(bundle["means"][top["feature"]])   # e.g. a fractional grid place
    # Scored directly by MS1's function: the form would refuse a fractional grid place, the model does not.
    probability = float(podium_chance(bundle, pd.DataFrame([values]))[0])
    assert probability == pytest.approx(top["without_probability"], abs=1e-6)


def test_contributions_are_sorted_and_labelled():
    local = explain_local(prefill(846, 1144)["values"])
    sizes = [abs(item["shap"]) for item in local["contributions"]]
    assert sizes == sorted(sizes, reverse=True)
    assert len(local["contributions"]) == 19
    grid = [item for item in local["contributions"] if item["feature"] == "grid_pos"][0]
    assert grid["label"] == "Grid position"


def test_user_values_win_and_are_marked():
    row = prefill(846, 1144, {"grid_pos": 5})
    assert row["values"]["grid_pos"] == 5.0
    assert row["source"]["grid_pos"] == "user"
    assert row["source"]["quali_pos"] == "table"
    assert row["row_found"] is True


def test_unknown_given_feature_is_refused():
    with pytest.raises(ValueError):
        prefill(846, 1144, {"tyre_compound": 2})


def test_blank_in_the_row_becomes_the_median():
    blank = TABLE[TABLE.quali_pos.isna()].iloc[0]
    row = prefill(int(blank.driverId), int(blank.raceId))
    assert row["source"]["quali_pos"] == "median"
    assert row["values"]["quali_pos"] == float(load_bundle()["medians"]["quali_pos"])


def test_pair_not_in_the_table_uses_medians():
    row = prefill(1, 321)                               # race 321 is the 1990 US GP: before the table starts (2003)
    assert row["row_found"] is False
    for feature in load_bundle()["features"]:
        assert row["source"][feature] == "median"
    result = predict(row["values"], 1, 321)
    assert 0.0 < result["probability"] < 1.0
    assert result["actual_finish"] is None
    assert result["actual_podium"] is None


def test_missing_value_gives_no_probability():
    values = prefill(846, 1144)["values"]
    del values["grid_pos"]
    with pytest.raises(ValueError):
        predict(values)


def test_shap_plot_is_a_figure():
    figure = shap_plot(explain_local(prefill(846, 1144)["values"]))
    assert len(figure.axes) == 1
    assert len(figure.axes[0].patches) == 8              # the top 8 contributions


def test_out_of_range_and_fractional_values_are_refused():
    values = prefill(846, 1144)["values"]
    values["grid_pos"] = 30.0
    values["career_starts"] = 12.5
    problems = input_problems(values)
    assert "Grid position must be from 1 to 24." in problems
    assert "Career starts must be a whole number." in problems
    with pytest.raises(ValueError):
        predict(values)


def test_a_complete_valid_row_has_no_problems():
    assert input_problems(prefill(846, 1144)["values"]) == []


@pytest.mark.skipif(not is_reachable(), reason="Neo4j is not reachable with config.txt")
def test_actual_finish_before_2003_comes_from_the_graph():
    """Ayrton Senna (102) won the 1990 United States GP (race 321), before the pre-race table starts."""
    result = predict(prefill(102, 321)["values"], 102, 321)
    assert result["actual_finish"] == 1
    assert result["actual_podium"] is True
