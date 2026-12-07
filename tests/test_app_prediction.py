"""Tests for app/prediction_form.py: the prediction view's form, its gray defaults and its validation (brief 4.a, 4.b).

The saved model and the pre-race table are used for real (no Neo4j needed); the graph facts and the
language-model explanation are fakes. Norris (846) at the 2024 Miami Grand Prix (1126) is QA item pred-1.
"""
from app.prediction_form import (blank_form, feature_names, field_help, fill_medians, finish_text, form_from_chat,
                                 gray_css, gray_features, current_sources, run_prediction)

NORRIS_MIAMI = {"driver": {"id": 846, "name": "Lando Norris"}, "race": {"id": 1126, "name": "Miami Grand Prix",
                                                                         "year": 2024},
                "given": {"grid_pos": 5.0}}


def no_facts(driver_id, race_id, constructor_id):
    return []


def fake_explain(values, local, facts, driver_name=None, race_name=None, source=None):
    return {"text": "The model relies most on the grid position.", "prompt": "PERSONA ...", "model": "fake",
            "error": None, "error_detail": None, "latency_s": 0.0, "input_tokens": 1, "output_tokens": 1}


def test_chat_form_marks_the_typed_grid_as_user():
    form = form_from_chat(NORRIS_MIAMI)
    assert form["mode"] == "chat"
    assert form["driver_name"] == "Lando Norris" and form["race_name"] == "2024 Miami Grand Prix"
    assert form["values"]["grid_pos"] == 5.0 and form["source"]["grid_pos"] == "user"
    for feature in feature_names():
        if feature != "grid_pos":
            assert form["source"][feature] in ["table", "median"]
    gray = gray_features(form["source"])
    assert "grid_pos" not in gray and len(gray) == len(feature_names()) - 1


def test_an_edited_value_becomes_user():
    form = form_from_chat(NORRIS_MIAMI)
    values = dict(form["values"])
    values["quali_pos"] = 2.0 if form["values"]["quali_pos"] != 2.0 else 3.0
    sources = current_sources(form, values)
    assert sources["quali_pos"] == "user" and sources["grid_pos"] == "user"
    assert sources["drv_champ_pos"] == form["source"]["drv_champ_pos"]


def test_blank_form_is_refused_with_19_messages_and_no_probability():
    form = blank_form()
    outcome = run_prediction(form["values"], form, current_sources(form, form["values"]), no_facts, fake_explain)
    assert len(outcome["problems"]) == 19
    assert outcome["problems"][0] == "Grid position is missing."
    assert "result" not in outcome


def test_grid_30_is_refused_with_the_range_message():
    form = form_from_chat(NORRIS_MIAMI)
    values = dict(form["values"])
    values["grid_pos"] = 30.0
    outcome = run_prediction(values, form, current_sources(form, values), no_facts, fake_explain)
    assert outcome["problems"] == ["Grid position must be from 1 to 24."]
    assert "result" not in outcome


def test_a_cleared_field_is_refused_as_missing():
    form = form_from_chat(NORRIS_MIAMI)
    values = dict(form["values"])
    values["quali_pos"] = None
    sources = current_sources(form, values)
    assert sources["quali_pos"] == "missing"
    outcome = run_prediction(values, form, sources, no_facts, fake_explain)
    assert outcome["problems"] == ["Qualifying position is missing."]


def test_valid_chat_row_gives_probability_class_and_actual():
    form = form_from_chat(NORRIS_MIAMI)
    outcome = run_prediction(form["values"], form, form["source"], no_facts, fake_explain)
    assert outcome["problems"] == []
    assert round(outcome["result"]["probability"], 3) == 0.333  # report section 6.4, case 4
    assert outcome["result"]["podium"] is True and round(outcome["result"]["threshold"], 3) == 0.171
    assert finish_text(outcome["result"]) == "P1 (podium)"
    assert outcome["explanation"]["text"] == "The model relies most on the grid position."
    assert outcome["local"]["contributions"][0]["shap"] != 0


def test_fill_medians_keeps_typed_values():
    form = blank_form()
    values = dict(form["values"])
    values["grid_pos"] = 3.0
    filled = fill_medians(form, values)
    assert filled["values"]["grid_pos"] == 3.0 and filled["source"]["grid_pos"] == "user"
    assert filled["values"]["quali_pos"] == 11.0 and filled["source"]["quali_pos"] == "median"


def test_finish_text_without_a_known_finish():
    assert finish_text({"actual_finish": 15, "actual_podium": False}) == "P15 (no podium)"
    assert finish_text({"actual_finish": None, "actual_podium": None}) == "not known"


def test_gray_css_targets_the_widget_keys():
    css = gray_css(["grid_pos", "quali_pos"])
    assert ".st-key-feature_grid_pos input" in css and ".st-key-feature_quali_pos input" in css
    assert gray_css([]) == ""


def test_field_help_states_the_range():
    assert "Valid range: 1 to 24." in field_help("grid_pos")
    assert "Valid range: 0 to 7." in field_help("quali_gap_pct")


def test_facts_are_skipped_when_the_database_is_down():
    import neo4j

    def facts_down(driver_id, race_id, constructor_id):
        raise neo4j.exceptions.ServiceUnavailable("connection refused")

    form = form_from_chat(NORRIS_MIAMI)
    outcome = run_prediction(form["values"], form, form["source"], facts_down, fake_explain)
    assert outcome["facts"] == [] and outcome["facts_note"] == "The knowledge graph could not be reached, so no graph facts were used."
    assert round(outcome["result"]["probability"], 3) == 0.333
