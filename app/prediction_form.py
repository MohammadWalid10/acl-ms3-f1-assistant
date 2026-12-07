"""prediction_form.py - the prediction view's form: pre-filled from the chat or entered by hand (brief 4.a, 4.b).

A form is a plain dict:
    form = form_from_chat({"driver": {"id": 846, "name": "Lando Norris"},
                           "race": {"id": 1126, "name": "Miami Grand Prix", "year": 2024},
                           "given": {"grid_pos": 5.0}})      # read from "... starting from P5"
    form == {"mode": "chat", "driver_id": 846, "race_id": 1126, "driver_name": "Lando Norris",
             "race_name": "2024 Miami Grand Prix", "constructor_id": 1,
             "values": {"grid_pos": 5.0, ... 19 features}, "source": {"grid_pos": "user", "quali_pos": "table", ...}}

Each value's source says where it came from (Member 2's prefill): "user" (typed in the message or edited on
the form, shown in normal text), "table" (this driver's pre-race value) or "median" (the training median):
those two are defaults the user did not supply, so the form shows them in gray. "missing" is an empty field.

The fields have no minimum or maximum in the widget on purpose: a widget with limits silently replaces an
out-of-range number, so the user would never see why. Instead every value goes to Member 2's
input_problems, which refuses a missing, out-of-range or fractional value with a message, and no probability
is computed for a refused row.
"""
from neo4j.exceptions import DriverError, Neo4jError

from prediction.explain import explain, prerace_facts
from prediction.predict import explain_local, input_problems, load_bundle, load_specs, predict, prefill

# The colour of a default value (not typed by the user), as asked by brief 4.a: "shown in gray".
GRAY = "#8c8c8c"
FACTS_DOWN_NOTE = "The knowledge graph could not be reached, so no graph facts were used."


def feature_names():
    """The model's 19 features, in the model's own order (also the form's order)."""
    return list(load_bundle()["features"])


def widget_key(feature):
    """The Streamlit key of a feature's input. Streamlit also gives the input the CSS class st-key-<key>."""
    return "feature_" + feature


def form_from_chat(request):
    """The form for a prediction asked in the chat: driver, race and the values the message gave."""
    driver = request["driver"]
    race = request["race"]
    row = prefill(driver["id"], race["id"], request["given"])
    return {"mode": "chat", "driver_id": driver["id"], "race_id": race["id"], "driver_name": driver["name"],
            "race_name": str(race["year"]) + " " + race["name"], "constructor_id": row["constructor_id"],
            "values": row["values"], "source": row["source"]}


def blank_form():
    """The form for manual entry: no driver, no race, every field empty."""
    values = {}
    source = {}
    for feature in feature_names():
        values[feature] = None
        source[feature] = "missing"
    return {"mode": "manual", "driver_id": None, "race_id": None, "driver_name": None, "race_name": None,
            "constructor_id": None, "values": values, "source": source}


def fill_medians(form, values):
    """The form with the empty fields set to the training median (gray); typed values stay the user's."""
    medians = load_bundle()["medians"]
    filled = dict(form)
    filled["values"] = {}
    filled["source"] = {}
    sources = current_sources(form, values)
    for feature in feature_names():
        if values[feature] is None:
            filled["values"][feature] = float(medians[feature])
            filled["source"][feature] = "median"
        else:
            filled["values"][feature] = float(values[feature])
            filled["source"][feature] = sources[feature]
    return filled


def current_sources(form, values):
    """Where each value on the form now comes from: a value the user changed becomes "user"."""
    sources = {}
    for feature in feature_names():
        value = values[feature]
        start = form["values"][feature]
        if value is None:
            sources[feature] = "missing"
        elif form["source"][feature] == "user" or start is None or float(value) != float(start):
            sources[feature] = "user"
        else:
            sources[feature] = form["source"][feature]
    return sources


def gray_features(sources):
    """The features whose value is a default (from the pre-race table or the training median)."""
    return [feature for feature in feature_names() if sources[feature] in ["table", "median"]]


def gray_css(features):
    """A style block that writes these features' input text in gray ("" when there are none)."""
    if len(features) == 0:
        return ""
    selectors = [".st-key-" + widget_key(feature) + " input" for feature in features]
    return "<style>" + ", ".join(selectors) + " { color: " + GRAY + "; }</style>"


def field_label(feature):
    spec = load_specs()[feature]
    return spec["label"] + " (" + spec["unit"] + ")"


def field_help(feature):
    """The help text under a field's "?" icon: what it means, then its valid range (from the data)."""
    spec = load_specs()[feature]
    text = spec["help"] + f" Valid range: {spec['min']:g} to {spec['max']:g}."
    if spec["kind"] in ["int", "flag"]:
        text += " Whole numbers only."
    return text


def run_prediction(values, form, sources, facts_fn=prerace_facts, explain_fn=explain):
    """Press of Predict. A refused row gives {"problems": [...]} and nothing else: no probability (brief 4.a).

    A valid row gives the probability and class at MS1's threshold, the actual finish when the race is known,
    the live SHAP and LIME explanation, the graph facts from earlier races, and the language-model explanation.
    """
    problems = input_problems(values)
    if len(problems) > 0:
        return {"problems": problems}
    result = predict(values, form["driver_id"], form["race_id"])
    local = explain_local(values)
    facts = []
    facts_note = None
    if form["mode"] == "chat":
        try:
            facts = facts_fn(form["driver_id"], form["race_id"], form["constructor_id"])
        except (Neo4jError, DriverError):
            # The prediction itself needs no database; the explanation then goes without graph facts.
            facts_note = FACTS_DOWN_NOTE
    explanation = explain_fn(values, local, facts, driver_name=form["driver_name"], race_name=form["race_name"],
                             source=sources)
    return {"problems": [], "result": result, "local": local, "facts": facts, "facts_note": facts_note,
            "explanation": explanation}


def finish_text(result):
    """The actual finish next to the prediction: "P1 (podium)", "P15 (no podium)" or "not known"."""
    if result["actual_finish"] is None:
        return "not known"
    if result["actual_podium"]:
        return "P" + str(result["actual_finish"]) + " (podium)"
    return "P" + str(result["actual_finish"]) + " (no podium)"
