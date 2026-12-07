"""streamlit_app.py - the assistant's interface: a chat view and a prediction view (brief section 5).

This file only draws. Every decision is made by plain functions that the tests call without Streamlit:
    app/session.py          the entity cache, follow-ups, clarifying questions, routing, the two answers
    app/trace.py            what the retrieval trace shows
    app/prediction_form.py  the prediction form, its gray defaults and its validation
    app/turn_log.py         the turn log (logs/turns.jsonl)

Run from the repo root:  .venv/Scripts/python -m streamlit run app/streamlit_app.py
"""
import io
import os
import sys
import uuid

# Streamlit runs this file as a script from app/, so the repo root is put on the import path to reach the
# other parts (nlu/, retrieval/, llm/, prediction/).
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.prediction_form import (blank_form, current_sources, feature_names, field_help, field_label,  # noqa: E402
                                 fill_medians, finish_text, form_from_chat, gray_css, gray_features, run_prediction,
                                 widget_key)
from app.session import cache_rows, candidate_text, new_session, run_turn  # noqa: E402
from app.trace import table_rows, trace_view  # noqa: E402
from app.turn_log import LOG_PATH, append_log, prediction_record, turn_records  # noqa: E402
from llm.config import COMPARE, get_model  # noqa: E402
from nlu.names import get_tables  # noqa: E402
from prediction.predict import load_specs, shap_plot  # noqa: E402
from retrieval.retrieve import is_reachable  # noqa: E402

VIEWS = ["Chat", "Prediction"]


# ---------------------------------------------------------------- set-up

@st.cache_resource(show_spinner="Reading the name tables from the knowledge graph ...")
def warm_up():
    """Read the entity extractor's name tables once per server, so the first question does not wait for it."""
    get_tables()
    return True


@st.cache_data(ttl=30, show_spinner=False)
def database_up():
    """Whether Neo4j answers, checked at most every 30 seconds."""
    return is_reachable()


def start_session():
    """The state of one browser session (brief 1.b: one entity cache per session)."""
    if "chat" not in st.session_state:
        st.session_state["chat"] = new_session()
        st.session_state["session_id"] = uuid.uuid4().hex[:8]
        st.session_state["form"] = None
        st.session_state["form_values"] = None
        st.session_state["outcome"] = None
        # The open view is our own value, not a widget's: a widget chosen from code (st.tabs, then a segmented
        # control) sometimes came back to its old choice on the next button press, which hid the Predict result.
        st.session_state["view"] = "Chat"


def show_view(name):
    st.session_state["view"] = name


def view_buttons():
    """The two views as two buttons; the open one is highlighted."""
    with st.container(horizontal=True):
        for name in VIEWS:
            kind = "secondary"
            if st.session_state["view"] == name:
                kind = "primary"
            st.button(name, key="view_" + name, type=kind, on_click=show_view, args=(name,))


def new_conversation():
    st.session_state["chat"] = new_session()


def queue_message(message):
    """A candidate button sends its name as the user's reply, exactly as if it had been typed."""
    st.session_state["queued"] = message


def read_log():
    with open(LOG_PATH, encoding="utf-8") as f:
        return f.read()


def model_label(alias):
    return get_model(alias).model_id


def plain(text):
    """Text for st.markdown, with "$" escaped (Streamlit's Markdown would read $...$ as a formula)."""
    return str(text).replace("$", "\\$")


# ---------------------------------------------------------------- sidebar

def sidebar():
    """The two compared models, the entity cache, the database status and the turn log."""
    with st.sidebar:
        st.header("Models")
        model_a = st.selectbox("Model A", COMPARE, index=0, format_func=model_label, key="model_a")
        others = [alias for alias in COMPARE if alias != model_a]  # the two columns always differ
        model_b = st.selectbox("Model B", others, index=0, format_func=model_label, key="model_b")

        st.header("Entity cache")
        st.caption("A follow-up replaces only the slot it names; an out-of-scope question leaves this as it is.")
        st.dataframe(pd.DataFrame(cache_rows(st.session_state["chat"])), hide_index=True, width="stretch")
        st.button("New conversation", on_click=new_conversation)

        st.header("Status")
        if database_up():
            st.success("Knowledge graph (Neo4j): connected")
        else:
            st.error("Knowledge graph (Neo4j): not reachable")
        if os.path.exists(LOG_PATH):
            # A function, so the log file is read only when the button is clicked, not on every rerun.
            st.download_button("Download the turn log", read_log, file_name="turns.jsonl", on_click="ignore")
        st.caption("Every turn is logged to logs/turns.jsonl.")
    return model_a, model_b


# ---------------------------------------------------------------- chat view

def draw_answers(turn):
    """The two models' answers side by side, each labelled with its model id (brief 3.b, 5.2)."""
    columns = st.columns(2)
    for column, result in zip(columns, turn["answers"]):
        with column:
            st.markdown("**" + result["model_id"] + "**")
            if result["error"]:
                st.error(result["error"])  # only ever "API connection error" (brief 3.a)
            # Each line stays its own line (Markdown would join a "Scope:" line to the list above it).
            st.markdown(plain(result["answer"]).replace("\n", "\n\n"))
            st.caption(f"{result['latency_s']:.2f} s · {result['input_tokens']} tokens in · "
                       f"{result['output_tokens']} tokens out")


def draw_trace(trace, turn):
    """The retrieval trace (brief 5.3): intent and entities, the subgraph or the value, Cypher, parameters, rows."""
    st.markdown("**Intent:** `" + str(trace["intent"]) + "` (classifier: " + str(trace["method"]) + ")")
    st.markdown("**Entities** (from this message, reused from the cache, or built from both)")
    st.dataframe(pd.DataFrame(trace["entities"]), hide_index=True)
    if trace["graph"] is not None:
        st.markdown("**Subgraph** (the podium: race, circuit, season, results, drivers and teams)")
        st.graphviz_chart(trace["graph"]["dot"])
        left, right = st.columns(2)
        with left:
            st.markdown("Nodes")
            st.dataframe(pd.DataFrame(trace["graph"]["nodes"]), hide_index=True)
        with right:
            st.markdown("Edges")
            st.dataframe(pd.DataFrame(trace["graph"]["edges"]), hide_index=True)
        st.markdown("**Relationship statements**")
        st.code("\n".join(trace["graph"]["statements"]), language=None)
        st.markdown("**Raw results** (the rows the template returned)")
        st.dataframe(pd.DataFrame(table_rows(trace["rows"])), hide_index=True)
    elif len(trace["rows"]) > 0:
        st.markdown("**Result** (not a graph, so the value itself: the rows the template returned)")
        st.dataframe(pd.DataFrame(table_rows(trace["value"])), hide_index=True)
    st.markdown("**Scope of the figures:** " + str(trace["scope"]))
    st.markdown("**Cypher** (template `" + str(trace["template"]) + "`)")
    st.code(str(trace["cypher"]).strip(), language="sql")
    st.markdown("**Parameters**")
    st.json(trace["params"])
    if len(turn["answers"]) > 0:
        st.markdown("**Prompt sent to both models**")
        st.code(turn["answers"][0]["prompt"], language=None, height=300, wrap_lines=True)


def draw_turn(turn, waiting):
    """One turn of the thread: the user's message, then the reply (and its trace for an in-domain answer)."""
    with st.chat_message("user"):
        st.markdown(plain(turn["message"]))
    with st.chat_message("assistant"):
        if turn["kind"] == "answer":
            draw_answers(turn)
        else:
            st.markdown(plain(turn["text"]))
        if turn["kind"] == "clarify" and turn["candidates"] and waiting:
            with st.container(horizontal=True):
                for index, candidate in enumerate(turn["candidates"]):
                    st.button(candidate_text(candidate), key=f"pick_{turn['id']}_{index}", on_click=queue_message,
                              args=(candidate["name"],))
        trace = trace_view(turn)  # None for a refusal: no trace (brief 5.4)
        if trace is not None:
            with st.expander("Retrieval trace"):
                draw_trace(trace, turn)


def chat_view(model_a, model_b):
    chat = st.session_state["chat"]
    for index, turn in enumerate(chat["history"]):
        last = index == len(chat["history"]) - 1
        draw_turn(turn, waiting=last and chat["pending"] is not None)
    typed = st.chat_input("Ask about Formula 1, 1950-2024 (e.g. Who won the 2019 German Grand Prix?)")
    message = typed or st.session_state.pop("queued", None)
    if not message:
        return
    with st.chat_message("user"):
        st.markdown(plain(message))
    with st.chat_message("assistant"):
        with st.spinner("Classifying, retrieving from the graph and asking the two models ..."):
            turn = run_turn(chat, message, model_a, model_b)
    append_log(turn_records(turn, st.session_state["session_id"]))
    if turn["kind"] == "prediction":
        # Brief 4.a: the podium-prediction intent opens the prediction view with the fields filled in.
        load_form(form_from_chat(turn["prediction"]))
        st.session_state["outcome"] = None
        st.session_state["view"] = "Prediction"
    st.rerun()


# ---------------------------------------------------------------- prediction view

def load_form(form):
    """Show this form: its values are written into the inputs before they are drawn in the next run."""
    st.session_state["form"] = form
    st.session_state["form_values"] = dict(form["values"])
    st.session_state["load_form"] = True


def start_manual_entry():
    load_form(blank_form())
    st.session_state["outcome"] = None


def fill_blanks():
    # The filled values become the form's starting point, so they are shown as defaults (gray).
    load_form(fill_medians(st.session_state["form"], current_values()))


def current_values():
    """The values now on the form (the widgets keep them in the session state under their keys)."""
    values = {}
    for feature in feature_names():
        values[feature] = st.session_state.get(widget_key(feature), st.session_state["form_values"][feature])
    return values


def draw_feature_inputs(form):
    """The 19 inputs. Defaults (not typed by the user) are gray; the limits are in the help text, and an
    out-of-range value is refused on Predict with a message instead of being clamped by the widget."""
    reload = st.session_state.pop("load_form", False)
    for feature in feature_names():
        if reload or widget_key(feature) not in st.session_state:
            st.session_state[widget_key(feature)] = st.session_state["form_values"][feature]
    sources = current_sources(form, current_values())
    css = gray_css(gray_features(sources))
    if css != "":
        st.html(css)
    specs = load_specs()
    columns = st.columns(3)
    for index, feature in enumerate(feature_names()):
        # Places and flags are whole numbers; fractions are shown with 3 decimals (the stored value is not rounded).
        step = 1.0
        shown = "%g"
        if specs[feature]["kind"] == "float":
            step = 0.01
            shown = "%.3f"
        with columns[index % 3]:
            st.number_input(field_label(feature), key=widget_key(feature), help=field_help(feature), step=step,
                            format=shown, placeholder="required")
            if sources[feature] == "table":
                st.caption("default: this driver's pre-race value")
            elif sources[feature] == "median":
                st.caption("default: training median")
    st.session_state["form_values"] = current_values()


def shap_png(local):
    """Member 2's SHAP bar chart as PNG bytes."""
    buffer = io.BytesIO()
    shap_plot(local).savefig(buffer, format="png", dpi=150)
    return buffer.getvalue()


def draw_outcome(outcome):
    """The prediction (brief 4.b, 5): probability, class, actual finish, then SHAP beside the explanation."""
    if len(outcome["problems"]) > 0:
        st.error("This row is refused, so no probability is given:\n\n"
                 + "\n".join("- " + problem for problem in outcome["problems"]))
        return
    result = outcome["result"]
    first, second, third = st.columns(3)
    first.metric("Podium probability", f"{result['probability']:.1%}")
    second.metric("Predicted class", "Podium" if result["podium"] else "Not podium",
                  help=f"Podium when the probability is at least {result['threshold']:.1%}, the threshold chosen "
                       "in Milestone 1.")
    third.metric("Actual finish", finish_text(result))
    left, right = st.columns(2)
    with left:
        st.markdown("**What the model relied on (SHAP, computed live)**")
        st.image(outcome["shap_png"], width="stretch")
    with right:
        explanation = outcome["explanation"]
        st.markdown("**Explanation** (" + str(explanation["model"]) + ")")
        if explanation["error"]:
            st.error(explanation["error"])  # only "API connection error"; the text below is read from the numbers
        st.markdown(plain(explanation["text"]))
        if outcome["facts_note"]:
            st.caption(outcome["facts_note"])
    with st.expander("LIME weights (a local approximation, for comparison)"):
        st.dataframe(pd.DataFrame(outcome["local"]["lime"]), hide_index=True)
    with st.expander("Facts from the knowledge graph (races before this one)"):
        if len(outcome["facts"]) == 0:
            st.write("None used.")
        for fact in outcome["facts"]:
            st.markdown("`" + fact["template"] + "`: " + fact["scope"])
            st.dataframe(pd.DataFrame(table_rows(fact["rows"])), hide_index=True)
    with st.expander("Explanation prompt"):
        st.code(explanation["prompt"], language=None, wrap_lines=True)


def prediction_view():
    st.button("Start a manual entry", on_click=start_manual_entry)
    form = st.session_state["form"]
    if form is None:
        st.info("Ask the chat for a prediction, e.g. \"Predict Norris at the 2024 Miami Grand Prix starting from "
                "P5\", or start a manual entry.")
        return
    if form["mode"] == "chat":
        st.subheader(form["driver_name"] + ", " + form["race_name"])
        st.caption("Filled in from the chat. Values in gray are defaults you did not give (this driver's pre-race "
                   "data, or the training median); every value can be edited before you press Predict.")
    else:
        st.subheader("Manual entry")
        st.caption("Enter the 19 pre-race features. A missing or out-of-range value is refused with a message.")
    draw_feature_inputs(form)
    st.button("Fill the blanks with training medians", on_click=fill_blanks)
    if st.button("Predict", type="primary"):
        values = current_values()
        sources = current_sources(form, values)
        with st.spinner("Scoring with the saved Milestone 1 model, computing SHAP and LIME, writing the explanation"):
            outcome = run_prediction(values, form, sources)  # needs no database: graph facts are optional
        if len(outcome["problems"]) == 0:
            outcome["shap_png"] = shap_png(outcome["local"])  # drawn once, not again on every rerun
        st.session_state["outcome"] = outcome
        st.session_state["outcome_values"] = values
        append_log([prediction_record(form, values, sources, outcome, st.session_state["session_id"])])
    outcome = st.session_state["outcome"]
    if outcome is not None:
        if st.session_state.get("outcome_values") != current_values():
            st.info("The values have changed since this prediction: press Predict again to update it.")
        draw_outcome(outcome)


# ---------------------------------------------------------------- the page

def main():
    st.set_page_config(page_title="F1 Graph-RAG assistant", layout="wide")
    start_session()
    if database_up():  # when it is down, the sidebar says so instead of waiting for it on every rerun
        warm_up()
    model_a, model_b = sidebar()
    st.title("Formula 1 Graph-RAG assistant")
    st.caption("Answers come only from the Milestone 2 knowledge graph (1950-2024); predictions from the saved "
               "Milestone 1 model.")
    view_buttons()
    if st.session_state["view"] == "Prediction":
        prediction_view()
    else:
        chat_view(model_a, model_b)


main()
