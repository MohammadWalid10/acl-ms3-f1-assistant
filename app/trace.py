"""trace.py - what the retrieval trace shows for an in-domain answer (brief 5.3).

    trace = trace_view(turn)
    trace == {"intent": "race_result", "method": "llm",
              "entities": [{"slot": "race", "value": "2019 German Grand Prix (1020)", "from": "this message"}],
              "template": "race_classification", "cypher": "MATCH ...", "params": {"race_id": 1020},
              "rows": [...], "scope": "...",
              "graph": {"dot": "digraph {...}", "nodes": [...], "edges": [...], "statements": [...]},  # or None
              "value": None}   # the rows, when the result is not a graph (a count, a maximum, an average)

A refusal, a clarifying question, a prediction and a database failure have no trace: trace_view gives None
(brief 5.4: "an out-of-domain refusal with no retrieval trace").
"""
import json

from app.session import SLOTS, slot_text
from llm.contract import jsonable

# One fill colour per node label in the drawing, so the kinds of node can be told apart at a glance.
LABEL_COLOURS = {"Race": "#dbe8f6", "Result": "#f3f3f3", "Driver": "#fde2c8", "Constructor": "#d9f0d9",
                 "Circuit": "#efe0f5", "Season": "#fff4c2", "Status": "#f6d6d6", "Qualifying": "#e3e3e3",
                 "PitStop": "#e3e3e3"}

# Only these turns ran a template; every other kind has no trace.
TRACED_KINDS = ["answer", "no_data"]


def dot_text(text):
    """Text made safe inside a double-quoted DOT string."""
    return str(text).replace("\\", "\\\\").replace('"', '\\"')


def graph_to_dot(graph):
    """The subgraph in Graphviz's DOT language, which st.graphviz_chart draws: one box per node (its label
    and name), one arrow per relationship in its MS2 direction, labelled with its type."""
    lines = ["digraph {", "  rankdir=LR;",
             '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
             '  edge [fontname="Helvetica", fontsize=9];']
    for node in graph["nodes"]:
        colour = LABEL_COLOURS.get(node["label"], "#ffffff")
        label = dot_text(node["label"]) + "\\n" + dot_text(node["name"])
        lines.append('  "' + dot_text(node["key"]) + '" [label="' + label + '", fillcolor="' + colour + '"];')
    for edge in graph["edges"]:
        lines.append('  "' + dot_text(edge["source"]) + '" -> "' + dot_text(edge["target"]) + '" [label="'
                     + dot_text(edge["type"]) + '"];')
    lines.append("}")
    return "\n".join(lines)


def node_table(graph):
    return [{"key": node["key"], "label": node["label"], "name": node["name"]} for node in graph["nodes"]]


def edge_table(graph):
    return [{"source": edge["source"], "type": edge["type"], "target": edge["target"]} for edge in graph["edges"]]


def table_rows(rows):
    """Rows ready for a table on screen: a list or dict inside a cell is written out as JSON text, because a
    table column cannot hold nested values (the raw rows are shown unchanged as JSON below the table)."""
    shown = []
    for row in jsonable(rows):
        cells = {}
        for column, value in row.items():
            if isinstance(value, (list, dict)):
                cells[column] = json.dumps(value, ensure_ascii=False)
            else:
                cells[column] = value
        shown.append(cells)
    return shown


def statements(graph):
    """The relationship statements, e.g. "(Result P1)-[:BY_DRIVER]->(Driver Max Verstappen)"."""
    return [edge["statement"] for edge in graph["edges"]]


def entity_rows(turn):
    """The entities the query used, and whether each came from this message, from the cache, or from both (so
    a follow-up such as "And in 2020?" visibly reuses the cached driver, and "And in 2018?" after a race shows
    the 2018 race as the cached circuit plus this message's year)."""
    rows = []
    for slot in SLOTS:
        if slot in turn["entities"]:
            source = "this message"
            if slot in turn["from_cache"]:
                source = "cache"
            if slot in turn["from_both"]:
                source = "cache and this message"
            rows.append({"slot": slot, "value": slot_text(slot, turn["entities"][slot]), "from": source})
    return rows


def trace_view(turn):
    """Everything the trace shows for one turn, or None when the turn ran no template."""
    if turn["kind"] not in TRACED_KINDS:
        return None
    retrieval = turn["retrieval"]
    rows = jsonable(retrieval["rows"])
    trace = {"intent": turn["intent"], "method": turn["method"], "entities": entity_rows(turn),
             "template": retrieval["template"], "cypher": retrieval["cypher"],
             "params": jsonable(retrieval["params"]), "rows": rows, "scope": retrieval["scope"],
             "graph": None, "value": None}
    graph = retrieval.get("graph")
    if graph is not None:
        trace["graph"] = {"dot": graph_to_dot(graph), "nodes": node_table(graph), "edges": edge_table(graph),
                          "statements": statements(graph)}
    else:
        trace["value"] = rows  # not graphical: the value itself (brief 5.3)
    return trace
