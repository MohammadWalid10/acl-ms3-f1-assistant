"""Tests for app/trace.py: what the retrieval trace shows (brief 5.3) and that a refusal shows none (5.4)."""
from app.session import new_turn
from app.trace import edge_table, entity_rows, graph_to_dot, node_table, statements, trace_view

GRAPH = {"nodes": [{"key": "Driver:9201", "label": "Driver", "name": "Lewis Hamilton", "properties": {}},
                   {"key": "Race:9001", "label": "Race", "name": "2019 German Grand Prix", "properties": {}},
                   {"key": "Result:9501", "label": "Result", "name": "P1", "properties": {}}],
         "edges": [{"source": "Result:9501", "target": "Driver:9201", "type": "BY_DRIVER",
                    "statement": "(Result P1)-[:BY_DRIVER]->(Driver Lewis Hamilton)"},
                   {"source": "Result:9501", "target": "Race:9001", "type": "FOR_RACE",
                    "statement": "(Result P1)-[:FOR_RACE]->(Race 2019 German Grand Prix)"}]}
ROWS = [{"race": "2019 German Grand Prix", "finish": 1, "driver": "Lewis Hamilton"}]


def turn_with(kind, graph=None):
    turn = new_turn(1, "Who won the 2019 German Grand Prix?")
    turn.update({"kind": kind, "intent": "race_result", "method": "llm",
                 "entities": {"race": {"id": 9001, "name": "German Grand Prix", "year": 2019}, "season": 2019},
                 "from_cache": ["season"],
                 "retrieval": {"template": "race_classification", "cypher": "MATCH (race:Race {raceId: $race_id}) ...",
                               "params": {"race_id": 9001}, "rows": ROWS, "scope": "The top 10.", "graph": graph,
                               "missing": None}})
    return turn


def test_refusal_has_no_trace():
    for kind in ["refusal", "rephrase", "clarify", "no_race", "prediction", "db_down"]:
        assert trace_view(turn_with(kind)) is None


def test_graph_trace_has_drawing_tables_and_statements():
    trace = trace_view(turn_with("answer", GRAPH))
    assert trace["intent"] == "race_result" and trace["template"] == "race_classification"
    assert trace["params"] == {"race_id": 9001} and trace["rows"] == ROWS
    graph = trace["graph"]
    assert graph["dot"].count("->") == 2
    assert "BY_DRIVER" in graph["dot"] and "FOR_RACE" in graph["dot"]
    assert graph["nodes"] == node_table(GRAPH) and len(graph["nodes"]) == 3
    assert graph["edges"] == edge_table(GRAPH) and len(graph["edges"]) == 2
    assert graph["statements"] == ["(Result P1)-[:BY_DRIVER]->(Driver Lewis Hamilton)",
                                   "(Result P1)-[:FOR_RACE]->(Race 2019 German Grand Prix)"]
    assert edge_table(GRAPH)[0] == {"source": "Result:9501", "type": "BY_DRIVER", "target": "Driver:9201"}
    assert trace["value"] is None


def test_quotes_in_names_are_escaped_in_dot():
    graph = {"nodes": [{"key": "Driver:1", "label": "Driver", "name": 'Max "Mad Max" V', "properties": {}}],
             "edges": []}
    assert '\\"Mad Max\\"' in graph_to_dot(graph)


def test_non_graphical_trace_shows_the_value():
    trace = trace_view(turn_with("answer"))
    assert trace["graph"] is None
    assert trace["value"] == ROWS


def test_no_data_still_shows_the_query():
    turn = turn_with("no_data")
    turn["retrieval"]["rows"] = []
    trace = trace_view(turn)
    assert trace["cypher"].startswith("MATCH") and trace["rows"] == []


def test_entity_rows_mark_cached_slots():
    rows = entity_rows(turn_with("answer"))
    assert rows == [{"slot": "race", "value": "2019 German Grand Prix (9001)", "from": "this message"},
                    {"slot": "season", "value": "2019", "from": "cache"}]


def test_entity_rows_mark_slots_built_from_the_cache_and_the_message():
    # "And in 2018?" after the 2019 German Grand Prix: the race is the cached circuit plus this message's year.
    turn = turn_with("answer")
    turn["from_cache"] = []
    turn["from_both"] = ["race"]
    assert entity_rows(turn)[0] == {"slot": "race", "value": "2019 German Grand Prix (9001)",
                                    "from": "cache and this message"}


def test_statements_are_copied_from_the_edges():
    assert statements(GRAPH) == [edge["statement"] for edge in GRAPH["edges"]]


def test_table_rows_turn_lists_into_text():
    from app.trace import table_rows
    rows = [{"circuit": "Circuit de Monaco", "top_winners": [{"driver": "Ayrton Senna", "wins": 6}], "races": 70}]
    assert table_rows(rows) == [{"circuit": "Circuit de Monaco",
                                 "top_winners": '[{"driver": "Ayrton Senna", "wins": 6}]', "races": 70}]
