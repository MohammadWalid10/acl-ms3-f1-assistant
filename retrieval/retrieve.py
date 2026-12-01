"""retrieve.py - runs the Cypher templates on the Milestone 2 graph (brief sections 2.b and 5.3).

Input (from the entity extractor, Member 1): a dict holding only the entities the message named, e.g.
    {"drivers": [{"id": 1, "name": "Lewis Hamilton"}], "circuit": {"id": 9, "name": "Silverstone Circuit"},
     "year_to": 2019}
Output (to the answer prompt and the app, Members 3 and 4):
    retrieve("driver_performance", entities) ->
    {"template": "driver_record",
     "cypher": "<the template text>",
     "params": {"driver_id": 1, "year_from": None, "year_to": 2019, "circuit_id": 9},
     "rows": [{"driver": "Lewis Hamilton", "starts": 13, "wins": 6, ...}],   # [] -> EMPTY_MESSAGE, no LLM call
     "scope": "Grand Prix results 1950-2024 ...",
     "graph": None,          # or {"nodes": [...], "edges": [...]} for a graphical template
     "missing": None}        # or what to ask the user for, when no template could run

The connection settings come from config.txt through shared.config.load_config(); nothing here prints them.
"""
import neo4j
from neo4j import GraphDatabase, RoutingControl

from retrieval.templates import (DRIVER_NAME_BY_ID, INTENT_TEMPLATES, PARAMETERS, RACE_AT_CIRCUIT_IN_YEAR,
                                 RACE_NAME_BY_ID, TEMPLATES)
from shared.config import load_config

# Brief 2.b: when a template returns no rows, the user gets this and the LLM is not called.
EMPTY_MESSAGE = "The knowledge graph has no data for that question."

# What to ask the user for when an intent's required entities are missing.
MISSING_TEXT = {
    "driver_performance": "a driver",
    "constructor_performance": "a team",
    "head_to_head": "two drivers",
    "race_result": "a race (Grand Prix and year)",
    "circuit_info": "a circuit",
    "qualifying_grid": "a race (Grand Prix and year) or a driver",
    "pit_stops": "a race (Grand Prix and year) or a team",
    "season_history": "a season, or two seasons to compare",
    "retirements": "a driver or a team",
}

# The property that identifies a node of each label, and so names it in the subgraph.
ID_PROPERTY = {"Driver": "driverId", "Constructor": "constructorId", "Circuit": "circuitId", "Race": "raceId",
               "Season": "year", "Result": "resultId", "Status": "statusId", "Qualifying": "qualifyId",
               "PitStop": "eventId"}

# One driver (a pool of connections) for the whole app, created on first use and then reused.
CONNECTION = {"driver": None, "database": None}


def get_driver():
    if CONNECTION["driver"] is None:
        config = load_config()
        # Give up after a few seconds when the database is down, instead of the driver's default 30 s of retries.
        CONNECTION["driver"] = GraphDatabase.driver(config["NEO4J_URI"],
                                                    auth=(config["NEO4J_USERNAME"], config["NEO4J_PASSWORD"]),
                                                    connection_timeout=10, max_transaction_retry_time=5)
        CONNECTION["database"] = config.get("NEO4J_DATABASE")  # None means the server's default database
    return CONNECTION["driver"]


def run_query(cypher, params):
    """Run one query in a read transaction and return its rows as plain dicts {column: value}."""
    driver = get_driver()
    records, _, _ = driver.execute_query(cypher, params, routing_=RoutingControl.READ,
                                         database_=CONNECTION["database"])
    rows = []
    for record in records:
        rows.append(record.data())
    return rows


def is_reachable():
    """True when the graph answers a trivial query (the live tests skip, and the app can warn, when it is not)."""
    try:
        run_query("RETURN 1 AS ok", {})
        return True
    except Exception:
        return False


def driver_name_of(driver_id):
    """'Ayrton Senna' for 102, or None when there is no such driver (for headings and the explanation prompt)."""
    rows = run_query(DRIVER_NAME_BY_ID, {"driver_id": int(driver_id)})
    if len(rows) == 0:
        return None
    return rows[0]["name"]


def race_name_of(race_id):
    """'1990 United States Grand Prix' for 321, or None when there is no such race."""
    rows = run_query(RACE_NAME_BY_ID, {"race_id": int(race_id)})
    if len(rows) == 0:
        return None
    return rows[0]["name"]


def node_name(label, properties):
    """A short readable name for a node, used in the drawing and the relationship statements."""
    if label == "Driver":
        return properties["forename"] + " " + properties["surname"]
    if label == "Constructor":
        return properties["constructor_name"]
    if label == "Circuit":
        return properties["circuit_name"]
    if label == "Race":
        return str(properties["year"]) + " " + properties["name"]
    if label == "Result":
        return "P" + str(properties["positionOrder"])
    return str(properties[ID_PROPERTY[label]])


def node_to_dict(node):
    label = list(node.labels)[0]  # every node of the Milestone 2 graph has exactly one label
    properties = {}
    for key, value in node.items():
        if isinstance(value, (bool, int, float, str)):
            properties[key] = value
        else:
            properties[key] = str(value)  # Neo4j dates become "2019-07-28"
    key = label + ":" + str(properties[ID_PROPERTY[label]])
    return {"key": key, "label": label, "name": node_name(label, properties), "properties": properties}


def run_graph(cypher, params):
    """Run a subgraph query and return its nodes and edges as plain dicts, with each edge's direction."""
    driver = get_driver()
    graph = driver.execute_query(cypher, params, routing_=RoutingControl.READ, database_=CONNECTION["database"],
                                 result_transformer_=neo4j.Result.graph)
    nodes_by_element = {}
    for node in graph.nodes:
        nodes_by_element[node.element_id] = node_to_dict(node)
    edges = []
    for relationship in graph.relationships:
        start = nodes_by_element[relationship.start_node.element_id]
        end = nodes_by_element[relationship.end_node.element_id]
        statement = "(" + start["label"] + " " + start["name"] + ")-[:" + relationship.type + "]->(" \
                    + end["label"] + " " + end["name"] + ")"
        edges.append({"source": start["key"], "target": end["key"], "type": relationship.type,
                      "statement": statement})
    # The driver returns nodes in no fixed order; sorting keeps the drawing and the tables stable.
    nodes = sorted(nodes_by_element.values(), key=lambda item: item["key"])
    edges = sorted(edges, key=lambda item: (item["source"], item["type"], item["target"]))
    return {"nodes": nodes, "edges": edges}


def to_params(entities):
    """Turn the extracted entities into the Cypher parameters. Only ids and years are kept, never names."""
    params = {}
    for name in PARAMETERS:
        params[name] = None
    drivers = entities.get("drivers") or []
    if len(drivers) >= 1:
        params["driver_id"] = drivers[0]["id"]
    if len(drivers) >= 2:
        params["driver_2_id"] = drivers[1]["id"]
    if entities.get("constructor") is not None:
        params["constructor_id"] = entities["constructor"]["id"]
    if entities.get("circuit") is not None:
        params["circuit_id"] = entities["circuit"]["id"]
    if entities.get("race") is not None:
        params["race_id"] = entities["race"]["id"]
    params["season"] = entities.get("season")
    params["year_from"] = entities.get("year_from")
    params["year_to"] = entities.get("year_to")
    # Ids and years go to Cypher as integers: the text "1" would match no driverId and look like "no data".
    for name in PARAMETERS:
        if params[name] is not None:
            params[name] = int(params[name])
    # A single season is also a one-year range, so most templates need only the range filter ...
    if params["season"] is not None and params["year_from"] is None and params["year_to"] is None:
        params["year_from"] = params["season"]
        params["year_to"] = params["season"]
    # ... and a one-year range is also a season, so "in 2021" works whichever way it arrives.
    if params["season"] is None and params["year_from"] is not None and params["year_from"] == params["year_to"]:
        params["season"] = params["year_from"]
    return params


def template_ready(name, params):
    """True when every parameter the template needs is present (not None)."""
    for needed in TEMPLATES[name]["needs"]:
        if params[needed] is None:
            return False
    return True


def choose_template(intent, params):
    """The first template of the intent whose required parameters are all present, or None."""
    for name in INTENT_TEMPLATES[intent]:
        if template_ready(name, params):
            return name
    return None


def run_template(name, all_params, run=run_query, run_graph_query=run_graph):
    """Run one template by name and return the trace and the rows (the retrieve() shape, missing = None).

    run and run_graph_query are the functions that talk to Neo4j; tests pass fakes instead.
    """
    template = TEMPLATES[name]
    # Send (and show in the trace) only the parameters this template uses.
    params = {}
    for parameter in template["needs"] + template["optional"]:
        params[parameter] = all_params[parameter]
    rows = run(template["cypher"], params)
    graph = None
    # Draw the subgraph only when the template has one and there is data to draw.
    if template["graph_cypher"] is not None and len(rows) > 0:
        graph = run_graph_query(template["graph_cypher"], params)
    return {"template": name, "cypher": template["cypher"], "params": params, "rows": rows,
            "scope": template["scope"], "graph": graph, "missing": None}


def needs_race_from_circuit(intent, params):
    """True when a circuit and one year are given, no race is, and one of the intent's templates needs a race."""
    if params["race_id"] is not None or params["circuit_id"] is None:
        return False
    if params["year_from"] is None or params["year_from"] != params["year_to"]:
        return False
    for name in INTENT_TEMPLATES[intent]:
        if "race_id" in TEMPLATES[name]["needs"]:
            return True
    return False


def nothing_ran(missing):
    """The retrieve() shape when no template can run: `missing` says what to ask the user."""
    return {"template": None, "cypher": None, "params": {}, "rows": [], "scope": None, "graph": None,
            "missing": missing}


def retrieve(intent, entities, run=run_query, run_graph_query=run_graph):
    """Pick the template for this intent and these entities, run it, and return the trace and the rows."""
    if intent not in INTENT_TEMPLATES:
        raise ValueError("intent '" + intent + "' has no Cypher template: route it before calling retrieve")
    all_params = to_params(entities)

    # "At Monza in 2021" names a race by its circuit and year: find that race's id.
    if needs_race_from_circuit(intent, all_params):
        races = run(RACE_AT_CIRCUIT_IN_YEAR, {"circuit_id": all_params["circuit_id"],
                                              "year": all_params["year_from"]})
        if len(races) == 1:
            all_params["race_id"] = races[0]["race_id"]
        if len(races) > 1:
            names = []
            for race in races:
                names.append(race["race_name"])
            return nothing_ran("which race: " + " or ".join(names))

    name = choose_template(intent, all_params)
    if name is None:
        # Nothing can run without the missing entity: say what to ask the user for.
        return nothing_ran(MISSING_TEXT[intent])
    return run_template(name, all_params, run, run_graph_query)
