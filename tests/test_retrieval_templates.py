"""Static checks on every Cypher template (brief 2.b). No Neo4j needed.

Each test names the rule from the brief it protects:
- parameters only, never user text  -> every $name is a known parameter of that template;
- named columns                     -> every item of the final RETURN has "AS name";
- small context for the LLM         -> the template ends with LIMIT or its final RETURN aggregates;
- coverage of the question types    -> every retrieval intent has templates; the brief's counts hold.
"""
import re

from retrieval.retrieve import MISSING_TEXT
from retrieval.templates import FACT_TEMPLATES, INTENT_TEMPLATES, PARAMETERS, TEMPLATES

RETRIEVAL_INTENTS = ["driver_performance", "constructor_performance", "head_to_head", "race_result",
                     "circuit_info", "qualifying_grid", "pit_stops", "season_history", "retirements"]
AGGREGATIONS = ["count(", "sum(", "avg(", "min(", "max(", "collect("]
# Parameters that name an entity (a season or year range only narrows the period).
ENTITY_PARAMETERS = ["driver_id", "driver_2_id", "constructor_id", "circuit_id", "race_id"]


def all_queries(template):
    """The row query and, for graphical templates, the subgraph query."""
    queries = [template["cypher"]]
    if template["graph_cypher"] is not None:
        queries.append(template["graph_cypher"])
    return queries


def final_return(cypher):
    """The text of the last RETURN clause (after the last UNION part), without ORDER BY / LIMIT."""
    last_part = cypher.split("UNION ALL")[-1]
    text = last_part[last_part.rindex("RETURN") + len("RETURN"):]
    for keyword in ["ORDER BY", "LIMIT"]:
        if keyword in text:
            text = text[:text.index(keyword)]
    return text


def top_level_items(text):
    """Split a RETURN list at commas that are not inside (), [] or {}."""
    items = []
    depth = 0
    current = ""
    for char in text:
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        if char == "," and depth == 0:
            items.append(current.strip())
            current = ""
        else:
            current += char
    items.append(current.strip())
    return items


def unknown_parameters(template):
    """The $names a template uses that are not in PARAMETERS or not declared in its needs or optional."""
    allowed = template["needs"] + template["optional"]
    unknown = []
    for query in all_queries(template):
        for parameter in re.findall(r"\$(\w+)", query):
            if parameter not in PARAMETERS or parameter not in allowed:
                unknown.append(parameter)
    return unknown


def test_every_parameter_is_known():
    for name, template in TEMPLATES.items():
        assert unknown_parameters(template) == [], f"{name} uses an undeclared parameter"
        for parameter in template["needs"]:
            assert "$" + parameter in template["cypher"], f"{name}: needs {parameter} but never uses it"


def test_every_template_ends_with_limit_or_aggregation():
    for name, template in TEMPLATES.items():
        for query in all_queries(template):
            ends_with_limit = re.search(r"LIMIT \d+\s*$", query) is not None
            aggregates = any(word in final_return(query) for word in AGGREGATIONS)
            assert ends_with_limit or aggregates, f"{name}: no LIMIT and no aggregation at the end"


def test_every_column_is_named():
    for name, template in TEMPLATES.items():
        for part in template["cypher"].split("UNION ALL"):
            for item in top_level_items(final_return(part)):
                # "expression AS name", or a variable carried from WITH (its name is the column name)
                named = " AS " in item or re.fullmatch(r"\w+", item) is not None
                assert named, f"{name}: column '{item}' has no name"


def test_every_template_has_a_scope_note():
    for name, template in TEMPLATES.items():
        assert len(template["scope"]) > 20, f"{name}: scope note missing"


def test_every_intent_has_templates():
    assert sorted(INTENT_TEMPLATES) == sorted(RETRIEVAL_INTENTS)
    listed = []
    for intent, names in INTENT_TEMPLATES.items():
        assert len(names) >= 1
        for name in names:
            assert TEMPLATES[name]["intent"] == intent
            listed.append(name)
    assert sorted(listed + FACT_TEMPLATES) == sorted(TEMPLATES), "every template is listed exactly once"
    for name in FACT_TEMPLATES:
        assert TEMPLATES[name]["intent"] == "podium_prediction"
    assert sorted(MISSING_TEXT) == sorted(RETRIEVAL_INTENTS), "every intent says what to ask for"


def test_brief_counts_hold():
    """Brief 2.a: at least 3 types cross two or more hops, at least 2 take more than one entity."""
    multi_hop_intents = set()
    multi_entity_intents = set()
    for intent, names in INTENT_TEMPLATES.items():
        for name in names:
            template = TEMPLATES[name]
            if template["hops"] >= 2:
                multi_hop_intents.add(intent)
            entities = 0
            for parameter in template["needs"] + template["optional"]:
                if parameter in ENTITY_PARAMETERS:
                    entities += 1
            if entities >= 2:
                multi_entity_intents.add(intent)
    assert len(multi_hop_intents) >= 3
    assert len(multi_entity_intents) >= 2


def test_undeclared_parameter_is_caught():
    """The parameter check itself works: a template using an undeclared $name fails it."""
    bad = {"needs": ["driver_id"], "optional": [], "graph_cypher": None,
           "cypher": "MATCH (d:Driver {driverId: $driver_id}) WHERE d.surname = $surname "
                     "RETURN d.surname AS surname LIMIT 1"}
    assert unknown_parameters(bad) == ["surname"]
