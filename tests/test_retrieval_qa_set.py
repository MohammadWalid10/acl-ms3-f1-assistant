"""The question-answering test set (brief section 6) is complete and agrees with the template router.

No Neo4j needed: these tests only read eval/qa_test_set.csv and use the routing in retrieval/.
"""
from eval.qa_gold import entities_of, load_items
from retrieval.retrieve import retrieve
from retrieval.templates import INTENT_TEMPLATES, RACE_AT_CIRCUIT_IN_YEAR

ITEMS = load_items()


def routed_template(item):
    """The template retrieve() picks for an item, with a fake database (a race lookup finds one race)."""
    def fake_run(cypher, params):
        if cypher == RACE_AT_CIRCUIT_IN_YEAR:
            return [{"race_id": 1, "race_name": "a race"}]
        return [{"row": 1}]

    def fake_graph(cypher, params):
        return {"nodes": [], "edges": []}
    return retrieve(item["intent"], entities_of(item), run=fake_run, run_graph_query=fake_graph)["template"]


def test_at_least_30_items():
    assert len(ITEMS) >= 30


def test_every_retrieval_intent_has_4_questions():
    for intent in INTENT_TEMPLATES:
        normal = [item for item in ITEMS if item["intent"] == intent and item["kind"] == "normal"]
        assert len(normal) >= 4, f"{intent} has {len(normal)} normal questions"


def test_every_kind_the_brief_asks_for_is_there():
    kinds = set()
    for item in ITEMS:
        kinds.add(item["kind"])
    for kind in ["normal", "ambiguous", "follow_up", "out_of_scope", "empty", "prediction"]:
        assert kind in kinds, f"no '{kind}' item"


def test_ids_are_unique_and_follow_ups_point_back():
    seen = []
    for item in ITEMS:
        assert item["id"] not in seen
        if item["follows"] != "":
            assert item["follows"] in seen, f"{item['id']} follows an item that is not before it"
        seen.append(item["id"])


def test_each_item_routes_to_its_expected_template():
    for item in ITEMS:
        if item["template"] == "":
            continue
        chosen = routed_template(item)
        assert chosen == item["template"], f"{item['id']}: retrieve picks {chosen}, set says {item['template']}"


def test_non_retrieval_items_have_no_template():
    for item in ITEMS:
        if item["kind"] in ["out_of_scope", "ambiguous", "prediction"]:
            assert item["template"] == "", f"{item['id']} should not name a template"


def test_entities_are_read_as_integers():
    item = [item for item in ITEMS if item["id"] == "h2h-1"][0]
    entities = entities_of(item)
    assert entities["drivers"] == [{"id": 846, "name": ""}, {"id": 817, "name": ""}]
    assert entities["constructor"] == {"id": 1, "name": ""}
