"""The session rules on the live graph: Member 1's real entity extractor and Member 2's real templates.

Only the intent classifier is a fake (a dict), so no API call is made; every entity and every row comes from
Neo4j. Names are checked through the graph (driver_name_of, race_name_of), never ids typed from memory.
These tests skip, with the reason shown, when Neo4j is not reachable.
"""
import pytest

from app.session import new_session, understand
from retrieval.retrieve import driver_name_of, is_reachable, race_name_of

pytestmark = pytest.mark.skipif(not is_reachable(), reason="Neo4j is not reachable with config.txt")


def run_chain(intents):
    """Send the messages in order through one session; the classifier answers from `intents`."""
    def classify(message):
        return {"intent": intents[message], "method": "fake"}

    state = new_session()
    turns = []
    for message in intents:
        turns.append(understand(state, message, classify=classify))
    return state, turns


def driver_and_years(turn):
    params = turn["retrieval"]["params"]
    return driver_name_of(params["driver_id"]), params["year_from"], params["year_to"]


def test_the_briefs_follow_ups_on_the_graph():
    state, turns = run_chain({"How many points did Lewis Hamilton score in 2018?": "driver_performance",
                              "And in 2020?": "none",
                              "What about Norris?": "none",
                              "2021?": "none",
                              "What is the capital of France?": "out_of_scope",
                              "How many points did he score in 2019?": "driver_performance"})
    assert driver_and_years(turns[0]) == ("Lewis Hamilton", 2018, 2018)
    assert driver_and_years(turns[1]) == ("Lewis Hamilton", 2020, 2020)
    assert driver_and_years(turns[2]) == ("Lando Norris", 2020, 2020)
    assert driver_and_years(turns[3]) == ("Lando Norris", 2021, 2021)
    assert turns[4]["kind"] == "refusal" and turns[4]["retrieval"] is None
    assert driver_and_years(turns[5]) == ("Lando Norris", 2019, 2019)
    for index in [0, 1, 2, 3, 5]:
        assert turns[index]["kind"] == "answer" and len(turns[index]["retrieval"]["rows"]) == 1


def test_schumacher_is_asked_then_picked_on_the_graph():
    def classify(message):
        return {"intent": "driver_performance", "method": "fake"}

    state = new_session()
    clarify = understand(state, "How many podiums did Schumacher get?", classify=classify)
    assert clarify["kind"] == "clarify"
    assert [c["name"] for c in clarify["candidates"]] == ["Ralf Schumacher", "Michael Schumacher", "Mick Schumacher"]
    answer = understand(state, "Michael", classify=classify)
    assert answer["kind"] == "answer"
    assert driver_name_of(answer["retrieval"]["params"]["driver_id"]) == "Michael Schumacher"


def test_and_in_2018_moves_the_race_on_the_graph():
    state, turns = run_chain({"Who won the 2019 German Grand Prix?": "race_result", "And in 2018?": "none"})
    assert race_name_of(turns[0]["retrieval"]["params"]["race_id"]) == "2019 German Grand Prix"
    assert race_name_of(turns[1]["retrieval"]["params"]["race_id"]) == "2018 German Grand Prix"


def test_red_bull_ring_2020_is_asked_then_picked_on_the_graph():
    def classify(message):
        return {"intent": "race_result", "method": "fake"}

    state = new_session()
    clarify = understand(state, "Who won at the Red Bull Ring in 2020?", classify=classify)
    assert clarify["kind"] == "clarify"
    assert [c["name"] for c in clarify["candidates"]] == ["Austrian Grand Prix", "Styrian Grand Prix"]
    answer = understand(state, "Styrian", classify=classify)
    assert race_name_of(answer["retrieval"]["params"]["race_id"]) == "2020 Styrian Grand Prix"
