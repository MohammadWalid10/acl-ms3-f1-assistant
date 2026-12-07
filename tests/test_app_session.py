"""Tests for app/session.py: the entity cache, follow-ups, clarification turns and routing (brief 1.a, 1.b, 2.b).

No Neo4j and no API: the name tables and the pipeline stages are small fakes. The ids here are made up
(9001 and up) so they cannot be mistaken for graph ids; tests/test_app_live.py runs the same rules on the graph.
"""
import copy

import neo4j
import pytest

from app.session import (DB_DOWN_TEXT, REPHRASE_TEXT, cache_rows, is_follow_up, merge_entities, new_session,
                         pick_candidate, understand)
from llm.contract import NO_DATA_TEXT, PREDICTION_ROUTE_TEXT, REFUSAL_TEXT

HAMILTON = {"id": 9201, "name": "Lewis Hamilton"}
NORRIS = {"id": 9202, "name": "Lando Norris"}
BOTTAS = {"id": 9203, "name": "Valtteri Bottas"}
RALF = {"id": 9211, "name": "Ralf Schumacher", "years": "1997-2007"}
MICHAEL = {"id": 9212, "name": "Michael Schumacher", "years": "1991-2012"}
MICK = {"id": 9213, "name": "Mick Schumacher", "years": "2021-2022"}
JACKIE_LEWIS = {"id": 9214, "name": "Jackie Lewis", "years": "1961-1962"}
MIAMI_2024 = {"id": 9006, "name": "Miami Grand Prix", "year": 2024}
GERMAN_2019 = {"id": 9001, "name": "German Grand Prix", "year": 2019}
GERMAN_2018 = {"id": 9002, "name": "German Grand Prix", "year": 2018}
ITALIAN_2019 = {"id": 9003, "name": "Italian Grand Prix", "year": 2019}
HOCKENHEIM = {"id": 9101, "name": "Fake Hockenheim"}
MONZA = {"id": 9102, "name": "Fake Monza"}
RED_BULL_RING = {"id": 9103, "name": "Fake Red Bull Ring"}

TABLES = {
    "drivers": [
        {"id": 9201, "name": "Lewis Hamilton", "forename": "Lewis", "surname": "Hamilton", "first": 2007, "last": 2024},
        {"id": 9202, "name": "Lando Norris", "forename": "Lando", "surname": "Norris", "first": 2019, "last": 2024},
        {"id": 9203, "name": "Valtteri Bottas", "forename": "Valtteri", "surname": "Bottas", "first": 2013, "last": 2024},
        {"id": 9211, "name": "Ralf Schumacher", "forename": "Ralf", "surname": "Schumacher", "first": 1997, "last": 2007},
        {"id": 9212, "name": "Michael Schumacher", "forename": "Michael", "surname": "Schumacher", "first": 1991,
         "last": 2012},
        {"id": 9213, "name": "Mick Schumacher", "forename": "Mick", "surname": "Schumacher", "first": 2021, "last": 2022},
        {"id": 9214, "name": "Jackie Lewis", "forename": "Jackie", "surname": "Lewis", "first": 1961, "last": 1962},
    ],
    "constructors": [{"id": 9301, "name": "Williams", "ref": "williams", "first": 1977, "last": 2024}],
    "circuits": [
        {"id": 9101, "name": "Fake Hockenheim", "city": "Hockenheim", "country": "Germany", "ref": "hockenheim"},
        {"id": 9102, "name": "Fake Monza", "city": "Monza", "country": "Italy", "ref": "monza"},
        {"id": 9103, "name": "Fake Red Bull Ring", "city": "Spielberg", "country": "Austria", "ref": "red_bull_ring"},
    ],
    "races": [
        {"id": 9001, "name": "German Grand Prix", "year": 2019, "circuit_id": 9101},
        {"id": 9002, "name": "German Grand Prix", "year": 2018, "circuit_id": 9101},
        {"id": 9003, "name": "Italian Grand Prix", "year": 2019, "circuit_id": 9102},
        {"id": 9004, "name": "Austrian Grand Prix", "year": 2020, "circuit_id": 9103},
        {"id": 9005, "name": "Styrian Grand Prix", "year": 2020, "circuit_id": 9103},
        {"id": 9006, "name": "Miami Grand Prix", "year": 2024, "circuit_id": 9104},
    ],
}


def nothing_missing(**entities):
    """What extract_entities returns for a message that names these entities and leaves nothing missing."""
    named = dict(entities)
    named.setdefault("missing", [])
    named.setdefault("ambiguous", [])
    return named


def stages(intents, named, rows=None):
    """Fake classify / extract / retrieve keyed by the message. A message missing from `intents` makes the fake
    classifier fail the test, which proves it was not called. retrieve records every call."""
    calls = []
    if rows is None:
        rows = [{"driver": "someone", "points": 1.0}]

    def classify(message):
        return {"intent": intents[message], "method": "llm"}

    def extract(message, intent):
        return copy.deepcopy(named.get(message, nothing_missing()))

    def retrieve(intent, entities):
        calls.append({"intent": intent, "entities": copy.deepcopy(entities)})
        return {"template": "driver_record", "cypher": "MATCH (d:Driver {driverId: $driver_id}) ...",
                "params": {"driver_id": 1}, "rows": rows, "scope": "Grand Prix results 1950-2024.",
                "graph": None, "missing": None}

    return classify, extract, retrieve, calls


def ask(state, message, fakes):
    classify, extract, retrieve, calls = fakes
    return understand(state, message, classify, extract, retrieve, tables=TABLES)


# ---------------------------------------------------------------- follow-up or new question

def test_a_complete_new_question_is_not_a_follow_up():
    assert is_follow_up("driver_performance", {"drivers": [NORRIS], "season": 2021, "missing": []}) is False


def test_a_pronoun_question_is_a_follow_up():
    # "How many points did he score in 2019?": "he" names nobody, so the driver is missing.
    assert is_follow_up("driver_performance", {"season": 2019, "missing": ["driver"]}) is True


def test_a_message_with_no_new_intent_is_a_follow_up():
    assert is_follow_up("none", {"drivers": [NORRIS], "missing": []}) is True


# ---------------------------------------------------------------- merging into the cache

def test_and_in_2020_keeps_the_driver_and_replaces_the_season():
    entities, ambiguous = merge_entities({"drivers": [HAMILTON], "season": 2018},
                                         {"season": 2020, "missing": ["driver"], "ambiguous": []},
                                         "driver_performance", TABLES)
    assert entities == {"drivers": [HAMILTON], "season": 2020}
    assert ambiguous == []


def test_what_about_norris_keeps_the_season():
    entities, ambiguous = merge_entities({"drivers": [HAMILTON], "season": 2020},
                                         {"drivers": [NORRIS], "missing": [], "ambiguous": []},
                                         "driver_performance", TABLES)
    assert entities == {"drivers": [NORRIS], "season": 2020}


def test_a_year_replaces_a_range():
    # Years are one slot: "before 2020" then "And in 2014?" must not keep year_to 2019.
    entities, ambiguous = merge_entities({"drivers": [HAMILTON], "circuit": HOCKENHEIM, "year_to": 2019},
                                         {"season": 2014, "missing": ["driver"], "ambiguous": []},
                                         "driver_performance", TABLES)
    assert entities == {"drivers": [HAMILTON], "circuit": HOCKENHEIM, "season": 2014}


def test_merge_keeps_only_slots():
    entities, ambiguous = merge_entities({}, {"drivers": [NORRIS], "missing": [], "ambiguous": [],
                                              "no_race": None}, "driver_performance", TABLES)
    assert entities == {"drivers": [NORRIS]}


def test_a_driver_question_keeps_circuit_and_year_apart():
    # driver_performance needs no race, so Monza plus 2019 stays a circuit filter and a season.
    entities, ambiguous = merge_entities({"drivers": [HAMILTON], "circuit": MONZA},
                                         {"season": 2019, "missing": ["driver"], "ambiguous": []},
                                         "driver_performance", TABLES)
    assert entities == {"drivers": [HAMILTON], "circuit": MONZA, "season": 2019}


def test_a_cached_race_moves_to_the_new_year():
    # "Who won the 2019 German Grand Prix?" then "And in 2018?" is the 2018 race at the same circuit.
    entities, ambiguous = merge_entities({"race": GERMAN_2019}, {"season": 2018, "missing": [], "ambiguous": []},
                                         "race_result", TABLES)
    assert entities == {"race": GERMAN_2018}
    assert ambiguous == []


def test_a_cached_race_moves_to_a_named_circuit():
    entities, ambiguous = merge_entities({"race": GERMAN_2019}, {"circuit": MONZA, "missing": [], "ambiguous": []},
                                         "race_result", TABLES)
    assert entities == {"race": ITALIAN_2019}


def test_circuit_and_year_with_two_races_is_ambiguous():
    entities, ambiguous = merge_entities({"circuit": RED_BULL_RING}, {"season": 2020, "missing": [], "ambiguous": []},
                                         "race_result", TABLES)
    assert "race" not in entities
    assert len(ambiguous) == 1
    assert ambiguous[0]["slot"] == "race"
    assert [c["id"] for c in ambiguous[0]["candidates"]] == [9004, 9005]


def test_circuit_and_year_with_no_race_gives_no_race():
    entities, ambiguous = merge_entities({"circuit": HOCKENHEIM}, {"season": 2016, "missing": [], "ambiguous": []},
                                         "race_result", TABLES)
    assert entities["no_race"] == "Fake Hockenheim 2016"
    assert "race" not in entities


def test_head_to_head_keeps_the_cached_other_driver():
    # "How did he do against Bottas?" after a Hamilton question compares Hamilton and Bottas.
    entities, ambiguous = merge_entities({"drivers": [HAMILTON], "season": 2019},
                                         {"drivers": [BOTTAS], "missing": ["second driver"], "ambiguous": []},
                                         "head_to_head", TABLES)
    assert entities["drivers"] == [HAMILTON, BOTTAS]


# ---------------------------------------------------------------- the cache as the sidebar shows it

def test_cache_rows_show_names_and_ids():
    state = {"intent": "race_result", "entities": {"drivers": [HAMILTON, BOTTAS], "race": GERMAN_2019,
                                                     "season": 2019}}
    rows = cache_rows(state)
    assert rows[0] == {"slot": "intent", "value": "race_result"}
    assert {"slot": "drivers", "value": "Lewis Hamilton (9201), Valtteri Bottas (9203)"} in rows
    assert {"slot": "race", "value": "2019 German Grand Prix (9001)"} in rows
    assert {"slot": "season", "value": "2019"} in rows


# ---------------------------------------------------------------- one message -> one turn

def test_the_briefs_follow_ups_use_the_cache():
    intents = {"How many points did Lewis Hamilton score in 2018?": "driver_performance", "And in 2020?": "none",
               "What about Norris?": "none", "2021?": "none", "What is the capital of France?": "out_of_scope",
               "How many points did he score in 2019?": "driver_performance"}
    named = {"How many points did Lewis Hamilton score in 2018?": nothing_missing(drivers=[HAMILTON], season=2018),
             "And in 2020?": nothing_missing(season=2020, missing=["driver"]),
             "What about Norris?": nothing_missing(drivers=[NORRIS]),
             "2021?": nothing_missing(season=2021, missing=["driver"]),
             "How many points did he score in 2019?": nothing_missing(season=2019, missing=["driver"])}
    fakes = stages(intents, named)
    state = new_session()

    first = ask(state, "How many points did Lewis Hamilton score in 2018?", fakes)
    assert first["kind"] == "answer" and first["entities"] == {"drivers": [HAMILTON], "season": 2018}
    assert first["from_cache"] == []

    second = ask(state, "And in 2020?", fakes)
    assert second["intent"] == "driver_performance"  # "none" keeps the cached intent (brief 1.a)
    assert second["entities"] == {"drivers": [HAMILTON], "season": 2020}
    assert second["from_cache"] == ["drivers"]

    third = ask(state, "What about Norris?", fakes)
    assert third["entities"] == {"drivers": [NORRIS], "season": 2020}
    assert third["from_cache"] == ["season"]

    fourth = ask(state, "2021?", fakes)
    assert fourth["entities"] == {"drivers": [NORRIS], "season": 2021}

    refusal = ask(state, "What is the capital of France?", fakes)
    assert refusal["kind"] == "refusal" and refusal["text"] == REFUSAL_TEXT
    assert refusal["retrieval"] is None and refusal["ctx"] is None
    assert state["entities"] == {"drivers": [NORRIS], "season": 2021}  # not cleared (brief 1.b)
    assert state["intent"] == "driver_performance"

    sixth = ask(state, "How many points did he score in 2019?", fakes)
    assert sixth["entities"] == {"drivers": [NORRIS], "season": 2019}
    assert len(fakes[3]) == 5  # retrieve ran for every in-domain question, never for the refusal


def test_a_complete_new_question_replaces_the_cache():
    intents = {"How many wins did Lewis Hamilton have at Monza before 2020?": "driver_performance",
               "How many wins did Lando Norris have?": "driver_performance"}
    named = {"How many wins did Lewis Hamilton have at Monza before 2020?":
             nothing_missing(drivers=[HAMILTON], circuit=MONZA, year_to=2019),
             "How many wins did Lando Norris have?": nothing_missing(drivers=[NORRIS])}
    fakes = stages(intents, named)
    state = new_session()
    ask(state, "How many wins did Lewis Hamilton have at Monza before 2020?", fakes)
    turn = ask(state, "How many wins did Lando Norris have?", fakes)
    assert turn["entities"] == {"drivers": [NORRIS]}  # no stale Monza filter, no stale year_to


def test_schumacher_asks_and_a_typed_first_name_picks():
    question = "How many podiums did Schumacher get?"
    named = {question: nothing_missing(ambiguous=[{"text": "Schumacher", "candidates": [RALF, MICHAEL, MICK]}])}
    fakes = stages({question: "driver_performance"}, named)
    state = new_session()

    clarify = ask(state, question, fakes)
    assert clarify["kind"] == "clarify"
    assert clarify["text"] == ("Schumacher matches more than one driver: Ralf Schumacher (1997-2007), "
                               "Michael Schumacher (1991-2012), Mick Schumacher (2021-2022). Which one do you mean?")
    assert clarify["candidates"] == [RALF, MICHAEL, MICK]
    assert fakes[3] == []  # nothing is retrieved for a guess

    answer = ask(state, "Michael", fakes)  # "Michael" is not in the fake classifier: it must not be called
    assert answer["kind"] == "answer"
    assert answer["entities"] == {"drivers": [{"id": 9212, "name": "Michael Schumacher"}]}
    assert answer["question"] == "How many podiums did Schumacher get? (Michael)"
    assert len(fakes[3]) == 1


def test_yes_picks_the_only_candidate():
    question = "How many points did Lewis score in 2020?"
    named = {question: nothing_missing(season=2020, ambiguous=[{"text": "Lewis", "candidates": [JACKIE_LEWIS]}])}
    fakes = stages({question: "driver_performance"}, named)
    state = new_session()
    clarify = ask(state, question, fakes)
    assert clarify["text"] == "Did you mean Jackie Lewis (1961-1962)?"
    answer = ask(state, "yes", fakes)
    assert answer["entities"] == {"drivers": [{"id": 9214, "name": "Jackie Lewis"}], "season": 2020}


def test_a_name_that_fits_several_candidates_picks_none():
    assert pick_candidate("Schumacher", [RALF, MICHAEL, MICK]) is None
    assert pick_candidate("michael SCHUMACHER", [RALF, MICHAEL, MICK]) == MICHAEL


def test_a_new_question_drops_the_pending_one():
    first = "How many podiums did Schumacher get?"
    second = "Who won the 2019 German Grand Prix?"
    named = {first: nothing_missing(ambiguous=[{"text": "Schumacher", "candidates": [RALF, MICHAEL, MICK]}]),
             second: nothing_missing(race=GERMAN_2019)}
    fakes = stages({first: "driver_performance", second: "race_result"}, named)
    state = new_session()
    ask(state, first, fakes)
    turn = ask(state, second, fakes)
    assert turn["kind"] == "answer" and turn["intent"] == "race_result"
    assert turn["entities"] == {"race": GERMAN_2019}
    assert turn["question"] == second
    assert state["pending"] is None


def test_missing_race_is_asked_then_answered_from_the_reply():
    question = "Who won the race?"
    reply = "the 2019 German Grand Prix"
    named = {question: nothing_missing(missing=["race"]), reply: nothing_missing(race=GERMAN_2019)}
    fakes = stages({question: "race_result", reply: "none"}, named)
    state = new_session()
    clarify = ask(state, question, fakes)
    assert clarify["kind"] == "clarify"
    assert clarify["text"] == "To answer that I need a race (Grand Prix and year). Which one do you mean?"
    answer = ask(state, reply, fakes)
    assert answer["kind"] == "answer" and answer["intent"] == "race_result"
    assert answer["entities"] == {"race": GERMAN_2019}
    assert answer["question"] == "Who won the race? (the 2019 German Grand Prix)"


def test_double_header_reached_by_a_follow_up_is_asked():
    question = "Who won at the Red Bull Ring?"
    named = {question: nothing_missing(circuit=RED_BULL_RING, missing=["race"]),
             "2020": nothing_missing(season=2020, missing=["race"])}
    fakes = stages({question: "race_result", "2020": "none"}, named)
    state = new_session()
    ask(state, question, fakes)
    clarify = ask(state, "2020", fakes)
    assert clarify["kind"] == "clarify"
    assert [c["name"] for c in clarify["candidates"]] == ["Austrian Grand Prix", "Styrian Grand Prix"]
    answer = ask(state, "Styrian", fakes)
    assert answer["kind"] == "answer"
    assert fakes[3][-1]["entities"] == {"race": {"id": 9005, "name": "Styrian Grand Prix", "year": 2020}}


def test_no_race_does_not_call_retrieve_or_cache():
    question = "Who won the 2020 Monaco Grand Prix?"
    named = {question: nothing_missing(season=2020, no_race="2020 Monaco Grand Prix")}
    fakes = stages({question: "race_result"}, named)
    state = new_session()
    state["entities"] = {"drivers": [NORRIS], "season": 2021}
    state["intent"] = "driver_performance"
    turn = ask(state, question, fakes)
    assert turn["kind"] == "no_race"
    assert turn["text"] == ('The knowledge graph has no race for "2020 Monaco Grand Prix": it was not held, '
                            'or it is outside 1950-2024.')
    assert fakes[3] == []
    assert state["entities"] == {"drivers": [NORRIS], "season": 2021}
    assert state["intent"] == "driver_performance"


def test_none_without_a_cached_intent_asks_to_rephrase():
    fakes = stages({"And in 2020?": "none"}, {"And in 2020?": nothing_missing(season=2020)})
    turn = ask(new_session(), "And in 2020?", fakes)
    assert turn["kind"] == "rephrase" and turn["text"] == REPHRASE_TEXT


def test_unsure_asks_to_rephrase_and_keeps_the_cache():
    fakes = stages({"Tell me something about F1": "unsure"}, {})
    state = new_session()
    state["entities"] = {"drivers": [NORRIS]}
    turn = ask(state, "Tell me something about F1", fakes)
    assert turn["kind"] == "rephrase"
    assert state["entities"] == {"drivers": [NORRIS]}


def test_empty_rows_give_no_data_and_a_ctx():
    question = "How many wins did Lando Norris have in 2015?"
    fakes = stages({question: "driver_performance"}, {question: nothing_missing(drivers=[NORRIS], season=2015)},
                   rows=[])
    turn = ask(new_session(), question, fakes)
    assert turn["kind"] == "no_data" and turn["text"] == NO_DATA_TEXT
    assert turn["retrieval"]["rows"] == [] and turn["ctx"]["rows"] == []


def test_prediction_routes_with_given_values():
    question = "Predict Norris at the 2024 Miami Grand Prix starting from P5"
    fakes = stages({question: "podium_prediction"}, {question: nothing_missing(drivers=[NORRIS], race=MIAMI_2024)})
    turn = ask(new_session(), question, fakes)
    assert turn["kind"] == "prediction"
    assert turn["prediction"] == {"driver": NORRIS, "race": MIAMI_2024, "given": {"grid_pos": 5.0}}
    assert turn["text"].startswith(PREDICTION_ROUTE_TEXT)
    assert fakes[3] == []  # the prediction path runs no question template


def test_neo4j_failure_gives_db_down_and_keeps_the_cache():
    def extract_down(message, intent):
        raise neo4j.exceptions.ServiceUnavailable("connection refused")

    classify, extract, retrieve, calls = stages({"How many wins did Norris have?": "driver_performance"}, {})
    state = new_session()
    state["entities"] = {"drivers": [HAMILTON], "season": 2018}
    turn = understand(state, "How many wins did Norris have?", classify, extract_down, retrieve, tables=TABLES)
    assert turn["kind"] == "db_down" and turn["text"] == DB_DOWN_TEXT
    assert state["entities"] == {"drivers": [HAMILTON], "season": 2018}


def test_neo4j_failure_in_retrieval_restores_the_cache():
    question = "How many wins did Norris have in 2021?"

    def retrieve_down(intent, entities):
        raise neo4j.exceptions.ServiceUnavailable("connection refused")

    classify, extract, retrieve, calls = stages({question: "driver_performance"},
                                                {question: nothing_missing(drivers=[NORRIS], season=2021)})
    state = new_session()
    state["entities"] = {"drivers": [HAMILTON], "season": 2018}
    state["intent"] = "constructor_performance"
    turn = understand(state, question, classify, extract, retrieve_down, tables=TABLES)
    assert turn["kind"] == "db_down"
    assert state["entities"] == {"drivers": [HAMILTON], "season": 2018}
    assert state["intent"] == "constructor_performance"


@pytest.mark.parametrize("missing, text", [
    (["driver"], "To answer that I need a driver. Which one do you mean?"),
    (["race or driver"], "To answer that I need a race (Grand Prix and year) or a driver. Which one do you mean?"),
    (["second driver"], "To answer that I need a second driver. Which one do you mean?"),
])
def test_missing_slots_are_asked_in_words(missing, text):
    from app.session import missing_text
    assert missing_text(missing) == text
