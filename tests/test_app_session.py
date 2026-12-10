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
ALONSO = {"id": 9214, "name": "Fernando Alonso", "years": "2001-2024"}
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
        {"id": 9214, "name": "Fernando Alonso", "forename": "Fernando", "surname": "Alonso", "first": 2001,
         "last": 2024},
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

    def extract(message, intent, context=None):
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
    assert is_follow_up("driver_performance", {"drivers": [NORRIS], "season": 2021, "missing": []},
                        "How many points did Lando Norris score in 2021?") is False


def test_a_pronoun_question_is_a_follow_up():
    # "How many points did he score in 2019?": "he" names nobody, so the driver is missing.
    assert is_follow_up("driver_performance", {"season": 2019, "missing": ["driver"]},
                        "How many points did he score in 2019?") is True


def test_a_follow_up_opening_is_a_follow_up():
    # The deployed classifier labels "And how many podiums?" driver_performance (checked 8 Dec 2026).
    assert is_follow_up("driver_performance", {"missing": ["driver"]}, "And how many podiums?") is True


def test_a_name_the_extractor_does_not_know_is_not_a_follow_up():
    # "Verstapen" (misspelt) names no driver, but nothing in the message points back to the conversation.
    assert is_follow_up("driver_performance", {"season": 2021, "missing": ["driver"]},
                        "How many points did Verstapen score in 2021?") is False


def test_a_message_with_no_new_intent_is_a_follow_up():
    assert is_follow_up("none", {"drivers": [NORRIS], "missing": []}, "What about Norris?") is True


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


def test_a_named_race_drops_the_cached_circuit_and_years():
    # A race fixes its circuit and its year: a cached season or circuit must not stay beside it.
    entities, ambiguous = merge_entities({"drivers": [HAMILTON], "circuit": MONZA, "season": 2018},
                                         {"race": GERMAN_2019, "missing": [], "ambiguous": []},
                                         "qualifying_grid", TABLES)
    assert entities == {"drivers": [HAMILTON], "race": GERMAN_2019}


def test_a_team_replaces_the_driver_when_the_intent_takes_either():
    # retirements takes a driver or a team (Member 1's needs [["driver"], ["team"]]): "What about Williams?"
    # after a Norris question is about Williams, and a driver named after a team replaces the team.
    williams = {"id": 9301, "name": "Williams"}
    entities, ambiguous = merge_entities({"drivers": [NORRIS], "season": 2022},
                                         {"constructor": williams, "missing": [], "ambiguous": []},
                                         "retirements", TABLES)
    assert entities == {"constructor": williams, "season": 2022}
    entities, ambiguous = merge_entities({"constructor": williams, "season": 2022},
                                         {"drivers": [NORRIS], "missing": [], "ambiguous": []},
                                         "retirements", TABLES)
    assert entities == {"drivers": [NORRIS], "season": 2022}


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


def test_a_race_in_a_follow_up_becomes_its_circuit_and_year_for_a_driver_record():
    # driver_record takes a circuit and years but no race id: "And at the 2019 German Grand Prix?" after a 2018
    # question is the driver at that circuit in 2019, not the cached 2018 season.
    first = "How many points did Lewis Hamilton score in 2018?"
    second = "And at the 2019 German Grand Prix?"
    named = {first: nothing_missing(drivers=[HAMILTON], season=2018),
             second: nothing_missing(race=GERMAN_2019, missing=["driver"])}
    fakes = stages({first: "driver_performance", second: "none"}, named)
    state = new_session()
    ask(state, first, fakes)
    turn = ask(state, second, fakes)
    assert turn["entities"] == {"drivers": [HAMILTON], "circuit": HOCKENHEIM, "season": 2019}
    assert turn["from_cache"] == ["drivers"]


def test_a_race_in_a_new_driver_question_becomes_its_circuit_and_year():
    question = "How many points did Lewis Hamilton score at the 2019 German Grand Prix?"
    fakes = stages({question: "driver_performance"}, {question: nothing_missing(drivers=[HAMILTON], race=GERMAN_2019)})
    turn = ask(new_session(), question, fakes)
    assert turn["entities"] == {"drivers": [HAMILTON], "circuit": HOCKENHEIM, "season": 2019}


def test_a_race_built_from_the_cache_and_the_message_is_marked_as_both():
    # "And in 2018?" after "Who won the 2019 German Grand Prix?": the 2018 race is the cached circuit plus this
    # message's year, so the trace must not say it came from the cache alone.
    first = "Who won the 2019 German Grand Prix?"
    named = {first: nothing_missing(race=GERMAN_2019), "And in 2018?": nothing_missing(season=2018)}
    fakes = stages({first: "race_result", "And in 2018?": "none"}, named)
    state = new_session()
    ask(state, first, fakes)
    turn = ask(state, "And in 2018?", fakes)
    assert turn["entities"] == {"race": GERMAN_2018}
    assert turn["from_cache"] == []
    assert turn["from_both"] == ["race"]


def test_a_misspelt_driver_is_asked_for_not_taken_from_the_cache():
    # "How many points did Verstapen score in 2021?" after a Hamilton question: the extractor finds no driver,
    # and the message has no "he" or "and": the driver is asked for, Hamilton's rows are never fetched.
    first = "How many points did Lewis Hamilton score in 2018?"
    second = "How many points did Verstapen score in 2021?"
    named = {first: nothing_missing(drivers=[HAMILTON], season=2018),
             second: nothing_missing(season=2021, missing=["driver"])}
    fakes = stages({first: "driver_performance", second: "driver_performance"}, named)
    state = new_session()
    ask(state, first, fakes)
    turn = ask(state, second, fakes)
    assert turn["kind"] == "clarify"
    assert turn["text"] == "To answer that I need a driver. Which one do you mean?"
    assert len(fakes[3]) == 1  # retrieve ran for the first question only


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


def test_a_picked_driver_replaces_the_cached_driver():
    # "What about Schumacher?" after a Hamilton question, then "Michael": the query is about Michael, not Hamilton.
    first = "How many points did Lewis Hamilton score in 2018?"
    second = "What about Schumacher?"
    named = {first: nothing_missing(drivers=[HAMILTON], season=2018),
             second: nothing_missing(ambiguous=[{"text": "Schumacher", "candidates": [RALF, MICHAEL, MICK]}])}
    fakes = stages({first: "driver_performance", second: "none"}, named)
    state = new_session()
    ask(state, first, fakes)
    assert ask(state, second, fakes)["kind"] == "clarify"
    answer = ask(state, "Michael", fakes)
    assert answer["entities"] == {"drivers": [{"id": 9212, "name": "Michael Schumacher"}], "season": 2018}
    assert fakes[3][-1]["entities"]["drivers"] == [{"id": 9212, "name": "Michael Schumacher"}]


def test_a_picked_driver_joins_the_cached_other_driver_in_a_head_to_head():
    # "How did he do against Schumacher?" after Hamilton v Bottas, then "Michael": Hamilton v Michael.
    first = "Compare Lewis Hamilton and Valtteri Bottas as teammates."
    second = "How did he do against Schumacher?"
    named = {first: nothing_missing(drivers=[HAMILTON, BOTTAS]),
             second: nothing_missing(missing=["second driver"],
                                     ambiguous=[{"text": "Schumacher", "candidates": [RALF, MICHAEL, MICK]}])}
    fakes = stages({first: "head_to_head", second: "head_to_head"}, named)
    state = new_session()
    ask(state, first, fakes)
    assert ask(state, second, fakes)["kind"] == "clarify"
    answer = ask(state, "Michael", fakes)
    assert answer["entities"]["drivers"] == [HAMILTON, {"id": 9212, "name": "Michael Schumacher"}]


def test_yes_picks_the_only_candidate():
    # "Alonso" in 1990: the only driver of that name raced from 2001, so the extractor asks (nlu/entities.py).
    question = "How many points did Alonso score in 1990?"
    named = {question: nothing_missing(season=1990, ambiguous=[{"text": "Alonso", "candidates": [ALONSO]}])}
    fakes = stages({question: "driver_performance"}, named)
    state = new_session()
    clarify = ask(state, question, fakes)
    assert clarify["text"] == "Did you mean Fernando Alonso (2001-2024)?"
    answer = ask(state, "yes", fakes)
    assert answer["entities"] == {"drivers": [{"id": 9214, "name": "Fernando Alonso"}], "season": 1990}


def test_a_name_that_fits_several_candidates_picks_none():
    assert pick_candidate("Schumacher", [RALF, MICHAEL, MICK]) is None
    assert pick_candidate("michael SCHUMACHER", [RALF, MICHAEL, MICK]) == MICHAEL


def test_a_full_name_inside_a_longer_name_is_picked():
    # The Las Vegas buttons (circuits 44 and 80 in the graph): every word of "Las Vegas Street Circuit" is
    # also in "Las Vegas Strip Street Circuit", so the button for the first must pick it by its full name.
    short = {"id": 9105, "name": "Las Vegas Street Circuit", "years": "1981-1982"}
    longer = {"id": 9106, "name": "Las Vegas Strip Street Circuit", "years": "2023-2024"}
    assert pick_candidate("Las Vegas Street Circuit", [short, longer]) == short
    assert pick_candidate("Las Vegas Strip Street Circuit", [short, longer]) == longer
    assert pick_candidate("Las Vegas", [short, longer]) is None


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


@pytest.mark.parametrize("reply_label", ["driver_performance", "unsure"])
def test_a_reply_to_a_missing_driver_continues_the_question_whatever_its_label(reply_label):
    # The reply to "To answer that I need a driver" may be labelled with the waiting question's own intent, or
    # "unsure" by the fallback rules (they label "the 2019 German Grand Prix" unsure): it still answers the
    # waiting question, so its 2019 season stays and the models see both messages.
    question = "How many points did he score in 2019?"
    reply = "Lando Norris"
    named = {question: nothing_missing(season=2019, missing=["driver"]), reply: nothing_missing(drivers=[NORRIS])}
    fakes = stages({question: "driver_performance", reply: reply_label}, named)
    state = new_session()
    assert ask(state, question, fakes)["kind"] == "clarify"
    answer = ask(state, reply, fakes)
    assert answer["kind"] == "answer" and answer["intent"] == "driver_performance"
    assert answer["entities"] == {"drivers": [NORRIS], "season": 2019}
    assert answer["question"] == "How many points did he score in 2019? (Lando Norris)"


def test_a_new_question_after_a_missing_entity_question_stands_alone():
    question = "How many points did he score in 2019?"
    other = "Who won the 2019 German Grand Prix?"
    named = {question: nothing_missing(season=2019, missing=["driver"]), other: nothing_missing(race=GERMAN_2019)}
    fakes = stages({question: "driver_performance", other: "race_result"}, named)
    state = new_session()
    ask(state, question, fakes)
    turn = ask(state, other, fakes)
    assert turn["intent"] == "race_result" and turn["entities"] == {"race": GERMAN_2019}
    assert turn["question"] == other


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


def test_unsure_from_the_rules_with_neo4j_down_gives_db_down(monkeypatch):
    # No Groq key (or a failed call) and Neo4j stopped: the fallback rules cannot read the name tables and
    # answer "unsure" (nlu/llm_classifier.py). The user must hear that the database is down, not "rephrase".
    def classify(message):
        return {"intent": "unsure", "method": "rules_fallback"}

    def tables_down():
        raise neo4j.exceptions.ServiceUnavailable("connection refused")

    def tables_up():
        return TABLES

    fakes = stages({}, {})
    monkeypatch.setattr("app.session.get_tables", tables_down)
    turn = understand(new_session(), "Who won the 2019 German Grand Prix?", classify, fakes[1], fakes[2])
    assert turn["kind"] == "db_down" and turn["text"] == DB_DOWN_TEXT
    monkeypatch.setattr("app.session.get_tables", tables_up)  # the database answers: the rules were unsure
    turn = understand(new_session(), "Tell me something about F1", classify, fakes[1], fakes[2])
    assert turn["kind"] == "rephrase"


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
    def extract_down(message, intent, context=None):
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


def test_neo4j_failure_keeps_the_pending_question():
    # "Michael" while the database is down: once it is back, "Michael" still answers "Which one do you mean?".
    question = "How many podiums did Schumacher get?"
    named = {question: nothing_missing(ambiguous=[{"text": "Schumacher", "candidates": [RALF, MICHAEL, MICK]}])}
    classify, extract, retrieve, calls = stages({question: "driver_performance"}, named)

    def retrieve_down(intent, entities):
        raise neo4j.exceptions.ServiceUnavailable("connection refused")

    state = new_session()
    understand(state, question, classify, extract, retrieve, tables=TABLES)
    down = understand(state, "Michael", classify, extract, retrieve_down, tables=TABLES)
    assert down["kind"] == "db_down"
    back = understand(state, "Michael", classify, extract, retrieve, tables=TABLES)  # not sent to the classifier
    assert back["kind"] == "answer"
    assert back["entities"] == {"drivers": [{"id": 9212, "name": "Michael Schumacher"}]}


@pytest.mark.parametrize("missing, text", [
    (["driver"], "To answer that I need a driver. Which one do you mean?"),
    (["race or driver"], "To answer that I need a race (Grand Prix and year) or a driver. Which one do you mean?"),
    (["second driver"], "To answer that I need a second driver. Which one do you mean?"),
])
def test_missing_slots_are_asked_in_words(missing, text):
    from app.session import missing_text
    assert missing_text(missing) == text


# ---------------------------------------------------------------- follow-ups the cached intent cannot answer

WILLIAMS = {"id": 9301, "name": "Williams"}


def test_a_place_reference_makes_a_follow_up():
    named = {"drivers": [HAMILTON], "missing": []}
    assert is_follow_up("driver_performance", named, "How many points did Hamilton score there?") is True
    assert is_follow_up("driver_performance", named, "How many points did Hamilton score in that race?") is True
    assert is_follow_up("driver_performance", named, "How many points did Hamilton score?") is False


def test_there_after_a_race_question_means_that_race():
    question = "How many points did Hamilton score there?"
    fakes = stages({question: "driver_performance"}, {question: nothing_missing(drivers=[HAMILTON])})
    state = new_session()
    state["intent"] = "race_result"
    state["entities"] = {"race": GERMAN_2019}
    turn = ask(state, question, fakes)
    assert turn["kind"] == "answer"
    # driver_record takes a circuit and years, never a race id, so the cached race becomes both.
    assert fakes[3][-1]["entities"] == {"drivers": [HAMILTON], "circuit": HOCKENHEIM, "season": 2019}


def test_a_team_follow_up_after_a_driver_question_asks_about_the_team():
    fakes = stages({"What about Williams?": "none"}, {"What about Williams?": nothing_missing(constructor=WILLIAMS)})
    state = new_session()
    state["intent"] = "driver_performance"
    state["entities"] = {"drivers": [NORRIS], "season": 2022}
    turn = ask(state, "What about Williams?", fakes)
    assert turn["intent"] == "constructor_performance"
    assert fakes[3][-1] == {"intent": "constructor_performance", "entities": {"constructor": WILLIAMS, "season": 2022}}


def test_a_driver_follow_up_after_a_team_question_asks_about_the_driver():
    fakes = stages({"What about Norris?": "none"}, {"What about Norris?": nothing_missing(drivers=[NORRIS])})
    state = new_session()
    state["intent"] = "constructor_performance"
    state["entities"] = {"constructor": WILLIAMS, "season": 2022}
    turn = ask(state, "What about Norris?", fakes)
    assert turn["intent"] == "driver_performance"
    assert fakes[3][-1] == {"intent": "driver_performance", "entities": {"drivers": [NORRIS], "season": 2022}}


def test_a_circuit_follow_up_the_cached_intent_cannot_use_is_asked_again():
    fakes = stages({"And at Monza?": "none"}, {"And at Monza?": nothing_missing(circuit=MONZA)})
    state = new_session()
    state["intent"] = "retirements"
    state["entities"] = {"constructor": WILLIAMS, "year_from": 2010, "year_to": 2015}
    turn = ask(state, "And at Monza?", fakes)
    assert turn["kind"] == "rephrase" and turn["text"] == REPHRASE_TEXT
    assert fakes[3] == []
    assert state["entities"] == {"constructor": WILLIAMS, "year_from": 2010, "year_to": 2015}


def test_a_follow_up_name_is_narrowed_by_the_cached_years():
    contexts = []

    def extract(message, intent, context=None):
        contexts.append(context)
        if context:
            return nothing_missing(drivers=[MICK])
        return nothing_missing(ambiguous=[{"text": "Schumacher", "candidates": [RALF, MICHAEL, MICK]}])

    classify, unused, retrieve, calls = stages({"What about Schumacher?": "none"}, {})
    state = new_session()
    state["intent"] = "driver_performance"
    state["entities"] = {"drivers": [HAMILTON], "season": 2021}
    turn = understand(state, "What about Schumacher?", classify, extract, retrieve, tables=TABLES)
    assert turn["kind"] == "answer"
    assert state["entities"] == {"drivers": [MICK], "season": 2021}
    assert contexts == [None, {"drivers": [HAMILTON], "season": 2021}]


def test_a_new_question_is_not_narrowed_by_the_conversation():
    contexts = []
    question = "How many wins did Schumacher get?"

    def extract(message, intent, context=None):
        contexts.append(context)
        return nothing_missing(ambiguous=[{"text": "Schumacher", "candidates": [RALF, MICHAEL, MICK]}])

    classify, unused, retrieve, calls = stages({question: "driver_performance"}, {})
    state = new_session()
    state["intent"] = "driver_performance"
    state["entities"] = {"drivers": [HAMILTON], "season": 2021}
    turn = understand(state, question, classify, extract, retrieve, tables=TABLES)
    assert turn["kind"] == "clarify"
    assert contexts == [None]


# ---------------------------------------------------------------- final review

def test_there_in_an_ordinary_question_is_not_a_place_reference():
    named = {"circuit": MONZA, "missing": []}
    assert is_follow_up("circuit_info", named, "How many Grands Prix were there at Monza?") is False
    assert is_follow_up("circuit_info", named, "Is there a Grand Prix at Monza?") is False
    assert is_follow_up("circuit_info", named, "There were how many races at Monza?") is False
    assert is_follow_up("driver_performance", {"drivers": [HAMILTON], "missing": []}, "Did Hamilton win there?") is True


def test_a_cued_complete_message_is_a_follow_up():
    # The deployed classifier labels "What about Norris's points?" driver_performance; it must keep the season.
    named = {"drivers": [NORRIS], "missing": []}
    assert is_follow_up("driver_performance", named, "What about Norris's points?") is True
    question = "What about Norris's points?"
    fakes = stages({question: "driver_performance"}, {question: nothing_missing(drivers=[NORRIS])})
    state = new_session()
    state["intent"] = "driver_performance"
    state["entities"] = {"drivers": [HAMILTON], "season": 2020}
    ask(state, question, fakes)
    assert fakes[3][-1]["entities"] == {"drivers": [NORRIS], "season": 2020}


def test_pit_stops_take_a_driver_or_a_team():
    fakes = stages({"What about Norris?": "none"}, {"What about Norris?": nothing_missing(drivers=[NORRIS])})
    state = new_session()
    state["intent"] = "pit_stops"
    state["entities"] = {"constructor": WILLIAMS, "season": 2019}
    ask(state, "What about Norris?", fakes)
    assert state["entities"] == {"drivers": [NORRIS], "season": 2019}


def template_retrieve(template):
    """A fake retrieve that ran `template` and found one row."""
    def retrieve(intent, entities):
        return {"template": template, "cypher": "MATCH ...", "params": {}, "rows": [{"value": 1}],
                "scope": "", "graph": None, "missing": None}
    return retrieve


def test_a_named_entity_the_template_cannot_use_is_not_dropped_silently():
    question = "How many poles did Lewis Hamilton get at Monza?"
    classify, extract, unused, calls = stages({question: "qualifying_grid"},
                                              {question: nothing_missing(drivers=[HAMILTON], circuit=MONZA)})
    state = new_session()
    turn = understand(state, question, classify, extract, template_retrieve("driver_qualifying"), tables=TABLES)
    assert turn["kind"] == "clarify" and "Fake Monza" in turn["text"]
    assert turn["ctx"] is None  # no model is asked

    question = "How many points did Hamilton and Norris score in 2022?"
    classify, extract, unused, calls = stages({question: "driver_performance"},
                                              {question: nothing_missing(drivers=[HAMILTON, NORRIS], season=2022)})
    turn = understand(new_session(), question, classify, extract, template_retrieve("driver_record"), tables=TABLES)
    assert turn["kind"] == "clarify" and "Lando Norris" in turn["text"]

    # A slot the template takes is used: the circuit filters driver_record.
    question = "How many points did Hamilton score at Monza?"
    classify, extract, unused, calls = stages({question: "driver_performance"},
                                              {question: nothing_missing(drivers=[HAMILTON], circuit=MONZA)})
    turn = understand(new_session(), question, classify, extract, template_retrieve("driver_record"), tables=TABLES)
    assert turn["kind"] == "answer"


def test_a_picked_driver_keeps_his_place_in_a_head_to_head():
    question = "How did Schumacher do against Hamilton in 2012?"
    named = {question: nothing_missing(drivers=[HAMILTON], season=2012, ambiguous=[
        {"text": "Schumacher", "candidates": [RALF, MICHAEL, MICK]}])}
    fakes = stages({question: "head_to_head", "Michael Schumacher": "none"}, named)
    state = new_session()
    assert ask(state, question, fakes)["kind"] == "clarify"
    ask(state, "Michael Schumacher", fakes)
    assert state["entities"]["drivers"] == [{"id": 9212, "name": "Michael Schumacher"}, HAMILTON]


# ---------------------------------------------------------------- third review

def test_a_new_intent_with_a_cue_does_not_turn_the_cached_race_into_a_circuit():
    question = "And how many poles did Hamilton get in 2020?"
    fakes = stages({question: "qualifying_grid"}, {question: nothing_missing(drivers=[HAMILTON], season=2020)})
    state = new_session()
    state["intent"] = "race_result"
    state["entities"] = {"race": GERMAN_2019}
    turn = ask(state, question, fakes)
    assert turn["kind"] == "answer"
    assert fakes[3][-1]["entities"] == {"drivers": [HAMILTON], "season": 2020}


def test_a_cached_circuit_the_template_cannot_use_is_not_dropped_silently():
    question = "How many poles did Schumacher get at Monza?"
    classify, extract, unused, calls = stages(
        {question: "qualifying_grid"},
        {question: nothing_missing(circuit=MONZA, ambiguous=[{"text": "Schumacher",
                                                              "candidates": [RALF, MICHAEL, MICK]}])})
    state = new_session()
    retrieve = template_retrieve("driver_qualifying")
    assert understand(state, question, classify, extract, retrieve, tables=TABLES)["kind"] == "clarify"
    turn = understand(state, "Michael Schumacher", classify, extract, retrieve, tables=TABLES)
    assert turn["kind"] == "clarify" and "Fake Monza" in turn["text"]


def test_a_second_team_the_extractor_reports_is_not_dropped_silently():
    question = "How many points did Williams and Ferrari score in 2020?"
    classify, extract, unused, calls = stages(
        {question: "constructor_performance"},
        {question: nothing_missing(constructor=WILLIAMS, season=2020,
                                   extra=[{"slot": "team", "id": 6, "name": "Ferrari"}])})
    turn = understand(new_session(), question, classify, extract, template_retrieve("constructor_record"),
                      tables=TABLES)
    assert turn["kind"] == "clarify" and "Ferrari" in turn["text"]


def test_a_complete_new_question_is_not_glued_onto_a_waiting_one():
    first = "How many points did Schumacher score?"
    second = "How many points did Norris score in 2024?"
    named = {first: nothing_missing(ambiguous=[{"text": "Schumacher", "candidates": [RALF, MICHAEL, MICK]}]),
             second: nothing_missing(drivers=[NORRIS], season=2024)}
    fakes = stages({first: "driver_performance", second: "driver_performance"}, named)
    state = new_session()
    assert ask(state, first, fakes)["kind"] == "clarify"
    turn = ask(state, second, fakes)
    assert turn["kind"] == "answer" and turn["question"] == second
