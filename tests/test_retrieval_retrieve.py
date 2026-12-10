"""retrieve(): entities -> parameters -> template -> rows, with a fake query runner (no Neo4j needed)."""
import pytest

from retrieval.retrieve import EMPTY_MESSAGE, choose_template, retrieve, to_params
from retrieval.templates import RACE_AT_CIRCUIT_IN_YEAR, TEMPLATES

GERMAN_GP_2019 = {"id": 1020, "name": "German Grand Prix", "year": 2019}


def fake_runner(rows):
    """A stand-in for run_query that records each call and returns fixed rows."""
    calls = []

    def run(cypher, params):
        calls.append({"cypher": cypher, "params": params})
        return rows
    return run, calls


def no_graph(cypher, params):
    raise AssertionError("the subgraph query should not run here")


def test_to_params_maps_every_slot():
    entities = {"drivers": [{"id": 1, "name": "Lewis Hamilton"}, {"id": 822, "name": "Valtteri Bottas"}],
                "constructor": {"id": 131, "name": "Mercedes"}, "circuit": {"id": 9, "name": "Silverstone Circuit"},
                "race": GERMAN_GP_2019, "year_from": 2014, "year_to": 2021}
    params = to_params(entities)
    assert params == {"driver_id": 1, "driver_2_id": 822, "constructor_id": 131, "circuit_id": 9,
                      "race_id": 1020, "season": None, "year_from": 2014, "year_to": 2021}


def test_season_becomes_a_one_year_range():
    params = to_params({"season": 2021})
    assert (params["season"], params["year_from"], params["year_to"]) == (2021, 2021, 2021)


def test_before_2020_keeps_only_year_to():
    params = to_params({"year_to": 2019})
    assert (params["season"], params["year_from"], params["year_to"]) == (None, None, 2019)


def test_missing_and_ambiguous_keys_are_ignored():
    entities = {"missing": ["race"], "ambiguous": [{"text": "Hamilton", "candidates": [{"id": 1}, {"id": 708}]}]}
    params = to_params(entities)
    for value in params.values():
        assert value is None


def test_choose_template_prefers_race_then_driver():
    assert choose_template("qualifying_grid", to_params({"race": GERMAN_GP_2019})) == "race_grid"
    assert choose_template("qualifying_grid", to_params({"drivers": [{"id": 1, "name": "x"}]})) == "driver_qualifying"
    assert choose_template("qualifying_grid", to_params({})) is None


def test_one_season_vs_two_seasons():
    assert choose_template("season_history", to_params({"season": 2021})) == "season_summary"
    assert choose_template("season_history", to_params({"year_from": 2020, "year_to": 2021})) == "team_changes"


def test_missing_entity_runs_nothing():
    run, calls = fake_runner([{"x": 1}])
    result = retrieve("race_result", {}, run=run, run_graph_query=no_graph)
    assert result["template"] is None
    assert result["rows"] == []
    assert result["missing"] == "a race (Grand Prix and year)"
    assert calls == []


def test_empty_rows_keep_the_trace():
    run, _ = fake_runner([])
    result = retrieve("pit_stops", {"race": {"id": 71, "name": "Australian Grand Prix", "year": 2005}},
                      run=run, run_graph_query=no_graph)
    assert result["rows"] == []
    assert result["template"] == "race_pit_stops"
    assert result["cypher"] == TEMPLATES["race_pit_stops"]["cypher"]
    assert result["params"] == {"race_id": 71, "driver_id": None, "constructor_id": None}
    assert result["missing"] is None


def test_empty_message_is_the_agreed_wording():
    """The app (Member 4) and the answer layer (Member 3) show exactly this text for an empty result."""
    assert EMPTY_MESSAGE == "The knowledge graph has no data for that question."


def test_rows_and_scope_pass_through():
    rows = [{"driver": "Lewis Hamilton", "starts": 13, "wins": 6}]
    run, calls = fake_runner(rows)
    entities = {"drivers": [{"id": 1, "name": "Lewis Hamilton"}], "circuit": {"id": 9, "name": "Silverstone"},
                "year_to": 2019}
    result = retrieve("driver_performance", entities, run=run, run_graph_query=no_graph)
    assert result["rows"] == rows
    assert result["scope"] == TEMPLATES["driver_record"]["scope"]
    assert result["graph"] is None
    assert calls[0]["params"] == {"driver_id": 1, "year_from": None, "year_to": 2019, "circuit_id": 9}


def test_graph_runs_only_for_a_graphical_template_with_rows():
    graph = {"nodes": [{"key": "Driver:830"}], "edges": []}
    run, _ = fake_runner([{"finish": 1}])
    result = retrieve("race_result", {"race": GERMAN_GP_2019}, run=run,
                      run_graph_query=lambda cypher, params: graph)
    assert result["graph"] == graph

    run, _ = fake_runner([])
    result = retrieve("race_result", {"race": GERMAN_GP_2019}, run=run, run_graph_query=no_graph)
    assert result["graph"] is None


def fake_with_races(races, rows):
    """A stand-in for run_query: the race lookup returns `races`, every template returns `rows`."""
    calls = []

    def run(cypher, params):
        if cypher == RACE_AT_CIRCUIT_IN_YEAR:
            return races
        calls.append({"cypher": cypher, "params": params})
        return rows
    return run, calls


def test_circuit_and_year_become_the_race():
    """'Which driver gained the most places at Monza in 2021?' names the race by its circuit and year."""
    run, calls = fake_with_races([{"race_id": 1065, "race_name": "2021 Italian Grand Prix"}], [{"fact": "x"}])
    result = retrieve("qualifying_grid", {"circuit": {"id": 14, "name": "Monza"}, "season": 2021}, run=run,
                      run_graph_query=no_graph)
    assert result["template"] == "race_grid"
    assert result["params"]["race_id"] == 1065


def test_two_races_at_one_circuit_in_one_year_are_asked_about():
    races = [{"race_id": 1, "race_name": "2020 Austrian Grand Prix"}, {"race_id": 2, "race_name": "2020 Styrian Grand Prix"}]
    run, calls = fake_with_races(races, [{"x": 1}])
    result = retrieve("race_result", {"circuit": {"id": 70, "name": "x"}, "season": 2020}, run=run,
                      run_graph_query=no_graph)
    assert result["template"] is None
    assert result["missing"] == "which race: 2020 Austrian Grand Prix or 2020 Styrian Grand Prix"
    assert calls == []


def test_circuit_and_year_without_a_race_intent_stay_a_filter():
    run, calls = fake_with_races([{"race_id": 1065, "race_name": "2021 Italian Grand Prix"}], [{"wins": 0}])
    result = retrieve("driver_performance", {"drivers": [{"id": 846, "name": "x"}], "circuit": {"id": 14, "name": "x"},
                                             "season": 2021}, run=run, run_graph_query=no_graph)
    assert result["template"] == "driver_record"
    assert result["params"]["circuit_id"] == 14
    assert "race_id" not in result["params"]


def test_intents_without_templates_raise():
    with pytest.raises(ValueError):
        retrieve("out_of_scope", {})
    with pytest.raises(ValueError):
        retrieve("podium_prediction", {"drivers": [{"id": 846, "name": "Lando Norris"}]})


def test_user_text_never_reaches_cypher():
    """Only ids and years become parameters; a name that looks like Cypher is never part of the query."""
    trick = "Hamilton'}) MATCH (n) DETACH DELETE n //"
    run, calls = fake_runner([{"starts": 1}])
    retrieve("driver_performance", {"drivers": [{"id": 1, "name": trick}]}, run=run, run_graph_query=no_graph)
    assert calls[0]["cypher"] == TEMPLATES["driver_record"]["cypher"]
    assert trick not in calls[0]["cypher"]
    assert trick not in calls[0]["params"].values()


def test_ids_and_years_sent_as_text_become_integers():
    params = to_params({"drivers": [{"id": "1", "name": "x"}], "race": {"id": "1020", "name": "x", "year": 2019},
                        "season": "2021"})
    assert (params["driver_id"], params["race_id"], params["season"]) == (1, 1020, 2021)
    assert (params["year_from"], params["year_to"]) == (2021, 2021)


def test_a_one_year_range_is_a_season():
    """year_from == year_to (no season) is one season, so season_history gives the season summary."""
    params = to_params({"year_from": 2021, "year_to": 2021})
    assert params["season"] == 2021
    assert choose_template("season_history", params) == "season_summary"
