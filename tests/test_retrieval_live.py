"""Every template on the live Milestone 2 graph, and known answers checked against MS1's CSVs with pandas.

The graph was built from the same Kaggle CSVs, so a pandas count on the CSVs is an independent check of
each template. These tests skip (with the reason shown) when Neo4j or the MS1 data folder is not
reachable, so the rest of the suite still runs on a teammate's PC.
"""
import os
import re

import pandas as pd
import pytest
from neo4j.exceptions import ClientError

from ms1_export.check_bundle import TABLE_PATH
from retrieval.retrieve import (driver_name_of, is_reachable, race_name_of, retrieve, run_query,
                                run_template, to_params)
from retrieval.templates import TEMPLATES
from shared.config import REPO_ROOT

MS1_DATA = os.path.join(REPO_ROOT, "..", "MS1", "acl-ms1-f1-podium-prediction", "f1_dataset")
NOT_STARTED = ["Did not qualify", "Did not prequalify", "Withdrew"]


pytestmark = pytest.mark.skipif(not is_reachable(), reason="Neo4j is not reachable with config.txt")
needs_csvs = pytest.mark.skipif(not os.path.isdir(MS1_DATA), reason="MS1's f1_dataset folder is not next to this repo")


def run(name, **given):
    """The rows of one template, sent exactly the parameters the app would send it."""
    all_params = to_params({})
    all_params.update(given)
    return run_template(name, all_params)["rows"]


def csv(name):
    return pd.read_csv(os.path.join(MS1_DATA, name + ".csv"), na_values=["\\N"])


def results_with_races():
    """results.csv joined with races.csv (year, circuit) and status.csv (status text)."""
    races = csv("races")[["raceId", "year", "circuitId", "name", "date"]]
    return csv("results").merge(races, on="raceId").merge(csv("status"), on="statusId")


# One sample parameter set per template, each with a known non-empty answer.
SAMPLES = {
    "driver_record": {"driver_id": 1, "circuit_id": 9, "year_to": 2019},
    "constructor_record": {"constructor_id": 3, "year_from": 2014, "year_to": 2021},
    "teammate_head_to_head": {"driver_id": 846, "driver_2_id": 817},
    "race_classification": {"race_id": 1020},
    "circuit_facts": {"circuit_id": 6},
    "race_grid": {"race_id": 1065},
    "driver_qualifying": {"driver_id": 830, "year_from": 2023, "year_to": 2023},
    "race_pit_stops": {"race_id": 1115},
    "team_pit_stops": {"constructor_id": 9, "year_from": 2023, "year_to": 2023},
    "season_summary": {"season": 2021},
    "team_changes": {"year_from": 2020, "year_to": 2021},
    "driver_retirements": {"driver_id": 1, "year_from": 2019, "year_to": 2019},
    "constructor_retirements": {"constructor_id": 3, "year_from": 2014, "year_to": 2021},
    "driver_circuit_before": {"driver_id": 846, "race_id": 1144},
    "driver_season_before": {"driver_id": 846, "race_id": 1144},
    "team_season_before": {"constructor_id": 1, "race_id": 1144},
}


def test_every_template_has_a_sample():
    assert sorted(SAMPLES) == sorted(TEMPLATES)


def test_every_template_runs_and_returns_named_columns():
    for name, given in SAMPLES.items():
        rows = run(name, **given)
        assert len(rows) >= 1, f"{name} returned no rows"
        for column in rows[0]:
            # Neo4j names an unnamed column after its expression ("d.surname", "count(r)").
            assert re.fullmatch(r"\w+", column), f"{name}: column '{column}' is an unnamed expression"


def test_graph_queries_run():
    for name, template in TEMPLATES.items():
        if template["graph_cypher"] is not None:
            all_params = to_params({})
            all_params.update(SAMPLES[name])
            graph = run_template(name, all_params)["graph"]
            assert len(graph["nodes"]) >= 1, f"{name}: the subgraph query returned nothing"


def test_optional_slot_off_means_no_filter():
    career = run("driver_record", driver_id=1)[0]
    one_season = run("driver_record", driver_id=1, year_from=2021, year_to=2021)[0]
    assert career["wins"] >= one_season["wins"]
    assert career["starts"] > one_season["starts"]


def test_no_data_gives_no_rows():
    assert run("driver_record", driver_id=846, year_from=2015, year_to=2015) == []   # Norris's first season is 2019
    assert run("race_pit_stops", race_id=71) == []                                    # 2005: pit stops start in 2011
    assert run("season_summary", season=2026) == []                                   # after the last season


def test_first_visit_has_no_earlier_circuit_facts():
    """A driver racing at a circuit for the first time (per MS1's table) has no earlier starts there."""
    table = pd.read_csv(TABLE_PATH)
    first_visits = table[(table.raceId == 1144) & (table.first_visit_circuit == 1)]
    assert len(first_visits) >= 1
    for driver_id in first_visits.driverId:
        assert run("driver_circuit_before", driver_id=int(driver_id), race_id=1144) == []


def test_renamed_teams_are_not_team_changes():
    """A team that disappears while another appears is a rename (Racing Point -> Aston Martin), not a move."""
    row = run("team_changes", year_from=2023, year_to=2024)[0]
    assert row["drivers_changed"] == 0
    assert len(row["renamed_team_only"]) >= 1
    row = run("team_changes", year_from=2020, year_to=2021)[0]
    moved = " ".join(row["changes"])
    renamed = " ".join(row["renamed_team_only"])
    assert "Carlos Sainz (McLaren to Ferrari)" in moved
    assert "Lance Stroll" in renamed and "Esteban Ocon" in renamed
    assert row["drivers_changed"] == len(row["changes"])


def test_zero_retirements_is_a_row_not_empty():
    rows = run("driver_retirements", driver_id=1, year_from=2019, year_to=2019)
    assert len(rows) == 1
    assert rows[0]["not_classified"] == 0


@needs_csvs
def test_hamilton_silverstone_before_2020():
    row = run("driver_record", driver_id=1, circuit_id=9, year_to=2019)[0]
    data = results_with_races()
    mine = data[(data.driverId == 1) & (data.circuitId == 9) & (data.year <= 2019) & ~data.status.isin(NOT_STARTED)]
    assert (row["starts"], row["wins"]) == (13, 6)                       # the brief's example question
    assert (mine.raceId.nunique(), int((mine.position == 1).sum())) == (13, 6)


@needs_csvs
def test_race_winner_matches_pandas():
    rows = run("race_classification", race_id=1020)
    data = results_with_races()
    winner_id = data[(data.raceId == 1020) & (data.positionOrder == 1)].driverId.iloc[0]
    drivers = csv("drivers")
    winner = drivers[drivers.driverId == winner_id].iloc[0]
    assert rows[0]["finish"] == 1
    assert rows[0]["driver"] == winner.forename + " " + winner.surname


@needs_csvs
def test_williams_reliability_matches_pandas():
    row = run("constructor_record", constructor_id=3, year_from=2014, year_to=2021)[0]
    data = results_with_races()
    mine = data[(data.constructorId == 3) & (data.year >= 2014) & (data.year <= 2021)]
    classified = mine.status.eq("Finished") | mine.status.str.startswith("+")
    assert row["entries"] == len(mine)
    assert row["classified_entries"] == int(classified.sum())


@needs_csvs
def test_verstappen_2023_qualifying_matches_pandas():
    row = run("driver_qualifying", driver_id=830, year_from=2023, year_to=2023)[0]
    races = csv("races")
    qualifying = csv("qualifying").merge(races[["raceId", "year"]], on="raceId")
    mine = qualifying[(qualifying.driverId == 830) & (qualifying.year == 2023)]
    assert row["qualifying_sessions"] == len(mine)
    assert row["fastest_in_qualifying"] == int((mine.position == 1).sum())
    assert row["q3_appearances"] == int(mine.q3.notna().sum())


@needs_csvs
def test_fastest_stop_matches_pandas():
    rows = run("race_pit_stops", race_id=1115)
    stops = csv("pit_stops")
    mine = stops[(stops.raceId == 1115) & (stops.milliseconds < 120000)]
    fastest = mine.sort_values("milliseconds").iloc[0]
    drivers = csv("drivers")
    driver = drivers[drivers.driverId == fastest.driverId].iloc[0]
    assert rows[0]["fastest_pit_lane_time_s"] == round(fastest.milliseconds / 1000.0, 3)
    assert rows[0]["driver"] == driver.forename + " " + driver.surname


@needs_csvs
def test_season_summary_matches_pandas():
    row = run("season_summary", season=2021)[0]
    data = results_with_races()
    season = data[data.year == 2021]
    assert row["races"] == csv("races").query("year == 2021").shape[0]
    assert row["different_winners"] == season[season.position == 1].driverId.nunique()


# ---------------------------------------------------------------- retrieve() end to end on the live graph
# Milestone 2's relationship directions: each type with its (start label, end label).
MS2_DIRECTIONS = {"FOR_RACE": ("Result", "Race"), "BY_DRIVER": ("Result", "Driver"),
                  "FOR_CONSTRUCTOR": ("Result", "Constructor"), "AT_CIRCUIT": ("Race", "Circuit"),
                  "IN_SEASON": ("Race", "Season"), "HAS_STATUS": ("Result", "Status")}


def test_write_is_refused():
    """Queries run in read transactions. The probe matches no node (driverId -1) and would change nothing."""
    with pytest.raises(ClientError) as refused:
        run_query("MATCH (d:Driver {driverId: -1}) SET d.surname = d.surname RETURN count(d) AS changed", {})
    assert refused.value.code == "Neo.ClientError.Statement.AccessMode"


def test_pit_stops_in_2005_is_empty_with_a_trace():
    result = retrieve("pit_stops", {"race": {"id": 71, "name": "Australian Grand Prix", "year": 2005}})
    assert result["rows"] == []
    assert result["template"] == "race_pit_stops"
    assert result["cypher"] is not None
    assert result["graph"] is None


def test_race_classification_graph_follows_ms2_directions():
    result = retrieve("race_result", {"race": {"id": 1020, "name": "German Grand Prix", "year": 2019}})
    graph = result["graph"]
    labels_by_key = {}
    for node in graph["nodes"]:
        labels_by_key[node["key"]] = node["label"]
    assert "Race:1020" in labels_by_key
    assert len([label for label in labels_by_key.values() if label == "Driver"]) == 3   # the podium
    for edge in graph["edges"]:
        start_label, end_label = MS2_DIRECTIONS[edge["type"]]
        assert labels_by_key[edge["source"]] == start_label
        assert labels_by_key[edge["target"]] == end_label
        assert edge["statement"].startswith("(" + start_label + " ")


def test_circuit_and_year_on_the_live_graph():
    """The brief's example names the race by circuit and year: 'at Monza in 2021'."""
    result = retrieve("qualifying_grid", {"circuit": {"id": 14, "name": "Monza"}, "season": 2021})
    assert result["params"]["race_id"] == 1065
    gained = [row for row in result["rows"] if row["fact"] == "most places gained"][0]
    assert gained["driver"] == "Valtteri Bottas"
    # The Red Bull Ring (circuit 70) held two races in 2020: the user is asked which one.
    result = retrieve("race_result", {"circuit": {"id": 70, "name": "Red Bull Ring"}, "season": 2020})
    assert result["template"] is None
    assert result["missing"].startswith("which race: ") and " or " in result["missing"]


@needs_csvs
def test_shared_drive_podium_counts_once_per_race():
    """Farina (642) has two podium results in the 1955 Argentine GP, a shared drive: one podium, not two."""
    row = run("driver_record", driver_id=642, year_from=1955, year_to=1955)[0]
    data = results_with_races()
    mine = data[(data.driverId == 642) & (data.year == 1955) & ~data.status.isin(NOT_STARTED)]
    assert row["podiums"] == mine[mine.positionOrder <= 3].raceId.nunique()
    assert row["wins"] == mine[mine.position == 1].raceId.nunique()


@needs_csvs
def test_pit_stop_average_is_for_the_whole_race():
    """The average is total stops / starters, and a driver filter does not change it."""
    everyone = run("race_pit_stops", race_id=1061)
    one = run("race_pit_stops", race_id=1061, driver_id=1)
    assert len(one) == 1 and one[0]["driver"] == "Lewis Hamilton"
    assert one[0]["average_stops_per_starter"] == everyone[0]["average_stops_per_starter"]
    data = results_with_races()
    starters = data[(data.raceId == 1061) & ~data.status.isin(NOT_STARTED)].driverId.nunique()
    stops = csv("pit_stops")
    total = len(stops[(stops.raceId == 1061) & (stops.milliseconds < 120000)])
    assert everyone[0]["average_stops_per_starter"] == round(total / starters, 2)


def test_names_for_display():
    assert driver_name_of(102) == "Ayrton Senna"
    assert race_name_of(321) == "1990 United States Grand Prix"


def test_poles_before_qualifying_data_come_from_the_grid():
    # Qualifying nodes start in 1994; Result.grid holds the pole sitter for every year.
    row = run("driver_qualifying", driver_id=102, year_from=1988, year_to=1988)[0]  # Ayrton Senna
    assert row["started_from_pole"] == 13 and row["qualifying_sessions"] == 0
    rows = run("race_grid", race_id=374)  # the 1988 Monaco Grand Prix
    assert [(row["fact"], row["driver"]) for row in rows if row["grid"] == 1] == [("grid top 3", "Ayrton Senna")]


def test_race_pit_stops_for_one_team():
    rows = run("race_pit_stops", race_id=1115, constructor_id=6)  # Ferrari at the 2023 Qatar Grand Prix
    assert len(rows) > 0
    assert {row["driver"] for row in rows} <= {"Charles Leclerc", "Carlos Sainz"}
    assert {row["constructor"] for row in rows} == {"Ferrari"}
