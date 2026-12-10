"""Checks on the name tables the entity extractor matches against (brief 1.b).

The first three tests use a fake `run` that returns a tiny table, so they need no Neo4j. The live tests
check the real counts and that every alias points at an existing id; they skip when Neo4j is down.
"""
import pytest

import nlu.names as names
from nlu.names import (CIRCUIT_ALIASES, DRIVER_ALIASES, TEAM_ALIASES, get_tables, load_tables,
                       normalise)
from retrieval.retrieve import is_reachable

# One row per query, chosen by a column only that query returns.
FAKE_ROWS = {
    "AS forename": [{"id": 815, "name": "Sergio Pérez", "forename": "Sergio", "surname": "Pérez",
                     "first": 2011, "last": 2024, "teams": [9]}],
    "AS circuit_id": [{"id": 1020, "name": "German Grand Prix", "year": 2019, "circuit_id": 20}],
    "AS city": [{"id": 18, "name": "Autódromo José Carlos Pace", "city": "São Paulo", "country": "Brazil",
                 "ref": "interlagos"}],
    "AS ref": [{"id": 9, "name": "Red Bull", "ref": "red_bull"}],
}


def fake_run(cypher, params):
    for column, rows in FAKE_ROWS.items():  # circuits also return "ref", so "AS city" is checked first
        if column in cypher:
            return rows
    raise AssertionError("unexpected query: " + cypher)


def test_normalise():
    assert normalise("Pérez's") == "perez s"
    assert normalise("  São-Paulo!! ") == "sao paulo"
    assert normalise("NÜRBURGRING") == "nurburgring"
    assert normalise("Tom Belsø") == "tom belso"  # letters NFKD does not split still become ASCII


def test_load_tables_shapes():
    tables = load_tables(run=fake_run)
    assert set(tables) == {"drivers", "constructors", "circuits", "races"}
    assert set(tables["drivers"][0]) == {"id", "name", "forename", "surname", "first", "last", "teams"}
    assert set(tables["constructors"][0]) == {"id", "name", "ref"}
    assert set(tables["circuits"][0]) == {"id", "name", "city", "country", "ref"}
    assert set(tables["races"][0]) == {"id", "name", "year", "circuit_id"}


def test_get_tables_loads_once(monkeypatch):
    calls = []

    def counting_run(cypher, params):
        calls.append(cypher)
        return fake_run(cypher, params)

    monkeypatch.setattr(names, "TABLES", None)
    first = get_tables(run=counting_run)
    second = get_tables(run=counting_run)
    assert first is second
    assert len(calls) == 4  # four queries the first time, none the second


live = pytest.mark.skipif(not is_reachable(), reason="Neo4j is not reachable with config.txt")


@live
def test_tables_counts():
    tables = load_tables()
    assert len(tables["drivers"]) == 861
    assert len(tables["constructors"]) == 212
    assert len(tables["circuits"]) == 77
    assert len(tables["races"]) == 1125


@live
def test_alias_ids_exist():
    tables = load_tables()
    for aliases, table in [(TEAM_ALIASES, "constructors"), (CIRCUIT_ALIASES, "circuits"),
                           (DRIVER_ALIASES, "drivers")]:
        ids = {row["id"] for row in tables[table]}
        for alias, alias_id in aliases.items():
            assert alias_id in ids, (alias, alias_id)
            assert alias == normalise(alias), alias  # stored the way messages are normalised
