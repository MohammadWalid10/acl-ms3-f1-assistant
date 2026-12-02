"""Checks on entity extraction (brief 1.b): years and ranges first. No Neo4j needed for these."""
import pytest

from nlu.entities import extract_years


@pytest.mark.parametrize("text, expected", [
    # A range, written five ways.
    ("How reliable was Williams between 2014 and 2021?", {"year_from": 2014, "year_to": 2021}),
    ("Ferrari's wins from 2014 to 2021", {"year_from": 2014, "year_to": 2021}),
    ("Hamilton's podiums 2014-2021", {"year_from": 2014, "year_to": 2021}),
    ("Hamilton's podiums 2014–2021", {"year_from": 2014, "year_to": 2021}),
    ("Points 2014 to 2021", {"year_from": 2014, "year_to": 2021}),
    # One end only.
    ("How many wins did Hamilton have at Silverstone before 2020?", {"year_to": 2019}),
    ("Norris's points until 2020", {"year_to": 2020}),
    ("Norris's points up to 2020", {"year_to": 2020}),
    ("Norris's points through 2020", {"year_to": 2020}),
    ("How many podiums has McLaren had since 2016?", {"year_from": 2016}),
    ("Alonso's starts from 2016", {"year_from": 2016}),
    ("Wins after 2015", {"year_from": 2016}),
    # Two separate years, and a single season.
    ("How did Red Bull do in 2021, and in 2019?", {"year_from": 2019, "year_to": 2021}),
    ("How many points did Ferrari score in 2019?", {"season": 2019}),
])
def test_year_rules(text, expected):
    result = extract_years(text)
    years = {key: value for key, value in result.items() if key != "consumed"}
    assert years == expected


def test_consumed_lists_the_matched_years():
    # So Task 4 does not read a race's year a second time.
    assert extract_years("between 2014 and 2021")["consumed"] == ["2014", "2021"]
    assert extract_years("Who won the 2019 German Grand Prix?")["consumed"] == ["2019"]


def test_no_year():
    assert extract_years("Who has won the most races at Monza?") == {"consumed": []}


def test_follow_up_year_only():
    assert extract_years("2021?") == {"season": 2021, "consumed": ["2021"]}


def test_numbers_that_are_not_years():
    # Lap 30, P5 and a 3-digit or 5-digit number are not years.
    assert extract_years("What was Norris's time on lap 30 from P5?") == {"consumed": []}
    assert extract_years("Car 1999 and 20210") == {"season": 1999, "consumed": ["1999"]}
