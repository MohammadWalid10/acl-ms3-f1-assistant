"""Checks on entity extraction (brief 1.b): years and ranges, then extract_entities on a small hand-made
copy of the graph's tables. Only the last test needs Neo4j (it skips when Neo4j is down)."""
import pytest

from nlu.entities import still_missing, extract_entities, extract_years, mentions
from retrieval.retrieve import is_reachable


@pytest.mark.parametrize("text, expected", [
    # A range, written five ways.
    ("How reliable was Williams between 2014 and 2021?", {"year_from": 2014, "year_to": 2021}),
    ("Ferrari's wins from 2014 to 2021", {"year_from": 2014, "year_to": 2021}),
    ("Hamilton's podiums 2014-2021", {"year_from": 2014, "year_to": 2021}),
    ("Hamilton's podiums 2014–2021", {"year_from": 2014, "year_to": 2021}),
    ("Points 2014 to 2021", {"year_from": 2014, "year_to": 2021}),
    ("Ferrari's wins from 2000 until 2004", {"year_from": 2000, "year_to": 2004}),
    ("Points from 2010 through 2015", {"year_from": 2010, "year_to": 2015}),
    ("Points since 2014 up to 2020", {"year_from": 2014, "year_to": 2020}),
    ("Wins after 2015 and before 2020", {"year_from": 2016, "year_to": 2019}),
    ("Wins in 2014, 2015 and 2016", {"year_from": 2014, "year_to": 2016}),
    ("Hamilton's wins since the 2015 season", {"year_from": 2015}),
    ("Wins before the 2015 season", {"year_to": 2014}),
    ("Points till 2015", {"year_to": 2015}),
    ("Wins prior to 2015", {"year_to": 2014}),
    ("Wins pre-2015", {"year_to": 2014}),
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


# ---------------------------------------------------------------------------------------------------------
# extract_entities, on a small hand-made copy of the graph's tables (real ids, names and years).
# It holds every name in the INTENTS examples, so tests/test_nlu_rule_classifier.py reuses it.

def driver(id, forename, surname, first, last, teams=()):
    return {"id": id, "name": forename + " " + surname, "forename": forename, "surname": surname,
            "first": first, "last": last, "teams": list(teams)}


def team(id, name, ref, first, last):
    return {"id": id, "name": name, "ref": ref, "first": first, "last": last}


TABLES = {
    "drivers": [
        driver(1, "Lewis", "Hamilton", 2007, 2024, [1, 131]), driver(708, "Duncan", "Hamilton", 1951, 1953, [133, 154]),
        driver(23, "Ralf", "Schumacher", 1997, 2007), driver(30, "Michael", "Schumacher", 1991, 2012),
        driver(854, "Mick", "Schumacher", 2021, 2022),
        driver(50, "Jos", "Verstappen", 1994, 2003), driver(830, "Max", "Verstappen", 2015, 2024),
        driver(846, "Lando", "Norris", 2019, 2024), driver(817, "Daniel", "Ricciardo", 2011, 2024),
        driver(815, "Sergio", "Pérez", 2011, 2024), driver(310, "Paddy", "Driver", 1963, 1974),
        driver(4, "Fernando", "Alonso", 2001, 2024), driver(822, "Valtteri", "Bottas", 2013, 2024, [3, 15, 51, 131]),
        driver(844, "Charles", "Leclerc", 2018, 2024), driver(832, "Carlos", "Sainz", 2015, 2024),
        driver(847, "George", "Russell", 2019, 2024), driver(849, "Nicholas", "Latifi", 2020, 2022),
        driver(857, "Oscar", "Piastri", 2023, 2024),
        driver(117, "Alain", "Prost", 1980, 1993), driver(360, "Bruce", "McLaren", 1958, 1970),
        driver(453, "Jackie", "Lewis", 1961, 1962), driver(250, "Carlos", "Pace", 1972, 1977),
        driver(71, "Damon", "Hill", 1992, 1999), driver(289, "Graham", "Hill", 1958, 1975),
        driver(829, "Will", "Stevens", 2014, 2015),
    ],
    "constructors": [
        team(1, "McLaren", "mclaren", 1968, 2024), team(6, "Ferrari", "ferrari", 1950, 2024),
        team(9, "Red Bull", "red_bull", 2005, 2024), team(131, "Mercedes", "mercedes", 1954, 2024),
        team(214, "Alpine F1 Team", "alpine", 2021, 2024), team(3, "Williams", "williams", 1975, 2024),
        team(210, "Haas F1 Team", "haas", 2016, 2024),
        team(20, "Prost", "prost", 1997, 2001), team(75, "Embassy Hill", "hill", 1975, 1975),
    ],
    "circuits": [
        {"id": 6, "name": "Circuit de Monaco", "city": "Monte-Carlo", "country": "Monaco", "ref": "monaco"},
        {"id": 9, "name": "Silverstone Circuit", "city": "Silverstone", "country": "UK", "ref": "silverstone"},
        {"id": 10, "name": "Hockenheimring", "city": "Hockenheim", "country": "Germany", "ref": "hockenheimring"},
        {"id": 14, "name": "Autodromo Nazionale di Monza", "city": "Monza", "country": "Italy", "ref": "monza"},
        {"id": 18, "name": "Autódromo José Carlos Pace", "city": "São Paulo", "country": "Brazil",
         "ref": "interlagos"},
        {"id": 70, "name": "Red Bull Ring", "city": "Spielberg", "country": "Austria", "ref": "red_bull_ring"},
        {"id": 79, "name": "Miami International Autodrome", "city": "Miami", "country": "USA", "ref": "miami"},
        {"id": 22, "name": "Suzuka Circuit", "city": "Suzuka", "country": "Japan", "ref": "suzuka"},
        {"id": 24, "name": "Yas Marina Circuit", "city": "Abu Dhabi", "country": "UAE", "ref": "yas_marina"},
        {"id": 39, "name": "Circuit Park Zandvoort", "city": "Zandvoort", "country": "Netherlands",
         "ref": "zandvoort"},
        {"id": 78, "name": "Losail International Circuit", "city": "Al Daayen", "country": "Qatar",
         "ref": "losail"},
        {"id": 38, "name": "Brands Hatch", "city": "Kent", "country": "UK", "ref": "brands_hatch"},
    ],
    "races": [
        {"id": 412, "name": "British Grand Prix", "year": 1986, "circuit_id": 38},
        {"id": 1020, "name": "German Grand Prix", "year": 2019, "circuit_id": 10},
        {"id": 1031, "name": "Austrian Grand Prix", "year": 2020, "circuit_id": 70},
        {"id": 1032, "name": "Styrian Grand Prix", "year": 2020, "circuit_id": 70},
        {"id": 1126, "name": "Miami Grand Prix", "year": 2024, "circuit_id": 79},
        {"id": 1128, "name": "Monaco Grand Prix", "year": 2024, "circuit_id": 6},
        {"id": 1038, "name": "Italian Grand Prix", "year": 2020, "circuit_id": 14},
        {"id": 1061, "name": "British Grand Prix", "year": 2021, "circuit_id": 9},
        {"id": 1065, "name": "Italian Grand Prix", "year": 2021, "circuit_id": 14},
        {"id": 1073, "name": "Abu Dhabi Grand Prix", "year": 2021, "circuit_id": 24},
        {"id": 1088, "name": "Dutch Grand Prix", "year": 2022, "circuit_id": 39},
        {"id": 1104, "name": "Monaco Grand Prix", "year": 2023, "circuit_id": 6},
        {"id": 1114, "name": "Japanese Grand Prix", "year": 2023, "circuit_id": 22},
        {"id": 1115, "name": "Qatar Grand Prix", "year": 2023, "circuit_id": 78},
        {"id": 1132, "name": "British Grand Prix", "year": 2024, "circuit_id": 9},
        {"id": 1136, "name": "Italian Grand Prix", "year": 2024, "circuit_id": 14},
    ],
}


def extract(message, intent="driver_performance"):
    return extract_entities(message, intent, TABLES)


def candidate_ids(item):
    return {candidate["id"] for candidate in item["candidates"]}


def test_brief_example():
    result = extract("How many wins did Hamilton have at Silverstone before 2020?")
    assert result["circuit"] == {"id": 9, "name": "Silverstone Circuit"}
    assert result["year_to"] == 2019
    assert "drivers" not in result
    assert result["ambiguous"][0]["text"] == "Hamilton"
    assert candidate_ids(result["ambiguous"][0]) == {1, 708}
    assert {"id": 1, "name": "Lewis Hamilton", "years": "2007-2024"} in result["ambiguous"][0]["candidates"]
    assert result["missing"] == []


def test_schumacher_three_candidates():
    result = extract("How many wins did Schumacher have?")
    assert "drivers" not in result
    assert len(result["ambiguous"]) == 1
    assert candidate_ids(result["ambiguous"][0]) == {23, 30, 854}


def test_schumacher_in_2021_is_mick():
    result = extract("How many points did Schumacher score in 2021?")
    assert result["drivers"][0]["id"] == 854
    assert result["ambiguous"] == []


def test_follow_up_season_only():
    result = extract("And in 2020?", "none")
    assert set(result) == {"season", "missing", "ambiguous"}
    assert result["season"] == 2020


def test_follow_up_driver_only():
    result = extract("What about Norris?", "none")
    assert set(result) == {"drivers", "missing", "ambiguous"}
    assert result["drivers"] == [{"id": 846, "name": "Lando Norris"}]


def test_pronoun_fills_nothing():
    result = extract("How many points did he score in 2019?")
    assert "drivers" not in result
    assert result["season"] == 2019
    assert result["missing"] == ["driver"]  # Member 4 fills it from the cache


def test_head_to_head_two_drivers_in_order():
    result = extract("Who finished ahead more often, Norris or Ricciardo at McLaren?", "head_to_head")
    assert [d["id"] for d in result["drivers"]] == [846, 817]
    assert result["constructor"] == {"id": 1, "name": "McLaren"}
    assert result["missing"] == []


@pytest.mark.parametrize("message", [
    "Who won the 2019 German Grand Prix?",
    "Who won the German GP 2019?",
    "Who won the German Grand Prix in 2019?",
])
def test_race_by_name_and_year(message):
    result = extract(message, "race_result")
    assert result["race"] == {"id": 1020, "name": "German Grand Prix", "year": 2019}
    assert "season" not in result  # the race's year is not read a second time
    assert result["missing"] == []


def test_gp_city_not_a_circuit():
    result = extract("Predict Norris at the 2024 Miami Grand Prix.", "podium_prediction")
    assert result["race"]["id"] == 1126
    assert "circuit" not in result


def test_team_alias():
    assert extract("How many wins did redbull get?", "constructor_performance")["constructor"]["id"] == 9
    assert extract("Points for Mercedes AMG in 2019", "constructor_performance")["constructor"]["id"] == 131


def test_circuit_by_city_and_alias():
    assert extract("Races held in Sao Paulo", "circuit_info")["circuit"]["id"] == 18
    assert extract("Where is Interlagos?", "circuit_info")["circuit"]["id"] == 18


def test_circuit_plus_year_becomes_race_for_prediction():
    result = extract("Predict Norris at Miami in 2024", "podium_prediction")
    assert result["race"] == {"id": 1126, "name": "Miami Grand Prix", "year": 2024}
    assert result["drivers"] == [{"id": 846, "name": "Lando Norris"}]
    assert result["missing"] == []


def test_circuit_plus_year_stays_for_driver_questions():
    # driver_performance does not need a race, so the circuit and the season are kept as they are.
    result = extract("How many points did Norris score at Miami in 2024?")
    assert result["circuit"]["id"] == 79 and result["season"] == 2024 and "race" not in result


def test_missing_entities():
    assert extract("Who won?", "race_result")["missing"] == ["race"]
    assert extract("Who got pole?", "qualifying_grid")["missing"] == ["race or driver"]
    assert extract("Was Norris faster?", "head_to_head")["missing"] == ["second driver"]
    assert extract("Which drivers changed teams since 2016?", "season_history")["missing"] == ["season"]


def test_common_word_surnames_need_full_name():
    result = extract("Which driver won the most races at Monza?", "circuit_info")
    assert "drivers" not in result and result["ambiguous"] == []
    assert extract("How many races did Paddy Driver start?")["drivers"][0]["id"] == 310


@pytest.mark.parametrize("message", ["perez points", "PÉREZ points", "Pérez's points", "Checo's points"])
def test_driver_accent_and_possessive(message):
    assert extract(message)["drivers"] == [{"id": 815, "name": "Sergio Pérez"}]


def test_two_races_at_one_circuit_in_a_year_is_ambiguous():
    result = extract("Predict Verstappen at the Red Bull Ring in 2020", "podium_prediction")
    assert result["drivers"] == [{"id": 830, "name": "Max Verstappen"}]  # Jos stopped racing in 2003
    assert "race" not in result and "constructor" not in result  # "Red Bull Ring" is not the team
    assert len(result["ambiguous"]) == 1
    assert candidate_ids(result["ambiguous"][0]) == {1031, 1032}
    assert result["missing"] == []


def test_race_in_a_year_without_data():
    # The race is named, so asking for it again would loop: "no_race" tells the app the data has no such race.
    result = extract("Who won the 2025 Monaco Grand Prix?", "race_result")
    assert "race" not in result
    assert result["season"] == 2025
    assert result["no_race"] == "2025 Monaco Grand Prix"
    assert result["missing"] == []


@pytest.mark.parametrize("message", ["", "   ", "?"])
def test_empty_message(message):
    assert extract(message) == {"missing": ["driver"], "ambiguous": []}
    assert extract(message, "none") == {"missing": [], "ambiguous": []}


def test_mentions():
    assert mentions("Who won the 2019 German Grand Prix?", TABLES) == {"race"}
    assert mentions("How many wins did Hamilton have at Silverstone before 2020?", TABLES) == \
        {"driver", "circuit", "year"}
    assert mentions("How many points did Ferrari score?", TABLES) == {"team"}
    assert mentions("What is the best pizza place in Cairo?", TABLES) == set()


@pytest.mark.skipif(not is_reachable(), reason="Neo4j is not reachable with config.txt")
def test_live_brief_example():
    result = extract_entities("How many wins did Hamilton have at Silverstone before 2020?", "driver_performance")
    assert result["circuit"] == {"id": 9, "name": "Silverstone Circuit"}
    assert result["year_to"] == 2019
    assert candidate_ids(result["ambiguous"][0]) == {1, 708}
    assert result["missing"] == []


def test_surname_that_is_a_team_name_is_the_driver_when_a_driver_is_needed():
    # Review: "Prost" is also a team; a driver question that names no other driver means Alain Prost.
    result = extract("How many wins did Prost have in 1989?")
    assert result["drivers"] == [{"id": 117, "name": "Alain Prost"}]
    assert "constructor" not in result
    assert extract("How reliable was Prost?", "constructor_performance")["constructor"]["id"] == 20


def test_team_name_stays_a_team_when_the_drivers_are_already_named():
    # McLaren is also Bruce McLaren's surname, but the two drivers here are named, so McLaren is the team.
    result = extract("Who finished ahead more often, Norris or Ricciardo at McLaren?", "head_to_head")
    assert [d["id"] for d in result["drivers"]] == [846, 817]
    assert result["constructor"] == {"id": 1, "name": "McLaren"}


def test_still_missing_is_computed_on_the_merged_entities():
    # "And in 2020?" alone lacks a driver; after the app merges the cached driver, nothing is missing.
    follow_up = extract("And in 2020?")
    assert follow_up["missing"] == ["driver"]
    merged = {"drivers": [{"id": 846, "name": "Lando Norris"}], **follow_up}
    assert still_missing(merged, "driver_performance") == []
    assert still_missing({"season": 2020}, "driver_performance") == ["driver"]
    assert still_missing({"drivers": [{"id": 846, "name": "Lando Norris"}]}, "head_to_head") == ["second driver"]


def test_a_surname_nobody_raced_with_in_those_years_is_asked_not_guessed():
    # The only driver surnamed Alonso raced from 2001: "Alonso" in 1990 is asked about, not taken.
    result = extract("How many points did Alonso score in 1990?")
    assert "drivers" not in result
    assert result["ambiguous"] == [{"text": "Alonso",
                                    "candidates": [{"id": 4, "name": "Fernando Alonso", "years": "2001-2024"}]}]
    # A full name is kept in a year the driver did not race: the answer is then empty, not a question.
    assert extract("How many wins did Lando Norris have in 2015?")["drivers"] == [{"id": 846, "name": "Lando Norris"}]


def test_a_surname_that_is_also_a_first_name_means_either_driver():
    # "Lewis" is Jackie Lewis's surname and Lewis Hamilton's first name. With no year both are asked about
    # (before, Jackie Lewis was taken outright); in 2020 only Lewis Hamilton was racing.
    no_year = extract("How many wins does Lewis have?")
    assert "drivers" not in no_year
    assert no_year["ambiguous"] == [{"text": "Lewis",
                                     "candidates": [{"id": 453, "name": "Jackie Lewis", "years": "1961-1962"},
                                                    {"id": 1, "name": "Lewis Hamilton", "years": "2007-2024"}]}]
    assert extract("How many points did Lewis score in 2020?")["drivers"] == [{"id": 1, "name": "Lewis Hamilton"}]


def test_a_capitalised_first_name_names_the_driver():
    # "What about Max?" used to name nobody, so the follow-up kept the cached driver. A first name written
    # with a capital after the first word now counts (in this small table, only Max Verstappen is a Max).
    assert extract("What about Max?")["drivers"] == [{"id": 830, "name": "Max Verstappen"}]
    assert extract("How many points did Max score in 2021?")["drivers"] == [{"id": 830, "name": "Max Verstappen"}]
    # Like a surname, a first name whose drivers all raced in other years is asked about, not taken.
    early = extract("How many points did Lando score in 2015?")
    assert "drivers" not in early
    assert early["ambiguous"] == [{"text": "Lando", "candidates": [{"id": 846, "name": "Lando Norris",
                                                                     "years": "2019-2024"}]}]


def test_first_names_that_are_everyday_words_stay_words():
    # The capital and the position keep ordinary words out: "Will" opens the question, "max" is lower case.
    will = extract("Will Leclerc finish on the podium?", "podium_prediction")
    assert will["drivers"] == [{"id": 844, "name": "Charles Leclerc"}]
    assert "drivers" not in extract("what about max?")
    # A full name is matched once: "Max" inside "Max Verstappen" is not read again.
    assert extract("How many points did Max Verstappen score?")["drivers"] == [{"id": 830, "name": "Max Verstappen"}]


def test_everyday_words_are_not_surnames():
    result = extract("Who had the better race pace in 2022, Leclerc or Sainz?", "head_to_head")
    assert result["drivers"] == [{"id": 844, "name": "Charles Leclerc"}, {"id": 832, "name": "Carlos Sainz"}]


@pytest.mark.parametrize("message", ["How many times did Hamilton win the British Grand Prix 2021-2024?",
                                     "Hamilton's wins at the British Grand Prix 2021 to 2024"])
def test_grand_prix_name_before_a_year_range_is_not_one_race(message):
    result = extract(message)
    assert "race" not in result and "season" not in result
    assert (result["year_from"], result["year_to"]) == (2021, 2024)


@pytest.mark.parametrize("message, intent, expected", [
    # The team was not racing in that year but a driver with that surname was: the driver.
    ("How many times did Hill retire in 1996?", "retirements", {"drivers": [{"id": 71, "name": "Damon Hill"}]}),
    ("How many wins did Prost have in 1989?", "constructor_performance",
     {"drivers": [{"id": 117, "name": "Alain Prost"}]}),
    # The team was racing and the driver was not: the team.
    ("How many times did Prost retire in 2000?", "retirements", {"constructor": {"id": 20, "name": "Prost"}}),
    ("How many points did McLaren score in 2019?", "constructor_performance",
     {"constructor": {"id": 1, "name": "McLaren"}}),
])
def test_team_or_driver_by_who_was_racing_that_year(message, intent, expected):
    result = extract(message, intent)
    assert {key: result.get(key) for key in expected} == expected
    assert ("constructor" in result) == ("constructor" in expected)


def test_grand_prix_name_without_a_year_is_its_circuit():
    assert extract("How many times has Hamilton won the Monaco Grand Prix?")["circuit"] == \
        {"id": 6, "name": "Circuit de Monaco"}
    # Held at two circuits: narrowed by the message's years, else asked.
    assert extract("Hamilton's wins at the British Grand Prix since 2000")["circuit"]["id"] == 9
    result = extract("Who has won the British Grand Prix most often?", "circuit_info")
    assert "circuit" not in result
    assert result["ambiguous"][0]["text"] == "British Grand Prix"
    assert candidate_ids(result["ambiguous"][0]) == {9, 38}
    assert result["missing"] == []


def test_circuit_and_year_with_no_race_is_flagged():
    # Monaco had no Grand Prix in 2020 (the fixture, like the graph, has none).
    result = extract("Who won at Monaco in 2020?", "race_result")
    assert result["no_race"] == "Circuit de Monaco 2020"
    assert result["missing"] == []
    assert "no_race" not in extract("Who won the 2019 German Grand Prix?", "race_result")


def test_racing_team_named_before_the_drivers_stays_the_team():
    result = extract("Compare McLaren teammates Prost and Norris in 1989", "head_to_head")
    assert result["constructor"] == {"id": 1, "name": "McLaren"}
    assert result["drivers"][0] == {"id": 117, "name": "Alain Prost"}
    assert all(item["text"] != "McLaren" for item in result["ambiguous"])


def test_a_named_team_narrows_a_shared_surname():
    # Duncan Hamilton (1951-53) never drove for Mercedes, so "Hamilton ... at Mercedes" is Lewis.
    result = extract("Compare Hamilton and Bottas as teammates at Mercedes.", "head_to_head")
    assert result["drivers"] == [{"id": 1, "name": "Lewis Hamilton"}, {"id": 822, "name": "Valtteri Bottas"}]
    assert result["ambiguous"] == []


def test_a_follow_up_without_a_year_is_narrowed_by_the_conversation():
    context = {"race": {"id": 1115, "name": "Qatar Grand Prix", "year": 2023}}
    result = extract_entities("What about Verstappen?", "pit_stops", TABLES, context=context)
    assert result["drivers"] == [{"id": 830, "name": "Max Verstappen"}] and result["ambiguous"] == []
    assert "race" not in result  # the conversation narrows the names; it is not copied into the result
    assert len(extract("What about Verstappen?", "pit_stops")["ambiguous"]) == 1  # no conversation: asked
    # The message's own year wins over the conversation's.
    result = extract_entities("What about Verstappen in 1998?", "driver_performance", TABLES,
                              context={"season": 2023})
    assert result["drivers"] == [{"id": 50, "name": "Jos Verstappen"}]


def test_an_unknown_full_name_is_not_read_as_a_first_name():
    tables = TABLES  # Will Stevens (829) is the only Will
    # "Power" is a surname the graph does not hold, so "Will" is not Will Stevens: the driver is asked for.
    result = extract_entities("How many points did Will Power score?", "driver_performance", tables)
    assert "drivers" not in result and result["missing"] == ["driver"]
    assert extract_entities("What about Will?", "driver_performance", tables)["drivers"] == [
        {"id": 829, "name": "Will Stevens"}]


def test_a_second_team_is_reported_not_dropped():
    result = extract("How many points did Ferrari and McLaren score in 2020?", "constructor_performance")
    assert result["constructor"] == {"id": 6, "name": "Ferrari"}
    assert result["extra"] == [{"slot": "team", "id": 1, "name": "McLaren"}]
    assert "extra" not in extract("How many points did Ferrari score in 2020?", "constructor_performance")
