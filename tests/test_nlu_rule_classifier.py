"""Checks on the rule-based intent classifier (brief 1.a). No Neo4j needed: the names come from the small
copy of the graph's tables in test_nlu_entities.py, which holds every name in the INTENTS examples."""
import pytest

from nlu.intents import INTENTS
from nlu.rule_classifier import classify_rules
from test_nlu_entities import TABLES

EXAMPLES = [(example, label) for label in INTENTS for example in INTENTS[label]["examples"]]


def label_of(message):
    return classify_rules(message, TABLES)["intent"]


@pytest.mark.parametrize("message, label", EXAMPLES)
def test_every_example_gets_its_label(message, label):
    assert label_of(message) == label


def test_output_shape():
    result = classify_rules("Who won the 2019 German Grand Prix?", TABLES)
    assert set(result) == {"intent", "method", "raw"}
    assert result["method"] == "rules"
    assert result["raw"] != ""  # which rule decided, for the error analysis


@pytest.mark.parametrize("message", ["And in 2020?", "What about Norris?", "2021?", "What about him?"])
def test_follow_ups_are_none(message):
    assert label_of(message) == "none"


@pytest.mark.parametrize("message", ["What is the capital of France?", "Write me a poem about the sea",
                                     "How do I cook pasta?"])
def test_non_f1_is_out_of_scope(message):
    assert label_of(message) == "out_of_scope"


def test_predict_beats_podium():
    assert label_of("Will Norris get a podium at the 2024 Miami GP?") == "podium_prediction"
    assert label_of("What was the podium at the 2024 Miami GP?") == "race_result"


def test_team_vs_driver_points():
    assert label_of("How many points did Ferrari score in 2019?") == "constructor_performance"
    assert label_of("How many points did Leclerc score in 2019?") == "driver_performance"


def test_season_word_with_a_driver_is_performance():
    # "season" alone points to season_history, but a named driver makes it his own record.
    assert label_of("How many wins did Norris have in the 2024 season?") == "driver_performance"


def test_grand_prix_without_a_year_is_race_result():
    # retrieve() then asks for the year (missing "race").
    assert label_of("Who won the German Grand Prix?") == "race_result"


def test_year_after_2024_is_out_of_scope():
    assert label_of("Who won the 2025 Monaco Grand Prix?") == "out_of_scope"


@pytest.mark.parametrize("message", ["", "   ", "?"])
def test_empty_message_is_unsure(message):
    assert label_of(message) == "unsure"


def test_f1_but_unclear_is_unsure():
    assert label_of("Tell me something interesting about Ferrari and Hamilton in Formula 1 history") == "unsure"


@pytest.mark.parametrize("message", ["How did Verstappen do in 2023?", "Which circuit is Interlagos?",
                                     "Was Ferrari any good in 2020?"])
def test_short_full_question_is_not_a_follow_up(message):
    # A follow-up starts with a cue ("and", "what about") or is only a name or a year; these are new questions.
    assert label_of(message) != "none"


def test_past_podium_question_is_not_a_prediction():
    # Review: "can ... podium" matched the prediction rule even for a finished race.
    assert label_of("Can you tell me who was on the podium at the 2021 Monaco Grand Prix?") == "race_result"
    assert label_of("Could Russell make the top three at the 2024 British Grand Prix?") == "podium_prediction"


def test_record_question_without_a_name_is_not_a_follow_up():
    # Review: rule 11 answered "none" (keep the last intent) for a new question that names nobody.
    assert label_of("Who has the most wins in Formula 1 history?") == "unsure"


def test_record_question_about_he_is_a_driver_question():
    # The brief's own follow-up example: "he" is the cached driver, so this is a driver's record.
    assert label_of("How many points did he score in 2019?") == "driver_performance"
    assert label_of("What about him?") == "none"


def test_points_earned_is_a_record_not_a_salary():
    # "earn" is out of scope only for money ("How much does Lewis Hamilton earn per year?", an INTENTS example).
    assert label_of("How many points did Hamilton earn in 2019?") == "driver_performance"
    assert label_of("How many points did Ferrari earn in 2004?") == "constructor_performance"


def test_plural_championships_is_about_f1():
    assert label_of("Who won the most championships?") != "out_of_scope"


def test_surname_team_not_racing_that_year_is_the_driver():
    assert label_of("How many wins did Prost have in 1989?") == "driver_performance"
    assert label_of("How many races did Hill win in 1996?") == "driver_performance"
    assert label_of("How many points did McLaren score in 2019?") == "constructor_performance"


def test_learn_is_not_earn():
    assert label_of("How much do I need to learn to understand Hamilton's results?") != "out_of_scope"


def test_fastest_lap_time_is_a_race_result():
    assert label_of("Who set the fastest lap time at the 2023 Monaco GP?") == "race_result"
    assert label_of("What were Norris's lap times at the 2023 Monaco GP?") == "out_of_scope"


def test_a_cued_follow_up_with_a_long_race_name_is_a_follow_up():
    # "British Grand Prix" alone is three of the seven words.
    assert label_of("And at the 2021 British Grand Prix?") == "none"
