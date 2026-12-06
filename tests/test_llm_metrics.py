"""Tests for llm/metrics.py: number and name matching, correctness, faithfulness, explanation fidelity and the
causal-language hint. The rows are real gold rows of the QA set."""
import pytest

from llm.contract import REFUSAL_TEXT
from llm.metrics import (atoms, causal_hint, correctness, coverage, explanation_fidelity, extract_numbers, faithfulness,
                         features_mentioned, is_refusal, names_in, number_matches, says_insufficient)
from tests.test_llm_answer import CTX

H2H = {"question": "Who scored more points as teammates in 2023, Verstappen or Perez?", "intent": "head_to_head",
       "entities": {"drivers": [{"id": 830, "name": "Max Verstappen"}, {"id": 815, "name": "Sergio Pérez"}]},
       "params": {"driver_id": 830, "driver_2_id": 815, "year_from": 2023, "year_to": 2023},
       "rows": [{"driver_1": "Max Verstappen", "driver_2": "Sergio Pérez", "constructor": "Red Bull",
                 "shared_races": 22, "driver_1_points": 530.0, "driver_2_points": 260.0}],
       "scope": "Only races where both drivers drove for the same team."}
CIRCUIT = {"question": "Who has won the most races at Monaco?", "intent": "circuit_info", "entities": {},
           "rows": [{"circuit": "Circuit de Monaco", "grands_prix": 70,
                     "most_wins": ["Ayrton Senna (6)", "Graham Hill (5)", "Michael Schumacher (5)"]}],
           "scope": "Grands Prix held at this circuit, 1950-2024."}


def test_extract_numbers():
    found = [n[0] for n in extract_numbers("He scored 1,234.5 points, won 3 races, finished P2 and 2nd in F1.")]
    assert found == [1234.5, 3.0, 2.0, 2.0]
    assert [n[0] for n in extract_numbers("eight wins and two podiums")] == [8.0, 2.0]
    assert [n[0] for n in extract_numbers("his third stop, a second faster")] == []
    assert [n[0] for n in extract_numbers("his third stop", ordinals=True)] == [3.0]


def test_list_numbering_and_the_top_three_are_not_figures():
    text = "Gains:\n1. Felipe Nasr gained 12\n**2.** Esteban Ocon gained 10\nThe two teammates met 44 times."
    assert [n[0] for n in extract_numbers(text)] == [12.0, 10.0, 44.0]
    assert [n[0] for n in extract_numbers("the top three by points, from top_three_by_points")] == []


def test_number_matching_rules():
    assert number_matches((0.831, 3, False), 0.831)
    assert number_matches((0.83, 2, False), 0.831)     # rounded, with the decimals shown
    assert number_matches((83.1, 1, True), 0.831)      # a share as a percentage
    assert not number_matches((1.0, 0, False), 0.831)  # rounding to a whole number is not exact
    assert not number_matches((386.0, 0, False), 385.5)


def test_list_cells_are_split():
    assert list(atoms(["Ayrton Senna (6)", "Max Verstappen: 388.5 points, 10 wins",
                       "Carlos Sainz (McLaren to Ferrari)", True, None])) == \
        ["Ayrton Senna", 6, "Max Verstappen", 388.5, 10, "Carlos Sainz", "McLaren", "Ferrari"]


def test_correctness_uses_the_answer_key():
    assert correctness("Charles Leclerc had 11 podiums in 2022.", [11])["score"] == 1.0
    assert correctness("Charles Leclerc had 3 wins in 2022.", [11])["missing"] == [11]
    assert correctness("Perez scored 260 points; Verstappen 530.", ["Max Verstappen", 530.0, 260.0])["score"] == 1.0
    assert correctness("Ayrton Senna won 6 times at Monaco.", ["Ayrton Senna", 6])["score"] == 1.0


def test_coverage_counts_every_value_of_the_row():
    full = coverage("Charles Leclerc had 11 podiums in 2022.", CTX["rows"])
    assert 0 < full["score"] < 1
    assert "Charles Leclerc" in full["found"] and 291 in full["missing"]


def test_faithful_answers():
    assert faithfulness("Charles Leclerc took 11 podiums and 291.0 points from 22 starts in 2022.", CTX)["score"] == 1.0
    assert faithfulness("Max Verstappen scored 530 points to Sergio Perez's 260 at Red Bull.", H2H)["score"] == 1.0
    assert faithfulness("Ayrton Senna won 6 of the 70 Grands Prix at Monaco.", CIRCUIT)["score"] == 1.0
    assert faithfulness("In Formula 1 terms, Leclerc had the top three finishes 11 times.", CTX)["score"] == 1.0


def test_unsupported_name_and_number():
    result = faithfulness("Charles Leclerc had 11 podiums in 2022, while Max Verstappen won 15 races.", CTX)
    assert result["score"] == 0.0
    assert result["unsupported_names"] == ["max verstappen"]
    assert result["unsupported_numbers"] == [15.0]
    assert "lewis hamilton" in names_in("Pérez beat Lewis Hamilton at Monza.")


def test_refusal_and_insufficient():
    assert is_refusal(REFUSAL_TEXT)
    assert not is_refusal("Max Verstappen won.")
    assert says_insufficient("The knowledge graph has no weather data, so I can't tell you.")
    assert says_insufficient("The records don’t include any salary information.")
    assert not says_insufficient("He won 19 races.")


CASE = {"top_up": [{"label": "Grid position", "value": 1.0, "shap": 1.368},
                   {"label": "Qualifying position", "value": 1.0, "shap": 1.049},
                   {"label": "Team average best finish, last 10 races", "value": 2.8, "shap": 0.754}],
        "top_down": [{"label": "Team retirement rate, last 10 races", "value": 0.0, "shap": -0.292},
                     {"label": "Team podiums per race, last 10 races", "value": 0.9, "shap": -0.218},
                     {"label": "Driver retirement rate, last 10 races", "value": 0.0, "shap": -0.166}]}


def test_features_by_label_or_paraphrase():
    assert features_mentioned("His Grid position and the Team retirement rate, last 10 races") == \
        {"grid_pos", "team_form_dnf_rate"}
    assert features_mentioned("He qualified on pole; his podium rate at the circuit is low.") == \
        {"quali_pos", "circuit_podium_rate"}
    # the driver's and the team's retirement rates are not confused
    assert features_mentioned("the Driver retirement rate, last 10 races") == {"drv_form_dnf_rate"}


def test_explanation_fidelity():
    good = ("The model relies most on his Grid position (1) and his Qualifying position (1); the Team average best "
            "finish, last 10 races also pushes it up.")
    fidelity = explanation_fidelity(good, CASE)
    assert fidelity["recall_at_k"] == 1.0 and fidelity["precision"] == 1.0
    off = explanation_fidelity("The model relies on his Grid position and his career starts.", CASE)
    assert off["recall_at_k"] == pytest.approx(1 / 3, abs=1e-3) and off["precision"] == 0.5


def test_causal_hint():
    assert not causal_hint("The model relies on his grid position; it is linked with a higher chance.")
    assert not causal_hint("It is in the podium class because the probability is above the 17.1% threshold.")
    assert not causal_hint("These pushes do not mean that the grid position caused the result.")
    assert causal_hint("He will finish on the podium because he starts from pole.")
    assert causal_hint("His pole position caused the high chance.")


def test_grand_prix_named_by_its_circuit_is_supported():
    ctx = {**CTX, "entities": {"circuit": {"id": 6, "name": "Circuit de Monaco"}}}
    assert faithfulness("Charles Leclerc had 11 podiums at the Monaco Grand Prix.", ctx)["score"] == 1.0
    assert faithfulness("Charles Leclerc had 11 podiums at the British Grand Prix.", ctx)["score"] == 0.0


def test_compound_number_words_and_plural_names():
    assert [n[0] for n in extract_numbers("He reached Q3 twenty-three times, or twenty‑one.")] == [23.0, 21.0]
    assert correctness("Collisions (11) and accidents (7) were the most common.", ["Collision", 11, "Accident", 7])[
        "score"] == 1.0
