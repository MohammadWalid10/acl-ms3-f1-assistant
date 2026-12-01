"""Pre-race details typed in a chat message become prefill's `given` values (brief 4.a, chat mode)."""
from prediction.given import read_given
from prediction.predict import prefill


def test_starting_position():
    assert read_given("Predict Norris at the 2024 Miami Grand Prix starting from P5") == {"grid_pos": 5.0}
    assert read_given("Leclerc starts 19th in Abu Dhabi 2024, podium chances?") == {"grid_pos": 19.0}
    assert read_given("What if Norris starts from the grid position 2?") == {"grid_pos": 2.0}


def test_qualifying_and_grid_together():
    message = "Verstappen qualified on pole for the 2023 Belgian GP but starts 6th"
    assert read_given(message) == {"quali_pos": 1.0, "grid_pos": 6.0}
    assert read_given("Norris qualified 3rd and starts from P5 at Miami 2024") == {"quali_pos": 3.0, "grid_pos": 5.0}


def test_pole_and_pit_lane():
    assert read_given("Predict Hamilton starting from pole at Silverstone 2024") == {"grid_pos": 1.0}
    assert read_given("Predict Hamilton from the pit lane at Silverstone 2024") == {"pit_lane_start": 1.0}


def test_years_and_plain_questions_give_nothing():
    assert read_given("Predict Norris at the 2024 Miami Grand Prix") == {}
    assert read_given("What are Leclerc's chances of a podium at the 2024 Abu Dhabi Grand Prix?") == {}


def test_out_of_range_values_are_not_used():
    assert read_given("Predict Norris starting from P30 at Miami 2024") == {}       # the largest grid is 24


def test_given_values_are_marked_as_typed_by_the_user():
    row = prefill(846, 1126, read_given("Predict Norris at the 2024 Miami Grand Prix starting from P5"))
    assert row["values"]["grid_pos"] == 5.0
    assert row["source"]["grid_pos"] == "user"
    assert row["source"]["quali_pos"] == "table"
