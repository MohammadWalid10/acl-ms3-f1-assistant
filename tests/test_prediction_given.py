"""Pre-race details typed in a chat message become prefill's `given` values (brief 4.a, chat mode)."""
from prediction.given import read_given
from prediction.predict import load_table, prefill


def test_starting_position():
    assert read_given("Predict Norris at the 2024 Miami Grand Prix starting from P5") == {"grid_pos": 5.0}
    assert read_given("Leclerc starts 19th in Abu Dhabi 2024, podium chances?") == {"grid_pos": 19.0}
    assert read_given("What if Norris starts from the grid position 2?") == {"grid_pos": 2.0}


def test_qualifying_and_grid_together():
    message = "Verstappen qualified on pole for the 2023 Belgian GP but starts 6th"
    assert read_given(message) == {"quali_pos": 1.0, "grid_pos": 6.0}
    assert read_given("Norris qualified 3rd and starts from P5 at Miami 2024") == {"quali_pos": 3.0, "grid_pos": 5.0}


def test_pole_and_pit_lane():
    # Pole is both places unless the message gives the other one ("qualified on pole but starts 6th").
    assert read_given("Predict Hamilton starting from pole at Silverstone 2024") == {"grid_pos": 1.0, "quali_pos": 1.0}
    assert read_given("Verstappen qualified on pole at Spa 2023") == {"quali_pos": 1.0, "grid_pos": 1.0}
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


def test_a_pit_lane_start_puts_the_grid_slot_at_the_back_of_the_field():
    # In the training table every pit-lane starter's grid_pos is the number of starters in that race.
    table = load_table()
    field = len(table[table["raceId"] == 1144])  # the 2024 Abu Dhabi GP
    row = prefill(846, 1144, read_given("Predict Norris from the pit lane at the 2024 Abu Dhabi GP"))
    assert row["values"]["pit_lane_start"] == 1.0
    assert row["values"]["grid_pos"] == float(field) and row["source"]["grid_pos"] == "user"
    # A grid slot the user typed is kept.
    assert prefill(846, 1144, {"pit_lane_start": 1.0, "grid_pos": 3.0})["values"]["grid_pos"] == 3.0


def test_pole_with_a_pit_lane_start_keeps_the_grid_at_the_back():
    message = "Predict Leclerc at the 2024 Monaco Grand Prix, qualified on pole but starts from the pit lane"
    assert read_given(message) == {"quali_pos": 1.0, "pit_lane_start": 1.0}
