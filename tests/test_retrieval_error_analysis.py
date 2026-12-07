"""Error analysis (brief section 6): each failed question is put in the FIRST pipeline stage that went wrong."""
from eval import error_analysis
from eval.error_analysis import first_failure

GOLD = {"id": "drv-4", "kind": "normal", "intent": "driver_performance", "template": "driver_record",
        "driver_ids": "1", "constructor_id": "", "circuit_id": "9", "race_id": "", "season": "",
        "year_from": "", "year_to": "2019"}


def run(**changes):
    """A system run that got everything right, with some fields changed."""
    row = {"intent": "driver_performance", "template": "driver_record", "driver_ids": "1", "constructor_id": "",
           "circuit_id": "9", "race_id": "", "season": "", "year_from": "", "year_to": "2019",
           "asked_clarification": "0", "correct": "1", "faithful": "1"}
    row.update(changes)
    return row


def test_a_right_answer_has_no_failure():
    assert first_failure(GOLD, run()) is None


def test_wrong_intent_is_an_intent_failure():
    assert first_failure(GOLD, run(intent="circuit_info", correct="0")) == "intent"


def test_wrong_driver_is_an_entity_failure():
    assert first_failure(GOLD, run(driver_ids="708", correct="0")) == "entity"


def test_season_and_one_year_range_are_the_same_entity():
    gold = dict(GOLD, year_to="", season="2021")
    assert first_failure(gold, run(year_to="2021", year_from="2021")) is None


def test_wrong_template_is_a_query_failure():
    assert first_failure(GOLD, run(template="driver_qualifying")) == "query"


def test_unfaithful_answer_is_a_hallucination():
    assert first_failure(GOLD, run(faithful="0", correct="0")) == "hallucination"


def test_faithful_but_wrong_answer_is_a_misread():
    assert first_failure(GOLD, run(correct="0")) == "misread"


def test_ambiguous_name_must_be_asked_about():
    gold = dict(GOLD, kind="ambiguous", template="", driver_ids="")
    assert first_failure(gold, run(asked_clarification="1")) is None
    assert first_failure(gold, run(asked_clarification="0")) == "entity"


def test_out_of_scope_needs_only_the_right_intent():
    gold = dict(GOLD, kind="out_of_scope", intent="out_of_scope", template="")
    assert first_failure(gold, run(intent="out_of_scope")) is None
    assert first_failure(gold, run(intent="race_result")) == "intent"


def test_a_circuit_and_year_match_the_race_they_name():
    """qual-5: the gold names a circuit and one year ("at Silverstone in 2023"); the extractor turns them into
    that race's id. Both name the same race, so it is not an entity failure. The race lookup is a fake here."""
    gold = dict(GOLD, intent="qualifying_grid", template="race_grid", driver_ids="", circuit_id="9", season="2023",
                year_to="")
    row = run(intent="qualifying_grid", template="race_grid", driver_ids="", circuit_id="", race_id="9001",
              year_to="")
    assert first_failure(gold, row, find_races=lambda circuit_id, year: [9001]) is None
    assert first_failure(gold, row, find_races=lambda circuit_id, year: [9002]) == "entity"


def test_a_circuit_and_year_stay_apart_for_an_intent_without_a_race():
    """driver_record takes a circuit and years but no race id: a run that sent the race of "at Silverstone in
    2023" ran with no circuit or year filter at all, so it is an entity failure, not the same race."""
    gold = dict(GOLD, circuit_id="9", season="2023", year_to="")
    row = run(circuit_id="", race_id="9001", year_to="")
    assert first_failure(gold, row, find_races=lambda circuit_id, year: [9001]) == "entity"


def test_main_stops_with_a_message_when_neo4j_is_down(monkeypatch, tmp_path, capsys):
    """The comparison looks races up in the graph, so without Neo4j it says so and writes nothing."""
    output = tmp_path / "error_analysis.csv"
    monkeypatch.setattr(error_analysis, "OUTPUT_PATH", str(output))
    monkeypatch.setattr(error_analysis, "is_reachable", lambda: False)
    error_analysis.main()
    assert "Neo4j" in capsys.readouterr().out
    assert not output.exists()
