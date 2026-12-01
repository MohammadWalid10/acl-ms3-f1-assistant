"""Error analysis (brief section 6): each failed question is put in the FIRST pipeline stage that went wrong."""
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
