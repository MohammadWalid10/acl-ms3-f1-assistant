"""Tests for the answer step (app/session.answer_turn, run_turn) and the turn log (app/turn_log.py), brief 3.a/3.b.

A fake provider replaces the API: no network and no key are needed.
"""
import datetime
import json

from app.session import answer_turn, new_session, new_turn, run_turn
from app.turn_log import append_log, prediction_record, turn_records
from llm.answer import compare_models
from llm.contract import API_ERROR_TEXT, REFUSAL_TEXT, build_ctx
from llm.fallback import read_rows
from llm.providers import FakeProvider, OpenAICompatProvider

ENTITIES = {"drivers": [{"id": 9202, "name": "Lando Norris"}], "season": 2021}
RETRIEVAL = {"template": "driver_record", "cypher": "MATCH (d:Driver {driverId: $driver_id}) ...",
             "params": {"driver_id": 9202, "year_from": 2021, "year_to": 2021, "circuit_id": None},
             "rows": [{"driver": "Lando Norris", "starts": 22, "points": 160.0}],
             "scope": "Grand Prix results 1950-2024.", "graph": None, "missing": None}
BRIEF_FIELDS = ["user_message", "intent", "entities", "template", "cypher", "rows", "prompt", "answer", "model_id",
                "latency_s", "input_tokens", "output_tokens"]


def answer_ready_turn():
    """A turn that understand() would end in "answer" (made by hand so these tests need no stages)."""
    turn = new_turn(1, "How many points did Lando Norris score in 2021?")
    turn.update({"kind": "answer", "intent": "driver_performance", "method": "llm", "entities": ENTITIES,
                 "retrieval": RETRIEVAL,
                 "ctx": build_ctx(turn["question"], "driver_performance", ENTITIES, RETRIEVAL)})
    return turn


def compare_with(provider):
    def compare(ctx, model_a, model_b):
        return compare_models(ctx, model_a, model_b, provider=provider, parallel=False)
    return compare


def test_two_models_get_the_same_prompt():
    turn = answer_turn(answer_ready_turn(), "gpt-oss-20b", "qwen3.8-27b",
                       compare=compare_with(FakeProvider("Lando Norris scored 160.0 points in 2021.")))
    left, right = turn["answers"]
    assert left["model_id"] == "groq:openai/gpt-oss-20b" and right["model_id"] == "groq:qwen/qwen3.8-27b"
    assert left["prompt"] == right["prompt"] and left["prompt"] != ""
    assert left["answer"] == "Lando Norris scored 160.0 points in 2021."


def test_failed_call_shows_api_error_and_the_rows():
    turn = answer_ready_turn()
    answer_turn(turn, "gpt-oss-20b", "qwen3.8-27b", compare=compare_with(FakeProvider(fail="HTTP 500")))
    for result in turn["answers"]:
        assert result["error"] == API_ERROR_TEXT
        assert result["answer"] == read_rows(turn["ctx"])
        assert "points: 160.0" in result["answer"]


def test_missing_key_falls_back_without_network(monkeypatch):
    monkeypatch.setattr("llm.providers.api_key", lambda spec: None)
    provider = OpenAICompatProvider(max_retries=0)

    def no_network(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(provider.session, "post", no_network)
    turn = answer_turn(answer_ready_turn(), "gpt-oss-20b", "qwen3.8-27b", compare=compare_with(provider))
    assert [result["error"] for result in turn["answers"]] == [API_ERROR_TEXT, API_ERROR_TEXT]
    assert turn["answers"][0]["answer"] == read_rows(turn["ctx"])


def test_no_model_kinds_never_call_compare():
    def compare_must_not_run(ctx, model_a, model_b):
        raise AssertionError("a model was called")

    for kind in ["no_data", "clarify", "rephrase", "refusal", "no_race", "prediction", "db_down"]:
        turn = new_turn(1, "question")
        turn["kind"] = kind
        assert answer_turn(turn, "gpt-oss-20b", "qwen3.8-27b", compare=compare_must_not_run)["answers"] == []


def test_run_turn_answers_and_keeps_the_history():
    def classify(message):
        return {"intent": "out_of_scope", "method": "llm"}

    state = new_session()
    turn = run_turn(state, "What is the capital of France?", "gpt-oss-20b", "qwen3.8-27b", classify=classify)
    assert turn["kind"] == "refusal" and turn["text"] == REFUSAL_TEXT
    assert state["history"] == [turn]


def test_a_record_has_the_briefs_fields():
    turn = answer_turn(answer_ready_turn(), "gpt-oss-20b", "qwen3.8-27b",
                       compare=compare_with(FakeProvider("Lando Norris scored 160.0 points.")))
    records = turn_records(turn, "session-1")
    assert len(records) == 2  # one line per model answer
    for record in records:
        for field in BRIEF_FIELDS:
            assert field in record
    assert records[0]["user_message"] == "How many points did Lando Norris score in 2021?"
    assert records[0]["template"] == "driver_record" and records[0]["rows"] == RETRIEVAL["rows"]


def test_a_no_model_turn_is_logged_with_its_text():
    turn = new_turn(3, "What is the capital of France?")
    turn.update({"kind": "refusal", "intent": "out_of_scope", "text": REFUSAL_TEXT})
    records = turn_records(turn, "session-1")
    assert len(records) == 1
    assert records[0]["answer"] == REFUSAL_TEXT
    assert records[0]["model_id"] == "" and records[0]["input_tokens"] == 0 and records[0]["prompt"] == ""


def test_dates_in_rows_are_logged_as_text(tmp_path):
    path = tmp_path / "turns.jsonl"
    append_log([{"rows": [{"race": "2019 German Grand Prix", "date": datetime.date(2019, 7, 28)}]}], str(path))
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["rows"][0]["date"] == "2019-07-28"


def test_append_log_writes_one_line_per_record(tmp_path):
    path = tmp_path / "logs" / "turns.jsonl"  # the folder is created when missing
    append_log([{"turn": 1}, {"turn": 2}], str(path))
    append_log([{"turn": 3}], str(path))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["turn"] for line in lines] == [1, 2, 3]


def test_prediction_record_has_the_explanation_fields():
    form = {"mode": "chat", "driver_id": 9202, "race_id": 9006, "driver_name": "Lando Norris",
            "race_name": "2024 Miami Grand Prix", "constructor_id": 9301, "values": {}, "source": {}}
    outcome = {"problems": [], "result": {"probability": 0.333, "podium": True, "threshold": 0.171,
                                          "actual_finish": 1, "actual_podium": True},
               "explanation": {"text": "The model relies on ...", "prompt": "PERSONA ...",
                               "model": "openai/gpt-oss-20b", "error": None, "error_detail": None,
                               "latency_s": 1.2, "input_tokens": 1262, "output_tokens": 231}}
    outcome["facts"] = [{"template": "driver_circuit_before", "cypher": "MATCH (d:Driver {driverId: $driver_id}) ...",
                         "params": {"driver_id": 9202, "race_id": 9006}, "rows": [{"starts": 2, "podiums": 0}],
                         "scope": "Races before this one."}]
    record = prediction_record(form, {"grid_pos": 5.0}, {"grid_pos": "user"}, outcome, "session-1")
    assert record["kind"] == "prediction"
    assert record["probability"] == 0.333 and record["podium"] is True and record["actual_finish"] == 1
    for field in BRIEF_FIELDS:  # a prediction turn is logged with the same fields as a question
        assert field in record
    assert record["intent"] == "podium_prediction"
    assert record["entities"] == {"driver": {"id": 9202, "name": "Lando Norris"},
                                  "race": {"id": 9006, "name": "2024 Miami Grand Prix"}}
    assert record["template"] == ["driver_circuit_before"] and record["rows"] == [[{"starts": 2, "podiums": 0}]]
    assert record["answer"] == "The model relies on ..."


def test_a_refused_prediction_is_logged_without_a_probability():
    form = {"mode": "manual", "driver_id": None, "race_id": None, "driver_name": None, "race_name": None,
            "constructor_id": None, "values": {}, "source": {}}
    outcome = {"problems": ["Grid position must be from 1 to 24."]}
    record = prediction_record(form, {"grid_pos": 30.0}, {"grid_pos": "user"}, outcome, "session-1")
    assert record["problems"] == ["Grid position must be from 1 to 24."]
    assert record["probability"] is None and record["answer"] == ""
    for field in BRIEF_FIELDS:
        assert field in record
    assert record["entities"] == {} and record["template"] == []
