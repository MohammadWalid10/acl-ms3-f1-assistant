"""Tests for llm/answer.py and llm/contract.py: the rules before any model call, the fallback on a failed call,
the side-by-side comparison and the hand-over shapes. A fake provider replaces the API: no network, no key.
"""
import datetime

import pytest

from llm.answer import answer, clarify_text, compare_models, explain_call
from llm.contract import (API_ERROR_TEXT, NO_DATA_TEXT, PREDICTION_ROUTE_TEXT, REFUSAL_TEXT, build_ctx,
                          normalize_ctx, turn_log)
from llm.fallback import read_rows
from llm.providers import FakeProvider, OpenAICompatProvider

# drv-1 of the QA set, in the shapes Members 1 and 2 hand over.
ENTITIES = {"drivers": [{"id": 844, "name": "Charles Leclerc"}], "season": 2022, "year_from": 2022, "year_to": 2022}
RETRIEVAL = {"template": "driver_record", "cypher": "MATCH (d:Driver {driverId: $driver_id}) ...",
             "params": {"driver_id": 844, "year_from": 2022, "year_to": 2022, "circuit_id": None},
             "rows": [{"driver": "Charles Leclerc", "starts": 22, "wins": 3, "podiums": 11, "points": 291.0,
                       "average_finish": 5.5, "best_finish": 1, "first_year": 2022, "last_year": 2022}],
             "scope": "Grand Prix results 1950-2024 (sprint races are not in the graph).", "graph": None,
             "missing": None}
CTX = build_ctx("How many podiums did Leclerc get in 2022?", "driver_performance", ENTITIES, RETRIEVAL)


def test_success_returns_model_text_and_usage():
    result = answer(CTX, "gpt-oss-20b", provider=FakeProvider("Charles Leclerc had 11 podiums in 2022."))
    assert result.answer == "Charles Leclerc had 11 podiums in 2022."
    assert result.model_id == "groq:openai/gpt-oss-20b"
    assert result.error is None and not result.used_fallback and result.llm_called
    assert result.input_tokens > 0 and result.output_tokens > 0
    for part in ["### Persona", "### Context", "### Task", '"driver": "Charles Leclerc"', "drivers = Charles Leclerc"]:
        assert part in result.prompt


def test_failure_shows_only_api_error_and_reads_the_rows():
    result = answer(CTX, "gpt-oss-20b", provider=FakeProvider(fail="HTTP 500 from groq: boom"))
    assert result.error == API_ERROR_TEXT
    assert result.used_fallback
    assert result.answer == read_rows(CTX)
    assert "podiums: 11" in result.answer
    assert "HTTP 500" in result.error_detail  # for the log only


def test_missing_key_falls_back_without_network(monkeypatch):
    monkeypatch.setattr("llm.providers.api_key", lambda spec: None)
    provider = OpenAICompatProvider(max_retries=0)

    def no_network(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(provider.session, "post", no_network)
    result = answer(CTX, "gpt-oss-20b", provider=provider)
    assert result.error == API_ERROR_TEXT
    assert result.used_fallback
    assert "GROQ_API_KEY" in result.error_detail


@pytest.mark.parametrize("change, text, outcome", [
    ({"intent": "out_of_scope"}, REFUSAL_TEXT, "refusal"),
    ({"intent": "podium_prediction"}, PREDICTION_ROUTE_TEXT, "prediction_route"),
    ({"rows": []}, NO_DATA_TEXT, "no_data"),
    ({"rows": [], "template": None, "missing": "a driver"}, clarify_text("a driver"), "clarify"),
])
def test_fixed_answers_make_no_call(change, text, outcome):
    fake = FakeProvider()
    result = answer({**CTX, **change}, "qwen3.8-27b", provider=fake)
    assert result.answer == text
    assert result.outcome == outcome
    assert fake.calls == []
    assert not result.llm_called and result.prompt == ""
    assert (result.input_tokens, result.output_tokens) == (0, 0)


def test_fixed_texts_match_the_rest_of_the_app():
    from prediction.explain import API_ERROR
    from retrieval.retrieve import EMPTY_MESSAGE
    assert API_ERROR_TEXT == API_ERROR
    assert NO_DATA_TEXT == EMPTY_MESSAGE


def test_unknown_model_raises():
    with pytest.raises(KeyError):
        answer(CTX, "no-such-model", provider=FakeProvider())


def test_compare_sends_the_same_prompt_to_both_models():
    fake = FakeProvider(lambda messages, spec: f"answer from {spec.alias}")
    left, right = compare_models(CTX, "gpt-oss-20b", "qwen3.8-27b", provider=fake)
    assert len(fake.calls) == 2
    assert fake.calls[0][1] == fake.calls[1][1]
    assert left.prompt == right.prompt
    assert {left.answer, right.answer} == {"answer from gpt-oss-20b", "answer from qwen3.8-27b"}
    assert (left.model_id, right.model_id) == ("groq:openai/gpt-oss-20b", "groq:qwen/qwen3.8-27b")


def test_compare_one_failure_does_not_affect_the_other():
    def reply(messages, spec):
        if spec.alias == "qwen3.8-27b":
            raise RuntimeError("provider bug")
        return "fine"

    left, right = compare_models(CTX, "gpt-oss-20b", "qwen3.8-27b", provider=FakeProvider(reply), parallel=False)
    assert left.answer == "fine" and left.error is None
    assert right.error == API_ERROR_TEXT and right.answer == read_rows(CTX)


def test_compare_out_of_scope_makes_no_call():
    fake = FakeProvider()
    left, right = compare_models({**CTX, "intent": "out_of_scope"}, "gpt-oss-20b", "qwen3.8-27b", provider=fake)
    assert fake.calls == []
    assert left.answer == right.answer == REFUSAL_TEXT
    assert left.model_id != right.model_id


def test_build_ctx_takes_the_hand_overs_as_they_are():
    assert CTX["template"] == "driver_record"
    assert CTX["entities"]["drivers"][0]["name"] == "Charles Leclerc"
    assert CTX["missing"] is None
    no_template = build_ctx("Who won?", "out_of_scope", {}, None)
    assert no_template["rows"] == [] and no_template["template"] is None


def test_turn_log_has_the_brief_fields():
    log = turn_log(CTX, answer(CTX, "gpt-oss-20b", provider=FakeProvider("ok")))
    for key in ["user_message", "intent", "entities", "template", "cypher", "params", "rows", "prompt", "answer",
                "model_id", "latency_s", "input_tokens", "output_tokens", "error", "used_fallback"]:
        assert key in log


def test_normalize_converts_dates_and_rejects_bad_rows():
    ctx = normalize_ctx({**CTX, "rows": [{"date": datetime.date(2021, 7, 18), "x": float("nan")}]})
    assert ctx["rows"] == [{"date": "2021-07-18", "x": None}]
    with pytest.raises(TypeError):
        normalize_ctx({**CTX, "rows": "not rows"})


def test_explain_call_fits_member_2s_explain():
    """prediction.explain.explain(..., call=explain_call) words the explanation with any model here."""
    from prediction.explain import explain
    from prediction.predict import explain_local, prefill
    row = prefill(846, 1144)  # Lando Norris, 2024 Abu Dhabi Grand Prix
    local = explain_local(row["values"])
    fake = FakeProvider("The model relies most on his grid position.")

    def call(prompt, model):
        return explain_call(prompt, model, provider=fake)

    result = explain(row["values"], local, [], model="qwen3.8-27b", call=call)
    assert result["text"] == "The model relies most on his grid position."
    assert result["error"] is None and result["input_tokens"] > 0
    assert fake.calls[0][1] == [{"role": "user", "content": result["prompt"]}]

    def failing(prompt, model):
        return explain_call(prompt, model, provider=FakeProvider(fail=True))

    assert explain(row["values"], local, [], model="qwen3.8-27b", call=failing)["error"] == API_ERROR_TEXT
