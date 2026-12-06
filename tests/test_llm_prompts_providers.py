"""Tests for llm/prompts.py, llm/config.py and llm/providers.py. HTTP is replaced by a fake session."""
import json
import os

import pytest
import requests

from llm.config import MODELS, ModelSpec, api_key, get_model, is_free
from llm.prompts import FEW_SHOT, build_messages, context_block
from llm.providers import OpenAICompatProvider, ProviderError, clean_text
from shared.config import REPO_ROOT
from tests.test_llm_answer import CTX


def test_three_parts_and_two_styles():
    zero = build_messages(CTX, "zero", "v1")
    few = build_messages(CTX, "few", "v1")
    for messages in [zero, few]:
        assert [m["role"] for m in messages] == ["system", "user"]
        assert "### Persona" in messages[0]["content"]
        assert "### Context" in messages[1]["content"] and "### Task" in messages[1]["content"]
    assert "### Worked examples" not in zero[1]["content"]
    assert "### Worked examples" in few[1]["content"]
    # the context is the same in both styles: only the examples differ
    assert few[1]["content"].endswith(zero[1]["content"].split("### Context", 1)[1])


def test_versions_differ_only_in_the_task():
    v1, v2 = build_messages(CTX, "zero", "v1"), build_messages(CTX, "zero", "v2")
    assert v1[0] == v2[0]
    assert v1[1]["content"].split("### Task")[0] == v2[1]["content"].split("### Task")[0]
    assert v1[1]["content"] != v2[1]["content"]


def test_context_has_question_intent_entities_scope_and_rows():
    block = context_block(CTX)
    assert "Question: How many podiums did Leclerc get in 2022?" in block
    assert "driver_performance (A driver's starts" in block  # the intent with Member 1's description
    assert "drivers = Charles Leclerc; season = 2022" in block  # names, not ids
    assert "Scope: Grand Prix results" in block
    assert '"points": 291.0' in block  # exact values


def test_bad_style_or_version():
    with pytest.raises(ValueError):
        build_messages(CTX, "one-shot")
    with pytest.raises(ValueError):
        build_messages(CTX, "zero", "v9")


def test_examples_are_not_test_questions():
    """A worked example must not give away a test answer: no same question, and no test item that runs the
    same template on the same driver, team or season."""
    with open(os.path.join(REPO_ROOT, "eval", "results", "qa_gold.json"), encoding="utf-8") as f:
        gold = json.load(f)
    for example in FEW_SHOT:
        entities = example["entities"]
        subject = {"driver_id": entities.get("drivers", [{}])[0].get("id"),
                   "constructor_id": entities.get("constructor", {}).get("id"), "season": entities.get("season")}
        for item in gold:
            assert item["question"] != example["question"]
            if item.get("template") == example["template"]:
                for name, value in subject.items():
                    assert value is None or item["params"].get(name) != value, (example["question"], item["id"])


def test_few_shot_rows_are_what_the_templates_return():
    """Live check against Neo4j (skips when the graph is not running)."""
    from retrieval.retrieve import is_reachable, run_template, to_params
    if not is_reachable():
        pytest.skip("Neo4j is not reachable")
    for example in FEW_SHOT:
        result = run_template(example["template"], to_params(example["entities"]))
        assert result["rows"] == example["rows"], example["question"]


# ------------------------------------------------------------------ config


def test_every_configured_model_is_free():
    assert all(is_free(spec) for spec in MODELS)


def test_get_model_by_alias_id_or_name():
    spec = get_model("gpt-oss-20b")
    assert get_model("groq:openai/gpt-oss-20b") is spec and get_model("openai/gpt-oss-20b") is spec
    with pytest.raises(KeyError):
        get_model("gpt-9")


def test_key_from_config_and_placeholder_ignored(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    groq, openrouter, local = get_model("gpt-oss-20b"), get_model("lfm-3-1.7b"), get_model("ollama-llama3.2-3b")
    assert api_key(groq, {"GROQ_API_KEY": "abc"}) == "abc"
    assert api_key(groq, {"GROQ_API_KEY": "your_groq_api_key"}) is None
    assert api_key(openrouter, {"GROQ_API_KEY": "abc"}) is None
    assert api_key(openrouter, {"OPENROUTER_API_KEY": "xyz"}) == "xyz"
    assert api_key(local, {}) is None
    monkeypatch.setenv("GROQ_API_KEY", "from-env")
    assert api_key(groq, {"GROQ_API_KEY": "abc"}) == "from-env"


def test_config_example_holds_no_real_key():
    with open(os.path.join(REPO_ROOT, "config.example.txt"), encoding="utf-8") as f:
        for line in f:
            line = line.strip().lstrip("# ")
            if "_API_KEY=" in line:
                assert line.split("=", 1)[1].startswith("your_"), line


# ------------------------------------------------------------------ provider


class FakeResponse:
    def __init__(self, status, body=None, headers=None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = json.dumps(body) if body is not None else ""

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


def ok_body(text="Hello", usage=True, finish="stop"):
    body = {"choices": [{"message": {"content": text}, "finish_reason": finish}]}
    if usage:
        body["usage"] = {"prompt_tokens": 120, "completion_tokens": 9}
    return body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setattr("llm.providers.api_key", lambda spec: "test-key-123")


def provider(responses):
    return OpenAICompatProvider(max_retries=2, backoff_s=0, session=FakeSession(responses))


QUESTION = [{"role": "user", "content": "q"}]


def test_request_shape_and_usage(key):
    p = provider([FakeResponse(200, ok_body("<think>hmm</think>Final answer."))])
    reply = p.chat(get_model("qwen3.8-27b"), QUESTION)
    assert reply.text == "Final answer."
    assert (reply.input_tokens, reply.output_tokens, reply.tokens_estimated) == (120, 9, False)
    call = p.session.calls[0]
    assert call["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer test-key-123"
    assert call["json"]["model"] == "qwen/qwen3.8-27b"
    assert call["json"]["temperature"] == 0.0
    assert call["json"]["reasoning_effort"] == "none"


def test_missing_usage_is_estimated(key):
    p = provider([FakeResponse(200, ok_body("Answer", usage=False))])
    reply = p.chat(get_model("qwen3.8-27b"), [{"role": "user", "content": "x" * 400}])
    assert reply.tokens_estimated and reply.input_tokens == 100


def test_rate_limit_is_retried(key):
    p = provider([FakeResponse(429, {"error": "rate"}, {"retry-after": "0"}), FakeResponse(200, ok_body())])
    assert p.chat(get_model("qwen3.8-27b"), QUESTION).text == "Hello"
    assert len(p.session.calls) == 2


def test_daily_quota_is_not_retried(key):
    p = provider([FakeResponse(429, {"error": "Rate limit exceeded: free-models-per-day"})])
    with pytest.raises(ProviderError):
        p.chat(get_model("qwen3.8-27b"), QUESTION)
    assert len(p.session.calls) == 1


def test_auth_error_is_not_retried_and_hides_the_key(key):
    p = provider([FakeResponse(401, {"error": "invalid api key"})])
    with pytest.raises(ProviderError) as failure:
        p.chat(get_model("qwen3.8-27b"), QUESTION)
    assert "401" in str(failure.value) and "test-key-123" not in str(failure.value)
    assert len(p.session.calls) == 1


def test_network_error_becomes_provider_error(key):
    p = provider([requests.ConnectionError("down")] * 3)
    with pytest.raises(ProviderError):
        p.chat(get_model("qwen3.8-27b"), QUESTION)
    assert len(p.session.calls) == 3


def test_empty_or_malformed_completion(key):
    for body in [ok_body("<think>only thinking"), {"unexpected": True}, ok_body("", finish="length")]:
        with pytest.raises(ProviderError):
            provider([FakeResponse(200, body)]).chat(get_model("qwen3.8-27b"), QUESTION)


def test_paid_model_is_refused_before_any_request(key):
    paid = ModelSpec("paid", "openrouter", "google/gemma-4-31b-it", "Google Gemma 4", "31B")
    p = provider([FakeResponse(200, ok_body())])
    with pytest.raises(ProviderError) as failure:
        p.chat(paid, QUESTION)
    assert "not a free model" in str(failure.value)
    assert p.session.calls == []
    free = ModelSpec("free", "openrouter", "google/gemma-4-31b-it:free", "Google Gemma 4", "31B")
    assert p.chat(free, QUESTION).text == "Hello"


def test_account_id_is_not_logged(key):
    p = provider([FakeResponse(404, {"error": {"message": "unavailable"}, "user_id": "user_secret123"})])
    with pytest.raises(ProviderError) as failure:
        p.chat(get_model("qwen3.8-27b"), QUESTION)
    assert "user_secret123" not in str(failure.value)


def test_clean_text():
    assert clean_text("  <THINK>a\nb</THINK>\nDone ") == "Done"
