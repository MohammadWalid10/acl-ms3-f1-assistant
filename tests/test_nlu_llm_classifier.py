"""Checks on the LLM intent classifier (brief 1.a, the second classifier) and on classify(), the one entry
point the app calls. The model is replaced by fake `call` functions, so no API key is needed; the last test
calls Groq for real and skips when config.txt has no key."""
import pytest

import nlu.classify as classify_module
import nlu.names as names
from nlu.classify import classify
from nlu.intents import LABELS
from nlu.llm_classifier import build_prompt, classify_llm, parse_label
from nlu.rule_classifier import classify_rules
from shared.config import has_groq_key, load_config
from test_nlu_entities import TABLES


def fake_call(reply):
    def call(prompt, model):
        return {"text": reply, "input_tokens": 700, "output_tokens": 12}
    return call


def failing_call(prompt, model):
    raise TimeoutError("no answer in 20 s")


@pytest.fixture(autouse=True)
def small_tables(monkeypatch):
    # The fallback runs the rule classifier, which reads the name tables: use the small copy, not Neo4j.
    monkeypatch.setattr(names, "TABLES", TABLES)


def test_parse_label():
    assert parse_label(" 'Race_Result'. ") == "race_result"
    assert parse_label("`head_to_head`") == "head_to_head"
    assert parse_label("I think race_result") == "unsure"
    assert parse_label("none") == "none"
    assert parse_label("") == "unsure"


def test_prompt_lists_every_label():
    prompt = build_prompt("Who won the 2019 German Grand Prix?")
    for label in LABELS + ["none", "unsure"]:
        assert "- " + label + ":" in prompt, label
    assert "Who won the 2019 German Grand Prix?" in prompt
    assert prompt.endswith("Answer with exactly one label from this list and nothing else.")


def test_llm_reply_becomes_the_intent():
    result = classify_llm("Who won the 2019 German Grand Prix?", call=fake_call("race_result"))
    assert result["intent"] == "race_result"
    assert result["method"] == "llm"
    assert result["raw"] == "race_result"
    assert result["input_tokens"] == 700 and result["output_tokens"] == 12
    assert result["latency_s"] >= 0


def test_off_list_reply_is_unsure():
    result = classify_llm("Who won the 2019 German Grand Prix?", call=fake_call("the race winner question"))
    assert result["intent"] == "unsure"
    assert result["raw"] == "the race winner question"  # kept for the error analysis


def test_failure_falls_back_to_rules():
    message = "How many points did Ferrari score in 2019?"
    result = classify_llm(message, call=failing_call)
    assert result["method"] == "rules_fallback"
    assert result["intent"] == classify_rules(message, TABLES)["intent"] == "constructor_performance"
    assert result["raw"] == "TimeoutError"


def test_classify_uses_deployed(monkeypatch):
    monkeypatch.setattr(classify_module, "classify_llm", lambda message: {"intent": "race_result", "method": "llm"})
    monkeypatch.setattr(classify_module, "DEPLOYED", "llm")
    assert classify("Who won the 2019 German Grand Prix?")["method"] == "llm"
    monkeypatch.setattr(classify_module, "DEPLOYED", "rules")
    assert classify("Who won the 2019 German Grand Prix?")["method"] == "rules"


@pytest.mark.skipif(not has_groq_key(load_config()), reason="no Groq key in config.txt")
def test_live_brief_examples(capsys):
    questions = {
        "How many wins did Hamilton have at Silverstone before 2020?": "driver_performance",
        "Who won the 2019 German Grand Prix?": "race_result",
        "How reliable was Williams between 2014 and 2021?": "constructor_performance",
        "Where is the Suzuka circuit located?": "circuit_info",
        "What is the best pizza place in Cairo?": "out_of_scope",
    }
    for question, label in questions.items():
        result = classify_llm(question)
        with capsys.disabled():
            print("\n", result["intent"], result["method"], result["latency_s"], "s |", question)
        assert result["method"] == "llm"  # a fallback here means the key or the call is broken
        assert result["intent"] == label


def test_prompt_says_the_question_decides_not_the_names():
    # Task 9: on both the labelled set and Member 2's QA questions the model picked driver_performance for
    # poles, teammate comparisons and circuit records whenever a driver was named, and race_result for sprints.
    prompt = build_prompt("How many poles did Max Verstappen take in 2023?")
    assert "what is asked, not by which names appear" in prompt
    assert "sprint" in prompt.split("Message:")[0].split("Labels:")[0]  # a rule stated before the label list


def test_fallback_never_raises(monkeypatch):
    # Review: when Groq fails and the rules cannot load the name tables (Neo4j down), answer "unsure".
    import nlu.llm_classifier as llm_module

    def tables_down(message):
        raise ConnectionError("Neo4j is not reachable")

    monkeypatch.setattr(llm_module, "classify_rules", tables_down)
    result = classify_llm("How many points did Ferrari score in 2019?", call=failing_call)
    assert result["intent"] == "unsure"
    assert result["method"] == "rules_fallback"
    assert "TimeoutError" in result["raw"] and "ConnectionError" in result["raw"]


def test_prompt_says_a_pronoun_is_the_previous_turns_driver_or_team():
    # The brief's follow-up "How many points did he score in 2019?" came back "unsure": the model did not know
    # who "he" is. The prompt says so, with its own example, so the brief's sentence stays a fair test.
    prompt = build_prompt("anything")
    header = prompt.split("Labels:")[0]
    assert "previous question" in header
    # Its reasoning was "there's no previous context in this single message": say the app keeps it.
    assert "only the latest message" in header
    assert "How many points did he score in 2019?" not in prompt



@pytest.mark.parametrize("message", ["", "   ", "?"])
def test_empty_message_is_unsure_without_a_call(message):
    calls = []

    def call(prompt, model):
        calls.append(prompt)
        return {"text": "none", "input_tokens": 700, "output_tokens": 12}

    result = classify_llm(message, call=call)
    assert calls == []  # nothing to classify: no request spent
    assert result["intent"] == "unsure" and result["method"] == "llm"
