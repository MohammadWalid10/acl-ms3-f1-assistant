"""Checks on the intent evaluation (brief 1.a): accuracy, the confusion matrix and the reply cache.
Fake classifiers and fake calls only: no API key and no Neo4j needed."""
import pytest

import nlu.names as names
from eval.intent_eval import MATRIX_LABELS, accuracy, cached_llm, confusion
from test_nlu_entities import TABLES


@pytest.fixture(autouse=True)
def small_tables(monkeypatch):
    monkeypatch.setattr(names, "TABLES", TABLES)  # a fallback would run the rules on these, not on Neo4j


def test_accuracy_counts_unsure_as_wrong():
    gold = ["race_result", "pit_stops", "head_to_head", "circuit_info"]
    predicted = ["race_result", "unsure", "head_to_head", "none"]
    assert accuracy(gold, predicted) == 0.5


def test_confusion_shape_and_sum():
    gold = ["race_result", "pit_stops", "pit_stops"]
    predicted = ["race_result", "unsure", "pit_stops"]
    matrix = confusion(gold, predicted, MATRIX_LABELS)
    assert len(MATRIX_LABELS) == 13 and MATRIX_LABELS[-2:] == ["none", "unsure"]
    assert len(matrix) == 13 and all(len(row) == 13 for row in matrix)
    assert sum(sum(row) for row in matrix) == 3
    pit = MATRIX_LABELS.index("pit_stops")
    assert matrix[pit][MATRIX_LABELS.index("unsure")] == 1  # row = gold, column = predicted
    assert matrix[pit][pit] == 1


def test_cache_hit_makes_no_call(tmp_path):
    calls = []

    def answering_call(prompt, model):
        calls.append(prompt)
        return {"text": "race_result", "input_tokens": 0, "output_tokens": 0}

    def failing_call(prompt, model):
        raise AssertionError("the cache should have answered")

    first = cached_llm("Who won the 2019 German Grand Prix?", cache_dir=str(tmp_path), call=answering_call)
    second = cached_llm("Who won the 2019 German Grand Prix?", cache_dir=str(tmp_path), call=failing_call)
    assert len(calls) == 1
    assert first["intent"] == second["intent"] == "race_result"
    assert second["method"] == "llm"


def test_rate_limit_waits_and_retries_once(tmp_path):
    attempts = []
    waits = []

    def limited_once(prompt, model):
        attempts.append(1)
        if len(attempts) == 1:
            raise RateLimited("429")
        return {"text": "pit_stops", "input_tokens": 0, "output_tokens": 0}

    result = cached_llm("How many stops did Mercedes make in 2021?", cache_dir=str(tmp_path), call=limited_once,
                        sleep=waits.append, rate_limit_errors=(RateLimited,))
    assert result["intent"] == "pit_stops"
    assert len(attempts) == 2
    assert 60 in waits


class RateLimited(Exception):
    pass
