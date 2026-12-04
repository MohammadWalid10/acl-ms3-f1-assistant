"""Checks on the labelled intent set (brief 1.a): eval/intent_test_set.csv, the questions both classifiers
are measured on. It must be balanced and must not repeat the examples the classifiers were built from."""
import csv
import os
from collections import Counter

from nlu.intents import INTENTS, LABELS
from nlu.names import normalise

SET_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval", "intent_test_set.csv")
KINDS = {"normal", "paraphrase", "oos_non_f1", "oos_missing_data"}


def read_set():
    with open(SET_PATH, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_counts():
    rows = read_set()
    assert len(rows) == 66
    counts = Counter(row["intent"] for row in rows)
    print("\nquestions per intent:", dict(counts))
    assert set(counts) == set(LABELS)
    for label in LABELS:
        assert counts[label] == 6, label
    for row in rows:
        assert set(row) == {"id", "question", "intent", "kind"}
        assert row["kind"] in KINDS, row["id"]
        assert row["question"].strip() != "", row["id"]


def test_out_of_scope_kinds():
    # 3 questions that are not about F1, and 3 about F1 data the graph does not hold.
    kinds = Counter(row["kind"] for row in read_set() if row["intent"] == "out_of_scope")
    assert kinds == {"oos_non_f1": 3, "oos_missing_data": 3}
    for row in read_set():
        if row["intent"] != "out_of_scope":
            assert row["kind"] in {"normal", "paraphrase"}, row["id"]


def test_no_overlap_with_examples():
    examples = [normalise(example) for label in LABELS for example in INTENTS[label]["examples"]]
    for row in read_set():
        question = normalise(row["question"])
        for example in examples:
            assert example not in question and question not in example, (row["id"], example)


def word_overlap(a, b):
    """Shared words over all words (Jaccard) of two normalised questions."""
    a, b = set(normalise(a).split()), set(normalise(b).split())
    return len(a & b) / len(a | b)


def test_questions_are_phrased_differently_from_the_examples():
    # Brief 1.a: "Phrase them differently from the examples used to build the classifiers." A question that
    # only swaps the names in its own intent's example ("Who won the 2008 Brazilian Grand Prix?") shares half
    # its words. (Resembling another intent's example is allowed: it makes the question harder, not easier.)
    too_close = []
    for row in read_set():
        for example in INTENTS.get(row["intent"], {}).get("examples", []):
            if word_overlap(row["question"], example) >= 0.5:
                too_close.append((row["id"], round(word_overlap(row["question"], example), 2), example))
    assert too_close == []


def test_questions_are_different():
    questions = [normalise(row["question"]) for row in read_set()]
    assert len(set(questions)) == len(questions)


def test_ids_unique():
    ids = [row["id"] for row in read_set()]
    assert len(set(ids)) == len(ids)
