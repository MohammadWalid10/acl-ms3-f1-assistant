"""Checks on the intent list (brief 1.a): the labels, their descriptions, examples and needed entities.

The labels must be exactly Member 2's question types plus out_of_scope and podium_prediction, because the
classifier's label is the key retrieve() looks the templates up by. No Neo4j needed.
"""
from nlu.intents import INTENTS, LABELS
from retrieval.templates import INTENT_TEMPLATES

SLOTS = ["driver", "second driver", "team", "circuit", "race", "season"]


def test_labels_match_retrieval():
    # Every retrieval label has templates, and only the two extra intents have none.
    assert set(LABELS) - {"out_of_scope", "podium_prediction"} == set(INTENT_TEMPLATES)
    assert len(LABELS) == 11


def test_every_intent_has_description_examples_needs():
    for label in LABELS:
        intent = INTENTS[label]
        assert intent["description"].strip() != "", label
        assert 4 <= len(intent["examples"]) <= 5, label
        for alternative in intent["needs"]:
            for slot in alternative:
                assert slot in SLOTS, (label, slot)


def test_needs_follow_member_2():
    # The entities each intent needs, as Member 2's templates require them (hand-over note).
    assert INTENTS["qualifying_grid"]["needs"] == [["race"], ["driver"]]
    assert INTENTS["pit_stops"]["needs"] == [["race"], ["team"]]
    assert INTENTS["head_to_head"]["needs"] == [["driver", "second driver"]]
    assert INTENTS["podium_prediction"]["needs"] == [["driver", "race"]]
    assert INTENTS["out_of_scope"]["needs"] == []


def test_examples_are_unique():
    # An example listed under two labels would teach both classifiers two answers for one question.
    seen = {}
    for label in LABELS:
        for example in INTENTS[label]["examples"]:
            assert example not in seen, (example, seen.get(example), label)
            seen[example] = label
