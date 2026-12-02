"""classify.py - the one intent classifier the app calls (brief 1.a).

    from nlu.classify import classify
    classify("Who won the 2019 German Grand Prix?")
    -> {"intent": "race_result", "method": "llm", "raw": "race_result", ...}

"intent" is one of the 11 labels in nlu/intents.py, or "none" (a follow-up: keep the last intent) or "unsure"
(ask the user to rephrase). "method" is "llm", "rules", or "rules_fallback" (the LLM call failed and the
rules answered).
"""
from nlu.llm_classifier import classify_llm
from nlu.rule_classifier import classify_rules

# Which classifier the app uses: "llm" or "rules". Set from the evaluation in eval/intent_eval.py on the
# 66 labelled questions (eval/results/intent_accuracy.csv): LLM 62/66 correct (93.9%), rules 48/66 (72.7%).
# The higher accuracy wins (a tie would go to the rules, which need no API); when a call fails, the rules
# still answer ("rules_fallback").
DEPLOYED = "llm"


def classify(message):
    """The intent of `message`, from the deployed classifier."""
    if DEPLOYED == "llm":
        return classify_llm(message)
    return classify_rules(message)
