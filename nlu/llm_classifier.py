"""llm_classifier.py - the LLM-based intent classifier (brief 1.a, the second of the two classifiers).

classify_llm(message) -> {"intent": "race_result", "method": "llm", "raw": "race_result",
                          "input_tokens": 1020, "output_tokens": 35, "latency_s": 0.6}

The model sees every label with its description and two examples, plus "none" and "unsure", and answers
with one label. A reply that is not exactly a label becomes "unsure". When the call fails for any reason
(no key, timeout, rate limit), the rule classifier answers instead with method "rules_fallback", so the
app never stops on a classification error.
"""
import time

from langchain_groq import ChatGroq

from nlu.intents import INTENTS
from nlu.names import normalise
from nlu.rule_classifier import classify_rules
from shared.config import has_groq_key, load_config

MODEL = "openai/gpt-oss-20b"

# How many of each intent's examples the prompt shows: two keeps a call near 1,000 input tokens (890-1,054 in
# the evaluation's cached replies), so the free plan's 8,000 tokens a minute allows about seven a minute.
PROMPT_EXAMPLES = 2

# The two answers that are not intents (the app keeps the last intent for "none", asks to rephrase for "unsure").
EXTRA_LABELS = {
    "none": 'a short follow-up that names no new question type, only a driver, team, year or pronoun '
            '(e.g. "And in 2020?", "What about Norris?").',
    "unsure": "about Formula 1, but the question type cannot be told.",
}

ANSWER_LINE = "Answer with exactly one label from this list and nothing else."


def call_groq(prompt, model=MODEL):
    """One call to Groq: {"text", "input_tokens", "output_tokens"}. Raises on any failure, a missing key too."""
    config = load_config()
    if not has_groq_key(config):
        raise RuntimeError("no Groq key in config.txt")
    # temperature 0: the same message always gets the same label. A short timeout and one retry, because
    # this runs on every message and the rules can answer instead.
    llm = ChatGroq(model=model, api_key=config["GROQ_API_KEY"], temperature=0, reasoning_effort="low",
                   timeout=20, max_retries=1)
    reply = llm.invoke(prompt)
    usage = reply.usage_metadata or {}
    return {"text": reply.content, "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0)}


def build_prompt(message):
    """The classification prompt: the labels with descriptions and examples, then the message."""
    lines = ["You sort questions sent to a Formula 1 assistant. Its data covers the Formula 1 World "
             "Championship Grands Prix from 1950 to 2024 (results, qualifying, pit stops, retirements).",
             "Choose the label by what is asked, not by which names appear: a question about one driver's "
             "poles or qualifying is qualifying_grid, two drivers compared is head_to_head, and who did best "
             "at a circuit is circuit_info. A question about anything the data does not hold (sprint races, "
             "weather, tyres, lap times, money) is out_of_scope even when it names a real race or driver.",
             "You see only the latest message; the app keeps the previous question and its names. So a message "
             'that says "he", "she" or "they" means the driver or team of that previous question: label it by '
             'what is asked ("How many races did he win in 2016?" is driver_performance), not unsure.',
             "", "Labels:"]
    for label, intent in INTENTS.items():
        examples = " | ".join('"' + example + '"' for example in intent["examples"][:PROMPT_EXAMPLES])
        lines.append("- " + label + ": " + intent["description"] + " Examples: " + examples)
    for label, description in EXTRA_LABELS.items():
        lines.append("- " + label + ": " + description)
    lines += ["", 'Message: """' + message + '"""', "", ANSWER_LINE]
    return "\n".join(lines)


def parse_label(text):
    """The label in the model's reply: spaces, quotes, backticks and a full stop removed, lower-cased.
    Anything that is then not exactly a label is "unsure"."""
    label = text.strip().strip("'\"`.").strip().lower()
    if label in INTENTS or label in EXTRA_LABELS:
        return label
    return "unsure"


def classify_llm(message, call=call_groq, model=MODEL):
    """The intent of `message` from the model, or from the rules when the call fails (see the top)."""
    start = time.time()
    if normalise(message) == "":  # "", "   ", "?": nothing to classify, so no request is spent on it
        return {"intent": "unsure", "method": "llm", "raw": "empty message, not sent",
                "input_tokens": 0, "output_tokens": 0, "latency_s": 0.0}
    try:
        reply = call(build_prompt(message), model)
    except Exception as error:  # any failure: the rules still give the app an answer
        try:
            result = classify_rules(message)
        except Exception as rules_error:  # the rules need the name tables; with Neo4j down too, ask to rephrase
            return {"intent": "unsure", "method": "rules_fallback",
                    "raw": type(error).__name__ + ", then " + type(rules_error).__name__}
        result["method"] = "rules_fallback"
        result["raw"] = type(error).__name__
        return result
    return {"intent": parse_label(reply["text"]), "method": "llm", "raw": reply["text"],
            "input_tokens": reply["input_tokens"], "output_tokens": reply["output_tokens"],
            "latency_s": round(time.time() - start, 2)}
