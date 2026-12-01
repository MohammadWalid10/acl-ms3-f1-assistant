"""explain.py - turns one podium prediction into a plain-language explanation (brief 4.c).

The prompt has three parts:
    PERSONA  who is speaking and to whom;
    CONTEXT  the feature values, the strongest pushes up and down (with the probability the model would
             give without each push), MS1's global SHAP findings, and pre-race facts from the graph;
    TASK     the rules: only the context, say up/down and roughly how much, plain words, never a cause.
A Groq model words the explanation. If the call fails or no key is set, the app shows only
"API connection error" and the explanation is built directly from the numbers (fallback_explanation).

Hand-over to the app (Member 4):
    facts = prerace_facts(846, 1144, 1)              # Norris, 2024 Abu Dhabi GP, McLaren
    result = explain(values, local, facts, driver_name="Lando Norris", race_name="2024 Abu Dhabi Grand Prix")
    result == {"text": "...", "prompt": "...", "model": "openai/gpt-oss-20b", "error": None,
               "latency_s": 2.4, "input_tokens": 1450, "output_tokens": 210}
"""
import time

from langchain_groq import ChatGroq

from prediction.predict import format_value, is_podium, load_bundle, load_specs
from retrieval.retrieve import run_query, run_template, template_ready, to_params
from retrieval.templates import FACT_TEMPLATES
from shared.config import has_groq_key, load_config

# The Groq model that words explanations; agreed with the LLM layer (Member 3), who compares the models.
DEFAULT_MODEL = "openai/gpt-oss-20b"
API_ERROR = "API connection error"
# gpt-oss models spend output tokens on reasoning before they answer; "low" keeps that short.
REASONING_EFFORT = {"openai/gpt-oss-20b": "low", "openai/gpt-oss-120b": "low"}
TOP = 3  # how many pushes up and how many pushes down the prompt lists

PERSONA = ("You are a Formula 1 data analyst. You explain what a podium-prediction model says about one "
           "driver in one race to fans who are not technical.")

TASK = """Write a short explanation (4 to 6 sentences) of this prediction for a Formula 1 fan who is not technical.
- Use only the facts in CONTEXT. Do not add any feature, value, race result or statistic that is not there.
- Say which features pushed the probability up and which pushed it down, and roughly by how much: use the
  "without this push" probabilities (for example "without it, the model would give about 40% instead of 69%").
- A contribution shows what the model relies on; it is not a cause. Write "the model relies on ..." or
  "... is linked with a higher chance". Never write that a feature caused the result, or that something
  happened "because of" a feature.
- Name each feature exactly as it is written in CONTEXT.
- A value marked "default" is not known for this driver: never describe it as a fact about the driver.
- The graph facts come from races before this one and are background only: they are not inputs of the model.
- Do not use the words "SHAP" or "log-odds". End by saying that this is an estimate from past races, not a certainty."""


def percent(probability):
    return f"{100 * probability:.1f}%"


def prerace_facts(driver_id, race_id, constructor_id=None, run=run_query):
    """Graph facts from races strictly before the predicted race (the date filter is inside each template).

    Each fact has the retrieve() trace shape: template, cypher, params, rows, scope. A fact whose entity is
    unknown (no constructor in manual mode) is left out.
    """
    all_params = to_params({})
    all_params["driver_id"] = driver_id
    all_params["race_id"] = race_id
    all_params["constructor_id"] = constructor_id
    facts = []
    for name in FACT_TEMPLATES:
        if template_ready(name, all_params):
            facts.append(run_template(name, all_params, run))
    return facts


def pushes(local, direction):
    """The strongest contributions in one direction (+1 up, -1 down), strongest first."""
    chosen = []
    for item in local["contributions"]:  # already sorted by size
        if item["shap"] * direction > 0 and len(chosen) < TOP:
            chosen.append(item)
    return chosen


def push_line(item, probability):
    value = format_value(item["feature"], item["value"])
    return (f"- {item['label']} = {value}: without this push the model would give about "
            f"{percent(item['without_probability'])} instead of {percent(probability)}")


def value_note(feature, source):
    """Where a value came from, so a default is never presented as this driver's real value."""
    if source is None:
        return ""
    if source.get(feature) == "median":
        return " - default: training median, not known for this driver"
    if source.get(feature) == "user":
        return " - given by the user"
    return ""


def build_prompt(values, local, facts, driver_name=None, race_name=None, source=None):
    """The explanation prompt: PERSONA, CONTEXT, TASK. source is prefill's "source" dict (None in manual mode)."""
    bundle = load_bundle()
    specs = load_specs()
    probability = local["probability"]
    threshold = float(bundle["threshold"])
    if is_podium(probability):
        verdict = "podium"
    else:
        verdict = "no podium"

    lines = ["PERSONA", PERSONA, "", "CONTEXT"]
    if driver_name is not None:
        lines.append(f"Driver: {driver_name}")
    if race_name is not None:
        lines.append(f"Race: {race_name}")
    lines.append(f"Podium probability from the model: {percent(probability)} "
                 f"(predicted class: {verdict}; the model says podium from {percent(threshold)} up)")

    lines.append("")
    lines.append("Feature values used by the model:")
    for feature in bundle["features"]:
        lines.append(f"- {specs[feature]['label']} = {format_value(feature, values[feature])} "
                     f"({specs[feature]['unit']}{value_note(feature, source)})")

    lines.append("")
    lines.append("Strongest pushes UP on the probability for this driver and race:")
    for item in pushes(local, +1):
        lines.append(push_line(item, probability))
    lines.append("Strongest pushes DOWN on the probability for this driver and race:")
    for item in pushes(local, -1):
        lines.append(push_line(item, probability))

    # MS1's global finding: the features the model relies on most across all training rows (mean |SHAP|).
    top_global = []
    for feature, importance in bundle["global_shap"].head(6).items():
        top_global.append(f"{specs[feature]['label']} ({importance:.2f})")
    lines.append("")
    lines.append("Across all training races, the model relies most on: " + ", ".join(top_global) + ".")

    lines.append("")
    lines.append("Facts from the knowledge graph, from races before this one:")
    if len(facts) == 0:
        lines.append("- none available")
    for fact in facts:
        if len(fact["rows"]) == 0:
            lines.append(f"- {fact['scope']} -> no earlier data")
        for row in fact["rows"]:
            parts = []
            for key, value in row.items():
                parts.append(f"{key}: {value}")
            lines.append(f"- {fact['scope']} -> " + ", ".join(parts))

    lines.append("")
    lines.append("TASK")
    lines.append(TASK)
    return "\n".join(lines)


def fallback_sentence(item, direction_word):
    value = format_value(item["feature"], item["value"])
    return (f"{item['label']} ({value}) pushed the probability {direction_word}: without it, the model would "
            f"give about {percent(item['without_probability'])}.")


def fallback_explanation(local):
    """An explanation read straight from the numbers, used when the language model cannot be reached."""
    sentences = [f"The model gives a podium probability of {percent(local['probability'])}."]
    for item in pushes(local, +1)[:2]:
        sentences.append(fallback_sentence(item, "up"))
    for item in pushes(local, -1)[:2]:
        sentences.append(fallback_sentence(item, "down"))
    sentences.append("These numbers show which inputs the model relies on, not what decides a race.")
    return " ".join(sentences)


def call_groq(prompt, model):
    """One Groq call through langchain-groq. Raises on any failure, including a missing key."""
    config = load_config()
    if not has_groq_key(config):
        raise RuntimeError("no Groq API key is configured")
    llm = ChatGroq(model=model, api_key=config["GROQ_API_KEY"], temperature=0, timeout=120, max_retries=1,
                   reasoning_effort=REASONING_EFFORT.get(model))  # None for models without a reasoning setting
    reply = llm.invoke(prompt)
    usage = reply.usage_metadata or {}
    return {"text": reply.content, "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens")}


def explain(values, local, facts, model=DEFAULT_MODEL, call=call_groq, driver_name=None, race_name=None,
            source=None):
    """The explanation and everything the turn log needs (prompt, model, latency, tokens, error)."""
    prompt = build_prompt(values, local, facts, driver_name, race_name, source)
    start = time.perf_counter()
    try:
        reply = call(prompt, model)
        text = reply["text"].strip()
        if text == "":
            raise ValueError("the model returned no text")  # e.g. a reasoning model that ran out of tokens
        error = None
        error_detail = None
        input_tokens = reply["input_tokens"]
        output_tokens = reply["output_tokens"]
    except Exception as failure:
        # Brief 3.a: any failed call shows only "API connection error"; the facts still reach the user.
        text = fallback_explanation(local)
        error = API_ERROR
        error_detail = type(failure).__name__ + ": " + str(failure)[:300]  # for the turn log, not the screen
        input_tokens = None
        output_tokens = None
    latency = time.perf_counter() - start
    return {"text": text, "prompt": prompt, "model": model, "error": error, "error_detail": error_detail,
            "latency_s": latency, "input_tokens": input_tokens, "output_tokens": output_tokens}
