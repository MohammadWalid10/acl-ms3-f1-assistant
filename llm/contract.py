"""contract.py - what the LLM layer takes in and gives back (Member 3).

Input: a ctx dict. build_ctx() makes it from the pipeline's three hand-overs:

    ctx = build_ctx(message, classify(message)["intent"], extract_entities(message, intent), retrieve(intent, entities))
    ctx == {
        "question": "How many wins did Hamilton have at Silverstone before 2020?",
        "intent":   "driver_performance",              # nlu/intents.py label
        "entities": {"drivers": [{"id": 1, "name": "Lewis Hamilton"}], "circuit": {...}, "year_to": 2019},
        "template": "driver_record", "cypher": "...", "params": {...},
        "rows":     [{"driver": "Lewis Hamilton", "starts": 13, "wins": 6, ...}],
        "scope":    "Grand Prix results 1950-2024 ...",
        "missing":  None,                               # or what to ask the user for (retrieve's "missing")
    }

Output: an LLMResult (below). Its to_log() holds the brief's log fields for one model: answer, model, prompt,
latency, input and output tokens, error. turn_log() puts them next to the ctx for the app's turn log.
"""
import datetime
import math
from dataclasses import asdict, dataclass

from nlu.intents import INTENTS

INTENT_OUT_OF_SCOPE = "out_of_scope"
INTENT_PODIUM_PREDICTION = "podium_prediction"

# Fixed texts. API_ERROR_TEXT and NO_DATA_TEXT are the same strings as prediction.explain.API_ERROR and
# retrieval.retrieve.EMPTY_MESSAGE (tests/test_llm_answer.py checks it), so the app shows one wording.
REFUSAL_TEXT = ("I don't have the knowledge to answer that. I can only answer Formula 1 questions that the "
                "knowledge graph covers: drivers, constructors, circuits, races, results, qualifying and pit "
                "stops, from 1950 to 2024.")
NO_DATA_TEXT = "The knowledge graph has no data for that question."
API_ERROR_TEXT = "API connection error"
PREDICTION_ROUTE_TEXT = "This is a podium-prediction question, so it opens the prediction view."

CTX_KEYS = ["question", "intent", "entities", "template", "cypher", "params", "rows", "scope", "missing"]


def intent_description(intent):
    if intent in INTENTS:
        return f"{intent} ({INTENTS[intent]['description']})"
    return intent


def jsonable(value):
    """A value from a Neo4j row made safe for JSON and the prompt (dates, NaN, numpy numbers)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) else value
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    if hasattr(value, "iso_format"):  # neo4j.time.Date and DateTime
        return value.iso_format()
    if hasattr(value, "item"):  # numpy number
        return jsonable(value.item())
    return str(value)


def build_ctx(question, intent, entities, retrieval=None):
    """The ctx from the user's message, Member 1's intent and entities, and Member 2's retrieve() result.

    retrieval is None for out_of_scope and podium_prediction, which have no template.
    """
    retrieval = retrieval or {}
    ctx = {"question": question, "intent": intent, "entities": entities or {}}
    for key in ["template", "cypher", "params", "rows", "scope", "missing"]:
        ctx[key] = retrieval.get(key)
    return normalize_ctx(ctx)


def normalize_ctx(ctx):
    """A copy of ctx with every key present and every value JSON-safe. Raises TypeError on a bad shape."""
    if not isinstance(ctx, dict):
        raise TypeError("ctx must be a dict")
    out = {
        "question": str(ctx.get("question") or "").strip(),
        "intent": str(ctx.get("intent") or INTENT_OUT_OF_SCOPE),
        "entities": jsonable(dict(ctx.get("entities") or {})),
        "template": ctx.get("template"),
        "cypher": ctx.get("cypher"),
        "params": jsonable(dict(ctx.get("params") or {})),
        "rows": ctx.get("rows") or [],
        "scope": str(ctx.get("scope") or "").strip(),
        "missing": ctx.get("missing") or None,
    }
    if not isinstance(out["rows"], list) or not all(isinstance(r, dict) for r in out["rows"]):
        raise TypeError("ctx['rows'] must be a list of dicts (named columns)")
    out["rows"] = [jsonable(r) for r in out["rows"]]
    return out


@dataclass
class LLMResult:
    # The brief's log fields
    answer: str                 # the text to show: the model's answer, the reading of the rows, or a fixed text
    model_id: str               # "provider:model", e.g. "groq:openai/gpt-oss-20b"
    prompt: str                 # the exact prompt sent (all messages); "" when no call was made
    latency_s: float            # seconds the API call took; 0.0 when no call was made
    input_tokens: int
    output_tokens: int
    error: str = None           # API_ERROR_TEXT when the call failed (the only error text the UI shows)
    used_fallback: bool = False  # True when answer is the reading of the rows (the call failed)
    # For the log and the evaluation
    model_alias: str = ""
    style: str = ""             # "zero" or "few"
    prompt_version: str = ""    # "v1" or "v2"
    llm_called: bool = False    # False for refusals, empty results, clarifications and prediction routing
    error_detail: str = None    # for the log only, never for the screen
    tokens_estimated: bool = False  # True when the provider sent no usage block
    outcome: str = ""           # llm, fallback, refusal, no_data, clarify, prediction_route

    def to_log(self):
        return asdict(self)


def turn_log(ctx, result):
    """One log row with the brief's fields (3.b) for one model: the ctx, then the result."""
    c = normalize_ctx(ctx)
    return {"user_message": c["question"], "intent": c["intent"], "entities": c["entities"],
            "template": c["template"], "cypher": c["cypher"], "params": c["params"], "rows": c["rows"],
            "scope": c["scope"], **result.to_log()}
