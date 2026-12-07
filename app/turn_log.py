"""turn_log.py - writes every turn to logs/turns.jsonl (brief 3.b: "Log every turn").

One JSON object per line. A turn the two models answered gives two lines, one per model, so each line holds
one model's answer, prompt, latency and tokens. A turn with no model call (refusal, clarification, no data,
prediction routing) gives one line with its fixed text. A podium prediction gives one line with the
explanation's prompt, model, latency and tokens.

    records = turn_records(turn, session_id)
    records[0] == {"time": "2026-12-07T21:04:11", "session": "3f9a2c1e", "turn": 1, "kind": "answer",
                   "user_message": "How many points did Lando Norris score in 2021?", "intent": "driver_performance",
                   "entities": {...}, "template": "driver_record", "cypher": "...", "params": {...}, "rows": [...],
                   "prompt": "...", "answer": "...", "model_id": "groq:openai/gpt-oss-20b", "latency_s": 0.71,
                   "input_tokens": 1159, "output_tokens": 120, "error": None, ...}
    append_log(records)

logs/ is in .gitignore: the log stays on the machine that ran the app.
"""
import datetime
import json
import os

from llm.contract import jsonable
from shared.config import REPO_ROOT

LOG_PATH = os.path.join(REPO_ROOT, "logs", "turns.jsonl")

# The fields of one model's answer (LLMResult.to_log()) copied into its log line.
ANSWER_FIELDS = ["answer", "model_id", "prompt", "latency_s", "input_tokens", "output_tokens", "error",
                 "error_detail", "used_fallback", "outcome", "style", "prompt_version"]


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def turn_base(turn, session_id):
    """The fields every log line of a chat turn shares: the message, the intent, the entities and the trace."""
    retrieval = turn["retrieval"] or {}  # None when no template ran
    classifier = turn["classifier"]
    return {"time": now(), "session": session_id, "turn": turn["id"], "kind": turn["kind"],
            "user_message": turn["message"], "question": turn["question"], "intent": turn["intent"],
            "classifier_method": turn["method"], "classifier_input_tokens": classifier.get("input_tokens", 0),
            "classifier_output_tokens": classifier.get("output_tokens", 0),
            "classifier_latency_s": classifier.get("latency_s", 0.0), "entities": turn["entities"],
            "from_cache": turn["from_cache"], "template": retrieval.get("template"),
            "cypher": retrieval.get("cypher"), "params": retrieval.get("params"),
            "rows": retrieval.get("rows"), "scope": retrieval.get("scope")}


def turn_records(turn, session_id):
    """The log lines of one chat turn: one per model answer, or one with the fixed text when no model ran."""
    records = []
    for result in turn["answers"]:
        record = turn_base(turn, session_id)
        for field in ANSWER_FIELDS:
            record[field] = result.get(field)
        records.append(record)
    if len(records) == 0:
        record = turn_base(turn, session_id)
        record.update({"answer": turn["text"], "model_id": "", "prompt": "", "latency_s": 0.0, "input_tokens": 0,
                       "output_tokens": 0, "error": None, "outcome": turn["kind"]})
        records.append(record)
    return records


def prediction_record(form, values, sources, outcome, session_id):
    """The log line of one press of Predict: the inputs, the result (or the refusal) and the explanation call."""
    result = outcome.get("result") or {}  # a refused row has no result and no explanation
    explanation = outcome.get("explanation") or {}
    entities = {}
    if form["mode"] == "chat":
        message = "prediction form: " + str(form["driver_name"]) + ", " + str(form["race_name"])
        entities = {"driver": {"id": form["driver_id"], "name": form["driver_name"]},
                    "race": {"id": form["race_id"], "name": form["race_name"]}}
    else:
        message = "prediction form: manual entry"
    # The graph facts given to the explanation are this turn's templates, Cypher and rows.
    facts = outcome.get("facts", [])
    return {"time": now(), "session": session_id, "kind": "prediction", "user_message": message,
            "intent": "podium_prediction", "entities": entities, "template": [fact["template"] for fact in facts],
            "cypher": [fact["cypher"] for fact in facts], "params": [fact["params"] for fact in facts],
            "rows": [fact["rows"] for fact in facts],
            "mode": form["mode"], "driver_id": form["driver_id"], "race_id": form["race_id"], "values": values,
            "source": sources, "problems": outcome.get("problems", []), "probability": result.get("probability"),
            "podium": result.get("podium"), "threshold": result.get("threshold"),
            "actual_finish": result.get("actual_finish"), "prompt": explanation.get("prompt", ""),
            "answer": explanation.get("text", ""), "model_id": explanation.get("model", ""),
            "latency_s": explanation.get("latency_s", 0.0), "input_tokens": explanation.get("input_tokens"),
            "output_tokens": explanation.get("output_tokens"), "error": explanation.get("error"),
            "error_detail": explanation.get("error_detail")}


def append_log(records, path=LOG_PATH):
    """Add the records to the log file, one JSON line each. Dates and numpy numbers become plain JSON values."""
    folder = os.path.dirname(path)
    if folder != "":
        os.makedirs(folder, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(jsonable(record), ensure_ascii=False) + "\n")
