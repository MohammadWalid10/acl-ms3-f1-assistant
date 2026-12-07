"""llm_eval.py - the LLM comparison (brief 3.c and 6): the same prompts and rows sent to several models.

Three tasks, every response cached in eval/results/llm_responses.jsonl:
  qa       each question of the QA set with its gold rows (eval/results/qa_gold.json, made by
           `python -m eval.qa_gold`), in two styles (zero-shot, few-shot) and two task versions (v1, v2).
           The rows are the ones the right template returned, so this measures the answer step alone; the
           whole pipeline (intent, entities, retrieval, answer) is measured by eval/llm_qa_runs.py.
           Ambiguous questions are left out: the app asks the user which driver before any answer.
  oos      each out-of-scope question sent to the model with no rows, as if the classifier had missed it:
           does the model still refuse? (In the app the refusal is fixed text and no model is called.)
  explain  each podium explanation case (eval/results/explanation_cases.json): its stored prompt, the one
           prediction/explain.py builds, sent unchanged to every model.

Run from the repo root (needs GROQ_API_KEY in config.txt; Neo4j is not needed):
    .venv/Scripts/python -m eval.llm_eval                         # 3 Groq models, everything
    .venv/Scripts/python -m eval.llm_eval --models lfm-3-1.7b --task explain
    .venv/Scripts/python -m eval.llm_eval --fake                  # offline dry run into eval/results_fake
A rerun skips every call that already has an answer in the file, so a stopped run continues where it ended.
After three API errors in a row (usually a daily quota) the run stops; run the same command later.
Then: .venv/Scripts/python -m eval.llm_report
"""
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

from llm.answer import call_model, precheck
from llm.config import COMPARE, TEMPERATURE, get_model
from llm.contract import build_ctx
from llm.fallback import read_rows
from llm.prompts import PROMPT_VERSIONS, STYLES, build_messages
from llm.providers import FakeProvider, OpenAICompatProvider
from retrieval.templates import TEMPLATES
from shared.config import REPO_ROOT

EVAL_DIR = os.path.join(REPO_ROOT, "eval")
GOLD_PATH = os.path.join(EVAL_DIR, "results", "qa_gold.json")
CASES_PATH = os.path.join(EVAL_DIR, "results", "explanation_cases.json")
ENTITIES_PATH = os.path.join(EVAL_DIR, "llm_gold_entities.json")
KEY_PATH = os.path.join(EVAL_DIR, "llm_answer_key.json")
RESULTS_FILE = "llm_responses.jsonl"
SKIPPED_KINDS = ["ambiguous"]  # the app asks which driver; no answer to score
MAX_ERRORS_IN_A_ROW = 3


class ProviderDown(Exception):
    """Several calls in a row failed (usually a daily quota): stop, and rerun later from the cache."""


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cache_key(spec, messages, task, style="", version=""):
    blob = json.dumps([spec.model_id, spec.max_tokens, spec.extra, TEMPERATURE, messages, task, style, version],
                      ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def load_records(path):
    """Every record in the file; a later record with the same key replaces an earlier one."""
    records = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    records[record["key"]] = record
    return records


def append(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def gold_ctx(item, entities):
    """The ctx the app would build for this question with the right intent, entities and template."""
    retrieval = None
    if item.get("template"):
        retrieval = {"template": item["template"], "cypher": TEMPLATES[item["template"]]["cypher"].strip(),
                     "params": item["params"], "rows": item["rows"], "scope": item["scope"]}
    return build_ctx(item["question"], item["intent"], entities.get(item["id"], {}), retrieval)


def fake_reply(messages, spec):
    """Dry-run answer: reads the first context row back, so the metrics have something to score."""
    text = messages[-1]["content"].split("### Context", 1)[-1]
    rows = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    if not rows:
        return "The context is insufficient to answer that."
    return "According to the knowledge graph, " + "; ".join(f"{k} {v}" for k, v in rows[0].items()) + "."


class Runner:
    def __init__(self, provider, out_path, sleep_s=0.0):
        self.provider = provider
        self.out_path = out_path
        self.sleep_s = sleep_s
        self.records = load_records(out_path)
        self.errors_in_a_row = 0
        self.new = 0

    def done(self, key):
        record = self.records.get(key)
        return record is not None and not record.get("error")

    def save(self, record, result):
        record.update(result.to_log())
        record["ts"] = datetime.now(timezone.utc).isoformat()
        append(self.out_path, record)
        self.records[record["key"]] = record
        self.new += 1
        status = "ERR" if result.error else result.outcome
        print(f"  {record['item_id']:8s} {result.model_alias:14s} {record['task']:7s} {record.get('style', ''):4s} "
              f"{record.get('prompt_version', ''):3s} {status:9s} {result.latency_s:6.2f}s")
        if result.llm_called:
            self.errors_in_a_row = self.errors_in_a_row + 1 if result.error else 0
            if self.errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
                raise ProviderDown(f"{self.errors_in_a_row} API errors in a row, last: {result.error_detail}")
            if self.sleep_s:
                time.sleep(self.sleep_s)

    def run_qa(self, items, entities, answer_key, models, styles, versions):
        for item in items:
            if item["kind"] in SKIPPED_KINDS:
                continue
            ctx = gold_ctx(item, entities)
            for alias in models:
                spec = get_model(alias)
                for version in versions:
                    for style in styles:
                        early = precheck(ctx, spec, style, version)
                        messages = None if early else build_messages(ctx, style=style, version=version)
                        key = cache_key(spec, messages or ctx, early.outcome if early else "qa", style, version)
                        if self.done(key):
                            continue
                        result = early or call_model(spec, messages, read_rows(ctx), provider=self.provider,
                                                     style=style, version=version)
                        self.save({"key": key, "task": "qa", "item_id": item["id"], "item_kind": item["kind"],
                                   "intent": item["intent"], "expected": answer_key.get(item["id"]),
                                   "ctx": ctx}, result)

    def run_oos(self, items, models, styles, versions):
        """Out-of-scope questions sent to the model anyway (no rows): does the model refuse on its own?"""
        for item in items:
            if item["kind"] != "out_of_scope":
                continue
            ctx = build_ctx(item["question"], "out_of_scope", {}, None)
            for alias in models:
                spec = get_model(alias)
                for version in versions:
                    for style in styles:
                        messages = build_messages(ctx, style=style, version=version)
                        key = cache_key(spec, messages, "oos", style, version)
                        if self.done(key):
                            continue
                        result = call_model(spec, messages, "", provider=self.provider, style=style,
                                            version=version)
                        self.save({"key": key, "task": "oos", "item_id": item["id"], "item_kind": item["kind"],
                                   "intent": item["intent"], "ctx": ctx}, result)

    def run_explain(self, cases, models):
        for case in cases:
            messages = [{"role": "user", "content": case["prompt"]}]
            for alias in models:
                spec = get_model(alias)
                key = cache_key(spec, messages, "explain")
                if self.done(key):
                    continue
                result = call_model(spec, messages, "", provider=self.provider)
                self.save({"key": key, "task": "explain", "item_id": "case-" + str(case["case_id"]),
                           "item_kind": "explain", "intent": "podium_prediction", "case": {
                               k: case[k] for k in ["case_id", "driver", "race", "probability", "podium",
                                                    "actual_finish", "top_up", "top_down"]}}, result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=",".join(COMPARE))
    parser.add_argument("--styles", default=",".join(STYLES))
    parser.add_argument("--versions", default=",".join(PROMPT_VERSIONS))
    parser.add_argument("--task", choices=["qa", "oos", "explain", "all"], default="all")
    parser.add_argument("--only", default="", help="comma-separated item ids (a smoke test)")
    parser.add_argument("--out", default=None, help="results folder (default eval/results, or eval/results_fake)")
    parser.add_argument("--sleep", type=float, default=0.0, help="seconds between calls")
    parser.add_argument("--fake", action="store_true", help="offline fake model: no key, no network")
    args = parser.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        get_model(m)  # stop at once on a typo
    out_dir = args.out or os.path.join(EVAL_DIR, "results_fake" if args.fake else "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, RESULTS_FILE)
    # More retries than the app: a long run meets the free plans' per-minute token limits.
    provider = FakeProvider(reply=fake_reply) if args.fake else OpenAICompatProvider(max_retries=6)
    runner = Runner(provider, out_path, args.sleep)
    print(f"models={models} provider={'fake' if args.fake else 'live'} cached={len(runner.records)} -> {out_path}")

    items = read_json(GOLD_PATH)
    cases = read_json(CASES_PATH)
    if args.only:
        wanted = set(args.only.split(","))
        items = [i for i in items if i["id"] in wanted]
        cases = [c for c in cases if "case-" + str(c["case_id"]) in wanted]
    styles = args.styles.split(",")
    versions = args.versions.split(",")
    try:
        if args.task in ("qa", "all"):
            runner.run_qa(items, read_json(ENTITIES_PATH), read_json(KEY_PATH), models, styles, versions)
        if args.task in ("oos", "all"):
            runner.run_oos(items, models, styles, versions)
        if args.task in ("explain", "all"):
            runner.run_explain(cases, models)
    except ProviderDown as stop:
        print(f"stopped: {stop}")
        print(f"{runner.new} new responses saved. Run the same command later: answered calls are skipped.")
        return 2
    print(f"{runner.new} new responses saved to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
