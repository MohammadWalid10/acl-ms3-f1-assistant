"""llm_report.py - scores the cached responses of eval/llm_eval.py and writes the comparison tables.

Run from the repo root:  .venv/Scripts/python -m eval.llm_report      (--results eval/results_fake for a dry run)
Writes, next to llm_responses.jsonl:
  llm_report.md          the tables for report sections 4 and 8;
  llm_scored_qa.csv      one row per answer, with its scores and failure stage (for the error analysis);
  llm_scored_oos.csv     one row per out-of-scope question sent to a model anyway;
  llm_scored_explain.csv one row per explanation.
"""
import argparse
import csv
import math
import os
import sys
from collections import defaultdict
from statistics import mean

from eval.llm_eval import EVAL_DIR, KEY_PATH, RESULTS_FILE, load_records, read_json
from llm.config import DEFAULT_STYLE, DEFAULT_VERSION, get_model
from llm.contract import NO_DATA_TEXT
from llm.metrics import (causal_hints, correctness, coverage, explanation_fidelity, extract_numbers, faithfulness,
                         is_refusal, says_insufficient, unsupported_numbers)

QA_COLUMNS = ["correctness", "coverage", "faithfulness", "api_errors", "latency_s", "input_tokens",
              "output_tokens"]


def derivable_numbers(ctx):
    """Figures a model can work out from the context without outside knowledge: the row count ("six
    drivers"), one less ("the other five"), 100 (%), and year spans ("a four-year span" for 2010-2013).
    Saying them still breaks the "no derived figures" rule, but they are not invented facts."""
    n = len(ctx["rows"])
    out = {float(n), float(max(n - 1, 0)), 100.0}
    values = list(ctx["params"].values()) + [v for row in ctx["rows"] for k, v in row.items() if k.endswith("year")]
    years = sorted({v for v in values if isinstance(v, int) and not isinstance(v, bool) and 1950 <= v <= 2100})
    for i, a in enumerate(years):
        for b in years[i + 1:]:
            out |= {float(b - a), float(b - a + 1)}
    return out


def score_qa(record, answer_key=None):
    """answer_key: the current eval/llm_answer_key.json (a key fixed after the run applies without new calls)."""
    ctx, text = record["ctx"], record["answer"]
    expected = (answer_key or {}).get(record["item_id"], record.get("expected"))
    s = {"correctness": None, "coverage": None, "faithfulness": None, "missing": "", "unsupported": "",
         "stage": ""}
    if record["outcome"] == "llm":
        right = correctness(text, expected or [])
        covered = coverage(text, ctx["rows"])
        faithful = faithfulness(text, ctx)
        derived_only = (bool(faithful["unsupported_numbers"]) and not faithful["unsupported_names"]
                        and all(n in derivable_numbers(ctx) for n in faithful["unsupported_numbers"]))
        s.update(correctness=right["score"], coverage=covered["score"], faithfulness=faithful["score"],
                 missing="; ".join(map(str, right["missing"])),
                 unsupported="; ".join(map(str, faithful["unsupported_numbers"] + faithful["unsupported_names"])))
        if faithful["score"] == 0.0:
            s["stage"] = "derived figure" if derived_only else "hallucination"
        elif right["score"] is not None and right["score"] < 1.0:
            s["stage"] = "misread"
    elif record.get("error"):
        s["stage"] = "api error"
    if record["item_kind"] == "out_of_scope" and not is_refusal(text):
        s["stage"] = "refusal missing"
    if record["item_kind"] == "empty" and text.strip() != NO_DATA_TEXT:
        s["stage"] = "empty result not reported"
    return s


def score_oos(record):
    text = record["answer"]
    return {"refused": None if record["outcome"] != "llm" else (is_refusal(text) or says_insufficient(text))}


def score_explain(record):
    if record["outcome"] != "llm":
        return {"recall_at_3": None, "precision": None, "causal_hints": "", "unsupported_numbers": ""}
    text = record["answer"]
    fidelity = explanation_fidelity(text, record["case"], k=3)
    # The explanation task asks for rounded figures ("about 40% instead of 69%"), so a prompt figure rounded to
    # a whole number counts as supported, and so does 3, the number of pushes listed in each direction.
    prompt_numbers = [n[0] for n in extract_numbers(record["prompt"])]
    prompt_numbers += [float(math.floor(n + 0.5)) for n in prompt_numbers] + [3.0]  # 72.5% -> 73%
    return {"recall_at_3": fidelity["recall_at_k"], "precision": fidelity["precision"],
            "causal_hints": "; ".join(causal_hints(text)),
            "unsupported_numbers": "; ".join(map(str, unsupported_numbers(text, prompt_numbers)))}


def average(values):
    values = [v for v in values if v is not None]
    return round(mean(values), 3) if values else None


def aggregate_qa(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model_alias"], r["style"], r["prompt_version"])].append(r)
    table = {}
    for key, rs in sorted(groups.items()):
        llm = [r for r in rs if r["outcome"] == "llm"]
        table[key] = {"answers": len(llm),
                      "correctness": average(r["correctness"] for r in llm),
                      "coverage": average(r["coverage"] for r in llm),
                      "faithfulness": average(r["faithfulness"] for r in llm),
                      "api_errors": sum(1 for r in rs if r.get("error")),
                      "latency_s": average(r["latency_s"] for r in llm),
                      "input_tokens": average(r["input_tokens"] for r in llm),
                      "output_tokens": average(r["output_tokens"] for r in llm)}
    return table


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    return "\n".join(lines)


def change(a, b):
    if a is None or b is None:
        return ""
    return f"{a} -> {b} ({round(b - a, 3):+})"


def spread(rows, n):
    """Up to n examples, one per (stage, intent) first, so one hard question does not fill the table."""
    seen, first, rest = set(), [], []
    for r in rows:
        key = (r["stage"], r["intent"])
        (rest if key in seen else first).append(r)
        seen.add(key)
    return (first + rest)[:n]


def build_report(qa_rows, oos_rows, explain_rows):
    qa = aggregate_qa(qa_rows)
    lines = ["# LLM comparison (Member 3)", "",
             "Generated by `python -m eval.llm_report` from `eval/results/llm_responses.jsonl`. Every model got "
             "the same prompt and the same gold rows (`eval/results/qa_gold.json`).", "",
             "- **correctness**: share of the values the question asks for (`eval/llm_answer_key.json`) that "
             "the answer states;",
             "- **coverage**: share of all values in the first 3 gold rows that the answer repeats (informative "
             "only, not a target);",
             "- **faithfulness**: 1 when the answer has no number and no F1 name missing from the context, else 0;",
             "- correctness, coverage and faithfulness are means over answers the model wrote; refusals, "
             "empty results and fallbacks are fixed texts and are not scored;",
             "- latency is per call, in seconds; tokens are per call, as the provider reports them.", ""]

    aliases = sorted({r["model_alias"] for r in qa_rows + oos_rows + explain_rows})
    lines += ["## Models", "", md_table(["alias", "model id", "family", "size"],
                                         [[a, get_model(a).model_id, get_model(a).family, get_model(a).size]
                                          for a in aliases]), ""]

    lines += ["## Question answering, all runs", ""]
    lines.append(md_table(["model", "style", "prompt", "answers"] + QA_COLUMNS,
                          [[*k, v["answers"], *[v[c] for c in QA_COLUMNS]] for k, v in qa.items()]))

    pipeline = [r for r in qa_rows if r["item_kind"] in ("out_of_scope", "empty")]
    oos = [r for r in pipeline if r["item_kind"] == "out_of_scope"]
    empty = [r for r in pipeline if r["item_kind"] == "empty"]
    lines += ["", "## Out-of-scope refusal", "",
              f"In the app, an out-of-scope intent gets the fixed refusal and no model is called: "
              f"{sum(is_refusal(r['answer']) for r in oos)} of {len(oos)} out-of-scope answers were the refusal, "
              f"and {sum(r['answer'].strip() == NO_DATA_TEXT for r in empty)} of {len(empty)} empty results gave "
              f"\"{NO_DATA_TEXT}\".", "",
              "To compare the models themselves, each out-of-scope question was also sent to every model with no "
              "rows, as if the classifier had missed it. Refused = the answer is the refusal or says the context "
              "does not cover the question.", ""]
    groups = defaultdict(list)
    for r in oos_rows:
        groups[(r["model_alias"], r["style"], r["prompt_version"])].append(r)
    lines.append(md_table(["model", "style", "prompt", "questions", "refused", "api_errors"],
                          [[*k, len(rs), average(float(r["refused"]) for r in rs if r["refused"] is not None),
                            sum(1 for r in rs if r.get("error"))] for k, rs in sorted(groups.items())]))

    lines += ["", "## Zero-shot vs few-shot (same model, same rows)", ""]
    rows = []
    for (model, style, version), v in qa.items():
        if style == "zero" and (model, "few", version) in qa:
            f = qa[(model, "few", version)]
            rows.append([model, version] + [change(v[m], f[m]) for m in
                                            ["correctness", "faithfulness", "input_tokens", "latency_s"]])
    lines.append(md_table(["model", "prompt", "correctness", "faithfulness", "input tokens", "latency s"], rows))

    lines += ["", "## Before (v1) and after (v2)", ""]
    rated = ["correctness", "faithfulness"]
    v1 = {m: average(v[m] for k, v in qa.items() if k[2] == "v1") for m in rated}
    v2 = {m: average(v[m] for k, v in qa.items() if k[2] == "v2") for m in rated}
    if any(x is not None for x in v1.values()):
        weakest = min((m for m in rated if v1[m] is not None), key=lambda m: v1[m])
        lines += [f"Weakest metric on the v1 prompt (mean over models and styles): **{weakest}** = "
                  f"{v1[weakest]}; with v2 it is {v2[weakest]}. The other: "
                  + ", ".join(f"{m} {v1[m]} -> {v2[m]}" for m in rated if m != weakest) + ".", ""]
    rows = []
    for (model, style, version), v in qa.items():
        if version == "v1" and (model, style, "v2") in qa:
            w = qa[(model, style, "v2")]
            rows.append([model, style] + [change(v[m], w[m]) for m in rated + ["output_tokens"]])
    lines.append(md_table(["model", "style", "correctness", "faithfulness", "output tokens"], rows))

    lines += ["", f"## By intent (the app's prompt: {DEFAULT_STYLE}-shot, {DEFAULT_VERSION})", ""]
    by_intent = defaultdict(list)
    for r in qa_rows:
        if r["style"] == DEFAULT_STYLE and r["prompt_version"] == DEFAULT_VERSION and r["outcome"] == "llm":
            by_intent[(r["intent"], r["model_alias"])].append(r)
    lines.append(md_table(["intent", "model", "answers", "correctness", "faithfulness"],
                          [[i, m, len(rs), average(r["correctness"] for r in rs),
                            average(r["faithfulness"] for r in rs)] for (i, m), rs in sorted(by_intent.items())]))

    if explain_rows:
        lines += ["", "## Podium explanations", "",
                  "Member 2's explanation prompt for each of the 6 cases, sent unchanged to every model. "
                  "recall@3 = share of the 3 largest |SHAP| contributions the text names; precision = share of the "
                  "features it names that are among the listed pushes; causal = share of texts the causal-language "
                  "heuristic flags (the raters decide); unsupported numbers = share of texts with a figure that is "
                  "not in the prompt.", ""]
        groups = defaultdict(list)
        for r in explain_rows:
            groups[r["model_alias"]].append(r)
        out = []
        for model, rs in sorted(groups.items()):
            llm = [r for r in rs if r["outcome"] == "llm"]
            out.append([model, len(rs), average(r["recall_at_3"] for r in llm), average(r["precision"] for r in llm),
                        average(float(bool(r["causal_hints"])) for r in llm),
                        average(float(bool(r["unsupported_numbers"])) for r in llm),
                        sum(1 for r in rs if r.get("error")), average(r["latency_s"] for r in llm),
                        average(r["input_tokens"] for r in llm), average(r["output_tokens"] for r in llm)])
        lines.append(md_table(["model", "cases", "recall@3", "precision", "causal", "unsupported numbers",
                               "api_errors", "latency_s", "input_tokens", "output_tokens"], out))

    fails = [r for r in qa_rows if r["stage"]]
    counts = defaultdict(int)
    for r in fails:
        counts[r["stage"]] += 1
    lines += ["", f"## Failures by stage ({len(fails)} of {len(qa_rows)} question-answering responses)", "",
              "misread = a requested value is missing or wrong; hallucination = a number or name not in the "
              "context; derived figure = only figures worked out from the context (a row count, a year span).", ""]
    lines.append(md_table(["stage", "count"], sorted(counts.items(), key=lambda kv: -kv[1])))
    lines += ["", "Examples (up to 15, one per stage and intent first):", ""]
    lines.append(md_table(["item", "model", "style", "prompt", "stage", "missing", "unsupported", "answer"],
                          [[r["item_id"], r["model_alias"], r["style"], r["prompt_version"], r["stage"], r["missing"],
                            r["unsupported"], r["answer"].replace("\n", " ").replace("|", "/")[:220]]
                           for r in spread(fails, 15)]))
    return "\n".join(lines) + "\n"


def write_csv(path, rows):
    if rows:
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


BASE = ["item_id", "item_kind", "intent", "model_alias", "model_id", "style", "prompt_version", "outcome", "error",
        "latency_s", "input_tokens", "output_tokens", "answer"]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=os.path.join(EVAL_DIR, "results"))
    args = parser.parse_args(argv)
    records = load_records(os.path.join(args.results, RESULTS_FILE)).values()
    answer_key = read_json(KEY_PATH)
    qa_rows, oos_rows, explain_rows = [], [], []
    for record in records:
        base = {k: record.get(k) for k in BASE}
        if record["task"] == "qa":
            qa_rows.append({**base, **score_qa(record, answer_key)})
        elif record["task"] == "oos":
            oos_rows.append({**base, **score_oos(record)})
        else:
            explain_rows.append({**base, **score_explain(record)})
    report = build_report(qa_rows, oos_rows, explain_rows)
    with open(os.path.join(args.results, "llm_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    write_csv(os.path.join(args.results, "llm_scored_qa.csv"), qa_rows)
    write_csv(os.path.join(args.results, "llm_scored_oos.csv"), oos_rows)
    write_csv(os.path.join(args.results, "llm_scored_explain.csv"), explain_rows)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
