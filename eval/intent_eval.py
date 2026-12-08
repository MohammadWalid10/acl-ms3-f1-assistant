"""intent_eval.py - measures both intent classifiers on the labelled set (brief 1.a).

Run from the repo root:  .venv/bin/python -m eval.intent_eval

It classifies every question in eval/intent_test_set.csv with the rules and with the LLM, then writes to
eval/results/:
    intent_predictions.csv   one row per question: the gold label and each classifier's answer
    intent_accuracy.csv      accuracy, correct/total, how often each asks the user to rephrase ("unsure")
    intent_confusion_rules.png, intent_confusion_llm.png   rows = gold label, columns = predicted label
    intent_held_out_accuracy.csv   the same accuracy on Member 2's QA questions (eval/qa_test_set.csv), which
                                   were written separately: a check on wording the classifiers were not tuned on

Every LLM reply is cached in eval/cache/intent_llm/ (one file per prompt), so running it again on the same
machine makes no new API calls. The folder is git-ignored: a fresh clone calls the model once per question
again, and the labels of the reported run stay in eval/results/intent_predictions.csv. New calls are paced
to stay under the free plan's 8,000 tokens a minute.
"""
import csv
import hashlib
import json
import os
import time

import groq
import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from nlu.intents import LABELS  # noqa: E402
from nlu.llm_classifier import call_groq, classify_llm  # noqa: E402
from nlu.rule_classifier import classify_rules  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SET_PATH = os.path.join(REPO_ROOT, "eval", "intent_test_set.csv")
QA_SET_PATH = os.path.join(REPO_ROOT, "eval", "qa_test_set.csv")
CACHE_DIR = os.path.join(REPO_ROOT, "eval", "cache", "intent_llm")
RESULTS_DIR = os.path.join(REPO_ROOT, "eval", "results")

# The confusion matrix shows the 11 labels and the two answers that are not labels.
MATRIX_LABELS = LABELS + ["none", "unsure"]

# Groq's free plan for gpt-oss-20b allows 8,000 tokens a minute; after a 429 (rate limited) wait a minute.
TOKENS_PER_MINUTE = 8000
RATE_LIMIT_WAIT_S = 60

# The heatmap's colours: white for zero, then one blue from light to dark as the count grows.
BLUES = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
TEXT_DARK = "#1f1f1f"


def cached_call(prompt, model, cache_dir, call, sleep, rate_limit_errors):
    """The model's reply to `prompt`, from the cache when this exact prompt was asked before."""
    name = hashlib.sha1((model + "\n" + prompt).encode("utf-8")).hexdigest() + ".json"
    path = os.path.join(cache_dir, name)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    start = time.time()
    try:
        reply = call(prompt, model)
    except rate_limit_errors:
        sleep(RATE_LIMIT_WAIT_S)
        start = time.time()  # the wait is not the call's latency
        reply = call(prompt, model)  # one retry; a second failure reaches classify_llm's fallback
    reply = dict(reply, latency_s=round(time.time() - start, 2))

    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(reply, f, indent=1)
    # Spread the calls out: this call's tokens as a share of a minute's allowance.
    sleep((reply["input_tokens"] + reply["output_tokens"]) * 60 / TOKENS_PER_MINUTE)
    return reply


def cached_llm(message, cache_dir=CACHE_DIR, call=call_groq, sleep=time.sleep,
               rate_limit_errors=(groq.RateLimitError,)):
    """classify_llm(message) with the replies cached; latency_s is the original call's, not the cache read's."""
    replies = []

    def call_with_cache(prompt, model):
        replies.append(cached_call(prompt, model, cache_dir, call, sleep, rate_limit_errors))
        return replies[-1]

    result = classify_llm(message, call=call_with_cache)
    if result["method"] == "llm" and replies:  # an empty message is answered without a call
        result["latency_s"] = replies[-1]["latency_s"]
    return result


def accuracy(gold, predicted):
    """Share of questions labelled correctly; "unsure" and "none" are never a gold label, so they count as wrong."""
    correct = sum(1 for g, p in zip(gold, predicted) if g == p)
    return correct / len(gold)


def confusion(gold, predicted, labels):
    """matrix[i][j] = how many questions with gold label labels[i] were predicted as labels[j]."""
    matrix = [[0] * len(labels) for _ in labels]
    for g, p in zip(gold, predicted):
        matrix[labels.index(g)][labels.index(p)] += 1
    return matrix


def plot_confusion(matrix, labels, title, path):
    """A heatmap with the count in every non-zero cell, gold labels down the side, predictions along the top."""
    colours = LinearSegmentedColormap.from_list("counts", BLUES)
    highest = max(max(row) for row in matrix)
    figure, axes = plt.subplots(figsize=(9.5, 8.5))
    axes.imshow(matrix, cmap=colours, vmin=0, vmax=highest)
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            if count > 0:
                dark_cell = count > highest * 0.55
                axes.text(j, i, str(count), ha="center", va="center", fontsize=11,
                          color="white" if dark_cell else TEXT_DARK)
    axes.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right", fontsize=9)
    axes.set_yticks(range(len(labels)), labels=labels, fontsize=9)
    axes.set_xlabel("Predicted intent", fontsize=10)
    axes.set_ylabel("Gold intent", fontsize=10)
    axes.set_title(title, fontsize=12, loc="left")
    # Thin white lines between the cells.
    axes.set_xticks([x - 0.5 for x in range(1, len(labels))], minor=True)
    axes.set_yticks([y - 0.5 for y in range(1, len(labels))], minor=True)
    axes.grid(which="minor", color="white", linewidth=2)
    axes.tick_params(which="minor", length=0)
    for side in axes.spines.values():
        side.set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def read_set(path=SET_PATH):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def held_out_rows(path=QA_SET_PATH):
    """Member 2's QA questions as a second labelled set: id, question, intent, kind.

    Follow-ups are left out: their gold intent is the previous turn's, which a classifier that sees one
    message cannot know (it rightly answers "none"). Kind "empty" is kept: those are full questions whose
    answer is empty ("How many wins did Lando Norris have in 2015?").
    """
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["kind"] != "follow_up":
                rows.append({"id": row["id"], "question": row["question"], "intent": row["intent"],
                             "kind": row["kind"]})
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classify_all(questions):
    """Both classifiers on every question: one dict per question (gold, answers, raw text, timings)."""
    predictions = []
    for number, row in enumerate(questions, start=1):
        start = time.time()
        rules = classify_rules(row["question"])
        rules_s = time.time() - start
        llm = cached_llm(row["question"])
        predictions.append({"id": row["id"], "question": row["question"], "gold": row["intent"],
                            "rules": rules["intent"], "llm": llm["intent"], "llm_method": llm["method"],
                            "rules_raw": rules["raw"], "llm_raw": llm["raw"], "kind": row["kind"],
                            "rules_latency_s": round(rules_s, 3), "llm_latency_s": llm.get("latency_s", "")})
        print(number, "/", len(questions), row["id"], "gold", row["intent"], "| rules", rules["intent"],
              "| llm", llm["intent"], "(" + llm["method"] + ")", flush=True)
    return predictions


def summarise(predictions, method):
    """One row of the accuracy table for `method` ("rules" or "llm")."""
    gold = [p["gold"] for p in predictions]
    predicted = [p[method] for p in predictions]
    latencies = [p[method + "_latency_s"] for p in predictions if p[method + "_latency_s"] != ""]
    # The LLM's answers that came from the rules because the call failed: counted in its accuracy, so shown.
    fallbacks = sum(1 for p in predictions if p["llm_method"] == "rules_fallback") if method == "llm" else 0
    return {"method": method, "accuracy": round(accuracy(gold, predicted), 3),
            "correct": sum(1 for g, p in zip(gold, predicted) if g == p), "total": len(gold),
            "rephrase_rate": round(predicted.count("unsure") / len(gold), 3),
            "mean_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else "",
            "fallbacks": fallbacks}


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    predictions = classify_all(read_set())
    gold = [p["gold"] for p in predictions]
    summary = []
    for method in ["rules", "llm"]:
        summary.append(summarise(predictions, method))
        matrix = confusion(gold, [p[method] for p in predictions], MATRIX_LABELS)
        name = "Rule classifier" if method == "rules" else "LLM classifier (gpt-oss-20b)"
        title = (name + ": " + str(summary[-1]["correct"]) + "/" + str(len(gold)) + " correct ("
                 + str(round(summary[-1]["accuracy"] * 100)) + "%)")
        plot_confusion(matrix, MATRIX_LABELS, title, os.path.join(RESULTS_DIR, "intent_confusion_" + method + ".png"))
    write_csv(os.path.join(RESULTS_DIR, "intent_predictions.csv"), predictions)
    write_csv(os.path.join(RESULTS_DIR, "intent_accuracy.csv"), summary)

    print("\nHeld-out check on Member 2's QA questions:")
    held_out = classify_all(held_out_rows())
    held_out_summary = [summarise(held_out, "rules"), summarise(held_out, "llm")]
    write_csv(os.path.join(RESULTS_DIR, "intent_held_out_accuracy.csv"), held_out_summary)

    print("\nLabelled set:")
    for row in summary:
        print(row)
    print("Held-out (Member 2's QA questions):")
    for row in held_out_summary:
        print(row)
    for p in held_out:
        if p["llm"] != p["gold"]:
            print("  held-out LLM miss:", p["id"], p["gold"], "->", p["llm"], "|", p["question"])
    fallbacks = sum(1 for p in predictions + held_out if p["llm_method"] == "rules_fallback")
    print("LLM calls that fell back to the rules:", fallbacks)
    best = "llm" if summary[1]["accuracy"] > summary[0]["accuracy"] else "rules"  # a tie -> rules (no API)
    print("Deploy:", best)


if __name__ == "__main__":
    main()
