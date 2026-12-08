"""Redraw the two intent confusion matrices for the report at print resolution.

Same data (eval/results/intent_predictions.csv), same code (eval.intent_eval.confusion and plot_confusion);
only the figure size (7.4 x 6.8 in, so the labels are larger next to the cells) and the dpi (300) differ.
Usage (from the repo root): python hires_matrices.py <output folder>
"""
import csv
import os
import sys

import matplotlib.figure
import matplotlib.pyplot as plt

sys.path.insert(0, os.getcwd())
import eval.intent_eval as ie  # noqa: E402

out_dir = sys.argv[1]
real_savefig = matplotlib.figure.Figure.savefig
real_subplots = plt.subplots
matplotlib.figure.Figure.savefig = lambda self, path, dpi=None, **kw: real_savefig(self, path, dpi=300, **kw)
plt.subplots = lambda *a, figsize=None, **kw: real_subplots(*a, figsize=(7.4, 6.8), **kw)

with open(os.path.join("eval", "results", "intent_predictions.csv"), encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
gold = [r["gold"] for r in rows]
for method in ["rules", "llm"]:
    predicted = [r[method] for r in rows]
    correct = sum(1 for g, p in zip(gold, predicted) if g == p)
    matrix = ie.confusion(gold, predicted, ie.MATRIX_LABELS)
    name = "Rule classifier" if method == "rules" else "LLM classifier (gpt-oss-20b)"
    title = name + ": " + str(correct) + "/" + str(len(gold)) + " correct (" + str(round(correct / len(gold) * 100)) + "%)"
    path = os.path.join(out_dir, "intent_confusion_" + method + ".png")
    ie.plot_confusion(matrix, ie.MATRIX_LABELS, title, path)
    print(path, title, "diagonal sum", sum(matrix[i][i] for i in range(len(matrix))))
