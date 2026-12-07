"""Tests for eval/llm_ratings.py: the summary of the two raters' scores (report section 5).

Every sheet here is synthetic, written for the test: no real rating is filled in, simulated or guessed.
"""
from sklearn.metrics import cohen_kappa_score

from eval.llm_ratings import BRIEF_ROWS, summarise


def sheet_row(model, fluency_1="", fluency_2="", causal_1="", causal_2=""):
    return {"n": "1", "intent": "driver_performance", "item_id": "drv-1", "question": "q", "model_id": model,
            "answer": "a", "rater1_fluency_1to5": fluency_1, "rater2_fluency_1to5": fluency_2,
            "rater1_causal_Y_N": causal_1, "rater2_causal_Y_N": causal_2, "heuristic_causal": "N"}


def test_identical_raters_agree_fully():
    rows = []
    for model, scores in [("groq:a", ["3", "4", "5"]), ("groq:b", ["5", "4", "3"])]:
        for score in scores:
            rows.append(sheet_row(model, score, score, "N", "N"))
    summary = summarise(rows)
    assert summary["both_rated"] == 6
    assert summary["fluency_exact_agreement"] == 1.0
    assert summary["fluency_weighted_kappa"] == 1.0
    assert summary["causal_exact_agreement"] == 1.0
    assert summary["by_model"]["groq:a"]["mean_fluency_r1"] == 4.0


def test_kappa_uses_only_the_rows_both_raters_scored():
    first = ["5", "4", "3", "5", "2"]
    second = ["4", "4", "3", "5", "3"]
    rows = [sheet_row("groq:a", f1, f2, "N", "N") for f1, f2 in zip(first, second)]
    rows.append(sheet_row("groq:a", "1", "", "Y", ""))  # only rater 1 scored this one
    summary = summarise(rows)
    assert summary["both_rated"] == 5
    assert summary["fluency_exact_agreement"] == 3 / 5
    assert summary["fluency_within_one"] == 1.0
    expected = cohen_kappa_score([5, 4, 3, 5, 2], [4, 4, 3, 5, 3], labels=[1, 2, 3, 4, 5], weights="quadratic")
    assert abs(summary["fluency_weighted_kappa"] - expected) < 1e-12
    assert summary["by_model"]["groq:a"]["mean_fluency_r1"] == round((5 + 4 + 3 + 5 + 2 + 1) / 6, 2)
    assert summary["by_model"]["groq:a"]["y_r1"] == 1


def test_rows_after_the_briefs_120_are_ignored():
    rows = [sheet_row("groq:a", "4", "4", "N", "N") for _ in range(BRIEF_ROWS)]
    rows.append(sheet_row("groq:a", "1", "1", "Y", "Y"))  # an explanation row: outside the brief's 40 items
    summary = summarise(rows)
    assert summary["both_rated"] == 120
    assert summary["by_model"]["groq:a"]["mean_fluency_r1"] == 4.0
    assert summary["by_model"]["groq:a"]["y_r1"] == 0


def test_one_rater_only_gives_no_agreement():
    rows = [sheet_row("groq:a", "4", "", "N", ""), sheet_row("groq:b", "5", "", "Y", "")]
    summary = summarise(rows)
    assert summary["both_rated"] == 0
    assert summary["fluency_exact_agreement"] is None and summary["fluency_weighted_kappa"] is None
    assert summary["by_model"]["groq:b"]["mean_fluency_r2"] is None
    assert summary["by_model"]["groq:b"]["y_r1"] == 1


def test_kappa_is_none_when_it_is_not_defined():
    # Both raters gave every answer the same score: agreement is total, but kappa divides 0 by 0.
    rows = [sheet_row("groq:a", "5", "5", "N", "N") for _ in range(3)]
    summary = summarise(rows)
    assert summary["fluency_exact_agreement"] == 1.0
    assert summary["fluency_weighted_kappa"] is None
