"""Tests for ms1_export/compare_outputs.py: comparing a fresh run of the MS1 notebook with its stored outputs."""
from ms1_export.compare_outputs import compare_outputs


def code_cell(*outputs):
    return {"cell_type": "code", "source": "", "outputs": list(outputs)}


def stdout(text):
    return {"output_type": "stream", "name": "stdout", "text": text}


def stderr(text):
    return {"output_type": "stream", "name": "stderr", "text": text}


def plain(text, image=None):
    data = {"text/plain": text}
    if image is not None:
        data["image/png"] = image
    return {"output_type": "display_data", "data": data, "metadata": {}}


MARKDOWN = {"cell_type": "markdown", "source": "# title"}


def test_identical_cells_pass():
    cells = [MARKDOWN, code_cell(stdout("PR-AUC 0.726\n")), code_cell(plain("<Figure size 800x400 with 1 Axes>"))]
    assert compare_outputs(cells, cells, critical_cells={2}) == ([], [])


def test_minus_zero_is_not_a_difference():
    stored = [code_cell(stdout("mean after  -0.0  -0.00\nloss -0.05\n"))]
    fresh = [code_cell(stdout("mean after  0.0  0.00\nloss -0.05\n"))]
    assert compare_outputs(stored, fresh, critical_cells={1}) == ([], [])


def test_minus_zero_in_aligned_columns_is_not_a_difference():
    # pandas right-aligns numbers, so "-0.0" takes one more character than "0.0" (seen in MS1 cell 58)
    stored = [code_cell(stdout("team_points_share   -0.89   2.09         0.0   1.0\n"))]
    fresh = [code_cell(stdout("team_points_share   -0.89   2.09        -0.0   1.0\n"))]
    assert compare_outputs(stored, fresh, critical_cells={1}) == ([], [])


def test_difference_in_critical_cell_fails():
    stored = [MARKDOWN, code_cell(stdout("PR-AUC 0.726\n")), code_cell(stdout("ok\n"))]
    fresh = [MARKDOWN, code_cell(stdout("PR-AUC 0.725\n")), code_cell(stdout("ok\n"))]
    failures, warnings = compare_outputs(stored, fresh, critical_cells={2})
    assert len(failures) == 1 and failures[0].startswith("cell 2:") and warnings == []


def test_difference_elsewhere_is_a_warning():
    stored = [MARKDOWN, code_cell(stdout("shap 0.52.0\n")), code_cell(stdout("ok\n"))]
    fresh = [MARKDOWN, code_cell(stdout("shap 0.49.1\n")), code_cell(stdout("ok\n"))]
    failures, warnings = compare_outputs(stored, fresh, critical_cells={3})
    assert failures == [] and len(warnings) == 1 and warnings[0].startswith("cell 2:")


def test_stderr_and_images_are_ignored():
    stored = [code_cell(stderr("FutureWarning A\n"), plain("<Figure>", image="AAAA"))]
    fresh = [code_cell(stderr("FutureWarning B\n"), plain("<Figure>", image="BBBB"))]
    assert compare_outputs(stored, fresh, critical_cells={1}) == ([], [])
