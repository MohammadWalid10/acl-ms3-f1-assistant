"""compare_outputs.py - checks that a fresh run of the MS1 notebook printed what the Kaggle run printed.

The submitted notebook (acl-ms1-team-53.ipynb) stores the text each cell printed on Kaggle.
export_bundle.py runs the same notebook again on this PC; this file compares the two, cell by cell.

- Only printed text counts: stdout and the plain-text form of results. Warnings (stderr) and
  chart images are ignored, because they change with library versions without changing a number.
- "-0.0" and "0.0" are treated as equal: MS1's notes record that this sign differs between runs.
- A difference in a CRITICAL cell (one the saved bundle depends on) is a failure; anywhere else
  it is a warning to read, e.g. the data path (cell 2) or the shap version (cell 92).
Cell numbers count every cell from 1 (the first cell is cell 1).
"""
import difflib
import re

# Cells whose output the bundle depends on: modelling table (40), split (44), features (47),
# form window (52), feature selection (53), filling and rescaling (58), hand-off stats (67),
# baseline (74), model selection and threshold (81), permutation importance (94),
# global SHAP (97), local SHAP and LIME (100) and the inference function (107).
CRITICAL_CELLS = {40, 44, 47, 52, 53, 58, 67, 74, 81, 94, 97, 100, 107}


def as_text(value):
    """Notebook text is stored either as one string or as a list of strings."""
    return "".join(value) if isinstance(value, list) else value


def normalise(line):
    """Make lines comparable: turn -0.0, -0.00, ... into 0.0, 0.00, ... and collapse runs of spaces.

    Collapsing spaces matters because pandas right-aligns numbers: "-0.0" is one character wider than
    "0.0", so the same table can differ only in its column padding (MS1 cell 58).
    """
    line = re.sub(r"-(0\.0+)(?![0-9])", r"\1", line)
    return " ".join(line.split())


def text_outputs(cell):
    """The printed lines of one code cell: stdout, plain-text results and error messages."""
    lines = []
    for output in cell.get("outputs", []):
        kind = output.get("output_type")
        if kind == "stream" and output.get("name") == "stdout":
            lines += as_text(output.get("text", "")).splitlines()
        elif kind in ("execute_result", "display_data") and "text/plain" in output.get("data", {}):
            lines += as_text(output["data"]["text/plain"]).splitlines()
        elif kind == "error":
            lines.append(f"ERROR {output.get('ename')}: {output.get('evalue')}")
    return [normalise(line) for line in lines]


def compare_outputs(stored_cells, fresh_cells, critical_cells):
    """Compare two runs of the same notebook. Returns (failures, warnings), each a list of messages."""
    failures, warnings = [], []
    if len(stored_cells) != len(fresh_cells):
        failures.append(f"cell count differs: {len(stored_cells)} stored vs {len(fresh_cells)} fresh")
    for number, (stored, fresh) in enumerate(zip(stored_cells, fresh_cells), start=1):
        if stored.get("cell_type") != "code":
            continue
        old_lines, new_lines = text_outputs(stored), text_outputs(fresh)
        if old_lines == new_lines:
            continue
        changed = [line for line in difflib.unified_diff(old_lines, new_lines, "kaggle", "fresh", n=0, lineterm="")
                   if line.startswith(("-", "+")) and not line.startswith(("---", "+++"))]
        message = f"cell {number}: output differs\n    " + "\n    ".join(changed[:10])
        (failures if number in critical_cells else warnings).append(message)
    return failures, warnings
