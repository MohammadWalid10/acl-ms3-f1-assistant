"""Merge the two raters' forms (rater-1.xlsx, rater-2.xlsx) into eval/results/llm_qualitative_sheet.csv.

Run from the acl-ms3 repo root, only after both raters said their form is filled, with a Python that has
openpyxl (the system Python does):
    py -3 "../pit-wall/pit-wall/ratings/merge_ratings.py"
    py -3 "../pit-wall/pit-wall/ratings/merge_ratings.py" --sheet <copy.csv>     (a trial run on a copy)
then  .venv/Scripts/python -m eval.llm_ratings  for the numbers of report section 5.

Each form's hidden column "row" is the answer's row in the sheet (1 = first data row). "Fluency (1-5)" goes
into rater<N>_fluency_1to5 and "Causal (Y or blank)" into rater<N>_causal_Y_N; a blank causal cell is written
as N only when that row's fluency is filled in (the rater rated the answer). Nothing else in the sheet
changes. Never rerun eval.llm_qual_sheet afterwards: it rewrites the sheet with blank scores.
"""
import argparse
import csv
import os

from openpyxl import load_workbook

SHEET = os.path.join("eval", "results", "llm_qualitative_sheet.csv")
FORMS_DIR = os.path.dirname(os.path.abspath(__file__))


def read_form(path):
    """The rows of a form's "Rate" sheet as dicts keyed by the header."""
    rate = load_workbook(path, data_only=True)["Rate"]
    header = [cell.value for cell in rate[1]]
    rows = []
    for cells in rate.iter_rows(min_row=2):
        rows.append(dict(zip(header, [cell.value for cell in cells])))
    return rows


def merge_form(sheet, form_rows, rater):
    """Put one rater's scores into the sheet's rows; returns how many answers the rater scored."""
    scored = 0
    for row in form_rows:
        target = sheet[int(row["row"]) - 1]
        fluency = row["Fluency (1-5)"]
        causal = row["Causal (Y or blank)"]
        flagged = causal is not None and str(causal).strip().upper() == "Y"
        if fluency is not None and str(fluency).strip() != "":
            target[f"rater{rater}_fluency_1to5"] = str(int(fluency))
            target[f"rater{rater}_causal_Y_N"] = "Y" if flagged else "N"
            scored += 1
        elif flagged:
            target[f"rater{rater}_causal_Y_N"] = "Y"
    return scored


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheet", default=SHEET)
    args = parser.parse_args()
    with open(args.sheet, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        sheet = list(reader)
    for rater in [1, 2]:
        path = os.path.join(FORMS_DIR, f"rater-{rater}.xlsx")
        if not os.path.exists(path):
            print(f"rater {rater}: no form at {path}")
            continue
        print(f"rater {rater}: {merge_form(sheet, read_form(path), rater)} answers scored")
    with open(args.sheet, "w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig: Excel shows the accents
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(sheet)
    print(f"saved {args.sheet}")


if __name__ == "__main__":
    main()
