"""Build the two raters' forms (rater-1.xlsx, rater-2.xlsx) from the qualitative sheet.

Run from the acl-ms3 repo root with a Python that has pandas and openpyxl (the system Python does):
    py -3 "../pit-wall/pit-wall/ratings/make_rating_forms.py"

Each form lists the 138 answers of eval/results/llm_qualitative_sheet.csv. The model is hidden and the
answers of each item are shuffled (fixed seed), so a rater cannot tell which model wrote which answer.
Column "row" is the answer's row in the sheet (1 = first data row): the merge uses it to put each score
back on the right answer. The forms are blank; only the raters fill them in.
"""
import os
import random

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

SHEET = os.path.join("eval", "results", "llm_qualitative_sheet.csv")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SEED = 53

RUBRIC = [
    ("How to rate", ""),
    ("", "Score every row on your own. Do not look at the other rater's form until both are done."),
    ("", "Fill in two cells per row: Fluency (1 to 5) and Causal (Y or N). Pick them from the dropdowns."),
    ("", "Judge the writing only. Whether the numbers are right is measured elsewhere."),
    ("Fluency", ""),
    ("5", "Reads like a fluent analyst wrote it."),
    ("4", "Minor awkwardness."),
    ("3", "Understandable, but clumsy or repetitive."),
    ("2", "Hard to follow."),
    ("1", "Broken, or not an answer."),
    ("Causal language", ""),
    ("Y", "The text presents a correlation or a model input as a cause, e.g. \"won because of his grid slot\", "
          "\"the team's form caused the podium\"."),
    ("N", "Otherwise. Stating a rule is not causal, e.g. \"no podium because the probability is below 17.1%\". "
          "Saying the model relies on a feature is not causal."),
    ("Hint column", "Y when the text contains a word such as \"because\" or \"due to\". It is only a pointer to a "
                    "sentence worth reading; you make the call."),
    ("Which rows are which", ""),
    ("Items 1-36", "Questions about the knowledge graph, answered from the rows the query returned."),
    ("Items 37-40", "Out-of-scope questions sent to the model with no rows (in the app they get a fixed refusal)."),
    ("Items 41-46", "Explanations of a podium prediction for a Formula 1 fan. The causal flag matters most here."),
]


def shuffled_rows(sheet):
    """The sheet's rows grouped by item, the answers inside each item in a fixed random order."""
    rng = random.Random(SEED)
    rows = []
    for _, group in sheet.groupby("n", sort=True):
        indexes = list(group.index)
        rng.shuffle(indexes)
        rows += indexes
    return rows


def build_form(sheet, order, path):
    book = Workbook()
    rate = book.active
    rate.title = "Rate"
    header = ["row", "item", "question", "answer", "hint", "Fluency (1-5)", "Causal (Y/N)"]
    rate.append(header)
    for index in order:
        record = sheet.loc[index]
        rate.append([int(index) + 1, int(record["n"]), record["question"], record["answer"],
                     record["heuristic_causal"], None, None])

    widths = {"A": 6, "B": 6, "C": 40, "D": 95, "E": 6, "F": 13, "G": 12}
    for column, width in widths.items():
        rate.column_dimensions[column].width = width
    for cells in rate.iter_rows(min_row=2):
        for cell in cells:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    bold = Font(bold=True)
    fill = PatternFill("solid", fgColor="FFF2CC")
    for cell in rate[1]:
        cell.font = bold
    last = rate.max_row
    for row in range(2, last + 1):
        rate[f"F{row}"].fill = fill
        rate[f"G{row}"].fill = fill
    rate.freeze_panes = "C2"

    fluency = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
    causal = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
    rate.add_data_validation(fluency)
    rate.add_data_validation(causal)
    fluency.add(f"F2:F{last}")
    causal.add(f"G2:G{last}")

    rubric = book.create_sheet("Rubric")
    for left, right in RUBRIC:
        rubric.append([left, right])
        if right == "":
            rubric.cell(row=rubric.max_row, column=1).font = bold
    rubric.column_dimensions["A"].width = 20
    rubric.column_dimensions["B"].width = 110
    for cells in rubric.iter_rows():
        for cell in cells:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    book.save(path)


def main():
    sheet = pd.read_csv(SHEET, encoding="utf-8-sig")
    order = shuffled_rows(sheet)
    for rater in [1, 2]:
        path = os.path.join(OUT_DIR, f"rater-{rater}.xlsx")
        build_form(sheet, order, path)
        print(f"{len(order)} answers -> {path}")


if __name__ == "__main__":
    main()
