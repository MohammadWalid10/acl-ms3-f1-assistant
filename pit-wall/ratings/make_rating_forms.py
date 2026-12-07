"""Build the two raters' forms (rater-1.xlsx, rater-2.xlsx) from the qualitative sheet.

Run from the acl-ms3 repo root with a Python that has pandas and openpyxl (the system Python does):
    py -3 "../pit-wall/pit-wall/ratings/make_rating_forms.py"

The brief (section 6): "Qualitative sheet: a 1-5 fluency rubric for two raters, and a flag for causal
language, covering the answers of every compared model to the 4 questions per intent (40 in total). The
script prints the items. The scores are filled in by hand." So each form holds the 40 items x 3 compared
models = 120 answers (rows 1-120 of eval/results/llm_qualitative_sheet.csv). The sheet's rows 121-138, the 6
podium explanations Member 3 added, are outside the brief's 40 and are not in the forms.

The model is hidden and the 3 answers of each item are shuffled (fixed seed), so a rater cannot tell which
model wrote which answer. The last column, "row" (hidden), is the answer's row in the sheet (1 = first data
row): the merge uses it to put each score back on the right answer. The forms are blank; only the raters
fill them in.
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
BRIEF_ITEMS = 40  # items 41-46 of the sheet are the podium explanations, outside the brief's 40

RUBRIC = [
    ("How to rate", ""),
    ("", "Score every row on your own. Do not look at the other rater's form until both are done."),
    ("", "Each item (question) has 3 answers, one per model, in a random order. Rate each answer."),
    ("", "Fluency: pick 1 to 5 from the dropdown. Causal: put Y only when the answer is causal; leave it "
         "blank otherwise (blank counts as N)."),
    ("", "Judge the writing only. Whether the numbers are right is measured elsewhere."),
    ("", "Do not sort, delete or move rows."),
    ("Fluency", ""),
    ("5", "Reads like a fluent analyst wrote it."),
    ("4", "Minor awkwardness."),
    ("3", "Understandable, but clumsy or repetitive."),
    ("2", "Hard to follow."),
    ("1", "Broken, or not an answer."),
    ("Causal language", ""),
    ("Y", "The text presents a correlation or a model input as a cause, e.g. \"won because of his grid slot\", "
          "\"the team's form caused the podium\"."),
    ("blank", "Otherwise (most answers). Stating a rule is not causal, e.g. \"no podium because the probability "
              "is below 17.1%\"."),
    ("Hint column", "Y when the text contains a word such as \"because\" or \"due to\". It only points at a "
                    "sentence worth reading; you make the call."),
    ("Which items are which", ""),
    ("Items 1-36", "Questions about the knowledge graph, answered from the rows the query returned."),
    ("Items 37-40", "Out-of-scope questions sent to the model with no rows (in the app they get a fixed refusal)."),
]


def shuffled_rows(sheet):
    """The sheet's rows of the brief's 40 items, grouped by item, each item's answers in a fixed random order."""
    rng = random.Random(SEED)
    rows = []
    for item, group in sheet.groupby("n", sort=True):
        if item > BRIEF_ITEMS:
            continue
        indexes = list(group.index)
        rng.shuffle(indexes)
        rows += indexes
    return rows


def build_form(sheet, order, path):
    book = Workbook()
    rate = book.active
    rate.title = "Rate"
    rate.append(["item", "question", "answer", "hint", "Fluency (1-5)", "Causal (Y or blank)", "row"])
    for index in order:
        record = sheet.loc[index]
        rate.append([int(record["n"]), record["question"], record["answer"], record["heuristic_causal"],
                     None, None, int(index) + 1])

    widths = {"A": 6, "B": 40, "C": 100, "D": 6, "E": 13, "F": 12, "G": 6}
    for column, width in widths.items():
        rate.column_dimensions[column].width = width
    rate.column_dimensions["G"].hidden = True  # the merge key, not for the rater

    bold = Font(bold=True)
    score_fill = PatternFill("solid", fgColor="FFF2CC")
    shade_fill = PatternFill("solid", fgColor="EEF3F8")
    for cell in rate[1]:
        cell.font = bold
    last = rate.max_row
    for row in range(2, last + 1):
        shaded = rate[f"A{row}"].value % 2 == 0  # the 3 answers of an item share a background
        for column in "ABCD":
            cell = rate[f"{column}{row}"]
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if shaded:
                cell.fill = shade_fill
        rate[f"E{row}"].fill = score_fill
        rate[f"F{row}"].fill = score_fill
    rate.freeze_panes = "C2"

    fluency = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
    causal = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
    rate.add_data_validation(fluency)
    rate.add_data_validation(causal)
    fluency.add(f"E2:E{last}")
    causal.add(f"F2:F{last}")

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
