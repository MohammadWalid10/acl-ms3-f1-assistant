# Rating the answers (report section 5, the qualitative sheet)

The brief asks for "a 1–5 fluency rubric for two raters, and a flag for causal language", with "the scores
filled in by hand". So two **different people** each fill in one form. Nobody fills in both forms, and no
script or model fills in a score.

## What to do (about 45–60 minutes per rater)
1. **Get your form:** rater 1 takes `rater-1.xlsx`, rater 2 takes `rater-2.xlsx` (this folder; on GitHub:
   branch `pit-wall` → `pit-wall/ratings/` → the file → "Download raw file").
2. **Read the "Rubric" tab** first.
3. **On the "Rate" tab, fill in the two yellow cells of every row** from their dropdowns:
   - **Fluency (1-5):** how well it is written (5 fluent analyst ... 1 broken or not an answer);
   - **Causal (Y/N):** Y when it presents a correlation or a model input as a cause.
   There are 138 rows (46 items × 3 answers). Do not change the other columns, the order or the file name.
4. **Work alone.** Do not look at or discuss the other form until both are finished, or the agreement
   between raters means nothing.
5. **Save** as `.xlsx` (same name) and put it back in this folder (or send it to Member 4).

## What you do not see, on purpose
- **Which model wrote an answer.** The three answers to each item are shuffled, so the scores are not
  biased by a model's name. Column `row` lets the merge put every score back on the right answer.
- **Whether the numbers are right.** That is measured automatically (report section 4). Here you judge the
  writing only.

## Afterwards
Tell the Member 4 session "the rating forms are filled". It merges both forms into
`eval/results/llm_qualitative_sheet.csv` and writes the mean fluency per model, the agreement between the
two raters and the number of causal flags into report section 5.

The forms were built by `make_rating_forms.py` (fixed random seed 53) from the sheet that
`python -m eval.llm_qual_sheet` wrote. Do not run that script again after the merge: it rewrites the sheet
with blank scores.
