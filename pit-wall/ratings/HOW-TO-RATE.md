# Rating the answers (report section 5, the qualitative sheet)

## Why this is done by hand, by two people
The brief, section 6, word for word:
> "Qualitative sheet: a 1–5 fluency rubric for two raters, and a flag for causal language, covering the
> answers of every compared model to the 4 questions per intent (40 in total). The script prints the items.
> The scores are filled in by hand."

- **Filled in by hand:** a person scores each answer; no script or model fills in a score.
- **Two raters:** two different people, one form each. One person filling in both forms would make the
  agreement between raters meaningless.
- **Every compared model, 40 questions:** we compared 3 models, so 40 × 3 = **120 answers**. That is the
  brief's minimum for our setup.

What is **our** choice, not the brief's: the Excel form, hiding the model names, and shuffling the 3 answers
of each question (so nobody is biased by a model's name or position).

## What to do (about 30–40 minutes per rater)
1. **Get your form:** rater 1 takes `rater-1.xlsx`, rater 2 takes `rater-2.xlsx` (this folder; on GitHub:
   branch `pit-wall` → `pit-wall/ratings/` → the file → "Download raw file").
2. **Read the "Rubric" tab** (one minute).
3. **On the "Rate" tab, go down the 120 rows.** Each question (item 1 to 40) has 3 answers with the same
   background shade. For every answer:
   - **Fluency (1-5):** pick from the dropdown: 5 fluent analyst ... 1 broken or not an answer;
   - **Causal:** type or pick **Y** only when the answer presents a correlation or a model input as a cause.
     Leave it blank otherwise; most answers are blank. Blank counts as N.
4. **Work alone.** Do not look at or discuss the other form until both are finished.
5. **Do not sort, delete or move rows.** A hidden column maps each row back to its answer.
6. **Save** as `.xlsx` with the same name, and put it back in this folder (or send it to Member 4).

## For the Member 4 session: merging the forms
- Read sheet "Rate" of each form. The hidden column `row` is the answer's row in
  `eval/results/llm_qualitative_sheet.csv` (1 = first data row). Put "Fluency (1-5)" into
  `rater<N>_fluency_1to5` and "Causal (Y or blank)" into `rater<N>_causal_Y_N`, writing a blank causal cell
  as `N` **only when that row's fluency is filled in** (the rater rated it). Write the CSV back as
  `utf-8-sig`. Never rerun `eval.llm_qual_sheet` afterwards: it rewrites the sheet blank.
- Rows 121–138 of the sheet (the 6 podium explanations Member 3 added) are outside the brief's 40 and were
  not rated. Report section 5 must say so, and that causal wording in the explanations is checked in report
  section 6.4 and by the word-list hint instead.
- Report the mean fluency per model, the agreement between the raters (exact agreement and a weighted
  kappa, explained in plain words), the Y count per model, and that the raters saw no model names.

The forms were built by `make_rating_forms.py` (fixed random seed 53) from the sheet that
`python -m eval.llm_qual_sheet` wrote.
