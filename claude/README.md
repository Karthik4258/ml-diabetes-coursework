# MLNN diabetes workbook: cleaning, EDA and modelling

## Reproducing the report

Use Python 3.12.16 in a fresh environment. From this folder, run `python -m pip install -r requirements.txt` before running the analysis. This installs the library versions used to reproduce the report, including XGBoost 3.1.2.

## Layout

    project/
      data/
        MLNN_assignment_data_2026A.xlsx
      script/
        analysis.py
        requirements.txt
        plots/                 <- created on first run
        results_summary.json   <- created on first run

Run from inside `script/`:

    pip install -r requirements.txt
    python analysis.py

## Part 1: cleaning + EDA

- Reads the workbook with `header=1` (the sheet has a blank row above the
  real header row).
- Recovers messy numeric cells: quoted numbers (`"0.627"`), comma decimals
  (`0,351`), unit suffixes (`116 mg/dL`, `74 mmHg`, `28.1 kg/m2`), and the
  word `"zero"`.
- Recovers every outcome spelling (`Positive/Pos/Yes/True`,
  `Negative/Neg/No/False`) to `1`/`0`, and also counts a `0`/`1` outcome as
  recovered when that cell was stored as *text* in the workbook rather
  than as a genuine Excel number, so it still needed type coercion.
- Treats `?`, `missing`, `-999`, and blank cells as missing markers
  (converted to `NaN`), separately from the recovered values above.
- Drops the 8 exact duplicate rows (776 -> 768).
- Expects 722 recovered values and 157 missing markers; prints a NOTE if
  the counts on your copy of the workbook differ.
- Saves 4 black-and-grey charts at 300 DPI to `plots/`:
  class balance with a majority-class reference line, boxplots of every
  feature split by outcome, the lower triangle of the Pearson correlation
  matrix, and a horizontal comparison of zero-counts vs. missing-counts
  per feature.

## Part 2: Random Forest vs. XGBoost

- Two stratified holdouts (79/21 and 65/35), seed 461: overlapping stratified
  train/test partitions drawn from the full cleaned dataset, not external
  cohorts or two folds of one split.
- Every step lives inside a single `sklearn.Pipeline`:
  1. `MedicalMasker`: masks clinically-invalid zeros (glucose, blood
     pressure, skin thickness, insulin, BMI) and out-of-range ages
     (outside 18-100) to `NaN`. It's stateless, so dropping it inside the
     pipeline/`GridSearchCV` doesn't leak anything across CV folds; it
     was only moved there for structural correctness, not to change any
     numbers.
  2. `SimpleImputer(strategy="median", add_indicator=True)`: median
     fill plus a missingness-flag column per masked feature.
  3. `StandardScaler`.
  4. The classifier (Random Forest or XGBoost).
- Each model is scored once with default hyperparameters ("before"), then
  again after a 5-fold `GridSearchCV` tuned on F1 ("after"), using the
  same train split and held-out test split both times.
- Single-threaded throughout: `n_jobs=1` for Random Forest and
  `GridSearchCV`; XGBoost carries both `n_jobs=1` and `nthread=1`, plus
  `eval_metric="logloss"`.
- Outputs:
  - `results_summary.json`: full test scores (accuracy, balanced
    accuracy, precision, recall, specificity, F1, MCC, ROC-AUC, average
    precision, log loss, and the four confusion counts tn/fp/fn/tp) plus
    the best grid-search parameters, for all 8 split x model x stage
    combinations.
  - `05_confusion_matrices.png`: all 8 combinations, grey, with a
    shared "Predicted" / "Actual" axis label across the whole grid.
  - `06_feature_ranks.png`: feature importances from the tuned models.
  - `07_errors_by_feature.png`: pooled misclassification rate by
    glucose/BMI/age quartile. It pools *predictions*, not unique rows
    (a test row contributes once per split x model it was scored in),
    and bins on the *raw* test values (before the pipeline's
    medical-zero / age masking), so an invalid 0 or an out-of-range age
    still falls into its own quartile rather than being imputed away
    first.
  - `08_tree_round_curves.png`: Random Forest tree-count curve and
    XGBoost boosting-round (log loss) curve, both built from the same
    `make_pipeline()` used above, on an 80/20 inner validation split
    carved out of each outer training set. Boosting rounds are numbered
    from 1, not 0.

## Notes

- The 722/157 recovered/missing counts depend on cells' stored Excel
  type (text vs. number), not just their displayed value; re-saving
  the workbook in another tool could change which cells are text-typed
  and shift the recovered count.
- Grid search grids are kept small (2x2x2 = 8 combinations per model) to
  keep runtime under a minute; widen `RF_GRID`/`XGB_GRID` for a finer
  search.