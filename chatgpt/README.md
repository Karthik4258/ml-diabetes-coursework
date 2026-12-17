# MLNN assignment analysis

## Reproducing the report

Use Python 3.12.16 in a fresh environment. From this folder, run `python -m pip install -r requirements.txt` before running the analysis. This installs the library versions used to reproduce the report, including XGBoost 3.1.2.

The script cleans the Excel workbook, creates exploratory plots, and evaluates
random forest and XGBoost classifiers for the positive outcome (label 1).

## Run

Use Python 3.12, the version used to test the pinned dependencies. From the
directory containing `analysis.py`, run:

```sh
python -m venv .venv
# Activate .venv before installing the dependencies.
python -m pip install -r requirements.txt
python analysis.py
```

The default input is `../data/MLNN_assignment_data_2026A.xlsx`, sheet `Data`.
To use another copy of the workbook, pass its path:

```sh
python analysis.py "path/to/workbook.xlsx"
```

The workbook checks expect 722 recovered text cells, 157 missing cells before
deduplication, and 768 rows after deduplication.

## Evaluation

- The two stratified train/test splits are 79/21 (606/162 rows) and 65/35
  (499/269 rows). All randomized splits and models use seed 461.
- Each pipeline marks zero glucose, blood pressure, skin thickness, insulin,
  and BMI as missing, and marks ages outside 18 to 100 as missing. It then adds
  one missing flag per feature, median-fills, and standard-scales. The medians
  and scaling parameters are fitted only on the relevant training data.
- Default and tuned models use the same test rows within each split. Each grid
  runs five stratified folds on the outer training set and refits by mean F1.
  Model fitting and grid search use one thread.
- The tree-count and boosting-round curves use a separate fixed 80/20 split
  within each outer training set. Only the estimator count varies on the curves.

## Outputs

- `results_summary.json` contains test scores, confusion counts, ranked
  feature importances, glucose/BMI/age summaries by confusion group, and curve
  data. ROC-AUC, average precision, and XGBoost log loss use positive-class
  probabilities. The other scores use class predictions. The feature
  summaries use observed values in original units, before imputation.
- `plots/` contains the four exploratory plots, two curve figures, two
  confusion figures, and two feature-importance figures. All PNGs are
  grayscale at 300 DPI. Rows are actual classes in the confusion matrices.
- The importance plots show each model's top eight features. The JSON keeps
  all features and missing flags. Forest importance is impurity-based and
  XGBoost importance is gain-based, so compare ranks within each model.