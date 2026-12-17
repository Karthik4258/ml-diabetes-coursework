"""
analysis.py
-----------
Cleaning + graphing section, and the Random Forest / XGBoost modelling
comparison, for the MLNN diabetes workbook.

Expects:
    ../data/MLNN_assignment_data_2026A.xlsx   (relative to this script)

Produces (all written under ./plots/, relative to this script):
    01_class_balance.png
    02_boxplots_by_outcome.png
    03_pearson_half_heatmap.png
    04_zeros_missing_counts.png
    05_confusion_matrices.png
    06_feature_ranks.png
    07_errors_by_feature.png
    08_tree_round_curves.png
    results_summary.json   (full test scores for every split/model/stage)

and prints a short cleaning report (recovered / missing / duplicate counts).
"""

from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# --------------------------------------------------------------------------- #
# Paths (kept relative in every message printed below)
# --------------------------------------------------------------------------- #
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR / "../data/MLNN_assignment_data_2026A.xlsx"
PLOTS_DIR = SCRIPT_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)
RESULTS_PATH = SCRIPT_DIR / "results_summary.json"

# Black-and-grey palette used across every figure
GREY_DARK = "#1a1a1a"
GREY_MID = "#6e6e6e"
GREY_LIGHT = "#bdbdbd"
GREY_PALE = "#e8e8e8"

# =========================================================================== #
# PART 1 -- cleaning
# =========================================================================== #

# Row 0 of the sheet is blank, row 1 holds the real headers -> header=1.
# keep_default_na=False / na_values=[] so we control exactly what counts as
# "missing" ourselves, instead of letting pandas silently swallow markers.
# This also preserves whether each cell was stored as text or as a number,
# which matters for the Outcome column below.
raw = pd.read_excel(DATA_PATH, header=1, keep_default_na=False, na_values=[])
raw.columns = [c.strip() for c in raw.columns]

NUMERIC_COLS = [
    "Pregnancies",
    "glucose_level (mg/dL)",
    "Blood Pressure",
    "SKIN_THICKNESS",
    "Insulin (mu U/ml)",
    "BMI",
    "Diabetes_Pedigree_Func",
    "Age",
]
OUTCOME_COL = "Outcome / Target"
# Columns where a recorded 0 is a clinically invalid placeholder, not a real value
ZERO_INVALID_COLS = [
    "glucose_level (mg/dL)",
    "Blood Pressure",
    "SKIN_THICKNESS",
    "Insulin (mu U/ml)",
    "BMI",
]

MISSING_TOKENS = {"?", "missing", "-999", "n/a", "na", "none", "null", "nan", ""}
UNIT_PATTERN = re.compile(r"\s*(mg/dL|mmHg|kg/m2|mu U/ml)\s*$", flags=re.IGNORECASE)

OUTCOME_POSITIVE = {"1", "positive", "pos", "yes", "true"}
OUTCOME_NEGATIVE = {"0", "negative", "neg", "no", "false"}

n_recovered = 0
n_missing = 0


def clean_numeric_cell(raw_value) -> float:
    """Recover a messy numeric cell, or return NaN for a missing marker.

    Handles: surrounding quotes ("0.627"), comma decimals (0,351),
    unit suffixes (116 mg/dL, 74 mmHg, 28.1 kg/m2), and the word "zero".
    A cell that is already a plain number is left alone and NOT counted
    as recovered -- only numeric columns get this "leave plain cells out"
    treatment; the Outcome column is handled separately below.
    """
    global n_recovered, n_missing

    text = str(raw_value).strip()
    lowered = text.lower()

    if lowered in MISSING_TOKENS:
        n_missing += 1
        return np.nan

    if re.match(r"^-?\d+(\.\d+)?$", text):
        return float(text)

    if lowered == "zero":
        n_recovered += 1
        return 0.0

    fixed = text.strip('"').strip()
    fixed = UNIT_PATTERN.sub("", fixed)
    fixed = fixed.replace(",", ".")

    try:
        value = float(fixed)
    except ValueError:
        n_missing += 1
        return np.nan

    n_recovered += 1
    return value


def clean_outcome_cell(raw_value):
    """Map every outcome spelling to 0/1.

    Word spellings (Positive/Pos/Yes/True, Negative/Neg/No/False) always
    count as recovered. A "0" or "1" also counts as recovered when the
    cell was stored as TEXT in the workbook (it still needed type
    coercion from string to int) -- only a "0"/"1" stored as a genuine
    Excel number is left uncounted, as a plain cell.
    """
    global n_recovered, n_missing

    was_text = isinstance(raw_value, str)
    text = str(raw_value).strip().lower()

    if text in OUTCOME_POSITIVE or text in OUTCOME_NEGATIVE:
        value = 1 if text in OUTCOME_POSITIVE else 0
        if text not in ("0", "1") or was_text:
            n_recovered += 1
        return value

    n_missing += 1
    return np.nan


df = raw.copy()
for col in NUMERIC_COLS:
    df[col] = df[col].apply(clean_numeric_cell)

df[OUTCOME_COL] = df[OUTCOME_COL].apply(clean_outcome_cell)

print(f"Rows before dedup:       {len(df)}")
print(f"Text values recovered:   {n_recovered}")
print(f"Missing markers found:   {n_missing}")

# --------------------------------------------------------------------------- #
# Drop the repeated rows
# --------------------------------------------------------------------------- #
n_before = len(df)
df = df.drop_duplicates(keep="first").reset_index(drop=True)
n_dropped = n_before - len(df)
print(f"Repeated rows dropped:   {n_dropped}")
print(f"Rows after dedup:        {len(df)}")

EXPECTED_RECOVERED, EXPECTED_MISSING = 722, 157
if n_recovered != EXPECTED_RECOVERED or n_missing != EXPECTED_MISSING:
    print(
        f"NOTE: counted {n_recovered} recovered / {n_missing} missing, "
        f"which does not match the expected {EXPECTED_RECOVERED} / {EXPECTED_MISSING}."
    )

outcome_clean = df[OUTCOME_COL]

# --------------------------------------------------------------------------- #
# Chart 1 -- class bars with the majority line
# --------------------------------------------------------------------------- #
counts = outcome_clean.value_counts().reindex([0, 1]).fillna(0).astype(int)
majority_count = counts.max()

fig, ax = plt.subplots(figsize=(5, 4.5))
bars = ax.bar(
    ["Negative (0)", "Positive (1)"],
    counts.values,
    color=[GREY_LIGHT, GREY_DARK],
    edgecolor=GREY_DARK,
    linewidth=1,
)
ax.axhline(majority_count, color=GREY_MID, linestyle="--", linewidth=1.5)
ax.text(
    1.02, majority_count, f"majority = {majority_count}",
    va="center", ha="left", color=GREY_MID, fontsize=9,
    transform=ax.get_yaxis_transform(),
)
for bar, value in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 5, str(value),
             ha="center", va="bottom", fontsize=9, color=GREY_DARK)
ax.set_ylabel("Count")
ax.set_title("Outcome class balance")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(PLOTS_DIR / "01_class_balance.png", dpi=300)
plt.close(fig)

# --------------------------------------------------------------------------- #
# Chart 2 -- boxplots by outcome
# --------------------------------------------------------------------------- #
plot_df = df.dropna(subset=[OUTCOME_COL]).copy()
plot_df[OUTCOME_COL] = plot_df[OUTCOME_COL].astype(int)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, col in zip(axes.flat, NUMERIC_COLS):
    data_neg = plot_df.loc[plot_df[OUTCOME_COL] == 0, col].dropna()
    data_pos = plot_df.loc[plot_df[OUTCOME_COL] == 1, col].dropna()
    bp = ax.boxplot(
        [data_neg, data_pos],
        tick_labels=["0", "1"],
        patch_artist=True,
        medianprops=dict(color=GREY_DARK, linewidth=1.5),
        whiskerprops=dict(color=GREY_MID),
        capprops=dict(color=GREY_MID),
        flierprops=dict(markerfacecolor=GREY_MID, markeredgecolor=GREY_MID, markersize=3),
    )
    for patch, color in zip(bp["boxes"], [GREY_PALE, GREY_LIGHT]):
        patch.set_facecolor(color)
        patch.set_edgecolor(GREY_DARK)
    ax.set_title(col, fontsize=10)
    ax.set_xlabel("Outcome")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Feature distributions by outcome", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(PLOTS_DIR / "02_boxplots_by_outcome.png", dpi=300)
plt.close(fig)

# --------------------------------------------------------------------------- #
# Chart 3 -- half a Pearson heatmap
# --------------------------------------------------------------------------- #
corr = df[NUMERIC_COLS].corr(method="pearson")
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # hide upper triangle (keep lower + diagonal)
masked_corr = corr.mask(mask)

fig, ax = plt.subplots(figsize=(8, 7))
cmap = plt.get_cmap("Greys")
im = ax.imshow(masked_corr, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(NUMERIC_COLS)))
ax.set_yticks(range(len(NUMERIC_COLS)))
ax.set_xticklabels(NUMERIC_COLS, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(NUMERIC_COLS, fontsize=8)
for i in range(len(NUMERIC_COLS)):
    for j in range(len(NUMERIC_COLS)):
        if not mask[i, j]:
            value = corr.iloc[i, j]
            text_color = "white" if abs(value) > 0.5 else GREY_DARK
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    fontsize=7, color=text_color)
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=8)
ax.set_title("Pearson correlation (lower triangle)")
fig.tight_layout()
fig.savefig(PLOTS_DIR / "03_pearson_half_heatmap.png", dpi=300)
plt.close(fig)

# --------------------------------------------------------------------------- #
# Chart 4 -- horizontal counts of zeros and missing values
# --------------------------------------------------------------------------- #
zero_counts = pd.Series(
    {col: int((df[col] == 0).sum()) if col in ZERO_INVALID_COLS else 0 for col in NUMERIC_COLS}
)
missing_counts = df[NUMERIC_COLS].isna().sum()

summary = pd.DataFrame({"zeros": zero_counts, "missing": missing_counts}).loc[NUMERIC_COLS]

fig, ax = plt.subplots(figsize=(8, 5))
y_pos = np.arange(len(summary))
bar_h = 0.35
ax.barh(y_pos - bar_h / 2, summary["zeros"], height=bar_h, color=GREY_DARK, label="Zero values")
ax.barh(y_pos + bar_h / 2, summary["missing"], height=bar_h, color=GREY_LIGHT,
        edgecolor=GREY_DARK, label="Missing values")
ax.set_yticks(y_pos)
ax.set_yticklabels(summary.index)
ax.invert_yaxis()
ax.set_xlabel("Count")
ax.set_title("Zero vs. missing values per feature")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(PLOTS_DIR / "04_zeros_missing_counts.png", dpi=300)
plt.close(fig)

print("Saved 4 charts to: plots/")

# =========================================================================== #
# PART 2 -- Random Forest vs XGBoost, before/after a 5-fold F1 grid search,
#           on two stratified holdouts (79/21 and 65/35), seed 461.
# =========================================================================== #
import json

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, log_loss,
    matthews_corrcoef, confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 461
AGE_COL = "Age"


class MedicalMasker(BaseEstimator, TransformerMixin):
    """Mask clinically-invalid zeros and out-of-range ages to NaN.

    Stateless (no fit behaviour), so it is safe to drop straight into a
    Pipeline / GridSearchCV without leaking anything across folds --
    every fold applies the exact same rule independently.
    """

    def __init__(self, zero_invalid_cols, age_col, age_min=18, age_max=100):
        self.zero_invalid_cols = zero_invalid_cols
        self.age_col = age_col
        self.age_min = age_min
        self.age_max = age_max

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.zero_invalid_cols:
            X.loc[X[col] == 0, col] = np.nan
        X.loc[
            (X[self.age_col] < self.age_min) | (X[self.age_col] > self.age_max),
            self.age_col,
        ] = np.nan
        return X


model_df = df.dropna(subset=[OUTCOME_COL]).copy()
X_raw = model_df[NUMERIC_COLS].copy()
y = model_df[OUTCOME_COL].astype(int).values

# Two stratified holdouts, not two folds of the same split -- each is an
# independent train/test partition of the full cleaned dataset.
SPLITS = {"79_21": 0.21, "65_35": 0.35}

RF_GRID = {
    "clf__n_estimators": [100, 300],
    "clf__max_depth": [None, 8],
    "clf__min_samples_leaf": [1, 4],
}
XGB_GRID = {
    "clf__n_estimators": [100, 300],
    "clf__max_depth": [3, 6],
    "clf__learning_rate": [0.05, 0.2],
}


def make_pipeline(estimator):
    # Masking happens first, inside the pipeline, so it is refit (trivially,
    # since it is stateless) on every CV fold exactly like imputation/scaling.
    return Pipeline([
        ("mask", MedicalMasker(ZERO_INVALID_COLS, AGE_COL)),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("clf", estimator),
    ])


def score_block(estimator, X_te, y_te):
    """Full test scores, including specificity, balanced accuracy, average
    precision, MCC, and the four confusion-matrix counts."""
    y_pred = estimator.predict(X_te)
    y_proba = estimator.predict_proba(X_te)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_te, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "accuracy": round(accuracy_score(y_te, y_pred), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_te, y_pred), 4),
        "precision": round(precision_score(y_te, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_te, y_pred, zero_division=0), 4),
        "specificity": round(specificity, 4),
        "f1": round(f1_score(y_te, y_pred, zero_division=0), 4),
        "mcc": round(matthews_corrcoef(y_te, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_te, y_proba), 4),
        "average_precision": round(average_precision_score(y_te, y_proba), 4),
        "log_loss": round(log_loss(y_te, y_proba), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


results = {}            # JSON-able full test scores, before/after, per split/model
fitted = {}              # (split, model, stage) -> fitted estimator
test_sets = {}           # split -> (X_train, X_test, y_train, y_test)
predictions = {}         # (split, model, stage) -> (y_test, y_pred)

for split_name, test_size in SPLITS.items():
    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y, test_size=test_size, stratify=y, random_state=SEED
    )
    test_sets[split_name] = (X_train, X_test, y_train, y_test)

    model_specs = [
        ("random_forest", RandomForestClassifier(random_state=SEED, n_jobs=1), RF_GRID),
        ("xgboost", XGBClassifier(
            random_state=SEED, n_jobs=1, nthread=1, eval_metric="logloss", verbosity=0,
        ), XGB_GRID),
    ]

    for model_name, estimator, grid in model_specs:
        # --- before: default hyperparameters ---
        before_pipe = make_pipeline(estimator)
        before_pipe.fit(X_train, y_train)
        pred_before = before_pipe.predict(X_test)

        # --- after: 5-fold grid search tuned on F1 ---
        search = GridSearchCV(
            make_pipeline(estimator.__class__(**estimator.get_params())),
            grid, cv=5, scoring="f1", n_jobs=1, refit=True,
        )
        search.fit(X_train, y_train)
        after_pipe = search.best_estimator_
        pred_after = after_pipe.predict(X_test)

        key = f"{split_name}__{model_name}"
        results[key] = {
            "before": score_block(before_pipe, X_test, y_test),
            "after": {**score_block(after_pipe, X_test, y_test), "best_params": search.best_params_},
        }
        fitted[(split_name, model_name, "before")] = before_pipe
        fitted[(split_name, model_name, "after")] = after_pipe
        predictions[(split_name, model_name, "before")] = (y_test, pred_before)
        predictions[(split_name, model_name, "after")] = (y_test, pred_after)

with open(RESULTS_PATH, "w") as f:
    json.dump(results, f, indent=2)
print("Saved JSON scores to: results_summary.json")
print(json.dumps(results, indent=2))

# --------------------------------------------------------------------------- #
# Chart 5 -- confusion matrices (2 splits x 2 models x before/after)
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
col_order = [
    ("79_21", "random_forest", "before"), ("79_21", "random_forest", "after"),
    ("79_21", "xgboost", "before"), ("79_21", "xgboost", "after"),
]
row_order = [
    ("65_35", "random_forest", "before"), ("65_35", "random_forest", "after"),
    ("65_35", "xgboost", "before"), ("65_35", "xgboost", "after"),
]
for row_axes, combo_list in [(axes[0], col_order), (axes[1], row_order)]:
    for ax, (split_name, model_name, stage) in zip(row_axes, combo_list):
        y_true, y_pred = predictions[(split_name, model_name, stage)]
        cm = confusion_matrix(y_true, y_pred)
        ax.imshow(cm, cmap="Greys")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else GREY_DARK, fontsize=11)
        ax.set_title(f"{model_name}\n{split_name} / {stage}", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["0", "1"]); ax.set_yticklabels(["0", "1"])
fig.suptitle("Confusion matrices -- RF vs XGBoost, before/after tuning", fontsize=13)
fig.supxlabel("Predicted", fontsize=11)
fig.supylabel("Actual", fontsize=11)
fig.tight_layout(rect=[0.02, 0.02, 1, 0.95])
fig.savefig(PLOTS_DIR / "05_confusion_matrices.png", dpi=300)
plt.close(fig)

# --------------------------------------------------------------------------- #
# Chart 6 -- feature ranks (after-tuning importances, per split/model)
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for row, split_name in enumerate(SPLITS):
    for col, model_name in enumerate(["random_forest", "xgboost"]):
        ax = axes[row, col]
        pipe = fitted[(split_name, model_name, "after")]
        try:
            feat_names = pipe.named_steps["impute"].get_feature_names_out(NUMERIC_COLS)
        except Exception:
            feat_names = NUMERIC_COLS
        importances = pipe.named_steps["clf"].feature_importances_
        order = np.argsort(importances)
        ax.barh(np.array(feat_names)[order], importances[order],
                 color=GREY_DARK, edgecolor=GREY_DARK)
        ax.set_title(f"{model_name} -- {split_name}", fontsize=10)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Feature importance ranks (tuned models)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(PLOTS_DIR / "06_feature_ranks.png", dpi=300)
plt.close(fig)

# --------------------------------------------------------------------------- #
# Chart 7 -- misclassification rate by glucose / BMI / age (pooled, tuned models)
#
# This pools PREDICTIONS, not unique rows: each test observation appears
# once per (split, model) combination it was scored in, so the same patient
# can contribute up to 4 pooled predictions. The glucose/BMI/age values used
# for binning are the RAW test-set values from X_test -- i.e. before the
# in-pipeline medical-zero / out-of-range-age masking -- so a literal 0 or
# an out-of-range age still lands in its own (lowest/highest) quartile
# rather than being imputed away before this diagnostic sees it.
# --------------------------------------------------------------------------- #
error_rows = []
for split_name in SPLITS:
    X_train, X_test, y_train, y_test = test_sets[split_name]
    for model_name in ["random_forest", "xgboost"]:
        y_true, y_pred = predictions[(split_name, model_name, "after")]
        chunk = X_test.loc[:, ["glucose_level (mg/dL)", "BMI", "Age"]].copy()
        chunk["error"] = (y_true != y_pred).astype(int)
        error_rows.append(chunk)
error_df = pd.concat(error_rows, ignore_index=True)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, col in zip(axes, ["glucose_level (mg/dL)", "BMI", "Age"]):
    valid = error_df.dropna(subset=[col])
    bins = pd.qcut(valid[col], q=4, duplicates="drop")
    rate = valid.groupby(bins, observed=True)["error"].mean()
    ax.bar(range(len(rate)), rate.values, color=GREY_DARK, edgecolor=GREY_DARK)
    ax.set_xticks(range(len(rate)))
    ax.set_xticklabels([str(i) for i in rate.index], rotation=45, ha="right", fontsize=7)
    ax.set_title(f"Error rate by {col} quartile", fontsize=10)
    ax.set_ylabel("Misclassification rate")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Where the tuned models miss (pooled across splits/models)", fontsize=13)
fig.text(
    0.5, 0.94,
    "Counts pooled predictions (each test row contributes once per split x model); "
    "bins use raw test values before medical-zero / age masking.",
    ha="center", va="top", fontsize=8, color=GREY_MID,
)
fig.tight_layout(rect=[0, 0, 1, 0.90])
fig.savefig(PLOTS_DIR / "07_errors_by_feature.png", dpi=300)
plt.close(fig)

# --------------------------------------------------------------------------- #
# Chart 8 -- grey tree / boosting-round curves on an inner validation split
#            (built from the exact same make_pipeline() used in Part 2 above,
#            so masking/imputation/scaling are identical, not re-derived here)
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for row, split_name in enumerate(SPLITS):
    X_train, X_test, y_train, y_test = test_sets[split_name]
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=SEED
    )

    # -- RF tree curve: grow the forest with warm_start, inside the same
    #    pipeline, refitting mask -> impute -> scale -> clf at every step.
    #    Pipeline.fit() does not clone the classifier, so the RF instance
    #    keeps its warm_start state across these repeated pipe.fit() calls.
    ax = axes[row, 0]
    tree_counts = list(range(10, 201, 10))
    rf_train_f1, rf_val_f1 = [], []
    rf_pipe = make_pipeline(
        RandomForestClassifier(n_estimators=0, warm_start=True, random_state=SEED, n_jobs=1)
    )
    for n in tree_counts:
        rf_pipe.set_params(clf__n_estimators=n)
        rf_pipe.fit(X_tr, y_tr)
        rf_train_f1.append(f1_score(y_tr, rf_pipe.predict(X_tr)))
        rf_val_f1.append(f1_score(y_val, rf_pipe.predict(X_val)))
    ax.plot(tree_counts, rf_train_f1, color=GREY_LIGHT, label="train F1", linewidth=2)
    ax.plot(tree_counts, rf_val_f1, color=GREY_DARK, label="validation F1", linewidth=2)
    ax.set_title(f"RF tree curve -- {split_name}", fontsize=10)
    ax.set_xlabel("n_estimators (trees)")
    ax.set_ylabel("F1")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    # -- XGB round curve: same pipeline; the eval_set for the boosting-round
    #    log loss curve is derived from the pipeline's own mask/impute/scale
    #    steps (sliced out with pipe[:-1]), so it sees exactly what the
    #    classifier step sees -- not a separately hand-rolled transform.
    ax = axes[row, 1]
    xgb_pipe = make_pipeline(XGBClassifier(
        n_estimators=200, random_state=SEED, n_jobs=1, nthread=1,
        eval_metric="logloss", verbosity=0,
    ))
    preproc = xgb_pipe[:-1]
    X_tr_t = preproc.fit_transform(X_tr, y_tr)
    X_val_t = preproc.transform(X_val)
    xgb_pipe.fit(
        X_tr, y_tr,
        clf__eval_set=[(X_tr_t, y_tr), (X_val_t, y_val)],
        clf__verbose=False,
    )
    evals = xgb_pipe.named_steps["clf"].evals_result()
    rounds = range(1, len(evals["validation_0"]["logloss"]) + 1)  # rounds start at 1, not 0
    ax.plot(rounds, evals["validation_0"]["logloss"], color=GREY_LIGHT,
             label="train logloss", linewidth=2)
    ax.plot(rounds, evals["validation_1"]["logloss"], color=GREY_DARK,
             label="validation logloss", linewidth=2)
    ax.set_title(f"XGBoost round curve -- {split_name}", fontsize=10)
    ax.set_xlabel("boosting round")
    ax.set_ylabel("log loss")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

fig.suptitle("Tree / boosting-round curves on an inner validation split", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(PLOTS_DIR / "08_tree_round_curves.png", dpi=300)
plt.close(fig)

print("Saved charts 05-08 to: plots/")
print("Done.")