"""Part 1: clean the assignment workbook and save exploratory plots."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path("../data/MLNN_assignment_data_2026A.xlsx")
PLOTS = Path("plots")
HEADERS = [
    "Pregnancies", "glucose_level (mg/dL)", "Blood Pressure", "SKIN_THICKNESS",
    "Insulin (mu U/ml)", "BMI", "Diabetes_Pedigree_Func", "Age", "Outcome / Target",
]
FEATURES = [
    "Pregnancies", "Glucose", "Blood Pressure", "Skin Thickness",
    "Insulin", "BMI", "Diabetes Pedigree", "Age",
]
LABELS = ["Negative", "Positive"]
OUTCOME = dict.fromkeys(["0", "no", "neg", "negative", "false"], 0)
OUTCOME.update(dict.fromkeys(["1", "yes", "pos", "positive", "true"], 1))


def load_and_clean(path):
    # Excel row 1 is blank, row 2 is the header, and row 3 starts the data.
    raw = pd.read_excel(path, sheet_name="Data", header=1, dtype=object,
                        keep_default_na=False, engine="openpyxl")
    if raw.columns.str.strip().tolist() != HEADERS:
        raise ValueError(f"Unexpected workbook headers: {raw.columns.tolist()}")
    raw.columns = FEATURES + ["Outcome"]
    clean = pd.DataFrame(index=raw.index)

    for col in FEATURES:
        s = raw[col].astype("string").str.strip().str.strip("\"'").str.strip().str.lower()
        s = s.str.replace(r"\s*(?:mg/dl|mmhg|kg/m2)$", "", regex=True)
        s = s.str.replace(",", ".", regex=False).replace("zero", "0")
        s = s.replace(["", "?", "n/a", "na", "none", "null", "missing", "-999"], pd.NA)
        clean[col] = pd.to_numeric(s, errors="raise").astype(float)

    labels = raw["Outcome"].astype("string").str.strip().str.lower()
    mapped = labels.map(OUTCOME)
    if mapped.isna().any():
        raise ValueError(f"Unrecognised outcome labels: {labels[mapped.isna()].unique().tolist()}")
    clean["Outcome"] = mapped.astype(int)

    # A recovery is a raw text cell converted to a valid number or class.
    recovered = sum(
        int((raw[col].map(lambda value: isinstance(value, str)) & clean[col].notna()).sum())
        for col in raw
    )
    missing_before = int(clean.isna().sum().sum())
    df = clean.drop_duplicates().reset_index(drop=True)
    actual = (recovered, missing_before, len(df))
    expected = (722, 157, 768)
    print(f"Recovered text cells: {recovered}")
    print(f"Missing cells before deduplication: {missing_before}")
    print(f"Duplicate rows removed: {len(clean) - len(df)}")
    print(f"Rows after deduplication: {len(df)}")
    print(f"Missing cells after deduplication: {df.isna().sum().sum()}")
    if actual != expected:
        raise ValueError(f"Workbook checks (recoveries, missing before dedup, rows): "
                         f"expected {expected}, got {actual}")
    return df


def save(fig, filename):
    fig.savefig(PLOTS / filename, dpi=300, facecolor="white")
    plt.close(fig)


def make_plots(df):
    PLOTS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "grid.color": "0.88"})

    counts = df["Outcome"].value_counts().reindex([0, 1], fill_value=0)
    majority = int(counts.idxmax())
    baseline = counts.max() / len(df)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    bars = ax.bar(LABELS, counts.to_numpy(), color=["0.35", "0.70"], edgecolor="0.2")
    ax.bar_label(bars, padding=4)
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set(title="Outcome class counts", ylabel="Rows")
    ax.grid(axis="y")
    ax.axhline(counts.max(), color="0.15", linestyle="--",
               label=f"Always predict {LABELS[majority].lower()}: {baseline:.1%} accuracy")
    ax.legend(loc="upper right", frameon=False)
    save(fig, "class_counts.png")

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), layout="constrained")
    for ax, col in zip(axes.flat, FEATURES):
        groups = [df.loc[df["Outcome"].eq(i), col].dropna() for i in (0, 1)]
        boxes = ax.boxplot(groups, patch_artist=True, medianprops={"color": "0.1"},
                           flierprops={"markersize": 3, "markeredgecolor": "0.45"})
        for box, shade in zip(boxes["boxes"], ("0.45", "0.78")):
            box.set_facecolor(shade)
        ax.set_xticks([1, 2], LABELS)
        ax.set_title(col)
        ax.grid(axis="y")
    fig.suptitle("Feature distributions by outcome")
    save(fig, "boxplots_by_outcome.png")

    # Pearson correlations use pairwise complete observations.
    corr = df[FEATURES + ["Outcome"]].corr(method="pearson")
    values = corr.to_numpy()
    upper = np.triu(np.ones_like(values, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(9, 7.5), layout="constrained")
    heat = ax.imshow(np.ma.array(values, mask=upper), cmap="Greys", vmin=-1, vmax=1)
    for row in range(len(corr)):
        for col in range(row + 1):
            r = values[row, col]
            if np.isfinite(r):
                ax.text(col, row, f"{r:.2f}", ha="center", va="center",
                        color="white" if r > 0.4 else "black", fontsize=8)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    ax.set_title("Pearson correlations")
    fig.colorbar(heat, ax=ax, label="Pearson r", shrink=0.8)
    save(fig, "pearson_lower_triangle.png")

    # Feature zeros are kept separate from missing values. Outcome 0 is a class.
    x = df[FEATURES]
    y = np.arange(len(FEATURES))
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.barh(y - 0.19, x.eq(0).sum(), height=0.36, color="0.35", label="Zero")
    ax.barh(y + 0.19, x.isna().sum(), height=0.36, color="0.75",
            edgecolor="0.4", label="Missing")
    ax.set_yticks(y, FEATURES)
    ax.invert_yaxis()
    ax.set(title="Zero vs missing values by feature", xlabel="Cells after deduplication")
    ax.grid(axis="x")
    ax.legend(frameon=False)
    save(fig, "zero_vs_missing.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", nargs="?", type=Path, default=DATA)
    args = parser.parse_args()
    make_plots(load_and_clean(args.workbook))

# Part 2: modelling.
import json

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, log_loss, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

SEED = 461
ZERO_AS_MISSING = ["Glucose", "Blood Pressure", "Skin Thickness", "Insulin", "BMI"]
CHECK_FEATURES = ["Glucose", "BMI", "Age"]
MISSING_FLAGS = [f"{c}_missing" for c in FEATURES]
COUNTS = [10, 25, 50, 100, 200]
SPLITS = {"79/21": 0.21, "65/35": 0.35}


def apply_rules(x):
    x = x.loc[:, FEATURES].copy()
    x[ZERO_AS_MISSING] = x[ZERO_AS_MISSING].mask(x[ZERO_AS_MISSING].eq(0))
    x["Age"] = x["Age"].where(x["Age"].between(18, 100, inclusive="both"))
    return x


def add_missing_flags(x):
    flags = x.isna().astype(int).set_axis(MISSING_FLAGS, axis=1)
    return pd.concat([x, flags], axis=1)


def model_specs():
    return {
        "forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=1),
            {"model__n_estimators": [100, 200], "model__max_depth": [None, 6],
             "model__min_samples_leaf": [1, 4]},
        ),
        "xgboost": (
            XGBClassifier(random_state=SEED, n_jobs=1, nthread=1, eval_metric="logloss"),
            {"model__n_estimators": [100, 200], "model__max_depth": [3, 6],
             "model__learning_rate": [0.05, 0.1]},
        ),
    }


def model_pipeline(estimator):
    return Pipeline([
        ("rules", FunctionTransformer(apply_rules)),
        ("flags", FunctionTransformer(add_missing_flags)),
        ("median", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("model", clone(estimator)),
    ])


def scores(pipe, x, y, family):
    pred = pipe.predict(x)
    result = {"f1": f1_score(y, pred, zero_division=0),
              "recall": recall_score(y, pred, zero_division=0)}
    if family == "xgboost":
        result["log_loss"] = log_loss(y, pipe.predict_proba(x), labels=[0, 1])
    return result, pred


def evaluate(pipe, x, y, family):
    result, pred = scores(pipe, x, y, family)
    names = ("tn", "fp", "fn", "tp")
    counts = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    result["confusion_counts"] = dict(zip(names, map(int, counts)))
    tn, fp = counts[:2]
    p_positive = pipe.predict_proba(x)[:, 1]
    result.update({
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "precision": precision_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p_positive),
        "average_precision": average_precision_score(y, p_positive),
        "mcc": matthews_corrcoef(y, pred),
    })
    # Summarize observed values in original units, after rules but before imputation.
    observed = apply_rules(x)[CHECK_FEATURES]
    groups = {}
    for name, truth, guess in zip(names, [0, 0, 1, 1], [0, 1, 0, 1]):
        group = observed.loc[y.eq(truth).to_numpy() & (pred == guess)]
        groups[name] = {}
        for col in CHECK_FEATURES:
            s = group[col].dropna()
            groups[name][col] = {
                "observed": int(s.size), "missing": int(len(group) - s.size),
                "mean": float(s.mean()) if s.size else None,
                "median": float(s.median()) if s.size else None,
            }
    result["feature_summaries_by_confusion_group"] = groups
    importance = zip(FEATURES + MISSING_FLAGS, pipe.named_steps["model"].feature_importances_)
    result["feature_importance"] = [
        {"feature": name, "importance": float(value)}
        for name, value in sorted(importance, key=lambda pair: -pair[1])
    ]
    return result


def sweep(estimator, family, x_fit, x_val, y_fit, y_val):
    rows = []
    for n in COUNTS:
        pipe = model_pipeline(estimator).set_params(model__n_estimators=n)
        pipe.fit(x_fit, y_fit)
        rows.append({"n_estimators": n,
                     "train": scores(pipe, x_fit, y_fit, family)[0],
                     "validation": scores(pipe, x_val, y_val, family)[0]})
    return rows


def plot_sweeps(results):
    PLOTS.mkdir(parents=True, exist_ok=True)
    for family, title, filename in [
        ("forest", "Random forest tree count", "forest_tree_count.png"),
        ("xgboost", "XGBoost boosting rounds", "xgb_boosting_rounds.png"),
    ]:
        metrics = ["f1", "recall"] + (["log_loss"] if family == "xgboost" else [])
        fig, axes = plt.subplots(len(metrics), len(SPLITS), figsize=(9, 2.6 * len(metrics)),
                                 sharex=True, squeeze=False, layout="constrained")
        for j, (split, info) in enumerate(results.items()):
            rows = info["curves"][family]
            axes[0, j].set_title(f"{split} outer split")
            for i, metric in enumerate(metrics):
                ax = axes[i, j]
                for key, style, color in [
                    ("train", "--o", "0.55"), ("validation", "-s", "0.15"),
                ]:
                    ax.plot(COUNTS, [row[key][metric] for row in rows], style,
                            color=color, label=key.capitalize(), markersize=4)
                ax.set_xticks(COUNTS)
                ax.set_ylabel({"f1": "F1", "recall": "Recall", "log_loss": "Log loss"}[metric])
                ax.grid(axis="y")
            axes[-1, j].set_xlabel("Trees" if family == "forest" else "Boosting rounds")
        axes[0, 0].legend(frameon=False)
        fig.suptitle(title)
        save(fig, filename)


def plot_test_diagnostics(results):
    PLOTS.mkdir(parents=True, exist_ok=True)
    titles = {
        "forest_default": "Forest · default", "forest_tuned": "Forest · tuned",
        "xgboost_default": "XGBoost · default", "xgboost_tuned": "XGBoost · tuned",
    }
    for split, info in results.items():
        tag = split.replace("/", "_")
        models = info["models"]
        max_count = max(max(m["confusion_counts"].values()) for m in models.values())
        fig, axes = plt.subplots(2, 2, figsize=(7, 6.3), layout="constrained")
        for ax, (key, title) in zip(axes.flat, titles.items()):
            c = models[key]["confusion_counts"]
            matrix = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
            heat = ax.imshow(matrix, cmap="Greys", vmin=0, vmax=max_count)
            for (i, j), n in np.ndenumerate(matrix):
                gray = heat.cmap(heat.norm(n))[0]
                ax.text(j, i, str(n), ha="center", va="center",
                        color="white" if gray < 0.5 else "black")
            ax.set_xticks([0, 1], LABELS)
            ax.set_yticks([0, 1], LABELS)
            ax.set(title=title, xlabel="Predicted", ylabel="Actual")
        fig.colorbar(heat, ax=axes, label="Test rows", shrink=0.82)
        fig.suptitle(f"Test confusion matrices · {split} split")
        save(fig, f"confusion_{tag}.png")

        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, layout="constrained")
        max_value = max(m["feature_importance"][0]["importance"] for m in models.values())
        for ax, (key, title) in zip(axes.flat, titles.items()):
            top = models[key]["feature_importance"][:8]
            ax.barh([r["feature"] for r in top], [r["importance"] for r in top],
                    color="0.4")
            ax.invert_yaxis()
            ax.set_xlim(0, max_value * 1.08)
            ax.set_title(title)
            ax.grid(axis="x")
        for ax in axes[-1]:
            ax.set_xlabel("Model-reported importance")
        fig.suptitle(f"Top 8 feature importances · {split} split")
        save(fig, f"feature_importance_{tag}.png")


def run_models(df):
    x, y = df[FEATURES], df["Outcome"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"f1": "f1", "recall": "recall", "log_loss": "neg_log_loss"}
    results = {}
    with threadpool_limits(limits=1):
        for split, test_size in SPLITS.items():
            x_tr, x_te, y_tr, y_te = train_test_split(
                x, y, test_size=test_size, stratify=y, random_state=SEED)
            x_fit, x_val, y_fit, y_val = train_test_split(
                x_tr, y_tr, test_size=0.20, stratify=y_tr, random_state=SEED)
            info = {"n_train": len(y_tr), "n_test": len(y_te),
                    "positive_train": int(y_tr.sum()), "positive_test": int(y_te.sum()),
                    "curve_train": len(y_fit), "curve_validation": len(y_val),
                    "models": {}, "curves": {}}
            for family, (estimator, grid) in model_specs().items():
                default = model_pipeline(estimator).fit(x_tr, y_tr)
                family_scoring = {k: v for k, v in scoring.items()
                                  if k != "log_loss" or family == "xgboost"}
                search = GridSearchCV(model_pipeline(estimator), grid, cv=cv,
                                      scoring=family_scoring, refit="f1", n_jobs=1,
                                      error_score="raise").fit(x_tr, y_tr)
                tuned = evaluate(search.best_estimator_, x_te, y_te, family)
                tuned["best_params"] = search.best_params_
                tuned["best_cv_mean"] = {
                    k: float(search.cv_results_[f"mean_test_{k}"][search.best_index_])
                    * (-1 if k == "log_loss" else 1)
                    for k in family_scoring
                }
                info["models"][f"{family}_default"] = evaluate(default, x_te, y_te, family)
                info["models"][f"{family}_tuned"] = tuned
                # Only tree count varies. Fixed defaults avoid using outer CV choices here.
                info["curves"][family] = sweep(estimator, family, x_fit, x_val, y_fit, y_val)
            results[split] = info
    summary = {"seed": SEED, "positive_label": 1, "cv_folds": 5, "refit_metric": "f1",
               "curve_validation_fraction_of_training": 0.20, "splits": results}
    Path("results_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_sweeps(results)
    plot_test_diagnostics(results)


if __name__ == "__main__":
    run_models(load_and_clean(args.workbook))