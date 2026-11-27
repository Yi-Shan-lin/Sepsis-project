"""Train the selected models and evaluate the original held-out split.

Standalone command (no Notebook or exported bundle needed):

    python evaluate_best_models.py --data prepared_data/patient_features.csv

The fixed model settings below were selected using Notebook validation AP.
CSV mode preserves file row order and recreates the Notebook's stratified
80/20 split with random_state=42. It reproduces that partition when the CSV
and its row order are unchanged. Patient split IDs and a source SHA-256 are
saved for reproducibility. No hyperparameter search is repeated.

Optional alternative, to preserve an existing in-memory Notebook partition:

    from evaluate_best_models import export_bundle
    export_bundle(
        "evaluation_bundle.joblib",
        X_train_val, X_test, y_train_val, y_test,
        {
            "Baseline": (baseline_pipeline, baseline_cols),
            "LR": (best_lr_model, best_lr_cols),
            "RF": (best_rf_model, best_rf_cols),
            "GB": (best_gb_model, best_gb_cols),
            "MLP": (best_mlp_model, best_mlp_cols),
        },
    )

Terminal usage:
    python evaluate_best_models.py --bundle evaluation_bundle.joblib

All learned preprocessing is fitted on train/validation patients only.
Selection used validation AP; test PR-AUC uses trapezoidal integration.

Dependencies: numpy, pandas, scikit-learn>=1.6,<1.7, matplotlib, joblib.
Use the same Python environment as the Notebook when exporting and evaluating.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)


METRICS = ("ROC_AUC", "PR_AUC", "AP", "Brier")


def selected_models(columns):
    """Fixed choices from the existing CV experiments, not selected on test."""
    columns = list(columns)
    background = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
    vitals = ["HR", "SBP", "MAP", "DBP", "Temp", "Resp", "O2Sat"]
    vital_columns = [c for c in columns if any(c.startswith(f"{v}_") for v in vitals)]
    values = [c for c in columns if c.endswith(("_last", "_mean", "_range"))]
    # The current Notebook baseline uses means, not last observations.
    baseline_columns = [f"{v}_mean" for v in ["HR", "SBP", "Temp", "Resp", "O2Sat"]]

    def numeric_pipeline(model, add_indicator=False):
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True,
                                      add_indicator=add_indicator)),
            ("scaler", StandardScaler()),
            ("model", model),
        ])

    return {
        "Baseline": (
            numeric_pipeline(LogisticRegression(C=1.0, random_state=42, max_iter=3000),
                             add_indicator=True),
            baseline_columns,
        ),
        "LR": (
            numeric_pipeline(LogisticRegression(C=0.001, random_state=42, max_iter=3000)),
            vital_columns + background,
        ),
        "RF": (
            Pipeline([
                ("imputer", "passthrough"),
                ("model", RandomForestClassifier(
                    n_estimators=300, max_depth=5, min_samples_leaf=20,
                    class_weight=None, random_state=42, n_jobs=1)),
            ]),
            values + background,
        ),
        "GB": (
            Pipeline([("model", HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=100, max_leaf_nodes=3,
                min_samples_leaf=20, l2_regularization=10.0,
                early_stopping=False, class_weight=None, random_state=42))]),
            columns,
        ),
        "MLP": (
            numeric_pipeline(MLPClassifier(
                hidden_layer_sizes=(32,), activation="relu", solver="adam",
                alpha=1.0, batch_size=128, learning_rate_init=0.001,
                max_iter=300, early_stopping=False, n_iter_no_change=20,
                tol=1e-5, random_state=42)),
            columns,
        ),
    }


def bundle_from_csv(data_path):
    path = Path(data_path)
    frame = pd.read_csv(path, index_col="patient_id")
    if "target" not in frame or not frame["target"].isin([0, 1]).all():
        raise ValueError("CSV must contain binary, nonmissing target values.")
    X, y = frame.drop(columns="target"), frame["target"].astype(int)
    # Match the Notebook exactly: do not sort or otherwise reorder patients.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    validate_data(X_train, X_test, y_train, y_test)
    models = {}
    for name, (pipeline, columns) in selected_models(X.columns).items():
        missing = set(columns) - set(X.columns)
        if missing:
            raise ValueError(f"{name}: missing expected features: {sorted(missing)}")
        models[name] = {"pipeline": pipeline, "columns": columns}
    return {
        "format_version": 1, "sklearn_version": sklearn.__version__,
        "selection_metric": "five-fold validation average precision (AP)",
        "X_train_val": X_train, "X_test": X_test,
        "y_train_val": y_train, "y_test": y_test, "models": models,
        "source_csv": str(path.resolve()),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "split_method": "train_test_split(test_size=0.2, stratify=y, random_state=42); original CSV order",
    }


def validate_data(X_train, X_test, y_train, y_test):
    """Reject overlapping patients, misaligned labels, and invalid inputs."""
    for label, X, y in [("train_val", X_train, y_train), ("test", X_test, y_test)]:
        if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
            raise TypeError(f"{label}: require a DataFrame and an indexed Series.")
        if not X.index.is_unique or X.index.hasnans:
            raise ValueError(f"{label}: patient IDs must be unique and nonmissing.")
        if not X.index.equals(y.index):
            raise ValueError(f"{label}: feature and target indices must match in order.")
        if not X.columns.is_unique:
            raise ValueError(f"{label}: feature names must be unique.")
        if not y.isin([0, 1]).all() or y.nunique() != 2:
            raise ValueError(f"{label}: require both binary outcome classes.")
        if {"target", "SepsisLabel", "patient_id"}.intersection(X.columns):
            raise ValueError(f"{label}: remove identifiers and outcome columns from X.")
        if np.isinf(X.to_numpy(dtype=float)).any():
            raise ValueError(f"{label}: infinite feature values are not supported.")
    if not X_train.columns.equals(X_test.columns):
        raise ValueError("Train/validation and test feature schemas differ.")
    if len(X_train.index.intersection(X_test.index)):
        raise ValueError("Train/validation and test patients overlap.")


def export_bundle(path, X_train, X_test, y_train, y_test, models):
    """Freeze exact Notebook partitions and model settings, without fitting."""
    validate_data(X_train, X_test, y_train, y_test)
    if "Baseline" not in models:
        raise ValueError("Include the reference model using the name 'Baseline'.")
    frozen = {}
    for name, (pipeline, columns) in models.items():
        columns = list(columns)
        if not columns or len(columns) != len(set(columns)):
            raise ValueError(f"{name}: feature list is empty or contains duplicates.")
        if not set(columns).issubset(X_train.columns):
            raise ValueError(f"{name}: a selected feature is absent from X.")
        fitted_names = getattr(pipeline, "feature_names_in_", None)
        if fitted_names is not None and list(fitted_names) != columns:
            raise ValueError(f"{name}: selected columns differ from the fitted model.")
        frozen[name] = {"pipeline": clone(pipeline), "columns": columns}
    payload = {
        "format_version": 1,
        "sklearn_version": sklearn.__version__,
        "selection_metric": "five-fold validation average precision (AP)",
        "X_train_val": X_train.copy(),
        "X_test": X_test.copy(),
        "y_train_val": y_train.copy(),
        "y_test": y_test.copy(),
        "models": frozen,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path)
    print(f"Saved frozen choices for {', '.join(frozen)} to {path}")
    print(f"Train/validation: {len(y_train)} patients, {int(y_train.sum())} positives")
    print(f"Held-out test: {len(y_test)} patients, {int(y_test.sum())} positives")


def metric_values(y, probability):
    precision, recall, _ = precision_recall_curve(y, probability)
    return np.array([
        roc_auc_score(y, probability),
        auc(recall, precision),
        average_precision_score(y, probability),
        brier_score_loss(y, probability),
    ])


def evaluate_predictions(y, predictions, n_bootstrap=2000, seed=42):
    """Use identical patient resamples for all models; preserve class counts.

    Percentile intervals condition on the fitted models and observed prevalence.
    They do not include training variability or uncertainty in prevalence.
    """
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive.")
    y = np.asarray(y, dtype=int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Evaluation requires both binary classes.")
    names = list(predictions)
    probabilities = {}
    for name in names:
        p = np.asarray(predictions[name], dtype=float)
        if p.shape != y.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f"{name}: require one finite probability in [0, 1] per patient.")
        probabilities[name] = p
    point = {name: metric_values(y, probabilities[name]) for name in names}
    samples = np.empty((n_bootstrap, len(names), len(METRICS)))
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    for b in range(n_bootstrap):
        indices = np.concatenate([
            rng.choice(negative, len(negative), replace=True),
            rng.choice(positive, len(positive), replace=True),
        ])
        for m, name in enumerate(names):
            samples[b, m] = metric_values(y[indices], probabilities[name][indices])
    rows = []
    for m, name in enumerate(names):
        low, high = np.quantile(samples[:, m], [0.025, 0.975], axis=0)
        row = {"model": name}
        for j, metric in enumerate(METRICS):
            row[metric] = point[name][j]
            row[f"{metric}_CI_low"] = low[j]
            row[f"{metric}_CI_high"] = high[j]
        rows.append(row)
    return pd.DataFrame(rows)


def calibration_bins(y, predictions, n_bins=5):
    rows = []
    for name, probability in predictions.items():
        frame = pd.DataFrame({"outcome": np.asarray(y), "probability": probability})
        # Quantile bins may collapse when predictions are tied.
        if frame["probability"].nunique() == 1:
            frame["bin"] = 0
        else:
            frame["bin"] = pd.qcut(
                frame["probability"], q=n_bins, labels=False, duplicates="drop"
            )
        for number, group in frame.groupby("bin", observed=True):
            rows.append({
                "model": name, "bin": int(number) + 1,
                "patients": len(group), "positives": int(group["outcome"].sum()),
                "mean_predicted_risk": group["probability"].mean(),
                "observed_positive_rate": group["outcome"].mean(),
            })
    return pd.DataFrame(rows)


def save_calibration_plot(bins, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    upper = min(1.0, max(0.03, 1.15 * bins[
        ["mean_predicted_risk", "observed_positive_rate"]
    ].to_numpy().max()))
    ax.plot([0, upper], [0, upper], "k--", label="Perfect calibration")
    for name, group in bins.groupby("model", sort=False):
        ax.plot(group["mean_predicted_risk"], group["observed_positive_rate"],
                marker="o", label=name)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed positive proportion",
           title="Held-out test calibration (up to 5 quantile bins)",
           xlim=(0, upper), ylim=(0, upper))
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def markdown_table(results):
    lines = [
        "| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | AP (95% CI) | Brier (95% CI) |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in results.iterrows():
        cells = [row["model"]]
        for metric in METRICS:
            cells.append(f"{row[metric]:.6f} ({row[f'{metric}_CI_low']:.6f}–"
                         f"{row[f'{metric}_CI_high']:.6f})")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run(bundle_path, output_dir, n_bootstrap=2000, seed=42, data_path=None):
    bundle = bundle_from_csv(data_path) if data_path is not None else joblib.load(bundle_path)
    if bundle.get("format_version") != 1:
        raise ValueError("Unsupported evaluation bundle format.")
    if bundle["sklearn_version"] != sklearn.__version__:
        raise ValueError("Use the Notebook's scikit-learn version: " + bundle["sklearn_version"])
    X_train, X_test = bundle["X_train_val"], bundle["X_test"]
    y_train, y_test = bundle["y_train_val"], bundle["y_test"]
    validate_data(X_train, X_test, y_train, y_test)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "patient_id": list(X_train.index) + list(X_test.index),
        "split": ["train_val"] * len(X_train) + ["test"] * len(X_test),
    }).to_csv(output / "patient_split.csv", index=False)
    predictions, fitted, specifications = {}, {}, {}
    for name, item in bundle["models"].items():
        columns = item["columns"]
        model = clone(item["pipeline"])
        print(f"Fitting {name} on train/validation only ({len(columns)} features)...", flush=True)
        model.fit(X_train[columns], y_train)
        positive_column = np.flatnonzero(np.asarray(model.classes_) == 1)
        if len(positive_column) != 1:
            raise ValueError(f"{name}: cannot identify the positive class.")
        predictions[name] = model.predict_proba(X_test[columns])[:, positive_column[0]]
        fitted[name] = {"pipeline": model, "columns": columns}
        specifications[name] = {"columns": columns, "parameters": {
            key: repr(value) for key, value in model.get_params(deep=True).items()
        }}
    print(f"Computing {n_bootstrap} stratified patient bootstrap resamples...", flush=True)
    results = evaluate_predictions(y_test, predictions, n_bootstrap, seed)
    results.insert(1, "n_features", [len(fitted[name]["columns"]) for name in results["model"]])
    results["mean_predicted_risk"] = [predictions[name].mean() for name in results["model"]]
    results.to_csv(output / "test_results.csv", index=False)
    table = markdown_table(results)
    (output / "test_results.md").write_text(table, encoding="utf-8")
    prediction_frame = pd.DataFrame(predictions, index=X_test.index)
    prediction_frame.insert(0, "target", y_test)
    prediction_frame.to_csv(output / "test_predictions.csv", index_label="patient_id")
    bins = calibration_bins(y_test, predictions)
    bins.to_csv(output / "calibration_bins.csv", index=False)
    save_calibration_plot(bins, output / "calibration.png")
    joblib.dump(fitted, output / "fitted_models.joblib")
    constant_brier = brier_score_loss(y_test, np.full(len(y_test), y_train.mean()))
    metadata = {
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
        "selection_metric": bundle["selection_metric"],
        "source_csv": bundle.get("source_csv"),
        "source_sha256": bundle.get("source_sha256"),
        "split_method": bundle.get("split_method", "exact partitions exported from Notebook"),
        "PR_AUC_definition": "auc(recall, precision), trapezoidal integration",
        "AP_definition": "average_precision_score; reported separately from PR-AUC",
        "train_val_patients": len(y_train), "train_val_positives": int(y_train.sum()),
        "test_patients": len(y_test), "test_positives": int(y_test.sum()),
        "train_prevalence": float(y_train.mean()), "test_prevalence": float(y_test.mean()),
        "constant_training_prevalence_Brier": float(constant_brier),
        "bootstrap_resamples": n_bootstrap, "bootstrap_seed": seed,
        "CI_method": "stratified patient percentile bootstrap; fixed fitted models and class counts",
        "models": specifications,
    }
    (output / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nTest: {len(y_test)} patients, {int(y_test.sum())} positives ({y_test.mean():.2%})")
    print(table)
    print(f"Constant training-prevalence predictor Brier: {constant_brier:.6f}")
    print("CI conditions on observed class counts and fitted models; it excludes training variability.")
    print("Calibration bins have few events; inspect event counts before interpreting the plot.")
    print(f"Results saved to {output.resolve()}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", help="Patient feature CSV; default: prepared_data/patient_features.csv")
    source.add_argument("--bundle", help="Optional previously exported Notebook bundle")
    parser.add_argument("--output-dir", default="test_results")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data_path = args.data if args.data is not None else (
        None if args.bundle is not None else "prepared_data/patient_features.csv"
    )
    run(args.bundle, args.output_dir, args.bootstrap, args.seed, data_path=data_path)
