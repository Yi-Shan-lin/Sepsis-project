"""Batch preprocessing from data_preprocess_demo.ipynb.

Run: python prepare_data.py --data-dir training_setA --output-dir prepared_data
Dependencies: numpy, pandas

The original notebook's cohort rules and feature definitions are preserved.
Missing values remain NaN.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


STATIC_COLS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
EXCLUDE_COLS = ["patient_id", "ICULOS", "target", "SepsisLabel"]
HISTORY_HOURS = range(1, 13)
FUTURE_HOURS = range(13, 25)


def read_patient(file):
    """Check the hourly index without shifting or renumbering ICU hours."""
    df = pd.read_csv(file, sep="|")
    required = {"ICULOS", "SepsisLabel", *STATIC_COLS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{file.name}: missing columns {sorted(missing)}")

    hours = df["ICULOS"]
    if hours.isna().any() or not (hours.ge(1) & hours.mod(1).eq(0)).all():
        raise ValueError(f"{file.name}: ICULOS must contain positive integers.")
    if hours.duplicated().any():
        raise ValueError(f"{file.name}: duplicate ICULOS values; check the file.")
    if not df["SepsisLabel"].isin([0, 1]).all():
        raise ValueError(f"{file.name}: SepsisLabel must contain only 0 or 1.")
    return df


def build_patient_features(patient_df, dynamic_cols):
    """Summarize available observations in ICU hours 1–12."""
    history = (
        patient_df.loc[patient_df["ICULOS"].between(1, 12)]
        .sort_values("ICULOS")
    )
    features = {}
    for col in dynamic_cols:
        observed = history[col].dropna()
        features[f"{col}_last"] = (
            observed.iloc[-1] if not observed.empty else np.nan
        )
        features[f"{col}_mean"] = observed.mean()
        features[f"{col}_range"] = (
            observed.max() - observed.min() if len(observed) >= 2 else np.nan
        )
        features[f"{col}_count"] = len(observed)
        # 1 means completely missing throughout the history window.
        features[f"{col}_missing"] = int(observed.empty)

    for col in STATIC_COLS:
        observed = history[col].dropna()
        features[col] = observed.iloc[-1] if not observed.empty else np.nan
    return features


def prepare_data(data_dir, output_dir):
    files = sorted(Path(data_dir).glob("*.psv"))
    if not files:
        raise FileNotFoundError(f"No .psv files found in {Path(data_dir).resolve()}")

    # Process each file once. Padding never counts toward the 24-record rule.
    audit_rows = []
    history_parts = []
    original_columns = None
    for file in files:
        df = read_patient(file)
        if original_columns is None:
            original_columns = list(df.columns)
        elif set(df.columns) != set(original_columns):
            raise ValueError(f"{file.name}: columns differ from the first file.")

        observed_hours = set(df["ICULOS"])
        missing_history = sorted(set(HISTORY_HOURS) - observed_hours)
        missing_future = sorted(set(FUTURE_HOURS) - observed_hours)
        early_positive = df.loc[
            df["ICULOS"].between(1, 12), "SepsisLabel"
        ].eq(1).any()
        future = df.loc[df["ICULOS"].between(13, 24), "SepsisLabel"]
        # A provisional 0 is unconfirmed when outcome hours are missing.
        target = int(future.eq(1).any())

        # Apply filters in the same order as the notebook.
        if early_positive:
            exclusion_reason = "early_sepsis"
        elif target == 0 and missing_future:
            exclusion_reason = "incomplete_negative_outcome"
        elif len(df) < 24:
            exclusion_reason = "fewer_than_24_records"
        else:
            exclusion_reason = "kept"

        audit_rows.append({
            "patient_id": file.stem,
            "target": target,
            "total_records": len(df),
            "early_positive": bool(early_positive),
            "missing_history_hours": missing_history,
            "missing_future_hours": missing_future,
            "n_missing_history": len(missing_history),
            "n_missing_future": len(missing_future),
            "n_missing_total": len(missing_history) + len(missing_future),
            "row_hour_mismatch": not np.array_equal(
                df["ICULOS"].to_numpy(), np.arange(1, len(df) + 1)
            ),
            "exclusion_reason": exclusion_reason,
        })

        if exclusion_reason != "kept":
            continue
        history = df.loc[df["ICULOS"].between(1, 12)].copy()
        history = history.drop(columns="SepsisLabel")
        history = (
            history.set_index("ICULOS")
            .reindex(HISTORY_HOURS)
            .reset_index()
        )
        history["patient_id"] = file.stem
        history["target"] = target
        history_parts.append(history)

    audit = pd.DataFrame(audit_rows)
    after_early = audit.loc[~audit["early_positive"]]
    after_outcome = after_early.loc[
        ~((after_early["target"] == 0) & (after_early["n_missing_future"] > 0))
    ]
    final_cohort = after_outcome.loc[after_outcome["total_records"] >= 24]

    flow_rows = []
    for stage, cohort in [
        ("All files (provisional targets)", audit),
        ("Exclude sepsis in hours 1–12 (provisional targets)", after_early),
        ("Exclude target=0 with incomplete hours 13–24", after_outcome),
        ("Keep at least 24 original records", final_cohort),
    ]:
        positive = int(cohort["target"].sum())
        flow_rows.append({
            "stage": stage,
            "patients": len(cohort),
            "positive": positive,
            "negative": len(cohort) - positive,
        })
    cohort_flow = pd.DataFrame(flow_rows)

    # Match the notebook's missing-hour summary before the later two filters.
    missing_hours_summary = after_early.groupby("target").agg(
        patients=("patient_id", "count"),
        patients_with_missing=("n_missing_total", lambda x: (x > 0).sum()),
        missing_hours_1_12=("n_missing_history", "sum"),
        missing_hours_13_24=("n_missing_future", "sum"),
        missing_hours_total=("n_missing_total", "sum"),
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output_dir / "patient_audit.csv", index=False)
    cohort_flow.to_csv(output_dir / "cohort_flow.csv", index=False)
    missing_hours_summary.to_csv(output_dir / "missing_hours_after_early_filter.csv")
    print(cohort_flow.to_string(index=False))
    print(f"\nFiles with row/ICULOS mismatch: {int(audit['row_hour_mismatch'].sum())}")
    print("Hours use ICULOS; original ICU times are preserved.")
    if not history_parts:
        raise ValueError("No patients remain. See patient_audit.csv for exclusions.")

    all_data = pd.concat(history_parts, ignore_index=True)
    rows_per_patient = all_data.groupby("patient_id").size()
    if not rows_per_patient.eq(12).all():
        raise ValueError("Each patient must have exactly 12 padded hourly rows.")

    feature_cols = [col for col in all_data.columns if col not in EXCLUDE_COLS]
    observed_counts = all_data.groupby("patient_id")[feature_cols].count()
    measurement_summary = pd.DataFrame({
        "Mean observed hours": observed_counts.mean(),
        "Missing (%)": all_data[feature_cols].isna().mean() * 100,
    })
    measurement_summary = (
        measurement_summary.sort_values("Missing (%)", ascending=False)
        .rename_axis("Variable").reset_index()
    )
    lines = [
        "| Variable | Mean observed hours per patient (out of 12) | Missing (%) |",
        "|---|---:|---:|",
    ]
    for _, row in measurement_summary.iterrows():
        lines.append(
            f"| {row['Variable']} | {row['Mean observed hours']:.2f} "
            f"| {row['Missing (%)']:.2f} |"
        )

    dynamic_cols = [col for col in feature_cols if col not in STATIC_COLS]
    patient_rows = []
    for patient_id, patient_df in all_data.groupby("patient_id", sort=False):
        features = build_patient_features(patient_df, dynamic_cols)
        features["patient_id"] = patient_id
        features["target"] = int(patient_df["target"].iloc[0])
        patient_rows.append(features)
    patient_features = pd.DataFrame(patient_rows).set_index("patient_id")

    # Save padded histories and one feature vector per patient; do not impute.
    all_data.to_csv(output_dir / "hourly_history.csv", index=False)
    patient_features.to_csv(output_dir / "patient_features.csv")
    measurement_summary.to_csv(output_dir / "measurement_summary.csv", index=False)
    (output_dir / "measurement_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    X = patient_features.drop(columns="target")
    y = patient_features["target"]
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Remaining positive patients: {int(y.sum())}")
    print(f"Remaining negative patients: {int(y.eq(0).sum())}")
    print(f"Positive share: {y.mean():.2%}")
    print(f"Results saved to: {output_dir.resolve()}")
    return patient_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("training_setA"))
    parser.add_argument("--output-dir", type=Path, default=Path("prepared_data"))
    args = parser.parse_args()
    prepare_data(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
