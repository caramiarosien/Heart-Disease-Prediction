"""Step 3: External Validation, Shift Diagnostics & Publication-Quality Figures.

Implements the locked external validation and shift-diagnostic protocol from
MASTERPLAN.md:
- Loads the 4 frozen Cleveland-trained `.joblib` pipelines (no retraining, no
  threshold tuning; fixed classification threshold = 0.5).
- Evaluates each frozen pipeline on the 3 independent external hospitals
  (Hungary, Switzerland, Long Beach VA) plus a pooled external benchmark (n=617),
  computing point estimates and 1,000-sample stratified bootstrap 95% CIs.
- Merges Cleveland internal 5-fold CV OOF results into a single unified table
  (`external_validation_metrics.csv` and `.md`).
- Runs four pre-specified shift diagnostics:
    1. Calibration Gap (`mean_pred_risk - observed_prevalence`) per hospital/model
    2. Feature Reliance vs. External Missingness (`shift_diagnostics_feature_reliance.csv`)
    3. Covariate Shift via Standardized Mean Difference (`shift_diagnostics_covariate_smd.csv`)
    4. Data-Hygiene Sensitivity Check for uncleaned impossible zeros (`chol_zero_sensitivity.csv`)
- Calls `figures.py` to draw the 3 colorblind-safe (Okabe-Ito), 300 DPI figures
  in `results/figures/`. All plotting code lives in `figures.py`.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

import figures
from common import (
    BINARY_FEATURES,
    COHORT_FILES,
    CONTINUOUS_FEATURES,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    get_feature_set,
    load_cohort,
)
from metrics import METRIC_NAMES, bootstrap_metrics, compute_metrics, df_to_markdown

# Fixed evaluation hyperparameters (MASTERPLAN.md Sections 2.D & 2.E)
THRESHOLD = 0.5
N_BOOTSTRAP = 1000
CI_LEVEL = 0.95

# Pre-specified 2 x 2 model grid in canonical display order
MODEL_SPECS: list[tuple[str, str, str]] = [
    ("full_13", "logreg", "Full-13 + LogReg"),
    ("full_13", "rf", "Full-13 + RF"),
    ("core_10", "logreg", "Core-10 + LogReg"),
    ("core_10", "rf", "Core-10 + RF"),
]

# External hospital ordering
EXTERNAL_HOSPITAL_KEYS = ["hungarian", "switzerland", "va"]

# Features evaluated for Standardized Mean Difference (continuous + binary)
SMD_FEATURES = [
    "age",
    "sex",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
    "exang",
    "fbs",
]


# ---------------------------------------------------------------------------
# 1. Model Loading & External Evaluation
# ---------------------------------------------------------------------------


def load_frozen_models() -> dict[tuple[str, str], Pipeline]:
    """Load the 4 frozen Cleveland-trained scikit-learn pipelines from disk."""
    models: dict[tuple[str, str], Pipeline] = {}
    for feature_set, model_name, _ in MODEL_SPECS:
        path = MODELS_DIR / f"{feature_set}_{model_name}.joblib"
        if not path.exists():
            raise FileNotFoundError(
                f"Expected frozen model at {path}. Run src/02_train_internal.py first."
            )
        models[(feature_set, model_name)] = joblib.load(path)
    return models


def load_internal_cleveland_rows(cleveland_df: pd.DataFrame) -> list[dict]:
    """Read Cleveland 5-fold CV OOF metrics into the unified schema."""
    internal_path = TABLES_DIR / "internal_cv_metrics.csv"
    internal_df = pd.read_csv(internal_path)

    n_patients = int(len(cleveland_df))
    n_disease = int(cleveland_df["target"].sum())
    n_healthy = n_patients - n_disease

    rows: list[dict] = []
    for feature_set, model_name, model_label in MODEL_SPECS:
        match = internal_df[
            (internal_df["feature_set"] == feature_set)
            & (internal_df["model"] == model_name)
        ]
        if len(match) != 1:
            raise RuntimeError(
                f"Expected 1 Cleveland CV row for {feature_set}/{model_name}, "
                f"found {len(match)}."
            )
        rec = match.iloc[0]

        row: dict[str, object] = {
            "cohort_key": "cleveland_cv",
            "hospital": "Cleveland (5-fold CV)",
            "evaluation_type": "internal_cv",
            "feature_set": feature_set,
            "model": model_name,
            "model_label": model_label,
            "n_patients": n_patients,
            "n_disease": n_disease,
            "n_healthy": n_healthy,
            "threshold": THRESHOLD,
        }
        for metric in METRIC_NAMES:
            row[metric] = float(rec[f"{metric}_oof"])
            row[f"{metric}_ci_low"] = float(rec[f"{metric}_oof_ci_low"])
            row[f"{metric}_ci_high"] = float(rec[f"{metric}_oof_ci_high"])

        obs_prev = float(rec["observed_prevalence_oof"])
        row["calibration_gap"] = float(rec["mean_pred_risk_oof"]) - obs_prev
        row["calibration_gap_ci_low"] = (
            float(rec["mean_pred_risk_oof_ci_low"]) - obs_prev
        )
        row["calibration_gap_ci_high"] = (
            float(rec["mean_pred_risk_oof_ci_high"]) - obs_prev
        )
        rows.append(row)

    return rows


def evaluate_cohort(
    cohort_key: str,
    hospital_label: str,
    evaluation_type: str,
    df: pd.DataFrame,
    models: dict[tuple[str, str], Pipeline],
) -> list[dict]:
    """Evaluate all 4 frozen pipelines on one cohort with stratified bootstrap CIs."""
    y_true = df["target"].to_numpy(dtype=int)
    n_patients = int(len(df))
    n_disease = int(y_true.sum())
    n_healthy = n_patients - n_disease

    rows: list[dict] = []
    for feature_set, model_name, model_label in MODEL_SPECS:
        features, _, _ = get_feature_set(feature_set)
        X = df[features].copy()

        pipe = models[(feature_set, model_name)]
        y_prob = pipe.predict_proba(X)[:, 1]

        boot = bootstrap_metrics(
            y_true=y_true,
            y_prob=y_prob,
            n_bootstrap=N_BOOTSTRAP,
            threshold=THRESHOLD,
            ci_level=CI_LEVEL,
            random_state=RANDOM_STATE,
        )

        row: dict[str, object] = {
            "cohort_key": cohort_key,
            "hospital": hospital_label,
            "evaluation_type": evaluation_type,
            "feature_set": feature_set,
            "model": model_name,
            "model_label": model_label,
            "n_patients": n_patients,
            "n_disease": n_disease,
            "n_healthy": n_healthy,
            "threshold": THRESHOLD,
        }
        for metric in METRIC_NAMES:
            row[metric] = boot[metric]["estimate"]
            row[f"{metric}_ci_low"] = boot[metric]["ci_low"]
            row[f"{metric}_ci_high"] = boot[metric]["ci_high"]

        # Stratified bootstrap preserves observed_prevalence exactly across replicates,
        # so the 95% CI for (mean_pred_risk - observed_prevalence) shifts identically.
        obs_prev = boot["observed_prevalence"]["estimate"]
        row["calibration_gap"] = boot["mean_pred_risk"]["estimate"] - obs_prev
        row["calibration_gap_ci_low"] = boot["mean_pred_risk"]["ci_low"] - obs_prev
        row["calibration_gap_ci_high"] = boot["mean_pred_risk"]["ci_high"] - obs_prev
        rows.append(row)

    return rows


def format_external_metrics_markdown(metrics_df: pd.DataFrame) -> str:
    """Create a readable Markdown table with point estimates and 95% bootstrap CIs."""

    def fmt_ci(row: pd.Series, metric: str) -> str:
        return (
            f"{row[metric]:.3f} "
            f"({row[f'{metric}_ci_low']:.3f}\u2013{row[f'{metric}_ci_high']:.3f})"
        )

    display_rows = []
    for _, row in metrics_df.iterrows():
        cal_gap = float(row["calibration_gap"])
        display_rows.append(
            {
                "Cohort": row["hospital"],
                "N": int(row["n_patients"]),
                "Model": row["model_label"],
                "ROC-AUC (95% CI)": fmt_ci(row, "roc_auc"),
                "PR-AUC (95% CI)": fmt_ci(row, "pr_auc"),
                "Balanced Acc (95% CI)": fmt_ci(row, "balanced_accuracy"),
                "Sensitivity (95% CI)": fmt_ci(row, "sensitivity"),
                "Specificity (95% CI)": fmt_ci(row, "specificity"),
                "Brier Score (95% CI)": fmt_ci(row, "brier_score"),
                "Mean Pred Risk": f"{row['mean_pred_risk']:.3f}",
                "Obs. Prev": f"{row['observed_prevalence']:.3f}",
                "Calib. Gap": f"{cal_gap:+.3f}",
                "Accuracy (Maj. Base)": (
                    f"{row['accuracy']:.3f} ({row['majority_baseline_acc']:.3f})"
                ),
            }
        )

    header = (
        "### Internal (Cleveland 5-Fold CV) & External Hospital Validation Metrics\n\n"
        "- **Protocol:** Frozen Cleveland-trained pipelines (`threshold = 0.50`, no "
        "retraining, no recalibration, impossible zeros `chol == 0` / `trestbps == 0` "
        "recoded to `NaN`).\n"
        "- **Uncertainty:** 1,000-sample stratified bootstrap 95% percentile CIs "
        "(`random_state = 42`).\n"
        "- **Calibration Gap:** `Mean Pred Risk - Observed Prevalence` (negative "
        "values indicate systematic under-prediction of disease risk).\n\n"
    )
    return header + df_to_markdown(pd.DataFrame(display_rows))


# ---------------------------------------------------------------------------
# 2. Shift Diagnostics
# ---------------------------------------------------------------------------


def compute_feature_reliance_table() -> pd.DataFrame:
    """Merge Cleveland Full-13 OOF permutation importance with external missingness."""
    imp_df = pd.read_csv(TABLES_DIR / "feature_importance_cleveland.csv")
    miss_df = pd.read_csv(TABLES_DIR / "missingness_by_hospital.csv")

    full_imp = imp_df[imp_df["feature_set"] == "full_13"].copy()
    logreg_imp = (
        full_imp[full_imp["model"] == "logreg"][
            ["feature", "perm_roc_auc_drop_mean", "perm_roc_auc_drop_sd"]
        ]
        .rename(
            columns={
                "perm_roc_auc_drop_mean": "logreg_perm_roc_auc_drop_mean",
                "perm_roc_auc_drop_sd": "logreg_perm_roc_auc_drop_sd",
            }
        )
        .reset_index(drop=True)
    )
    rf_imp = (
        full_imp[full_imp["model"] == "rf"][
            ["feature", "perm_roc_auc_drop_mean", "perm_roc_auc_drop_sd"]
        ]
        .rename(
            columns={
                "perm_roc_auc_drop_mean": "rf_perm_roc_auc_drop_mean",
                "perm_roc_auc_drop_sd": "rf_perm_roc_auc_drop_sd",
            }
        )
        .reset_index(drop=True)
    )

    miss_clean = miss_df.rename(
        columns={
            "Feature": "feature",
            "Feature Set": "feature_set_group",
            "Cleveland (%)": "cleveland_missing_pct",
            "Hungary (%)": "hungary_missing_pct",
            "Switzerland (%)": "switzerland_missing_pct",
            "Long Beach VA (%)": "va_missing_pct",
            "External Pooled (%)": "external_pooled_missing_pct",
        }
    )

    merged = (
        miss_clean.merge(logreg_imp, on="feature", how="inner")
        .merge(rf_imp, on="feature", how="inner")
        .sort_values("logreg_perm_roc_auc_drop_mean", ascending=False, ignore_index=True)
    )

    ordered_cols = [
        "feature",
        "feature_set_group",
        "logreg_perm_roc_auc_drop_mean",
        "logreg_perm_roc_auc_drop_sd",
        "rf_perm_roc_auc_drop_mean",
        "rf_perm_roc_auc_drop_sd",
        "cleveland_missing_pct",
        "hungary_missing_pct",
        "switzerland_missing_pct",
        "va_missing_pct",
        "external_pooled_missing_pct",
    ]
    return merged[ordered_cols]


def compute_smd(
    ref_series: pd.Series,
    ext_series: pd.Series,
    is_binary: bool,
) -> tuple[int, float, float, int, float, float, float]:
    """Compute Standardized Mean Difference (External minus Cleveland).

    Uses pooled sample SD (`ddof=1`) for continuous covariates and Austin's (2009)
    pooled Bernoulli variance `sqrt((p1*(1-p1) + p0*(1-p0)) / 2)` for binary
    covariates. Returns NaN cleanly if an external feature has <2 observed values
    (e.g., Switzerland serum cholesterol, which is 100% missing after cleaning).
    """
    ref_vals = ref_series.dropna().to_numpy(dtype=float)
    ext_vals = ext_series.dropna().to_numpy(dtype=float)

    n_ref = int(len(ref_vals))
    n_ext = int(len(ext_vals))

    ref_mean = float(np.mean(ref_vals)) if n_ref > 0 else np.nan
    ref_sd = float(np.std(ref_vals, ddof=1)) if n_ref > 1 else np.nan

    if n_ext < 2:
        ext_mean = float(np.mean(ext_vals)) if n_ext == 1 else np.nan
        return n_ref, ref_mean, ref_sd, n_ext, ext_mean, np.nan, np.nan

    ext_mean = float(np.mean(ext_vals))
    ext_sd = float(np.std(ext_vals, ddof=1))

    if is_binary:
        pooled_var = 0.5 * (
            ext_mean * (1.0 - ext_mean) + ref_mean * (1.0 - ref_mean)
        )
    else:
        pooled_var = 0.5 * (ext_sd**2 + ref_sd**2)

    if pooled_var <= 0.0:
        smd = np.nan
    else:
        smd = float((ext_mean - ref_mean) / np.sqrt(pooled_var))

    return n_ref, ref_mean, ref_sd, n_ext, ext_mean, ext_sd, smd


def compute_covariate_smd_table(
    cleveland_df: pd.DataFrame,
    external_cohorts: dict[str, tuple[str, pd.DataFrame]],
) -> pd.DataFrame:
    """Compute Standardized Mean Differences relative to Cleveland for each cohort."""
    rows = []
    for feature in SMD_FEATURES:
        is_binary = feature in BINARY_FEATURES
        feature_type = "binary" if is_binary else "continuous"
        assert is_binary or feature in CONTINUOUS_FEATURES

        for cohort_key, (hospital_label, ext_df) in external_cohorts.items():
            n_ref, ref_mean, ref_sd, n_ext, ext_mean, ext_sd, smd = compute_smd(
                cleveland_df[feature], ext_df[feature], is_binary=is_binary
            )
            rows.append(
                {
                    "feature": feature,
                    "feature_type": feature_type,
                    "cohort_key": cohort_key,
                    "hospital": hospital_label,
                    "cleveland_n": n_ref,
                    "cleveland_mean": ref_mean,
                    "cleveland_sd": ref_sd,
                    "external_n": n_ext,
                    "external_mean": ext_mean,
                    "external_sd": ext_sd,
                    "smd": smd,
                    "abs_smd": abs(smd) if pd.notna(smd) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def compute_chol_zero_sensitivity(
    models: dict[tuple[str, str], Pipeline],
) -> pd.DataFrame:
    """Diagnostic check: impact of leaving impossible zeros uncleaned in Switzerland & VA.

    Strictly a diagnostic sensitivity analysis; the primary protocol ALWAYS recodes
    `chol == 0` and `trestbps == 0` to `NaN` prior to Cleveland-fitted imputation.
    """
    rows = []
    diagnostic_cohorts = [
        ("switzerland", COHORT_FILES["switzerland"]["name"]),
        ("va", COHORT_FILES["va"]["name"]),
    ]

    for cohort_key, hospital_label in diagnostic_cohorts:
        df_cleaned = load_cohort(cohort_key, clean_impossible_zeros=True)
        df_uncleaned = load_cohort(cohort_key, clean_impossible_zeros=False)

        chol_zero_n = int((df_uncleaned["chol"] == 0).sum())
        trestbps_zero_n = int((df_uncleaned["trestbps"] == 0).sum())
        y_true = df_cleaned["target"].to_numpy(dtype=int)

        for feature_set, model_name, model_label in MODEL_SPECS:
            features, _, _ = get_feature_set(feature_set)
            pipe = models[(feature_set, model_name)]

            prob_cleaned = pipe.predict_proba(df_cleaned[features])[:, 1]
            prob_uncleaned = pipe.predict_proba(df_uncleaned[features])[:, 1]

            m_clean = compute_metrics(y_true, prob_cleaned, threshold=THRESHOLD)
            m_raw = compute_metrics(y_true, prob_uncleaned, threshold=THRESHOLD)

            max_abs_prob_diff = float(np.max(np.abs(prob_uncleaned - prob_cleaned)))
            mean_abs_prob_diff = float(np.mean(np.abs(prob_uncleaned - prob_cleaned)))

            rows.append(
                {
                    "hospital": hospital_label,
                    "cohort_key": cohort_key,
                    "n_patients": int(len(df_cleaned)),
                    "chol_zero_n": chol_zero_n,
                    "trestbps_zero_n": trestbps_zero_n,
                    "feature_set": feature_set,
                    "model": model_name,
                    "model_label": model_label,
                    "roc_auc_cleaned": m_clean["roc_auc"],
                    "roc_auc_uncleaned": m_raw["roc_auc"],
                    "delta_roc_auc": m_raw["roc_auc"] - m_clean["roc_auc"],
                    "balanced_acc_cleaned": m_clean["balanced_accuracy"],
                    "balanced_acc_uncleaned": m_raw["balanced_accuracy"],
                    "delta_balanced_acc": (
                        m_raw["balanced_accuracy"] - m_clean["balanced_accuracy"]
                    ),
                    "sensitivity_cleaned": m_clean["sensitivity"],
                    "sensitivity_uncleaned": m_raw["sensitivity"],
                    "specificity_cleaned": m_clean["specificity"],
                    "specificity_uncleaned": m_raw["specificity"],
                    "brier_cleaned": m_clean["brier_score"],
                    "brier_uncleaned": m_raw["brier_score"],
                    "delta_brier": m_raw["brier_score"] - m_clean["brier_score"],
                    "mean_pred_risk_cleaned": m_clean["mean_pred_risk"],
                    "mean_pred_risk_uncleaned": m_raw["mean_pred_risk"],
                    "delta_mean_pred_risk": (
                        m_raw["mean_pred_risk"] - m_clean["mean_pred_risk"]
                    ),
                    "mean_abs_prob_shift": mean_abs_prob_diff,
                    "max_abs_prob_shift": max_abs_prob_diff,
                    "diagnostic_note": (
                        "Diagnostic only (uncleaned zeros vs primary cleaned protocol)"
                    ),
                }
            )

    return pd.DataFrame(rows)



# ---------------------------------------------------------------------------
# 3. Main Orchestration
# ---------------------------------------------------------------------------


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figures.configure_matplotlib_style()

    # 1. Load frozen Cleveland models
    models = load_frozen_models()

    # 2. Load cleaned cohorts (primary protocol: impossible zeros -> NaN)
    cleveland_df = load_cohort("cleveland", clean_impossible_zeros=True)
    external_dfs = {
        key: load_cohort(key, clean_impossible_zeros=True)
        for key in EXTERNAL_HOSPITAL_KEYS
    }
    external_pooled_df = pd.concat(
        [external_dfs[key] for key in EXTERNAL_HOSPITAL_KEYS],
        ignore_index=True,
    )
    assert len(external_pooled_df) == 617, (
        f"Expected 617 pooled external patients, got {len(external_pooled_df)}"
    )

    # 3. Unified evaluation table: Cleveland CV + 3 external hospitals + External Pooled
    all_metric_rows: list[dict] = []
    all_metric_rows.extend(load_internal_cleveland_rows(cleveland_df))

    for key in EXTERNAL_HOSPITAL_KEYS:
        all_metric_rows.extend(
            evaluate_cohort(
                cohort_key=key,
                hospital_label=COHORT_FILES[key]["name"],
                evaluation_type="external_hospital",
                df=external_dfs[key],
                models=models,
            )
        )

    all_metric_rows.extend(
        evaluate_cohort(
            cohort_key="external_pooled",
            hospital_label="External Pooled",
            evaluation_type="external_pooled",
            df=external_pooled_df,
            models=models,
        )
    )

    metrics_df = pd.DataFrame(all_metric_rows)
    metrics_df.to_csv(TABLES_DIR / "external_validation_metrics.csv", index=False)
    md_text = format_external_metrics_markdown(metrics_df)
    (TABLES_DIR / "external_validation_metrics.md").write_text(md_text)

    # 4. Shift Diagnostics
    reliance_df = compute_feature_reliance_table()
    reliance_df.to_csv(
        TABLES_DIR / "shift_diagnostics_feature_reliance.csv", index=False
    )

    smd_cohorts = {
        key: (COHORT_FILES[key]["name"], external_dfs[key])
        for key in EXTERNAL_HOSPITAL_KEYS
    }
    smd_cohorts["external_pooled"] = ("External Pooled", external_pooled_df)
    smd_df = compute_covariate_smd_table(cleveland_df, smd_cohorts)
    smd_df.to_csv(TABLES_DIR / "shift_diagnostics_covariate_smd.csv", index=False)

    chol_sens_df = compute_chol_zero_sensitivity(models)
    chol_sens_df.to_csv(TABLES_DIR / "chol_zero_sensitivity.csv", index=False)

    # 5. Publication-Quality Figures (300 DPI)
    figures.make_fig1_cohort_audit()
    figures.make_fig2_external_performance(metrics_df)
    figures.make_fig3_shift_diagnostics(metrics_df, reliance_df)

    # 6. Concise CLI verification output
    print("=== External Validation & Internal CV Summary ===")
    print(md_text)

    print("=== Top Covariate Shifts (|SMD| >= 0.5 vs. Cleveland) ===")
    large_smd = (
        smd_df[
            (smd_df["cohort_key"] != "external_pooled") & (smd_df["abs_smd"] >= 0.5)
        ]
        .sort_values("abs_smd", ascending=False)
        [["hospital", "feature", "cleveland_mean", "external_mean", "smd"]]
    )
    print(large_smd.to_string(index=False))

    print("\n=== Data-Hygiene Sensitivity Check (Uncleaned Impossible Zeros) ===")
    print(
        chol_sens_df[
            [
                "hospital",
                "model_label",
                "roc_auc_cleaned",
                "roc_auc_uncleaned",
                "delta_roc_auc",
                "balanced_acc_cleaned",
                "balanced_acc_uncleaned",
                "delta_brier",
                "mean_abs_prob_shift",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved tables to:  {TABLES_DIR}")
    print(f"Saved figures to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
