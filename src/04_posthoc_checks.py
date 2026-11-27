"""Step 4: Post-hoc checks.

Post-hoc, exploratory checks added after an independent review (Milestone 5).
Not part of the pre-specified protocol in MASTERPLAN.md.

Five checks, one CSV each in `results/tables/posthoc_*.csv`:
a) Paired difference in ROC-AUC, Core-10 minus Full-13, per estimator and site.
b) Calibration intercept (calibration-in-the-large) and calibration slope.
c) Masking experiment: Full-13 on Cleveland with ca, thal and slope hidden.
d) Exact Clopper-Pearson 95% CIs for sensitivity and specificity at 0.5.
e) Chest-pain type (cp) mix per hospital and SMD of asymptomatic cp (= 4).

The models, loaders, feature sets and bootstrap settings are reused from
common.py, metrics.py, 02_train_internal.py and 03_evaluate_external.py.
"""

from __future__ import annotations

import importlib

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import COHORT_FILES, EXCLUDED_PORTABILITY_FEATURES, MODELS_DIR, RANDOM_STATE
from common import TABLES_DIR, get_feature_set, load_cohort
from metrics import compute_metrics

# File names start with a digit, so they cannot be imported with a plain `import`
train = importlib.import_module("02_train_internal")
evaluate = importlib.import_module("03_evaluate_external")

N_BOOTSTRAP = train.N_BOOTSTRAP  # 1000, same as the pre-specified analysis
THRESHOLD = train.THRESHOLD  # 0.5
MODEL_SPECS = evaluate.MODEL_SPECS  # (feature_set, model, label) for the 2 x 2 grid


def load_or_refit_models() -> dict[tuple[str, str], object]:
    """Load the 4 frozen Cleveland pipelines; refit them exactly as 02 does if missing."""
    cleveland = load_cohort("cleveland")
    models = {}
    for feature_set, model_name, _ in MODEL_SPECS:
        path = MODELS_DIR / f"{feature_set}_{model_name}.joblib"
        if path.exists():
            models[(feature_set, model_name)] = joblib.load(path)
        else:
            features, _, _ = get_feature_set(feature_set)
            pipe = train.build_pipeline(feature_set, model_name)
            pipe.fit(cleveland[features], cleveland["target"])
            models[(feature_set, model_name)] = pipe
    return models


def site_predictions(models) -> dict[str, tuple[str, np.ndarray, dict]]:
    """Return {site_key: (label, y_true, {(feature_set, model): predicted risk})}.

    Cleveland uses the committed out-of-fold predictions from 02. The external
    sites use the frozen models, exactly as 03 does.
    """
    oof = pd.read_csv(TABLES_DIR / "internal_cv_oof_predictions.csv")
    sites = {
        "cleveland_cv": (
            "Cleveland (5-fold CV)",
            oof["target"].to_numpy(dtype=int),
            {(fs, m): oof[f"{fs}_{m}"].to_numpy() for fs, m, _ in MODEL_SPECS},
        )
    }
    external = {key: load_cohort(key) for key in evaluate.EXTERNAL_HOSPITAL_KEYS}
    external["external_pooled"] = pd.concat(external.values(), ignore_index=True)
    for key, df in external.items():
        label = COHORT_FILES[key]["name"] if key in COHORT_FILES else "External Pooled"
        probs = {}
        for fs, m, _ in MODEL_SPECS:
            features, _, _ = get_feature_set(fs)
            probs[(fs, m)] = models[(fs, m)].predict_proba(df[features])[:, 1]
        sites[key] = (label, df["target"].to_numpy(dtype=int), probs)
    return sites


def bootstrap_indices(y: np.ndarray) -> list[np.ndarray]:
    """Stratified bootstrap resamples, drawn in exactly the same way as metrics.py.

    Positives and negatives are resampled separately (keeping both class counts
    fixed), 1000 times, with seed 42. Because metrics.py draws in the same order
    from the same seed, these are the same resamples behind the published CIs.
    """
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    rng = np.random.default_rng(RANDOM_STATE)
    samples = []
    for _ in range(N_BOOTSTRAP):
        sampled_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        sampled_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        samples.append(np.concatenate([sampled_pos, sampled_neg]))
    return samples


def percentile_ci(values: list[float]) -> tuple[float, float]:
    """95% percentile interval of bootstrap values."""
    low, high = np.percentile(np.asarray(values, dtype=float), [2.5, 97.5])
    return float(low), float(high)


# --- a) Paired Delta AUC (Core-10 minus Full-13) ---
def paired_delta_auc(sites) -> pd.DataFrame:
    rows = []
    for site_key, (label, y, probs) in sites.items():
        samples = bootstrap_indices(y)
        for model_name in ["logreg", "rf"]:
            p_full = probs[("full_13", model_name)]
            p_core = probs[("core_10", model_name)]
            delta = roc_auc_score(y, p_core) - roc_auc_score(y, p_full)
            # Paired: both models are scored on the same resampled patients
            boot = [
                roc_auc_score(y[idx], p_core[idx]) - roc_auc_score(y[idx], p_full[idx])
                for idx in samples
            ]
            low, high = percentile_ci(boot)
            rows.append({
                "site": label, "site_key": site_key, "model": model_name,
                "auc_full_13": roc_auc_score(y, p_full),
                "auc_core_10": roc_auc_score(y, p_core),
                "delta_auc_core_minus_full": delta,
                "ci_low": low, "ci_high": high,
                "ci_excludes_zero": bool(low > 0 or high < 0),
            })
    return pd.DataFrame(rows)


# --- b) Calibration intercept and slope ---
def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_slope(y: np.ndarray, lp: np.ndarray) -> float:
    """Slope from an unpenalized logistic regression of y on logit(p)."""
    fit = LogisticRegression(penalty=None, max_iter=1000).fit(lp.reshape(-1, 1), y)
    return float(fit.coef_[0, 0])


def calibration_in_the_large(y: np.ndarray, lp: np.ndarray) -> float:
    """Intercept `a` of the model logit P(y=1) = a + logit(p), slope fixed at 1.

    logit(p) is an "offset": a fixed term with coefficient 1. Only `a` is
    estimated, by maximum likelihood. This is a 1-D problem, solved with Newton
    steps: the first derivative of the log-likelihood is sum(y - q) and the
    second is -sum(q * (1 - q)), where q = sigmoid(a + logit(p)).
    a = 0 means the average risk is right; a < 0 means the model over-predicts,
    a > 0 means it under-predicts.
    """
    a = 0.0
    for _ in range(50):
        q = 1.0 / (1.0 + np.exp(-(a + lp)))
        step = np.sum(y - q) / np.sum(q * (1 - q))
        a += step
        if abs(step) < 1e-10:
            break
    return float(a)


def calibration_table(sites) -> pd.DataFrame:
    rows = []
    for site_key, (label, y, probs) in sites.items():
        samples = bootstrap_indices(y)
        n_neg = int((y == 0).sum())
        for fs, m, model_label in MODEL_SPECS:
            lp = logit(probs[(fs, m)])
            boot_a = [calibration_in_the_large(y[idx], lp[idx]) for idx in samples]
            boot_b = [calibration_slope(y[idx], lp[idx]) for idx in samples]
            a_low, a_high = percentile_ci(boot_a)
            b_low, b_high = percentile_ci(boot_b)
            rows.append({
                "site": label, "site_key": site_key, "model_label": model_label,
                "n_patients": len(y), "n_non_diseased": n_neg,
                "citl_intercept": calibration_in_the_large(y, lp),
                "citl_ci_low": a_low, "citl_ci_high": a_high,
                "calibration_slope": calibration_slope(y, lp),
                "slope_ci_low": b_low, "slope_ci_high": b_high,
                # Flag sites where the negative class is too small to trust (Switzerland)
                "caution": f"only {n_neg} non-diseased patients" if n_neg < 20 else "",
            })
    return pd.DataFrame(rows)


# --- c) Masking experiment on Cleveland (within the 5-fold CV) ---
def masking_experiment() -> pd.DataFrame:
    cleveland = load_cohort("cleveland")
    features, _, _ = get_feature_set("full_13")
    X = cleveland[features]
    y = cleveland["target"].to_numpy(dtype=int)
    cv = StratifiedKFold(n_splits=train.N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    rows = []
    for model_name in ["logreg", "rf"]:
        as_is = np.full(len(y), np.nan)
        masked = np.full(len(y), np.nan)
        for train_idx, val_idx in cv.split(X, y):
            pipe = train.build_pipeline("full_13", model_name)
            pipe.fit(X.iloc[train_idx], y[train_idx])
            X_val = X.iloc[val_idx]
            as_is[val_idx] = pipe.predict_proba(X_val)[:, 1]
            # Hide ca, thal and slope, as if this patient came from a hospital that
            # did not record them. The pipeline then fills in the training-fold
            # median (ca) or most frequent value (thal, slope).
            X_masked = X_val.copy()
            X_masked[EXCLUDED_PORTABILITY_FEATURES] = np.nan
            masked[val_idx] = pipe.predict_proba(X_masked)[:, 1]

        # Sanity check: the unmasked predictions must match the committed OOF file
        committed = pd.read_csv(TABLES_DIR / "internal_cv_oof_predictions.csv")
        assert np.allclose(as_is, committed[f"full_13_{model_name}"], atol=1e-9)

        for version, probs in [("as_is", as_is), ("ca_thal_slope_masked", masked)]:
            m = compute_metrics(y, probs, threshold=THRESHOLD)
            rows.append({
                "model": model_name, "version": version,
                "mean_pred_risk": m["mean_pred_risk"],
                "observed_prevalence": m["observed_prevalence"],
                "sensitivity": m["sensitivity"], "specificity": m["specificity"],
                "roc_auc": m["roc_auc"],
            })
    return pd.DataFrame(rows)


# --- d) Exact Clopper-Pearson CIs for sensitivity and specificity ---
def clopper_pearson(successes: int, n: int) -> tuple[float, float]:
    """Exact 95% binomial CI from the beta distribution (Clopper & Pearson, 1934)."""
    low = 0.0 if successes == 0 else beta.ppf(0.025, successes, n - successes + 1)
    high = 1.0 if successes == n else beta.ppf(0.975, successes + 1, n - successes)
    return float(low), float(high)


def clopper_pearson_table(sites) -> pd.DataFrame:
    rows = []
    for site_key, (label, y, probs) in sites.items():
        if site_key == "cleveland_cv":
            continue  # external sites only
        for fs, m, model_label in MODEL_SPECS:
            pred = (probs[(fs, m)] >= THRESHOLD).astype(int)
            for metric, cls in [("sensitivity", 1), ("specificity", 0)]:
                n = int((y == cls).sum())
                correct = int(((y == cls) & (pred == cls)).sum())
                low, high = clopper_pearson(correct, n)
                rows.append({
                    "site": label, "model_label": model_label, "metric": metric,
                    "correct": correct, "n": n, "estimate": correct / n,
                    "ci_low": low, "ci_high": high,
                })
    return pd.DataFrame(rows)


# --- e) Chest-pain type (cp) shift ---
def cp_shift_table() -> pd.DataFrame:
    cohorts = {key: load_cohort(key) for key in COHORT_FILES}
    external = [cohorts[key] for key in evaluate.EXTERNAL_HOSPITAL_KEYS]
    named = [(COHORT_FILES[key]["name"], df) for key, df in cohorts.items()]
    named.append(("External Pooled", pd.concat(external, ignore_index=True)))
    cleveland_cp4 = (cohorts["cleveland"]["cp"] == 4).astype(float)

    rows = []
    for label, df in named:
        row = {"hospital": label, "n": len(df), "cp_missing": int(df["cp"].isna().sum())}
        for code in [1, 2, 3, 4]:
            row[f"cp{code}_pct"] = 100.0 * float((df["cp"] == code).mean())
        # Same binary SMD as the pre-specified covariate table in 03 (Austin 2009)
        smd = evaluate.compute_smd(cleveland_cp4, (df["cp"] == 4).astype(float), is_binary=True)[-1]
        row["smd_cp4_vs_cleveland"] = smd
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    models = load_or_refit_models()
    sites = site_predictions(models)

    tables = {
        "posthoc_delta_auc": paired_delta_auc(sites),
        "posthoc_calibration": calibration_table(sites),
        "posthoc_masking": masking_experiment(),
        "posthoc_clopper_pearson": clopper_pearson_table(sites),
        "posthoc_cp_shift": cp_shift_table(),
    }
    print("=== Post-hoc, exploratory checks (not pre-specified) ===")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for name, df in tables.items():
            df.to_csv(TABLES_DIR / f"{name}.csv", index=False)
            print(f"\n--- {name}.csv ---")
            print(df.drop(columns=["site_key"], errors="ignore").round(3).to_string(index=False))
    print(f"\nSaved post-hoc tables to: {TABLES_DIR}")


if __name__ == "__main__":
    main()
