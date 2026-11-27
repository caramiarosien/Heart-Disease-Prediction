> **English translation; the German MASTERPLAN.md is the authoritative version.**

# Masterplan: Cross-Hospital External Validation of Heart Disease Prediction

> **Status:** Pre-specified protocol locked before model training (`2026-11-26`).  
> **Goal:** A scientifically sound external validation of a clinical tabular-data model across four independent hospitals of the UCI Heart Disease Dataset.

---

## 1. Research question & core idea

**Guiding question:** *Does a classic heart disease prediction model trained on patient data from one hospital (Cleveland, $n=303$) generalize to three independent hospitals (Hungary $n=294$, Switzerland $n=123$, Long Beach VA $n=200$) — and which data and hospital differences explain any changes in performance or calibration?*

**Why this approach:**
- Most tutorials train and test exclusively on Cleveland ($n=303$) with all 13 features.
- The public UCI dataset contains three further hospitals that are ignored almost everywhere — and in which several key Cleveland features were rarely recorded or clinical distributions differ strongly.
- Comparing a **tutorial model (`Full-13`)** with a **hospital-portable model (`Core-10`)** across all four sites tests external validity, robustness and calibration under real hospital shift.

---

## 2. Pre-specified experimental protocol (pre-specification)

All of the following decisions are **frozen before the first model run** (no post-hoc tuning on external test data, no metric shopping):

### A. Data & data hygiene
- **Source:** UCI Machine Learning Repository — Heart Disease Dataset (Janosi, Steinbrunn, Pfisterer & Detrano, 1988; 4 files: `processed.cleveland.data`, `processed.hungarian.data`, `processed.switzerland.data`, `processed.va.data`).
- **Outcome (`target`):** binarization of `num`:
  - `0` = no relevant vessel narrowing (`num == 0`)
  - `1` = angiographically confirmed heart disease (`num in {1, 2, 3, 4}`)
- **Missing & impossible values:**
  - `?` → `NaN`
  - **Biologically impossible zeros:** `chol == 0` and `trestbps == 0` → `NaN` (e.g. the Swiss hospital codes missing serum cholesterol as `0` for all 123 patients).
- **Zero-leakage principle:** imputation (median for numeric, mode for categorical features), standardization (`StandardScaler`) and one-hot encoding (`OneHotEncoder(handle_unknown="ignore")`) are fitted in a `scikit-learn` `Pipeline` **exclusively on the respective Cleveland training data**.

### B. Feature sets (core comparison)
1. **`Full-13` (tutorial/standard setup):** all 13 classic features:
   `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`.
2. **`Core-10` (hospital-portable setup):** the 10 more widely recorded clinical features — without the three features `ca`, `thal` and `slope`, which are mostly missing outside Cleveland.

### C. Model families (`random_state = 42`)
Both feature sets are trained with two pre-specified models suited to tabular data (2 × 2 design):
1. **Logistic Regression** (`LogisticRegression(C=1.0, max_iter=1000, random_state=42)`) — interpretable clinical standard, well-calibrated probabilities.
2. **Random Forest** (`RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=5, random_state=42)`) — non-linear comparison model to examine overfitting vs. generalization.

### D. Validation design
1. **Internal validation (Cleveland, $n=303$):** stratified 5-fold cross-validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), so that every Cleveland patient is scored out-of-fold exactly once.
2. **External validation (Hungary, Switzerland, Long Beach VA):** refit of the identical pipelines on all of Cleveland ($n=303$), then unchanged evaluation (no retraining and no threshold adjustment, fixed threshold $0.5$) on the three external hospitals.
3. **Confidence intervals:** 1,000-fold stratified bootstrap resampling (95% percentile CI) for all external metrics.

### E. Metrics
- **Primary (discrimination, prevalence-independent):** `ROC-AUC`
- **Secondary (decision quality at the 0.5 threshold):** `Balanced Accuracy`, `Sensitivity (Recall)`, `Specificity`, `PR-AUC`
- **Calibration:** `Brier Score` and comparison of *mean predicted probability vs. observed disease prevalence*
- **Context:** `Accuracy` only next to the **majority-class baseline**, to make the prevalence effect visible (especially Switzerland, ~93% diseased).

---

## 3. Cause analysis (shift diagnostics)

1. **Missingness shift:** missing rates per feature and hospital (`?` and biologically impossible `0` values documented separately).
2. **Covariate shift:** distribution differences in age, sex, chest pain type (`cp`), resting blood pressure, cholesterol, maximum heart rate (`thalach`) and `oldpeak`.
3. **Prevalence & calibration shift:** disease proportion (36%–93%) vs. average predicted risk of the Cleveland models.
4. **Feature dependence:** comparison of the most important predictors in Cleveland with their external availability.

---

## 4. Repository structure & deliverables

```text
Heart-Disease-Prediction/
├── MASTERPLAN.md
├── README.md
├── requirements.txt
├── data/
│   └── raw/                          # 4 UCI hospital files + source note
├── src/
│   ├── common.py                     # Shared schema, feature sets & loader
│   ├── metrics.py                    # Unified metrics & bootstrap CIs
│   ├── 01_audit_data.py              # Data download/audit, missingness & cohort tables
│   ├── 02_train_internal.py          # 5-fold CV on Cleveland, feature importance, final pipelines
│   └── 03_evaluate_external.py       # External evaluation (bootstrap CIs), shift diagnostics, 3 figures
├── results/
│   ├── models/                       # Frozen Cleveland pipelines (.joblib)
│   ├── tables/                       # Reproducible CSV/MD result tables
│   └── figures/
│       ├── fig1_cohort_audit.png
│       ├── fig2_external_performance.png
│       └── fig3_shift_diagnostics.png
└── report/
    └── report.md                     # 1–2 page English results report
```

---

## 5. Implementation plan

| Step | Content | Status |
| --- | --- | --- |
| **Step 0** | Freeze protocol as `MASTERPLAN.md`, create `README.md` + `requirements.txt`, push to GitHub | Done |
| **Step 1** | Load UCI raw data & `src/01_audit_data.py` (cohort & missingness audit, `?` and `0` analysis) | Done |
| **Step 2** | `src/02_train_internal.py` (5-fold CV on Cleveland for `Full-13` & `Core-10` × `LogReg` & `RF`, feature importance, save final models) | Done |
| **Step 3** | `src/03_evaluate_external.py` (external validation with 95% bootstrap CIs, shift diagnostics, 3 publication-ready figures) | Done |
| **Step 4** | English 1–2 page report (`report/report.md`), final `README.md` update & end-to-end verification | Done |
| **Step 5** | Independent devil's-advocate review & final corrections | Done |

---

## 6. Deviations and post-hoc additions (Milestone 5, 27 Nov 2026)

Sections 1–4 remain as the pre-specified protocol. This section records what deviates from it or was added later. Everything listed here is **post hoc and exploratory**.

### A. Timing of the pre-specification
- The protocol was written after a descriptive look at all four files (case counts, prevalence, missing rates) and **before the first model fit**, and recorded in commit `f9638ce`.
- `Core-10` is defined by feature availability. This would also be known in advance when deploying in a new hospital.
- Sections 1–3 are unchanged since `f9638ce`. In section 4 (repository structure), only the file names `common.py` and `metrics.py` were added, and "CSV/JSON/MD" became "CSV/MD".

### B. Deviation: `cp` in the covariate-shift table
- Section 3.2 names chest pain type (`cp`), but the pre-planned SMD table did not include it.
- Added in `results/tables/posthoc_cp_shift.csv`: share asymptomatic (`cp = 4`) Cleveland 47.5%, Hungary 41.8%, Switzerland 79.7%, Long Beach VA 65.5%; SMD versus Cleveland −0.115 (Hungary), 0.709 (Switzerland), 0.369 (VA).

### C. Post-hoc analyses (`src/04_posthoc_checks.py`, results in `results/tables/posthoc_*.csv`)
1. **Paired ΔAUC** (`Core-10` minus `Full-13`) per model and site, on the same bootstrap samples as the main CIs (`posthoc_delta_auc.csv`).
2. **Calibration intercept and slope** (intercept with slope fixed at 1; positive intercept = under-prediction) (`posthoc_calibration.csv`).
3. **Masking experiment:** `Full-13` in the Cleveland CV, with `ca`, `thal` and `slope` set to missing in the validation fold (`posthoc_masking.csv`).
4. **Exact Clopper-Pearson CIs** for sensitivity and specificity at the 0.5 threshold (`posthoc_clopper_pearson.csv`).
5. **`cp` distribution** per hospital (see B; `posthoc_cp_shift.csv`).

### D. Note on PR-AUC
- Section 2.E lists `PR-AUC` among the metrics at the 0.5 threshold. In fact, PR-AUC is threshold-free and depends strongly on prevalence. In Switzerland (93.5% diseased), a value around 0.97 is therefore almost trivial.

### E. Correction to the motivation (section 1)
- The statement that the three further hospitals are "ignored almost everywhere" is too strong. Detrano et al. (1989, *Am J Cardiol* 64:304–310) already applied a Cleveland-derived algorithm in Budapest, Zurich/Basel and Long Beach. What is accurate: most tutorials use only Cleveland. The project revisits Detrano's question of transportability with current reporting standards.

### F. Reproducibility
- `requirements.txt` pins exact versions (tested with Python 3.12); `run_all.sh` runs steps 01–04 in order.
- On a given machine the analysis is deterministic. All reported (rounded) numbers were identical on the machines tested.
- Raw CSVs can differ between machines from about the 13th decimal place (about 3e-13), because the floating-point libraries differ. The earlier statement "verified bit-identical" is therefore withdrawn.
- Figure generation was moved out of `03_evaluate_external.py` into `src/figures.py`; the analysis itself is unchanged.
