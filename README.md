# Cross-Hospital External Validation of Heart Disease Prediction

**Interactive results page:** https://caramiarosien.github.io/Heart-Disease-Prediction/

I trained heart disease models on one hospital (Cleveland, 303 patients) and tested them unchanged on three others (Hungary, Switzerland, Long Beach VA). The models still ranked patients well in Hungary but less well in Switzerland and VA, and the standard 13-feature models underestimated risk at all three. Dropping three tests that the other hospitals rarely recorded changed ranking little; it mainly raised predicted risk, which traded specificity for sensitivity.

![Shift diagnostics](results/figures/fig3_shift_diagnostics.png)

*Left: `ca` and `thal`, among the most important tests in Cleveland, and `slope` (moderate importance) are mostly missing elsewhere (orange). Right: mean predicted risk (markers, 95% CI) against observed prevalence (black bars) per hospital.*

## What I found

- **Inside Cleveland, the full 13-feature model ranks patients better.** ROC-AUC 0.911–0.913 for `Full-13` vs. 0.867–0.878 for `Core-10` (without `ca`, `thal`, `slope`); the paired CIs exclude 0.
- **At the other hospitals, both feature sets rank patients about equally well.** ROC-AUC is 0.878–0.898 in Hungary, 0.746–0.786 in Switzerland and 0.698–0.743 in VA. Only one of six paired differences has a CI excluding 0: VA logistic regression, +0.041 (0.009 to 0.075) for `Core-10`.
- **The 13-feature models underestimate risk outside Cleveland.** In VA, `Full-13` logistic regression predicts a mean risk of 0.443 where 0.745 of patients have disease. Hiding `ca`, `thal` and `slope` inside Cleveland lowers mean predicted risk from 0.461 to 0.304. This is consistent with the pipeline filling in low-risk Cleveland values for missing tests.
- **`Core-10` trades specificity for sensitivity.** In VA (logistic regression), sensitivity rises from 0.510 to 0.852 and specificity falls from 0.784 to 0.451. With similar ROC-AUC, this reflects a shift in mean predicted risk across the fixed 0.5 threshold, not better ranking.
- **Switzerland says little about specificity or calibration.** Only 8 of 123 patients are non-diseased. `Full-13` logistic regression specificity is 7/8 = 0.875 (exact 95% CI 0.473–0.997). Calling everyone diseased gives 93.5% accuracy, more than any model.

The full write-up is in [`report/report.md`](report/report.md) (about 2 pages).

---

## Background

Most tutorials on the [UCI Heart Disease data](https://archive.ics.uci.edu/dataset/45/heart+disease) use only the 303 Cleveland patients. The archive holds three more sites with the same 13 features. Detrano et al. (1989) already applied a Cleveland-derived algorithm to patients from Budapest, Zurich/Basel and Long Beach. This project revisits that transportability question with modern reporting: paired model comparisons, calibration intercept and slope, and a missingness audit.

## Project status

- [x] **Step 0:** Protocol written and committed in [`MASTERPLAN.md`](MASTERPLAN.md) (German; English translation in [`MASTERPLAN_EN.md`](MASTERPLAN_EN.md))
- [x] **Step 1:** Four-hospital cohort and missingness audit ([`src/01_audit_data.py`](src/01_audit_data.py))
- [x] **Step 2:** Internal 5-fold CV and final model training on Cleveland ([`src/02_train_internal.py`](src/02_train_internal.py))
- [x] **Step 3:** External validation and shift diagnostics ([`src/03_evaluate_external.py`](src/03_evaluate_external.py), figures in [`src/figures.py`](src/figures.py))
- [x] **Step 4:** Technical report ([`report/report.md`](report/report.md))
- [x] **Step 5:** Independent review and corrections, including post-hoc checks ([`src/04_posthoc_checks.py`](src/04_posthoc_checks.py))

## Pre-specified design

The protocol was written after a descriptive look at all four files (counts, prevalence, missingness) and before any model was fitted. It was committed in `f9638ce`. `Core-10` is defined by feature availability, which would be known at deployment. Deviations and post-hoc additions are listed in section 6 of the protocol.

- **Outcome:** angiographic heart disease (`num > 0`) vs. none (`num == 0`).
- **Data hygiene:** `?` and impossible zeros (`chol == 0`, `trestbps == 0`) are coded as missing. Imputation, scaling and one-hot encoding are fitted on Cleveland training data only, inside a `scikit-learn` `Pipeline`.
- **2 × 2 design:** `Full-13` (all 13 features) vs. `Core-10` (without `ca`, `thal`, `slope`), each with L2 logistic regression and a depth-limited random forest (`random_state=42`).
- **Evaluation:** models refitted on all of Cleveland and applied unchanged (fixed threshold 0.5, no recalibration). ROC-AUC is primary; also balanced accuracy, sensitivity, specificity, PR-AUC, Brier score, mean predicted risk vs. observed prevalence, and accuracy next to the majority-class baseline. 95% CIs come from a 1000× outcome-stratified bootstrap.

## Figures

**Figure 1. Missingness and prevalence by hospital.** (A) Share of missing values per feature after recoding `?` and impossible zeros; the `Full-13`-only features are below the orange line. (B) Observed prevalence (grey bars) against Cleveland's training prevalence (dashed line).

![Cohort audit](results/figures/fig1_cohort_audit.png)

**Figure 2. Internal vs. external performance.** (A) ROC-AUC and (B) balanced accuracy at 0.5, with 95% bootstrap CIs, per model and hospital. Markers are dodged within a hospital; hospitals are not joined.

![External performance](results/figures/fig2_external_performance.png)

## Results

<details>
<summary>Full results table (internal CV and the three external hospitals)</summary>

Frozen Cleveland-trained pipelines, threshold 0.50, 1000× outcome-stratified bootstrap 95% CIs. External Pooled rows are descriptive only: the pool is 48% Hungary.

| Cohort | N | Model | ROC-AUC (95% CI) | Balanced Acc (95% CI) | Sensitivity (95% CI) | Specificity (95% CI) | Brier Score (95% CI) | Mean Pred vs Obs Prev (Gap) | Accuracy (Maj. Base) |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |
| Cleveland (5-fold CV) | 303 | Full-13 + LogReg | 0.911 (0.876–0.940) | 0.844 (0.802–0.881) | 0.791 (0.727–0.856) | 0.896 (0.848–0.939) | 0.116 (0.093–0.140) | 0.461 vs 0.459 (+0.002) | 0.848 (0.541) |
| Cleveland (5-fold CV) | 303 | Full-13 + RF | 0.913 (0.880–0.941) | 0.837 (0.793–0.877) | 0.777 (0.705–0.842) | 0.896 (0.848–0.939) | 0.124 (0.107–0.142) | 0.457 vs 0.459 (-0.002) | 0.842 (0.541) |
| Cleveland (5-fold CV) | 303 | Core-10 + LogReg | 0.878 (0.839–0.914) | 0.788 (0.739–0.833) | 0.734 (0.662–0.806) | 0.841 (0.787–0.896) | 0.140 (0.117–0.166) | 0.459 vs 0.459 (+0.000) | 0.792 (0.541) |
| Cleveland (5-fold CV) | 303 | Core-10 + RF | 0.867 (0.825–0.905) | 0.762 (0.710–0.807) | 0.712 (0.640–0.777) | 0.811 (0.744–0.872) | 0.151 (0.133–0.170) | 0.460 vs 0.459 (+0.001) | 0.766 (0.541) |
| Hungary | 294 | Full-13 + LogReg | 0.885 (0.844–0.925) | 0.798 (0.751–0.847) | 0.660 (0.566–0.746) | 0.936 (0.899–0.968) | 0.127 (0.102–0.150) | 0.299 vs 0.361 (-0.062) | 0.837 (0.639) |
| Hungary | 294 | Full-13 + RF | 0.898 (0.856–0.935) | 0.760 (0.712–0.808) | 0.557 (0.462–0.651) | 0.963 (0.931–0.984) | 0.139 (0.122–0.156) | 0.289 vs 0.361 (-0.071) | 0.816 (0.639) |
| Hungary | 294 | Core-10 + LogReg | 0.878 (0.834–0.921) | 0.806 (0.760–0.857) | 0.783 (0.708–0.868) | 0.830 (0.777–0.878) | 0.134 (0.108–0.159) | 0.425 vs 0.361 (+0.064) | 0.813 (0.639) |
| Hungary | 294 | Core-10 + RF | 0.889 (0.846–0.928) | 0.815 (0.768–0.864) | 0.736 (0.651–0.821) | 0.894 (0.851–0.936) | 0.132 (0.113–0.152) | 0.419 vs 0.361 (+0.058) | 0.837 (0.639) |
| Switzerland | 123 | Full-13 + LogReg | 0.746 (0.555–0.904) | 0.724 (0.591–0.822) | 0.574 (0.487–0.661) | 0.875 (0.625–1.000) | 0.263 (0.217–0.314) | 0.550 vs 0.935 (-0.385) | 0.593 (0.935) |
| Switzerland | 123 | Full-13 + RF | 0.774 (0.590–0.938) | 0.627 (0.457–0.770) | 0.504 (0.409–0.600) | 0.750 (0.375–1.000) | 0.265 (0.232–0.301) | 0.501 vs 0.935 (-0.434) | 0.520 (0.935) |
| Switzerland | 123 | Core-10 + LogReg | 0.752 (0.585–0.889) | 0.637 (0.445–0.820) | 0.774 (0.696–0.844) | 0.500 (0.125–0.875) | 0.159 (0.119–0.202) | 0.700 vs 0.935 (-0.235) | 0.756 (0.935) |
| Switzerland | 123 | Core-10 + RF | 0.786 (0.553–0.955) | 0.723 (0.548–0.865) | 0.696 (0.609–0.774) | 0.750 (0.375–1.000) | 0.178 (0.153–0.205) | 0.603 vs 0.935 (-0.332) | 0.699 (0.935) |
| Long Beach VA | 200 | Full-13 + LogReg | 0.698 (0.614–0.776) | 0.647 (0.578–0.714) | 0.510 (0.436–0.591) | 0.784 (0.667–0.902) | 0.297 (0.259–0.338) | 0.443 vs 0.745 (-0.302) | 0.580 (0.745) |
| Long Beach VA | 200 | Full-13 + RF | 0.729 (0.647–0.806) | 0.666 (0.604–0.726) | 0.470 (0.396–0.550) | 0.863 (0.765–0.941) | 0.276 (0.252–0.303) | 0.423 vs 0.745 (-0.322) | 0.570 (0.745) |
| Long Beach VA | 200 | Core-10 + LogReg | 0.739 (0.655–0.814) | 0.652 (0.580–0.721) | 0.852 (0.792–0.906) | 0.451 (0.314–0.588) | 0.172 (0.143–0.202) | 0.714 vs 0.745 (-0.031) | 0.750 (0.745) |
| Long Beach VA | 200 | Core-10 + RF | 0.743 (0.665–0.816) | 0.670 (0.589–0.742) | 0.792 (0.725–0.859) | 0.549 (0.412–0.686) | 0.183 (0.160–0.208) | 0.615 vs 0.745 (-0.130) | 0.730 (0.745) |
| External Pooled (descriptive) | 617 | Full-13 + LogReg | 0.843 (0.812–0.873) | 0.738 (0.710–0.770) | 0.573 (0.524–0.624) | 0.903 (0.866–0.939) | 0.209 (0.188–0.229) | 0.396 vs 0.600 (-0.204) | 0.705 (0.600) |
| External Pooled (descriptive) | 617 | Full-13 + RF | 0.869 (0.839–0.897) | 0.720 (0.693–0.749) | 0.505 (0.457–0.554) | 0.935 (0.903–0.964) | 0.208 (0.195–0.223) | 0.375 vs 0.600 (-0.225) | 0.677 (0.600) |
| External Pooled (descriptive) | 617 | Core-10 + LogReg | 0.855 (0.824–0.885) | 0.774 (0.742–0.808) | 0.808 (0.768–0.849) | 0.741 (0.688–0.794) | 0.151 (0.132–0.169) | 0.573 vs 0.600 (-0.026) | 0.781 (0.600) |
| External Pooled (descriptive) | 617 | Core-10 + RF | 0.861 (0.831–0.892) | 0.782 (0.751–0.812) | 0.746 (0.705–0.789) | 0.818 (0.769–0.862) | 0.158 (0.143–0.170) | 0.519 vs 0.600 (-0.081) | 0.775 (0.600) |

Brier score depends on prevalence, so compare it within a hospital, not across hospitals. The source is [`results/tables/external_validation_metrics.csv`](results/tables/external_validation_metrics.csv); PR-AUC, covariate shift, feature reliance and the `chol == 0` sensitivity check are in the same folder.

</details>

## Post-hoc checks (added after independent review)

These were not pre-specified and are exploratory. Details and tables are in section 4 of the [report](report/report.md).

- **Paired ΔAUC (`Core-10` minus `Full-13`):** CIs exclude 0 inside Cleveland (−0.032 LR, −0.046 RF) and for VA LR (+0.041). All other external differences have CIs including 0.
- **Calibration intercept and slope:** `Full-13` logistic regression under-predicts at all external hospitals (intercept 0.53 in Hungary, 2.04 in VA, 3.53 in Switzerland). `Core-10` logistic regression has intercept 0.24 in VA (CI −0.01 to 0.48) and over-predicts in Hungary (−0.53). Random forest slopes are above 1 even inside Cleveland (1.46–1.64), so its predictions are compressed toward the middle.
- **Masking test:** hiding `ca`, `thal` and `slope` in the Cleveland validation folds lowers logistic regression mean predicted risk from 0.461 to 0.304 and sensitivity from 0.791 to 0.496, while specificity rises from 0.896 to 0.945. This supports the imputation explanation but does not prove it.
- **Exact CIs:** Clopper-Pearson intervals for sensitivity and specificity, mainly for the 8 non-diseased Swiss patients.
- **Chest-pain type:** asymptomatic share is 47.5% in Cleveland, 41.8% in Hungary, 79.7% in Switzerland and 65.5% in VA. This was listed in the protocol but missing from the original shift table.

## Limitations

- The outcome-stratified bootstrap fixes observed prevalence, which makes CIs for Brier, accuracy, PR-AUC, the calibration gap and the calibration intercept too narrow. CIs also ignore training variability (n=303), and internal CV CIs resample out-of-fold predictions without refitting.
- Switzerland has only 8 non-diseased patients, so its specificity and calibration are uninformative. Its PR-AUC (about 0.97) is high mainly because prevalence is 93.5%.
- Single imputation ignores imputation uncertainty. `Core-10` still imputes Cleveland values, e.g. `chol` for all Swiss patients and 26.5%–28.5% of several features in VA.
- These are 1980s angiography referral cohorts, mostly men.

## Reproduction

Requires Python 3.12 (noted at the top of `requirements.txt`; versions are pinned exactly).

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && ./run_all.sh
```

`run_all.sh` runs four steps in order. Steps 01–03 are the pre-specified analysis: audit, internal CV and training, external validation with figures. Step 04 (`src/04_posthoc_checks.py`) adds the post-hoc checks and writes `results/tables/posthoc_*.csv`.

The pipeline is deterministic on a given machine. All reported (rounded) numbers were identical on the machines tested. Raw CSV values can differ between machines from about the 13th decimal place (about 3e-13), because floating-point maths libraries differ.

## Repository structure

```text
Heart-Disease-Prediction/
├── MASTERPLAN.md                 # Protocol (German, authoritative), incl. section 6 on deviations
├── MASTERPLAN_EN.md              # English translation of the protocol
├── README.md
├── LICENSE                       # MIT licence for the code
├── requirements.txt              # Exact package versions (Python 3.12)
├── run_all.sh                    # Runs steps 01-04 in order
├── data/raw/                     # UCI files for the four hospitals + provenance
├── src/
│   ├── common.py                 # Shared schema, feature sets and cohort loader
│   ├── metrics.py                # Metrics and stratified bootstrap CIs
│   ├── 01_audit_data.py          # Cohort, missingness, impossible-zero and covariate audit
│   ├── 02_train_internal.py      # Internal 5-fold CV and final Cleveland models
│   ├── 03_evaluate_external.py   # External validation and shift diagnostics
│   ├── figures.py                # The three figures
│   └── 04_posthoc_checks.py      # Post-hoc checks (not pre-specified)
├── results/
│   ├── models/                   # Frozen Cleveland pipelines (gitignored)
│   ├── tables/                   # CSV/Markdown tables, incl. posthoc_*.csv
│   └── figures/                  # Figures 1-3 (300 DPI)
└── report/
    └── report.md                 # About 2-page technical report
```

## Licence and data

- **Code:** MIT licence, see [`LICENSE`](LICENSE).
- **Data:** the UCI files in `data/raw/` are licensed CC BY 4.0. Citation: Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
- **Sites:** Cleveland Clinic Foundation; Hungarian Institute of Cardiology, Budapest; University Hospitals Zurich and Basel; V.A. Medical Center, Long Beach, CA.
- **Prior work:** Detrano, R., et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *Am J Cardiol*, 64(5), 304–310.

## Use of AI tools

Code and text were drafted with the help of AI assistants (Claude, Codex). I set the question and the protocol, ran every step, checked the results and can explain each part of the code.
