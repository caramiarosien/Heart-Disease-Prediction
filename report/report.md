# Cross-Hospital External Validation of Heart Disease Prediction

**Abstract.** Detrano et al. (1989) applied a Cleveland-derived algorithm in Budapest, Zurich/Basel and Long Beach. We revisit this transportability question with modern reporting: paired comparisons, calibration intercept and slope, and a missingness audit. Models trained on Cleveland ($n=303$) were applied unchanged to Hungary ($n=294$), Switzerland ($n=123$, 8 non-diseased) and Long Beach VA ($n=200$). A pre-specified $2\times2$ design compared `Full-13` with `Core-10` (without `ca`, `thal`, `slope`), each with L2 logistic regression (LR) and random forest (RF), at a fixed 0.5 threshold. Inside Cleveland, `Full-13` ranked better (paired ΔAUC −0.032 LR, −0.046 RF; CIs exclude 0). Externally, ROC-AUC was 0.878–0.898 in Hungary, 0.746–0.786 in Switzerland and 0.698–0.743 in VA. Feature-set differences were small; only VA LR had a CI excluding 0 (+0.041, 0.009 to 0.075). The larger difference was calibration: `Full-13` under-predicted risk at all external sites (LR calibration intercept 0.53 to 3.53). `Core-10` raised mean predicted risk, trading specificity for sensitivity at 0.5 (VA LR: sensitivity 0.510→0.852, specificity 0.784→0.451). This is consistent with imputing Cleveland values for tests the external sites rarely recorded, plus prevalence shift (36.1%–93.5%).

---

## 1. Motivation and research question

Most tutorials use only the 303 Cleveland patients of the UCI heart disease data. The archive holds three more sites with the same schema (Janosi et al., 1988). Detrano et al. (1989) applied a discriminant function derived from 303 Cleveland patients to 425 Hungarian, 200 Long Beach and 143 Swiss patients. Their abstract reports over-prediction in Hungary and Long Beach and under-prediction (by 7%) in Switzerland. Their samples and model differ from the processed UCI files used here, so results are not directly comparable.

**Question:** Do Cleveland-trained models keep their discrimination and calibration at the other three sites, and which data differences are consistent with any change?

---

## 2. Data and pre-specified protocol

The protocol (`MASTERPLAN.md`; English translation `MASTERPLAN_EN.md`) was written after a descriptive look at all four files (counts, prevalence, missingness) and before any model was fitted, and committed in `f9638ce`. `Core-10` is defined by feature availability, which would be known at deployment. Protocol sections 1–3 are unchanged since then; section 4 (repository layout) only gained two file names and "CSV/JSON/MD" became "CSV/MD".

* **Outcome:** `num > 0` (angiographic narrowing > 50%) vs. `num == 0`.
* **Data hygiene:** `?` and impossible zeros (`chol == 0`, `trestbps == 0`) recoded to missing. Imputation (median/mode), scaling and one-hot encoding are fitted on Cleveland training data only, inside a `scikit-learn` `Pipeline`.
* **Models:** LR (`C=1.0`) and RF (300 trees, `max_depth=6`, `min_samples_leaf=5`), `random_state=42`.
* **Validation:** stratified 5-fold CV on Cleveland; then refit on all 303 patients and applied unchanged (no recalibration).
* **Metrics:** ROC-AUC (primary), balanced accuracy, sensitivity, specificity, PR-AUC, Brier score, mean predicted risk vs. observed prevalence; accuracy only next to the majority-class baseline. 95% CIs from a 1000× outcome-stratified bootstrap.

---

## 3. Results

### 3.1 Cohort and missingness audit

Prevalence is 45.9% in Cleveland, 36.1% in Hungary, 93.5% in Switzerland (8 non-diseased) and 74.5% in VA (Figure 1). Hungary is younger (mean age 47.8 vs. 54.4 years); VA is older (59.4) and 97.0% male.

Across the 617 external patients, `ca`, `thal` and `slope` are missing in 98.4%, 78.4% and 50.1% (Cleveland: 1.3%, 0.7%, 0.0%). `Core-10` still needs imputation: `chol` is missing for all Swiss patients (recorded as 0), and 26.5%–28.5% of `trestbps`, `chol`, `thalach`, `exang` and `oldpeak` are missing in VA.

![Figure 1](../results/figures/fig1_cohort_audit.png)

*Figure 1. (A) Missing values per feature and hospital after recoding `?` and impossible zeros; `Full-13`-only features below the orange line. (B) Observed prevalence (grey bars) against Cleveland's training prevalence (dashed line).*

### 3.2 Internal vs. external performance

Inside Cleveland, `Full-13` ranked better than `Core-10` (ROC-AUC 0.911–0.913 vs. 0.867–0.878). Mean predicted risk matched prevalence for all four models (gap −0.002 to +0.002).

| Site (n, prevalence) | Model | ROC-AUC (95% CI) | Sens / Spec at 0.5 | Brier | Mean risk |
| --- | --- | --- | --- | --- | --- |
| Cleveland CV (303, 45.9%) | Full-13 LR | 0.911 (0.876–0.940) | 0.791 / 0.896 | 0.116 | 0.461 |
| | Full-13 RF | 0.913 (0.880–0.941) | 0.777 / 0.896 | 0.124 | 0.457 |
| | Core-10 LR | 0.878 (0.839–0.914) | 0.734 / 0.841 | 0.140 | 0.459 |
| | Core-10 RF | 0.867 (0.825–0.905) | 0.712 / 0.811 | 0.151 | 0.460 |
| Hungary (294, 36.1%) | Full-13 LR | 0.885 (0.844–0.925) | 0.660 / 0.936 | 0.127 | 0.299 |
| | Full-13 RF | 0.898 (0.856–0.935) | 0.557 / 0.963 | 0.139 | 0.289 |
| | Core-10 LR | 0.878 (0.834–0.921) | 0.783 / 0.830 | 0.134 | 0.425 |
| | Core-10 RF | 0.889 (0.846–0.928) | 0.736 / 0.894 | 0.132 | 0.419 |
| Switzerland (123, 93.5%) | Full-13 LR | 0.746 (0.555–0.904) | 0.574 / 0.875 | 0.263 | 0.550 |
| | Full-13 RF | 0.774 (0.590–0.938) | 0.504 / 0.750 | 0.265 | 0.501 |
| | Core-10 LR | 0.752 (0.585–0.889) | 0.774 / 0.500 | 0.159 | 0.700 |
| | Core-10 RF | 0.786 (0.553–0.955) | 0.696 / 0.750 | 0.178 | 0.603 |
| Long Beach VA (200, 74.5%) | Full-13 LR | 0.698 (0.614–0.776) | 0.510 / 0.784 | 0.297 | 0.443 |
| | Full-13 RF | 0.729 (0.647–0.806) | 0.470 / 0.863 | 0.276 | 0.423 |
| | Core-10 LR | 0.739 (0.655–0.814) | 0.852 / 0.451 | 0.172 | 0.714 |
| | Core-10 RF | 0.743 (0.665–0.816) | 0.792 / 0.549 | 0.183 | 0.615 |

*Table 1. All metrics with CIs (incl. PR-AUC, accuracy): `results/tables/external_validation_metrics.csv`. Its External Pooled rows are descriptive only (the pool is 48% Hungary).*

Externally, discrimination held in Hungary (0.878–0.898) and fell in Switzerland (0.746–0.786) and VA (0.698–0.743). Paired differences between feature sets were small and mostly not resolvable (Section 4). `Full-13` RF had the highest AUC in Hungary.

Threshold metrics differ more. `Core-10` raised sensitivity and lowered specificity in Hungary and VA (VA RF: sensitivity 0.470→0.792, specificity 0.863→0.549). With similar AUC, this mostly reflects a shift of mean predicted risk across the fixed 0.5 threshold (calibration-in-the-large), not better ranking. Brier depends on prevalence, so we compare it only within a site. In Switzerland and VA, `Core-10` Brier was 33%–42% lower than `Full-13` (VA LR 0.297→0.172); in Hungary it was within 6%. In Switzerland, predicting disease for everyone gives 93.5% accuracy, more than any model (0.520–0.756).

![Figure 2](../results/figures/fig2_external_performance.png)

*Figure 2. (A) ROC-AUC and (B) balanced accuracy at 0.5, with 95% bootstrap CIs. Markers are dodged within a site; sites are not joined. Cleveland values are out-of-fold.*

### 3.3 Shift diagnostics

1. **Missingness and imputation.** In Cleveland, `ca` and `thal` are among the most important features (permutation importance as ROC-AUC drop: `ca` 0.058 LR, `thal` 0.052 RF; Figure 3A); `slope` is moderate (0.011 LR, rank 5; 0.005 RF, rank 7). Externally they are mostly missing, so the pipeline fills in Cleveland's median `ca = 0` and mode `thal = 3` (normal). The `slope` mode (upsloping) is a near tie: 142 vs. 140 patients with a flat slope. These are low-risk values. Lower `Full-13` risk externally is consistent with this; the masking test (Section 4) supports the direction but is not proof.
2. **Prevalence and calibration.** `Full-13` mean predicted risk fell below observed prevalence in Switzerland (gap −0.385 LR, −0.434 RF), VA (−0.302, −0.322) and Hungary (−0.062, −0.071; Figure 3B). `Core-10` gaps were −0.235/−0.332, −0.031/−0.130 and +0.064/+0.058. Over-prediction in Hungary is consistent with Cleveland's higher prevalence.
3. **Covariate shift** (standardized mean differences vs. Cleveland; Austin, 2009). `thalach` is lower in VA (−1.195), Switzerland (−1.146) and Hungary (−0.451). The male share is higher in VA (+0.826) and Switzerland (+0.625). Hungary is younger (−0.783), VA older (+0.581). For `cp`, see Section 4.
4. **Sentinel zeros (sensitivity check).** Leaving `chol == 0` in place, as a diagnostic only, lowered Swiss LR mean predicted risk by 0.161 (`Full-13`) and 0.183 (`Core-10`) and raised Brier by 0.149 and 0.128; ROC-AUC was unchanged. RF changed little (Brier +0.016, +0.013). The primary analysis already recodes these zeros, so they do not explain the primary results.

![Figure 3](../results/figures/fig3_shift_diagnostics.png)

*Figure 3. (A) Cleveland permutation importance (`Full-13` LR) against external missingness; the box gives RF values for `thal` and `ca`. (B) Mean predicted risk with 95% bootstrap CI; black bars mark observed prevalence. Markers below a bar mean under-prediction.*

---

## 4. Post-hoc checks (added after independent review)

Not pre-specified; exploratory (`src/04_posthoc_checks.py`).

**Paired ΔAUC, `Core-10` minus `Full-13`, on the same bootstrap resamples** (`posthoc_delta_auc.csv`):

| Site | LR | RF |
| --- | --- | --- |
| Cleveland CV | −0.032 (−0.059, −0.006) | −0.046 (−0.073, −0.021) |
| Hungary | −0.007 (−0.023, 0.007) | −0.010 (−0.024, 0.005) |
| Switzerland | +0.007 (−0.117, 0.140) | +0.012 (−0.129, 0.164) |
| Long Beach VA | **+0.041 (0.009, 0.075)** | +0.014 (−0.023, 0.055) |

**Calibration intercept / slope** (`posthoc_calibration.csv`; intercept with slope fixed at 1, positive means under-prediction; ideal slope 1):

| Site | Full-13 LR | Core-10 LR | Full-13 RF | Core-10 RF |
| --- | --- | --- | --- | --- |
| Cleveland CV | −0.02 / 0.88 | −0.00 / 0.94 | 0.01 / 1.64 | −0.01 / 1.46 |
| Hungary | 0.53 / 0.99 | −0.53 / 0.88 | 0.43 / 1.80 | −0.35 / 1.42 |
| Switzerland* | 3.53 / 0.53 | 2.59 / 0.55 | 3.04 / 1.46 | 2.48 / 1.65 |
| Long Beach VA | 2.04 / 0.44 | 0.24 / 0.56 | 1.66 / 0.93 | 0.75 / 0.88 |

*\*Only 8 non-diseased patients: Swiss calibration is uninformative.*

`Core-10` LR is near zero intercept in VA (0.24, CI −0.01 to 0.48) and over-predicts in Hungary. LR slopes of 0.44–0.56 in Switzerland and VA mean predictions are too extreme there. RF slopes exceed 1 even inside Cleveland (1.46–1.64): predictions are too compressed toward the middle, typical of shallow forests.

**Masking test** (`posthoc_masking.csv`). `ca`, `thal` and `slope` were set to missing in each Cleveland validation fold, so training-fold values were imputed:

| Full-13 model | Mean risk | Sensitivity | Specificity | ROC-AUC |
| --- | --- | --- | --- | --- |
| LR, as is → masked | 0.461 → 0.304 | 0.791 → 0.496 | 0.896 → 0.945 | 0.911 → 0.852 |
| RF, as is → masked | 0.457 → 0.305 | 0.777 → 0.331 | 0.896 → 0.976 | 0.913 → 0.856 |

Risk fell on the same patients, whose prevalence (0.459) did not change. This supports the direction in Section 3.3 but does not show that imputation is the only external cause. Whether under-prediction differs between external patients with observed and imputed `thal` is not in the committed tables.

**Chest-pain type** (`posthoc_cp_shift.csv`). `cp` was listed in the protocol but left out of the SMD table. Asymptomatic share (`cp = 4`): Cleveland 47.5%, Hungary 41.8%, Switzerland 79.7%, VA 65.5% (SMD −0.115, 0.709, 0.369).

**Exact CIs for Swiss specificity** (`posthoc_clopper_pearson.csv`; Clopper & Pearson, 1934): `Full-13` LR 7/8 = 0.875 (0.473–0.997; bootstrap 0.625–1.000); `Core-10` LR 4/8 = 0.500 (0.157–0.843); both RF 6/8 = 0.750 (0.349–0.968).

---

## 5. Discussion and limitations

Internal CV favoured `Full-13`. Externally, ranking differences between feature sets were small and mostly not resolvable, except VA with LR. The clearer difference was calibration: `Full-13` under-predicted risk where `ca`, `thal` and `slope` were largely imputed. `Core-10` reduced this but did not remove it in Switzerland or for VA RF, and it over-predicted in Hungary. Detrano et al. (1989) reported over-prediction in Hungary and Long Beach; our `Full-13` models under-predict there. Different samples, features and models make this contrast hard to interpret.

Limitations:

1. **Uncertainty is understated.** The outcome-stratified bootstrap fixes observed prevalence, which is too narrow for Brier, accuracy, PR-AUC, the calibration gap and the calibration intercept. CIs ignore training variability ($n=303$). Internal CV CIs resample out-of-fold predictions without refitting.
2. **Small samples.** Switzerland has 8 non-diseased patients: specificity moves by 0.125 per patient, ROC-AUC CIs are 0.30–0.40 wide, and calibration is uninformative. PR-AUC is threshold-free and prevalence-dependent; Swiss values near 0.97 are close to trivial.
3. **Single imputation** ignores imputation uncertainty and informative missingness.
4. **Historical referral cohorts** (68.0%–97.0% male) limit relevance to current practice.
5. **No recalibration or threshold tuning**, by design. Local intercept recalibration (Van Calster et al., 2019) is the natural next step.

Reporting follows TRIPOD+AI (Collins et al., 2024) in spirit, not as a full checklist.

---

## 6. References

1. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
2. Detrano, R., Janosi, A., Steinbrunn, W., Pfisterer, M., Schmid, J.-J., Sandhu, S., Guppy, K. H., Lee, S., & Froelicher, V. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *Am J Cardiol*, 64(5), 304–310. https://doi.org/10.1016/0002-9149(89)90524-9
3. Collins, G. S., Moons, K. G. M., Dhiman, P., et al. (2024). TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*, 385, e078378.
4. Van Calster, B., McLernon, D. J., van Smeden, M., Wynants, L., & Steyerberg, E. W. (2019). Calibration: The Achilles heel of predictive analytics. *BMC Medicine*, 17, 230.
5. Austin, P. C. (2009). Balance diagnostics for comparing the distribution of baseline covariates between treatment groups in propensity-score matched samples. *Statistics in Medicine*, 28, 3083–3107.
6. Clopper, C. J., & Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*, 26(4), 404–413.
