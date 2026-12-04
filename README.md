# XAI — 30-day hospital readmission in diabetic patients

End-to-end case study in explainable AI. **Task:** binary classification on the UCI dataset *Diabetes 130-US Hospitals for Years 1999-2008* ([archive.ics.uci.edu/dataset/296](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)), about 100,000 hospital encounters: does the patient readmit within less than 30 days of discharge? **Stakeholder:** a hospital quality manager who decides which patients receive post-discharge follow-up under a limited budget (top 5/10/20% by risk).

This README explains **what is in the repository, how to install it, the order in which to run it, and what each script produces**. The preregistrations of each phase were committed before the results were measured; section 8 lists them with their commits. The reasoning behind each decision is in the docstrings of `src/` and in the report.

---

## 1. Environment

```bash
python -m venv C:\venvs\xai-final
C:\venvs\xai-final\Scripts\activate
python -m pip install -r requirements.txt
```

**The virtual environment lives OUTSIDE the project, in `C:\venvs\xai-final`.** This is not a preference: the project path on the development machine exceeds Windows' 260-character limit, and a venv inside the project makes package installation fail with long paths. On other systems it can be created anywhere.

The versions in `requirements.txt` are exact. The file ends with a block of dependencies **used only by the notebook** (jupyter, notebook, ipykernel, nbconvert, nbformat); `src/` does not import them.

Two pins deserve an explanation:

- **`dice-ml==0.12` is pinned on purpose.** The reproducibility fix in Phase 3c depends on how `explainer_interfaces/dice_random.py` is written in that version: `random_seed` is not propagated to `np.random.choice` or `cfs_df.sample`, so the script sets the global state of `numpy` and `random` before each call. If the version is upgraded, check again that two runs produce the same CSV files.
- `raiutils==0.4.2` only provides the `UserConfigValidationException` exception that `src/xai_counterfactuals.py` catches.

**Data:** there is no need to download it manually. `src/data.py` fetches it with `ucimlrepo` the first time and caches the CSV in `data/raw/`, which is not versioned.

`IDS_mapping.csv` (description of the administrative IDs) comes from UCI's official zip for dataset 296 and is not versioned. No script reads it: it was used as a reference for the readable labels.

---

## 2. Execution order

All scripts are run **from the project root**, for example:

```bash
python src/xai_shap.py
```

Paths are computed from the location of each file itself, so the result does not depend on the directory from which the script is launched.

Order matters: several scripts **read CSV files written by earlier ones** (the "reads" column shows this). Modules without a `main` (`data.py` as a library, `evaluation.py`, `preprocessing.py`, `features.py`, `xai_cases.py`, `target_correction.py`) are not run directly; the other scripts import them.

### Phase 1 — Data

| # | script | what it does | produces | reads |
|---|---|---|---|---|
| 1 | `data.py` | Downloads, cleans, builds the target and makes the 60/20/20 split grouped by `patient_nbr`. Run directly, it prints the cleaning summary. | `data/raw/diabetes_130_raw.csv` (cache, not versioned) | — |
| 2 | `leakage_experiment.py` | Measures how much the metrics would be inflated by a row-level split instead of a patient-grouped split. Justifies the split. | console only | — |

### Phase 2 — Models and evaluation

| # | script | what it does | produces | reads |
|---|---|---|---|---|
| 3 | `train_baseline.py` | Two trivial baselines + logistic regression (selection of `C` on val). | `reports/figures/calibration_logreg.png` | — |
| 4 | `train_lgbm.py` | LightGBM with native categorical features and early stopping on val. Fixes the main model. | `reports/figures/calibration_logreg_vs_lgbm.png` | — |
| 5 | `cv_model_comparison.py` | 5-fold grouped CV **within train**: confirms that LightGBM beats LR without using val or test. | console only | — |
| 6 | `evaluate_test.py` | **FIRST test consultation** (original target). Metrics and top-k for the three models. | `metrics_final.csv`, `topk_final.csv`, `figures/calibration_logreg_vs_lgbm.png` | — |

### Phase 3 — XAI

| # | script | what it does | produces | reads |
|---|---|---|---|---|
| 7 | `xai_shap.py` | **Global.** TreeSHAP on val, compared with permutation importance and with the LR coefficients. | `xai_global_comparison.csv`, `xai_shap_levels.csv`, `figures/shap_global_bar.png`, `figures/shap_beeswarm_numeric.png`, `figures/shap_levels_categorical.png` | — |
| 8 | `xai_sanity.py` | **Sanity checks.** Label randomisation, guided shuffling, noise probes and stability across folds. It also fixes the 11 local cases with `xai_cases.py`. | `xai_sanity_label_randomization.csv`, `xai_sanity_guided_shuffling.csv`, `xai_sanity_noise_probes.csv`, `xai_sanity_sensitivity.csv`, `xai_sanity_topk_composition.csv`, `xai_sanity_local_stability.csv`, `xai_local_cases.csv` | — |
| 9 | `audit_discharge_leakage.py` | Audit of the discharge destination: how many "readmissions" are scheduled care? It is the origin of the central finding. | `audit_discharge_leakage.csv`, `audit_discharge_global.csv`, `audit_discharge_shares.csv` | `xai_shap_levels.csv` |
| 10 | `xai_counterfactuals.py` | **Local (counterfactuals).** DiCE + exhaustive enumeration of up to 2 changes, with the restricted action space. | `xai_counterfactuals_cases.csv`, `xai_counterfactuals_status.csv`, `xai_counterfactuals_population.csv`, `xai_counterfactuals_levers.csv`, `xai_counterfactuals_lab_range.csv`, `xai_counterfactuals_dice_audit.csv`, `xai_counterfactuals_DEMO_ENGANOSO.csv` and 5 `xai_counterfactuals_diag_*.csv` | `xai_local_cases.csv`, `audit_discharge_leakage.csv` |
| 11 | `xai_local.py` | **Local (SHAP).** Explanations of the 11 cases, in log-odds, with the `interpretable` flag read from the noise probes. | `xai_local_contributions.csv`, `xai_local_top_features.csv`, `xai_local_attribution_vs_sensitivity.csv`, `xai_local_perfiles_geometria.csv`, 11 figures `figures/shap_local_*.png` and `figures/shap_local_pares_contrastivos.png` | `xai_local_cases.csv`, `xai_sanity_noise_probes.csv`, `xai_counterfactuals_diag_sensibilidad.csv` |

### Phase 4 — Action: label correction, fairness and closing

| # | script | what it does | produces | reads |
|---|---|---|---|---|
| 12 | `phase4_prediction.py` | The **"before"** figures of the preregistered prediction, measured before changing anything. | `phase4_prediction.csv` | — |
| 13 | `phase4_correction.py` | Applies the target correction (`target_correction.py`) and measures the three steps, the gap, the paired contrasts and the before/after CV. | `phase4_split_check.csv`, `phase4_target_correction.csv`, `phase4_relabel_by_destination.csv`, `phase4_prediction_steps.csv`, `phase4_prediction_gaps.csv`, `phase4_paired_contrasts.csv`, `phase4_prediction_deltas.csv`, `phase4_val_metrics.csv`, `phase4_shap_discharge.csv`, `phase4_cv_lift.csv` | — |
| 14 | `phase4_fairness.py` | Fairness on val: top-k composition, FNR by group, proxy detectability and the distributive effect of relabelling. | `phase4_fairness_composition.csv`, `phase4_fairness_fnr.csv`, `phase4_fairness_proxies.csv`, `phase4_fairness_proxies_by_class.csv`, `phase4_fairness_relabel_distribution.csv`, `phase4_fairness_contrast_count.csv` | — |
| 15 | `phase4_relabel_vs_selection.py` | Read-only: Spearman correlation between each group's relabelling rate and the change in its flagging rate. | `phase4_relabel_vs_selection.csv`, `phase4_relabel_vs_selection_rho.csv` | `phase4_fairness_composition.csv`, `phase4_fairness_relabel_distribution.csv` |
| 16 | `phase4_ablation.py` | Ablation of `payer_code` with a preregistered decision rule. Decides which model is the deliverable. | `phase4_ablation_val.csv`, `phase4_ablation_cv.csv`, `phase4_ablation_composition.csv`, `phase4_ablation_decision.csv` | — |
| 17 | `phase4_test_final.py` | **SECOND test consultation**, with the deliverable model and the corrected label. | `phase4_test_global.csv`, `phase4_test_topk.csv`, `phase4_test_steps.csv`, `phase4_test_gaps.csv`, `phase4_test_paired_contrasts.csv`, `phase4_test_deltas.csv` | — |
| 18 | `phase4_figures.py` | Figures A (gap A − B on val and test) and B (`payer_code` ratios with and without the variable). Reads CSV files only: it trains and scores nothing. | `figures/phase4_fig_A_brecha_val_test.png`, `figures/phase4_fig_B_payer_code_val.png` | `phase4_prediction_gaps.csv`, `phase4_test_gaps.csv`, `phase4_paired_contrasts.csv`, `phase4_test_paired_contrasts.csv`, `phase4_ablation_composition.csv` |

### Phase 5A — The deliverable versus a logistic regression

| # | script | what it does | produces | reads |
|---|---|---|---|---|
| 19 | `phase5_lr_comparison.py --stage val` | Checks the deliverable's guardrail, audits that the Phase 2a LR is reproduced after parametrising the preprocessing, and chooses `C` with the corrected label and without `payer_code`. **Does not load test.** | `phase5_lr_c_grid.csv`, `phase5_lr_coefficients.csv` | — |
| 20 | `phase5_lr_comparison.py --stage test` | **THIRD test consultation**: Δ of PR-AUC between the deliverable and the LR, with a 95% CI by paired bootstrap over patients. Requires the three guardrails before computing the contrast. | `phase5_test_global.csv`, `phase5_test_topk.csv`, `phase5_test_primary_contrast.csv`, `phase5_test_secondary.csv` | — |

**The two stages are a single script run separately, on purpose:** if the choice of `C` contained an error, a single run would reveal it only after test had been looked at. In the commit of the val stage, `--stage test` did not yet exist as code.

### Phase 5B — Faithfulness of the explanations (SHAP versus permutation importance)

| # | script | what it does | produces | reads |
|---|---|---|---|---|
| 21 | `phase5b_probes.py` | Repeats the noise probes of Phase 3b on the **deliverable** (same `xai_sanity.noise_probes`, 10 seeds, rule `gana_a_sonda == 10`) and **fixes the interpretable set**: 10 variables. Computes for the first time the mean \|SHAP\| ranking of the deliverable. **Not a single line of PI code.** | `phase5b_noise_probes.csv`, `phase5b_probe_seeds.csv`, `phase5b_interpretable_set.csv`, `phase5b_probes_vs_old.csv`, `phase5b_probes_summary.csv` | `xai_sanity_noise_probes.csv` |
| 22 | `phase5b_faithfulness.py` | **PI versus SHAP** on the 10 variables: R = 30 repetitions, two metrics in a single call, preregistered discrepancy rule, Spearman concordance and direction of effects. | `phase5b_pi_all.csv`, `phase5b_faithfulness.csv`, `phase5b_concordance.csv`, `phase5b_direction_numeric.csv`, `phase5b_direction_categorical.csv` | `phase5b_interpretable_set.csv`, `phase5_lr_coefficients.csv` |
| 23 | `phase5b_admission_type.py` | Descriptive addendum on `admission_type_id`: relabelling by level, current × next cross-tabulation and SHAP by level. No verdict. | `phase5b_admtype_relabel_rate.csv`, `phase5b_admtype_crosstab.csv`, `phase5b_admtype_next_elective.csv`, `phase5b_admtype_shap_levels.csv` | `phase5b_direction_categorical.csv` |

**Script 21 runs before 22 and in an earlier commit, on purpose:** the list of interpretable variables is fixed and committed before the code that uses it exists, so it cannot be adjusted after seeing which variables suit the comparison. Script 22 **reads** that list from the CSV and checks with `assert` that the mean \|SHAP\| reproduces the one from script 21. **None of the three touches test.**

---

### Phase 5C — How far is the counterfactual boundary?

| # | script | what it does | produces | reads |
|---|---|---|---|---|
| 24 | `phase5c_frontier.py` | Redoes the counterfactual analysis **on the deliverable**, after the professor's objection to Phase 3c. States the actionable variables one by one, measures the **distance to the boundary** (required reduction versus maximum achievable) and walks through the **relaxation levels E0 to E5**, declaring at each one whether the enumeration is exhaustive. Recomputes the eligibility of the 11 cases and measures how many flagged patients have no possible action. | `phase5c_refactor_audit.csv`, `phase5c_eligibility.csv`, `phase5c_action_space_vars.csv`, `phase5c_action_space.csv`, `phase5c_no_actions.csv`, `phase5c_frontier_distance.csv`, `phase5c_ladder.csv` | `xai_local_cases.csv`, `xai_counterfactuals_diag_minimo_alcanzable.csv` |
| 25 | `phase5c_gower.py` | Measures the **nearest neighbour across the boundary** with **Gower** distance (train range, equal weights, `age` as numeric, missing values excluded from both numerator and denominator). Two sides that are NOT mixed: the **primary** is the model's boundary (a train row with a score below the top-5% cut-off) and the **secondary** is the corrected label `y = 0`. What is informative is not the distance but **what the distance is made of**: how many variables are actionable and how many are frozen. | `phase5c_nearest_neighbor.csv`, `phase5c_nn_variables.csv` | `xai_local_cases.csv` |
| 26 | `phase5c_lr_frontier.py` | The **logistic regression** boundary of Phase 5A (C = 1, without `payer_code`) **computed rather than searched for**: the logit is additive, so the maximum reduction within E0 is a minimum per variable plus a sum, with nothing to enumerate. Reports the required reduction, the maximum and an **UPPER BOUND** that resolves the ambiguity of the derived `change` variable in the most favourable way. Descriptive, **no verdict**. | `phase5c_lr_frontier.csv`, `phase5c_lr_deltas.csv` | `xai_local_cases.csv`, `phase5_lr_coefficients.csv` (context) |

**The relaxation that measures something is unfreezing variables, not raising k**, and the script itself shows it: in 7 of the 11 cases the two-change limit already coincided with the full Cartesian product of the space. **E4 without a limit on k (4.832·10¹⁰ combinations) and E5 (the 43 features, with continuous numeric variables) are declared NOT enumerable** and are not replaced by any heuristic search presented as proof: the `afirmacion` column of `phase5c_ladder.csv` says, level by level, whether what can be claimed is "no candidate exists" or only "the search found none".

**The refactor of `xai_counterfactuals.py` that this requires is audited by REPRODUCTION:** its new parameters have default values identical to those of Phase 3c, the script checks with `assert` that the 6 cases reproduce their `n_candidatos` (18, 18, 8, 2, 2, 2) and their levers, and the complete 3c was re-run to check that its **12 CSV files come out byte-identical**. **DiCE is not run in 5C:** in a space of 2 to 26 combinations, exhaustive enumeration is strictly stronger than random sampling. **It does not touch test.**

**The two parts of the answer to the professor go together, in this order.** First, the **enumeration** shows that the boundary cannot be crossed within the action space: with all 21 drugs free and up to 3 simultaneous changes, **29,167 candidates enumerated in full**, two of the three flagged cases remain above the cut-off. Then the **nearest neighbour** says what would have to change to cross it: **6 to 9 variables out of 43**, and in the 3 flagged cases **none of them is actionable**. In other words, the first counterfactual appears only when the discharge destination is allowed to move to any level, and the reason is that the variables a clinician can change barely matter. The boundary **is within the data and is close** (Gower 0.020 to 0.103), but the distance to it is made of variables that nobody can change.

---

The scripts 13 to 17, 20 and 24 each take several minutes: they train several models and, in the steps with confidence intervals, run 2,000 bootstrap replicates grouped by patient.

---

### Notebook: the full chain in one place

`notebooks/analisis.ipynb` walks through the whole chain from start to finish (data, model, explanations, target correction, fairness and the reading of test), with comments in each section. It imports the functions in `src/` without reimplementing them. It recomputes the fast steps (data, model, global SHAP, relabelling) and **reads from `reports/`** the slow ones (bootstrap, CV, DiCE, ablation). **It does not consult test.** It takes about 70 s on the development machine and is saved already executed, with its outputs.

To open it, from the project root with the venv activated:

```bash
jupyter notebook notebooks/analisis.ipynb
```

The notebook's guardrails **do not stop execution**: if a figure does not match the documented one (for example, because of a different LightGBM version), it prints expected versus obtained and leaves a visible warning at the end. The scripts in `src/` do use `assert` and fail.

---

## 3. Guardrails: what each `assert` protects

Before measuring anything important, the scripts **retrain the model and check that it is exactly the one that was closed on val**: same number of trees and same PR-AUC on val, checked with `assert`. There are four models with guardrails:

| model | trees | PR-AUC val | constant | where it is checked |
|---|---|---|---|---|
| Original (Phase 2, uncorrected target) | 122 | 0.2308 | `EXPECTED_TREES`, `EXPECTED_VAL_PR_AUC` in `evaluate_test.py` | `evaluate_test.py`, `xai_shap.py`, `phase4_prediction.py`, `phase4_correction.py`, `phase4_fairness.py`, `phase4_test_final.py` |
| Corrected WITH `payer_code` | 183 | 0.1893 | `NEW_TREES`, `NEW_VAL_PR_AUC` in `phase4_fairness.py` | `phase4_fairness.py`, `phase4_ablation.py`, `phase4_test_final.py` |
| **Deliverable: corrected WITHOUT `payer_code`** | **123** | **0.1868** | `ABL_TREES`, `ABL_VAL_PR_AUC` in `phase4_test_final.py` | `phase4_test_final.py`, `phase5_lr_comparison.py` |
| LR of Phase 5A, corrected WITHOUT `payer_code` | — (`C` = 1, 128 columns after one-hot) | 0.1804 | `LR_C`, `LR_VAL_PR_AUC`, `LR_N_COLS` in `phase5_lr_comparison.py` | `phase5_lr_comparison.py` (val and test stages) |

Phase 5A adds two more guardrails that are not about the model but about **reproduction**:

- **The Phase 2a LR is reproduced** after parametrising `build_lr_preprocessor`: the call without arguments returns `C` = 1 and PR-AUC val 0.2124 (`LR_2A_C`, `LR_2A_VAL_PR_AUC`). This is what guarantees that the refactor did not change any published figure, and it is checked by reproduction and not by reviewing the diff.
- **The deliverable reproduces its Phase 4 test figures**: PR-AUC 0.1890 and ROC-AUC 0.6655 (`TEST_PR_AUC_F4`, `TEST_ROC_AUC_F4`, source `phase4_test_global.csv`). It is the only guardrail that can be checked only once test has been scored, and it runs **before** the bootstrap, so that a failure aborts without having computed the contrast.

**What it means when a guardrail fails:** the retrained model is not the one that was documented, so no later figure would be the one the report states. Typical causes: different versions of LightGBM or scikit-learn (hence the exact pins), or a change in the preprocessing that alters early stopping. **It is not "fixed" by raising the expected number:** if it fails, find out what changed before using any output.

`xai_sanity.py` uses `EXPECTED_TREES` differently: it fixes 122 trees without early stopping in the auxiliary models, so that the collapse of the explanations under random labels is not an artefact of stopping early.

---

## 4. Important notice: test was consulted THREE times, and not all figures are comparable

| | when | script | with which model and label | PR-AUC on test |
|---|---|---|---|---|
| 1st | Phase 2c | `evaluate_test.py` | original model, **original target** | 0.227 |
| 2nd | Phase 4, point 4 | `phase4_test_final.py` | **deliverable** (without `payer_code`), **corrected target** | 0.1890 |
| 3rd | Phase 5A | `phase5_lr_comparison.py --stage test` | **deliverable** versus **logistic regression**, corrected target | 0.1890 versus 0.1827 |

**The 1st and 2nd are NOT comparable.** The target changed between them: the second answers a different question (how well it predicts the *corrected target* on unseen data), and its baseline is different, because relabelling lowered the prevalence from 11.39% to 9.85%. For this reason the figure compared across models throughout the project is the **lift = PR-AUC / prevalence**, not the raw PR-AUC.

**The 3rd is internal and comparable**, because its two models share the split, the corrected label and the variables: the deliverable's PR-AUC of 0.1890 is the SAME as in the 2nd consultation, and in fact the script checks it with `assert` before computing anything. The comparison with the LR is paired, over the same rows. Its preregistered verdict is **(c) indistinguishable**: Δ = +0.0062 with a 95% CI of [−0.0008; +0.0130], which includes zero and also does not reach the materiality threshold of 0.01.

Between the consultations, test was used **only** to apply the relabelling rule and report the count of changed rows, which is a description of the dataset. No model, feature or threshold decision has come out of test at any point, including in 5A: the deliverable was not changed after seeing the result. Nothing changed after seeing any of the three figures. The details of the three decisions and their conditions are in the preregistrations in section 8.

---

## 5. Citations and external code

**Papers and methodological references** (cited in the docstrings of the code, where they are used):

- **Strack, B. et al. (2014).** "Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records". *BioMed Research International*, 2014, 781670. — Main reference for the dataset. The filter of discharges due to death or hospice (`src/data.py`) and the ICD-9 mapping of Table 2 (`src/features.py`) come from here. The `Endocrine` extension for `diag_2`/`diag_3` is ours, not the paper's, and the code says so.
- **Lundberg, S. M. & Lee, S.-I. (2017).** "A Unified Approach to Interpreting Model Predictions". *NeurIPS*. — Framework of SHAP values.
- **Lundberg, S. M. et al. (2020).** "From local explanations to global understanding with explainable AI for trees". *Nature Machine Intelligence*. — **TreeSHAP**, the explainer used by `src/xai_shap.py` and `src/xai_local.py` (`feature_perturbation="tree_path_dependent"`).
- **Mothilal, R. K., Sharma, A. & Tan, C. (2020).** "Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations". *FAT\**. — **DiCE**, used with `method="random"` in `src/xai_counterfactuals.py`.
- **Adebayo, J. et al. (2018).** "Sanity Checks for Saliency Maps". *NeurIPS*. — The *data randomisation test* that implements the first sanity check in `src/xai_sanity.py` comes from here. The paper is about saliency maps in vision; here the idea (break the label and see whether the explanation collapses) is adapted to a tabular model, and this is declared as an adaptation, not a replication.
- **EEOC (1978),** *Uniform Guidelines on Employee Selection Procedures* — the **four-fifths rule** ([0.80; 1.25]) used by `src/phase4_fairness.py` as the disparity threshold.
- **Holm, S. (1979).** "A Simple Sequentially Rejective Multiple Test Procedure". *Scandinavian Journal of Statistics*. — Multiple-comparison correction within each family of fairness contrasts.

**Libraries and usage taken from their documentation** (no code was copied from third-party tutorials; these are standard uses of the documented API):

- `shap`: `shap.TreeExplainer` and `shap.summary_plot` for the beeswarm. The remaining figures are matplotlib written for this project.
- `lightgbm`: native categorical features, `early_stopping` and `pred_contrib`, the latter used as a second validation of the SHAP values.
- `scikit-learn`: `StratifiedGroupKFold`, `average_precision_score`, `roc_auc_score`, `brier_score_loss`, `calibration_curve`, `ColumnTransformer`.
- `dice-ml`: `dice_ml.Dice(..., method="random")`. **The reproducibility fix is not part of the API:** it was located by reading the source code of `dice_random.py` in version 0.12, and it consists of setting the global seeds of `numpy` and `random` before each call. It is explained in the docstring of `src/xai_counterfactuals.py`.
- `ucimlrepo`: download of dataset 296.

**Generative AI tools:** The analysis, the methodological decisions, the preregistrations and the report are my own, as is the phase-by-phase review and supervision. Claude Code (Anthropic) was used only as an assistant in writing the code.

> If, when reviewing, a question arises about the provenance of a specific part of the code, it is documented in the docstring of the corresponding module.

---

## 6. What is NOT in the repository, and why

- **`data/raw/`** — dataset cache. It is not versioned because it is regenerated automatically by `src/data.py` (download via `ucimlrepo`); versioning it would duplicate about 20 MB of public data.

This folder is excluded in [`.gitignore`](.gitignore).

---

## 7. Structure

```
final-project/
├── src/          # all scripts and modules (see section 2)
├── notebooks/    # analisis.ipynb: the full chain, narrated (see section 2)
├── reports/      # CSV results; reports/figures/ the charts (PNG, and vector PDF where it exists)
├── report/       # LaTeX report (main.tex, references.bib)
├── data/raw/     # dataset cache (not versioned)
├── requirements.txt
└── README.md     # this file
```

The two calibration figures (`reports/figures/calibration_logreg*.png`) have no PDF: they are generated by scripts that predict on test, and they are not re-run so as not to repeat the consultation.

## 8. Preregistrations

The criteria of each phase were committed before measuring the figures they validate. The exact text of each preregistration is in its commit and can be read with `git show <hash>`.

| commit | what it fixes |
|---|---|
| `6958efb` | Phase 4: target correction, prediction of the A − B gap and label/model decomposition |
| `e030ecc` | Phase 4, point 5: scope, multiple-comparison control and distributive effect of fairness |
| `0fe8d4b` | Phase 4: ablation of `payer_code` and single test consultation |
| `13066f1` | Phase 4: closing of the deliverable model and of the test consultation |
| `ed90e82` | Phase 5A: comparison of the deliverable with a logistic regression |
| `7033dbc` | Phase 5B: faithfulness of SHAP versus permutation importance |
| `4663ce7` | Phase 5B: interpretable list and addendum on `admission_type_id`, fixed before measuring the PI |
| `e047c06` | Phase 5C: distance to the boundary of the counterfactuals |
