# NB20 — Class imbalance (ready to run; not trained)

## Scope
Four frozen reference configurations, three new interventions each (12 new fits). Fixed retrospective 2018 benchmark: 822454 loans, 1799 positives, quarterly top 5% budget 41125. Holdout 2024 untouched by protocol. References: reports/nb18_6_results.csv and reports/nb19_30_results.csv.

| Case | Model | Window | Raw features | 2007–08 | Reference | Train n | Positives | Reference TP |
|---|---|---|---:|---|---|---:|---:|---:|
| xgb_keep_10y_18f | XGB | 10y | 18 | keep | NB18 | 4513665 | 18574 | 615 |
| xgb_exclude_10y_10f | XGB | 10y | 10 | exclude | NB19 | 3535618 | 5291 | 596 |
| lr_exclude_1y_5f | LR | 1y | 5 | exclude | NB19 | 617204 | 650 | 553 |
| rf_exclude_10y_10f | RF | 10y | 10 | exclude | NB19 | 3535618 | 5291 | 566 |

## Interventions
- weight_sqrt: positive weight sqrt(N_negative/N_positive); negative weight 1.
- weight_full: positive weight N_negative/N_positive; negative weight 1.
- undersample_20: every positive retained, at most 20 negatives per positive, seed 42, without replacement, no weighting.
- All three treatments use the encoder fitted on the original full training population. Only the model fitting stage is weighted/sampled. Preserve other hyperparameters.
- XGB uses scale_pos_weight; LR/RF use class_weight. Raw scores are not calibrated probabilities. Compare AP, ROC-AUC, quarterly Capture and Precision, Brier and log loss separately.
- Use the accepted NB19 feature selector digest, Gold hashes and exact 2018 membership checks. Record actual fit population, parameter contract, sampled index digest, preprocessor hash, model/prediction artifact hashes, and independent metric recheck. Do not infer causality across configurations.

## Execution
Three standalone Kaggle notebooks delivered directly in chat: NB20_XGBoost_Kaggle.ipynb (6 fits), NB20_Logistic_Regression_Kaggle.ipynb (3 fits), NB20_Random_Forest_Kaggle.ipynb (3 fits). Attach selaninguyen/ds0011, Internet Off. T4 x2 for XGB, CPU for LR/RF. XGB currently uses one physical GPU per worker. Default CASE_IDS and POLICIES_TO_RUN run all cases for that notebook. RF can be split by policies. Keep summary ZIPs and private prediction artifacts separately; no loan-level data on GitHub. Output /kaggle/working/nb20_<model>_results/.

## Provenance
Frozen ds317_base.py: f44accd9b16d0fedb543e64dd9ac876a23943272623541cc20809f820d01b974
Frozen m2_runner.py: 5335ff389f8134bb0e9aa20cf4ffcaff7470c216847144aec1020fe244004699
Frozen nb19_runner.py: 4e33d26ca87207932b6a0b029d9dd245875b60f9e8a3a39b71a26a3450008d44
NB20 policy: 842bd2626b4b6c4b0070c3f633733263acbe9b878b72bc7a839f5af02716f493
NB20 runner: fe98318e585ef838981819ba29edb78ae88b4a471f2202c9b04de3087c967fd7

Local checks: 69 assertions passed, including six synthetic CPU LR/RF fits, parameter contract, deterministic sampling, all-positive retention, notebook syntax and embedded source hashes. XGB GPU and Gold-scale end-to-end execution have not been verified. NB20 0/12 completed. Existing 2018 benchmarks are already observed; 2024 remains the final holdout subject to group approval.
