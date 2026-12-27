# FraudGuard AI • PaySim evaluation

The full archive contained 6,362,620 mobile-money events with 8,213 simulated fraud labels. No rows were sampled out. This is a research benchmark. The results do not establish performance on real payments.

## Chronological design

| Stage | Steps | Events | Frauds |
|---|---:|---:|---:|
| Initial fit | 1–226 | 2,847,035 | 2,541 |
| Hard-negative mining | 227–280 | 945,786 | 634 |
| Candidate selection | 281–327 | 779,935 | 512 |
| Probability calibration | 328–350 | 371,159 | 214 |
| Review threshold | 351–374 | 398,553 | 278 |
| Locked test | 375–743 | 1,020,152 | 4,034 |

All candidates fit the first two windows. A pilot trained on the first window identified 47,095 legitimate events in the highest-scoring 5% of the second window. One depth-three XGBoost variant doubled their training weight. The feature set uses log amount, round-hundred indicator, five transaction type indicators, log earlier incoming count and two cyclic hour features. Hour is a simulator phase, not an inferred local time zone. Balance fields, absolute step, account IDs, the existing fraud flag and target are excluded. Unlabeled earlier hours update receiver history even in the holdout.

| Model | Validation average precision |
|---|---:|
| Weighted logistic regression | 0.02769 |
| Balanced random forest | 0.10807 |
| Depth-six XGBoost | 0.16905 |
| Depth-three XGBoost | 0.32414 |
| Depth-three XGBoost with hard negatives | **0.34220** |

The selected model used sigmoid calibration followed by a separate F2 threshold search. The locked cutoff was 0.10399271444302392. Calibration reduced test Brier loss from 0.003684 to 0.002792. Brier improvement alone does not establish reliable probabilities under drift.

## Held-out results

| Actual | Alert | No alert |
|---|---:|---:|
| Fraud | 1,665 | 2,369 |
| Legitimate | 531 | 1,015,587 |

Precision 75.82% • recall 41.27% • F1 53.45% • false positive rate 0.0523% • ROC-AUC 0.97477 • average precision 0.56815 • trapezoidal PR-AUC 0.56903. Accuracy was 99.72%. Predicting every event legitimate would already yield 99.60% accuracy.

**Where it fails.** The detector missed 1,190 cash-outs and 1,179 transfers. Fraud prevalence rose from 0.070% in the threshold window to 0.395% in the test window. In the first two simulation days represented in the test set (day 16 partial and day 17), 154 of 255 alerts were correct, or 60.39%. On day 31 every event was labeled fraud. A single precision estimate hides this variation. These observations do not identify a cause for each miss.

**Verification.** audit_paysim.py rebuilt earlier receiver counts by a second algorithm, recomputed all holdout metrics and replayed five cases per confusion-matrix cell through FastAPI against a restored SQLite snapshot. All 20 matched scores and counts, returned graph and policy evidence and excluded same-hour and later history. All 59 automated tests also passed with the trained model loaded. Detailed counts are in audit.json and errors.csv.

**Next experiment.** Evaluate rolling validation on development windows and compare recall at a fixed daily review budget. Use a new simulation period for any future claim of out-of-sample improvement. Never adjust the current model based on these held-out labels and reuse these numbers as independent evidence.

![PaySim model evaluation](evaluation.png)
