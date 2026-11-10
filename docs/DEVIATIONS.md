# Deviations from the proposal

Every change we make to the plan in the proposal is logged here, with the reason. The video (segment A) and the report
(section 6) refer back to this file.

## cause_group audit

**Question.** `GENERAL_CAUSE` has 67 fires labelled "Under Investigation", and 27% of them became large (3.3% overall).
A fire that is still being investigated long after it started is probably an important one, so the label may leak the
outcome and inflate the models.

**Method.** `python scripts/cause_audit.py` scores Logistic Regression (`C=0.1`, balanced, scaled) and Gradient Boosting
(100 trees, balanced sample weights) with out-of-fold average precision on the training rows (5 stratified folds, seed
0), on three versions of the features:

| variant | logreg_oof_ap | gb_oof_ap |
|---|---|---|
| a. as now ("Under Investigation" grouped with Human/other) | 0.625 | 0.618 |
| b. "Under Investigation" kept as its own category | 0.627 | 0.615 |
| c. `cause_group` removed | 0.625 | 0.614 |

**Decision rule.** If removing `cause_group` changes both average precisions by less than 0.01, remove it: it is the
simplest option and carries no leakage risk. Otherwise keep the safest variant that scores well.

**Decision.** Remove `cause_group`. Removing it changed the average precision by 0.000 (logistic regression) and 0.003
(gradient boosting), both below 0.01, so the rule says remove it. `build_features` then returns 18 features (9
categorical, 9 numeric) instead of 19.

## Chronological split (extra check)

Proposal v5 only describes a random stratified 80/20 split. Big fire seasons cluster in time, so a random split can
put the same season in both the training and the test set. `chronological_split` in `src/splits.py` offers a second
view: train on fires from 2006 to 2021 (22,913 fires, 627 large) and test on 2022 to 2025 (4,915 fires, 305 large). It
is an additional robustness check on the final models, not a replacement for the main split.

## Additional linear model

| Date | What changed | Proposal v5 said | Why | Owner |
|---|---|---|---|---|
| 2026-11-10 | Added a balanced, scaled LinearSVC alongside Logistic Regression for comparison. | Use one linear model, Logistic Regression. | Check whether the choice of linear decision function changes model performance; this is an additional comparison, not a replacement for Logistic Regression. | Md Jubayer Khan |
