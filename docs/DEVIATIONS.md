# Deviations from the proposal

Every change we make to the plan in the proposal is logged here, with the reason. The video (slides 18 and 19) and the
report's deviations and limitations section refer back to this file.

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
is an extra check on the final models, not a replacement for the main split.

**Result.** `python scripts/chronological_check.py` refits all eight models with their saved settings (no new search)
and writes `results/chronological/`. Every non-baseline model still finds at least 80% of the large fires in the top
10% (0.807 to 0.830). The order of the models changes: the linear SVC, the RBF SVC and Logistic Regression lead (test AP
0.733 to 0.735), and Gradient Boosting falls to 0.687. Later fires are 6.2% large against 3.3% in the random split, so
AP is not comparable between the two splits, only the order and the recall are.

## LinearSVC (extra comparison)

Proposal v5 specifies one linear model, Logistic Regression. We added a scaled, class-balanced `LinearSVC` to
check whether the linear-model choice changes performance. Its decision scores are used because `LinearSVC` does not
provide probabilities; `C` is searched over 0.01, 0.1 and 1.0.

**Result.** The search chose `C = 0.01`, the smallest value in the grid. `LinearSVC` reaches an out-of-fold AP of 0.629
and a test AP of 0.601 (recall 0.860 at a 10% budget), against 0.625, 0.599 and 0.866 for Logistic Regression. The two
linear models are within 0.003 of each other, so the choice of linear model does not change the conclusion, and
Gradient Boosting stays the best model (test AP 0.610).

## SVC tuned on 25% of the rows

The proposal says every model is tuned by cross-validated grid search on the training set. The RBF SVC is too slow for
that, so `src/tuning.py` searches its grid on a stratified 25% subset of the training rows and then fits the final model
on all of them. `svc_subset_check` in `src/models/kernel_distance.py` checks the shortcut: on the full training split
the same settings (`C = 0.5`, `gamma = 0.003`) win at 25%, 50% and 100% of the rows (cross-validated AP 0.617, 0.631 and
0.629). The winner is at the corner of the grid (smallest `C` and `gamma`), so a wider grid might find a better setting.

## Second recall target

`check_success_criteria` also tests Recall@5% >= 0.65. That target is not in the proposal, which only asks for about 80%
of large fires in the top 10%. The best model passes both (0.871 at 10%, 0.688 at 5%).

## Measures the proposal mentioned but we did not report

- **F1.** The proposal lists F1 among the metrics. We did not compute it. We report average precision, ROC AUC, and
  recall and precision at the 10% and 5% budgets.
- **Confusion matrices.** The proposal says "confusion matrices"; we draw one, for the best model only.
- **A limit on false alarms.** The proposal says we would set one after seeing the baselines. We did not. Step 6 of the
  notebook reports the false alarms per large fire at the 10% budget (2.44 for Gradient Boosting) and leaves the limit
  to the client.

## Missing-value ablation (extra check)

**Question.** Weather, spread rate, temperature, wind speed and relative humidity are missing together for 2,835 fires
and none of those became large, so giving categorical missing values their own `"missing"` level may carry signal.

**Method.** `python scripts/missing_value_ablation.py` runs the best model (Gradient Boosting, frozen settings) twice
with `run_all` on the same stratified split and 5 folds: once with `missing_as_category=True` and once with
`missing_as_category=False` (most-frequent imputation). The result is saved to `results/missing_value_ablation.csv`.

| categorical imputation | oof_ap | test_ap | recall_10 |
|---|---:|---:|---:|
| explicit missing category (`True`) | 0.620 | 0.610 | 0.871 |
| most-frequent imputation (`False`) | 0.619 | 0.614 | 0.860 |
| difference (`True` minus `False`) | +0.000 | -0.004 | +0.011 |

**Decision.** Extra analysis only, not a change to the pipeline. Explicit `"missing"` levels slightly raise
out-of-fold AP (+0.0004) and Recall@10% (+0.011) while slightly lowering test AP (-0.004), so the effect is small and
mixed within test-set uncertainty.

