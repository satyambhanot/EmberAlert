# Implementation notes (from proposal review)

Things the person writing the model code should know. Not part of the proposal.

- **Gradient Boosting class weights.** `GradientBoostingClassifier` has no `class_weight`. Compute
  `w = compute_sample_weight("balanced", y_train)` and call
  `grid.fit(X_train, y_train, clf__sample_weight=w)` (the `clf__` prefix is the pipeline step name).
  `GridSearchCV` splits the weights per fold. Tested with scikit-learn 1.9.1.
  `HistGradientBoostingClassifier` has a real `class_weight` and handles NaN natively if we want to switch.
- **Alert cutoff.** Get out-of-fold training scores with `cross_val_predict(..., method="decision_function")`
  (SVMs) or `"predict_proba"` (others), take `np.percentile(scores, 90)`, apply it unchanged to the test scores.
- **Recall at a budget.** Rank test fires by score and take exactly the top 10% (and 5%); break ties by row order,
  as in `scripts/baseline_check.py`. A `>= 90th percentile` rule flags 12.6% for the size-only model because the
  size column has only 262 distinct values.
- **Report intervals.** Test set has about 186 large fires, so give recall with a 95% bootstrap interval.
- **Missing-value ablation.** Weather/spread/temperature/wind/humidity are missing together for 2,925 fires and none
  of those became large. Run the models with and without the "missing" categories and report the difference.
- **"Under Investigation" cause.** `GENERAL_CAUSE` has 67 fires labelled "Under Investigation" (27% large). They fall
  into "Human/other" in `cause_group`. Confirm in the data dictionary that the coarse cause is recorded at assessment.
- **Baseline numbers.** `python scripts/baseline_check.py` gives AP 0.505, recall 74.4% at top 10%, 59.1% at top 5%.
