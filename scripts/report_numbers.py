"""Print the report numbers that need a slow run, and save the two slow tables for the notebook.

Run from the repository root: ``python scripts/report_numbers.py`` (about 10 minutes).

* the largest Logistic Regression coefficients (report: baselines and linear models), using the settings in
  ``results/best_params.json``
* the Random Forest training and validation AP by ``max_depth`` (report: tree models), saved to
  ``results/depth_curve.csv``
* the SVC grid search on 25%, 50% and 100% of the training rows (``docs/DEVIATIONS.md``), saved to
  ``results/svc_subset_check.csv``
* the tied scores of k-NN, using its out-of-fold scores (report: kernel and distance models)

All four use the same stratified 80/20 split and 5 folds as the notebook, and none touches the test set. The notebook
reads the two CSV files instead of repeating the slow searches.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import registry, splits
from src.features import build_features, load_raw_data, make_target
from src.metrics import alert_cutoff
from src.models.kernel_distance import score_tie_report, svc_subset_check
from src.models.linear import explain_logreg
from src.models.trees import tree_overfitting_curve
from src.tuning import fit_final, oof_scores, tuned_from_params

RESULTS_DIR = Path("results")


def main() -> None:
    """Fit on the training split, print the three tables and save the two slow ones."""
    raw = load_raw_data()
    X_train, _, y_train, _ = splits.stratified_split(build_features(raw), make_target(raw))
    cv = splits.make_cv()

    specs = {spec.name: spec for spec in registry.discover_specs()}
    saved_params = json.loads((RESULTS_DIR / "best_params.json").read_text())
    tuned = tuned_from_params(specs["logreg"], saved_params["logreg"])
    print("Logistic Regression coefficients:")
    print(explain_logreg(fit_final(tuned, X_train, y_train)).round(2).to_string(index=False))

    depth_curve = tree_overfitting_curve(X_train, y_train, cv)
    depth_curve.to_csv(RESULTS_DIR / "depth_curve.csv", index=False)
    print("\nRandom Forest by max_depth:")
    print(depth_curve.fillna("None").round(3).to_string(index=False))

    subset_check = svc_subset_check(X_train, y_train, cv, fractions=(0.25, 0.5, 1.0))
    subset_check.insert(1, "C", subset_check["best_params"].map(lambda params: params["clf__C"]))
    subset_check.insert(2, "gamma", subset_check["best_params"].map(lambda params: params["clf__gamma"]))
    subset_check = subset_check.drop(columns="best_params")
    subset_check.to_csv(RESULTS_DIR / "svc_subset_check.csv", index=False)
    print("\nSVC grid search on a share of the training rows:")
    print(subset_check.round(3).to_string(index=False))

    knn_oof = oof_scores(tuned_from_params(specs["knn"], saved_params["knn"]), X_train, y_train, cv)
    ties = score_tie_report(knn_oof)
    lowest = knn_oof == knn_oof.min()
    print("\nk-NN out-of-fold scores:")
    print(f"  {ties['n_distinct']:,} distinct scores for {ties['n_rows']:,} fires")
    print(
        f"  {lowest.sum():,} fires ({lowest.mean():.1%}) share the lowest score, {y_train[lowest].sum()} of them large"
    )
    cutoff = alert_cutoff(knn_oof)
    print(f"  alert cutoff for a 10% budget: {cutoff:.4f}, fires tied at the cutoff: {(knn_oof == cutoff).sum()}")


if __name__ == "__main__":
    main()
