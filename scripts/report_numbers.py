"""Print the report numbers that the notebook does not show.

Run from the repository root: ``python scripts/report_numbers.py`` (about 10 minutes).

* the largest Logistic Regression coefficients (report section 3), using the settings in ``results/best_params.json``
* the Random Forest training and validation AP by ``max_depth`` (report section 4)
* the SVC grid search on 25%, 50% and 100% of the training rows (``docs/DEVIATIONS.md``)

All three use the same stratified 80/20 split and 5 folds as the notebook, and none touches the test set.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import registry, splits
from src.features import build_features, load_raw_data, make_target
from src.models.kernel_distance import svc_subset_check
from src.models.linear import explain_logreg
from src.models.trees import tree_overfitting_curve
from src.tuning import TunedModel, fit_final


def main() -> None:
    """Fit on the training split and print the three tables."""
    raw = load_raw_data()
    X_train, _, y_train, _ = splits.stratified_split(build_features(raw), make_target(raw))
    cv = splits.make_cv()

    spec = next(spec for spec in registry.discover_specs() if spec.name == "logreg")
    best_params = json.loads(Path("results/best_params.json").read_text())["logreg"]
    tuned = TunedModel(spec, best_params, float("nan"), spec.build_pipeline().set_params(**best_params))
    print("Logistic Regression coefficients:")
    print(explain_logreg(fit_final(tuned, X_train, y_train)).round(2).to_string(index=False))

    print("\nRandom Forest by max_depth:")
    print(tree_overfitting_curve(X_train, y_train, cv).round(3).to_string(index=False))

    print("\nSVC grid search on a share of the training rows:")
    print(svc_subset_check(X_train, y_train, cv, fractions=(0.25, 0.5, 1.0)).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
