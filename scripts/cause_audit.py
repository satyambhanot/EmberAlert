"""Check whether the ``cause_group`` feature leaks the outcome.

Run from the repository root: ``python scripts/cause_audit.py``

67 fires are labelled "Under Investigation" and 27% of them became large. A fire that is still being investigated is
probably an important one, so this label may carry information that is not available at the initial assessment. The
script scores two models with out-of-fold average precision (5 stratified folds, training rows only) on three
versions of the features:

(a) as now: "Under Investigation" is grouped with Human/other
(b) "Under Investigation" kept as its own category
(c) ``cause_group`` removed

Decision rule: if removing ``cause_group`` changes both average precisions by less than 0.01, remove it.
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import build_features, build_preprocessor, load_raw_data, make_target
from src.splits import make_cv, stratified_split

THRESHOLD = 0.01


def make_variants(raw):
    """Return the three feature versions as a dict from variant name to feature DataFrame.

    ``build_features`` no longer contains ``cause_group`` (this audit is why), so variants (a) and (b) add the column
    back here.
    """
    X = build_features(raw)
    lightning = raw["GENERAL_CAUSE"] == "Lightning"
    under_investigation = raw["GENERAL_CAUSE"] == "Under Investigation"
    as_now = np.where(lightning, "Lightning", "Human/other")
    own_category = np.where(under_investigation, "Under Investigation", as_now)
    return {
        "a_as_now": X.assign(cause_group=as_now),
        "b_own_category": X.assign(cause_group=own_category),
        "c_removed": X,
    }


def _preprocessor(X, scale_numeric):
    """Shared preprocessor; any column of ``X`` the template does not know (``cause_group``) is one-hot encoded."""
    template = build_preprocessor(scale_numeric=scale_numeric)
    known = {c for _, _, cols in template.transformers for c in cols}
    extra = [c for c in X.columns if c not in known]
    return ColumnTransformer(
        [(name, step, cols + extra if name == "cat" else cols) for name, step, cols in template.transformers]
    )


def oof_average_precision(X, y, cv):
    """Out-of-fold average precision of Logistic Regression and Gradient Boosting on ``X``."""
    scores = {"logreg": np.zeros(len(y)), "gb": np.zeros(len(y))}
    for train_idx, val_idx in cv.split(X, y):
        X_tr, X_val, y_tr = X.iloc[train_idx], X.iloc[val_idx], y.iloc[train_idx]

        logreg = Pipeline(
            [
                ("prep", _preprocessor(X, scale_numeric=True)),
                ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)),
            ]
        ).fit(X_tr, y_tr)
        scores["logreg"][val_idx] = logreg.decision_function(X_val)

        gb = Pipeline(
            [
                ("prep", _preprocessor(X, scale_numeric=False)),
                ("clf", GradientBoostingClassifier(n_estimators=100, random_state=0)),
            ]
        ).fit(X_tr, y_tr, clf__sample_weight=compute_sample_weight("balanced", y_tr))
        scores["gb"][val_idx] = gb.predict_proba(X_val)[:, 1]
    return {name: average_precision_score(y, s) for name, s in scores.items()}


def main():
    """Print the audit table and the decision."""
    raw = load_raw_data()
    y = make_target(raw)
    cv = make_cv()

    results = {}
    for name, X in make_variants(raw).items():
        X_train, _, y_train, _ = stratified_split(X, y)
        results[name] = oof_average_precision(X_train, y_train, cv)

    print(f"{'variant':<16}{'logreg_oof_ap':>15}{'gb_oof_ap':>12}")
    for name, ap in results.items():
        print(f"{name:<16}{ap['logreg']:>15.3f}{ap['gb']:>12.3f}")

    change = {m: abs(results["c_removed"][m] - results["a_as_now"][m]) for m in ("logreg", "gb")}
    print(f"\nchange when cause_group is removed: logreg {change['logreg']:.3f}, gb {change['gb']:.3f}")
    if max(change.values()) < THRESHOLD:
        print(f"Decision: REMOVE cause_group (both changes are below {THRESHOLD}).")
    else:
        print(f"Decision: KEEP cause_group (at least one change is {THRESHOLD} or more); choose the safest variant.")


if __name__ == "__main__":
    main()
