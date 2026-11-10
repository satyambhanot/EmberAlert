"""Reproduce the baseline numbers quoted in the proposal.

Run from the repository root: ``python scripts/baseline_check.py``

Prints the fire counts per size class and the area burned by all fires and by large ones. Then it scores a logistic
regression that only sees the log of the fire size at assessment (5-fold out-of-fold scores): average precision and
the share of large fires found in the top 10% and top 5% of scores.
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import build_features, load_raw_data, make_target


def recall_at_budget(y, score, budget):
    """Share of large fires in the top ``budget`` of fires by score (ties go by row order)."""
    n_flag = round(budget * len(y))
    order = np.argsort(-score, kind="stable")
    return y.to_numpy()[order[:n_flag]].sum() / y.sum()


def main():
    """Print the size-only baseline numbers quoted in the proposal."""
    raw = load_raw_data()
    y = make_target(raw)
    X = build_features(raw)[["log_assessment_ha"]].fillna(0)  # size at assessment is always filled in

    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    score = cross_val_predict(model, X, y, cv=cv, method="decision_function")

    print(raw["SIZE_CLASS"].value_counts().sort_index().to_string())
    print(f"fires: {len(y)}, large: {y.sum()} ({y.mean():.1%}), small: {(y == 0).sum()} ({1 - y.mean():.1%})")
    area_all, area_large = raw["CURRENT_SIZE"].sum(), raw.loc[y == 1, "CURRENT_SIZE"].sum()
    print(f"area burned: all {area_all:,.0f} ha, large {area_large:,.0f} ha ({area_large / area_all:.1%})")
    print(f"average precision:           {average_precision_score(y, score):.3f}")
    print(f"recall when flagging top 10%: {recall_at_budget(y, score, 0.10):.1%}")
    print(f"recall when flagging top 5%:  {recall_at_budget(y, score, 0.05):.1%}")


if __name__ == "__main__":
    main()
