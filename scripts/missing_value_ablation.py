"""Compare the best model with and without explicit categorical missing levels.

Run from the repository root: ``python scripts/missing_value_ablation.py``

Reuses the stratified 80/20 split, 5-fold CV and frozen ``gradient_boosting`` parameters from
``results/best_params.json``, writing only ``results/missing_value_ablation.csv``.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import splits  # noqa: E402
from src.contracts import ModelSpec  # noqa: E402
from src.features import build_features, build_preprocessor, load_raw_data, make_target  # noqa: E402
from src.models.trees import get_specs  # noqa: E402
from src.runner import BEST_PARAMS_FILE, run_all  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
OUTPUT_PATH = RESULTS_DIR / "missing_value_ablation.csv"


def spec_with_missing_setting(spec: ModelSpec, missing_as_category: bool) -> ModelSpec:
    """Return a copy of ``spec`` whose preprocessor sets ``missing_as_category``."""

    def build_pipeline():
        pipeline = spec.build_pipeline()
        num_steps = next(
            transformer for name, transformer, _ in pipeline.named_steps["prep"].transformers if name == "num"
        ).named_steps
        scale_numeric = "standardscaler" in num_steps
        pipeline.set_params(
            prep=build_preprocessor(scale_numeric=scale_numeric, missing_as_category=missing_as_category)
        )
        return pipeline

    return replace(spec, build_pipeline=build_pipeline)


def run_ablation(
    spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: Any,
    best_params: dict,
    work_dir: Path | None = None,
) -> pd.DataFrame:
    """Run ``spec`` with ``missing_as_category=True`` and ``False`` via ``run_all``."""
    rows = []
    parent_dir = work_dir or RESULTS_DIR
    parent_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent_dir, prefix="missing_ablation_") as temp_root:
        for missing_as_category in (True, False):
            run_dir = Path(temp_root) / str(missing_as_category)
            run_dir.mkdir()
            (run_dir / BEST_PARAMS_FILE).write_text(json.dumps({spec.name: best_params}), encoding="utf-8")

            ablation_spec = spec_with_missing_setting(spec, missing_as_category)
            result = run_all(
                specs=[ablation_spec],
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                cv=cv,
                run_tuning=False,
                results_dir=run_dir,
            )[0]
            rows.append(
                {
                    "variant": "explicit missing category" if missing_as_category else "most-frequent imputation",
                    "missing_as_category": missing_as_category,
                    "oof_ap": result.oof_ap,
                    "test_ap": result.test_ap,
                    "test_roc_auc": result.test_roc_auc,
                    "recall_10": result.recall_10,
                    "recall_10_lo": result.recall_10_ci[0],
                    "recall_10_hi": result.recall_10_ci[1],
                    "recall_5": result.recall_5,
                    "precision_10": result.precision_10,
                    "flagged_share": result.flagged_share,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Run the missing-value ablation for the best model and save the comparison CSV."""
    spec = next(s for s in get_specs() if s.name == "gradient_boosting")
    best_params = json.loads((RESULTS_DIR / BEST_PARAMS_FILE).read_text(encoding="utf-8"))[spec.name]

    raw = load_raw_data()
    X, y = build_features(raw), make_target(raw)
    X_train, X_test, y_train, y_test = splits.stratified_split(X, y)

    table = run_ablation(spec, X_train, y_train, X_test, y_test, splits.make_cv(), best_params)
    table.to_csv(OUTPUT_PATH, index=False)

    diff_ap = table.loc[0, "test_ap"] - table.loc[1, "test_ap"]
    diff_recall = table.loc[0, "recall_10"] - table.loc[1, "recall_10"]
    print(table[["variant", "oof_ap", "test_ap", "recall_10", "precision_10"]].round(3).to_string(index=False))
    print(f"\nDifference (explicit missing minus most-frequent): test AP {diff_ap:+.3f}, Recall@10% {diff_recall:+.3f}")


if __name__ == "__main__":
    main()
