"""Re-run the final models on a chronological split: train on 2006 to 2021, test on 2022 to 2025.

Run from the repository root: ``python scripts/chronological_check.py``

The main evaluation uses a random stratified 80/20 split. Big fire seasons cluster in time, so that split can put the
same season in both the training and the test set. This script keeps the tuned settings from
``results/best_params.json`` (no new search, so no new tuning on the later years), refits every model on the earlier
fires and scores it on the later ones. The tables go to ``results/chronological/`` and the frozen tables in
``results/`` are not touched.
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import registry, splits
from src.features import build_features, load_raw_data, make_target
from src.runner import run_all

FROZEN_DIR = Path("results")
OUTPUT_DIR = FROZEN_DIR / "chronological"


def main() -> None:
    """Fit every model on the 2006 to 2021 fires, score it on 2022 to 2025 and print the comparison."""
    raw = load_raw_data()
    X, y = build_features(raw), make_target(raw)
    train, test = splits.chronological_split(raw)
    print(f"train: {int(train.sum())} fires ({int(y[train].sum())} large)")
    print(f"test: {int(test.sum())} fires ({int(y[test].sum())} large)")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(FROZEN_DIR / "best_params.json", OUTPUT_DIR / "best_params.json")

    results = run_all(
        registry.discover_specs(),
        X[train],
        y[train],
        X[test],
        y[test],
        cv=splits.make_cv(),
        run_tuning=False,
        results_dir=OUTPUT_DIR,
    )
    table = pd.DataFrame(
        {
            "model": [r.name for r in results],
            "test_ap": [r.test_ap for r in results],
            "recall_10": [r.recall_10 for r in results],
            "recall_5": [r.recall_5 for r in results],
        }
    ).sort_values("test_ap", ascending=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
