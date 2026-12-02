from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from scripts.missing_value_ablation import run_ablation, spec_with_missing_setting
from src.contracts import ModelSpec
from src.features import build_preprocessor
from src.splits import make_cv, stratified_split


def _sample_spec() -> ModelSpec:
    return ModelSpec(
        name="logreg",
        family="linear",
        build_pipeline=lambda: Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
            ]
        ),
        param_grid={"clf__C": [0.1]},
        score_method="decision_function",
    )


def test_spec_with_missing_setting_controls_missing_category(wildfire_sample):
    X, _ = wildfire_sample
    spec = _sample_spec()

    prep_with = spec_with_missing_setting(spec, True).build_pipeline().named_steps["prep"].fit(X)
    prep_without = spec_with_missing_setting(spec, False).build_pipeline().named_steps["prep"].fit(X)

    assert any(name.endswith("_missing") for name in prep_with.get_feature_names_out())
    assert not any(name.endswith("_missing") for name in prep_without.get_feature_names_out())


def test_run_ablation_returns_both_variants_with_metrics(wildfire_sample, tmp_path):
    X, y = wildfire_sample
    X_train, X_test, y_train, y_test = stratified_split(X, y)
    table = run_ablation(
        spec=_sample_spec(),
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        cv=make_cv(n_splits=3),
        best_params={"clf__C": 0.1},
        work_dir=tmp_path,
    )

    assert len(table) == 2
    assert table["missing_as_category"].tolist() == [True, False]
    assert {"test_ap", "recall_10", "oof_ap"}.issubset(table.columns)
    assert ((table["test_ap"] >= 0.0) & (table["test_ap"] <= 1.0)).all()
    assert ((table["recall_10"] >= 0.0) & (table["recall_10"] <= 1.0)).all()
