import pytest

from src.contracts import ModelResult, ModelSpec
from src.reporting import COMPARISON_COLUMNS, check_success_criteria, comparison_table, training_summary


def _result(name, family, test_ap, recall_10=0.855, recall_5=0.704):
    return ModelResult(
        name=name,
        family=family,
        best_params={},
        oof_ap=test_ap,
        train_ap=test_ap,
        test_ap=test_ap,
        test_roc_auc=0.8,
        recall_10=recall_10,
        recall_10_ci=(recall_10 - 0.1, recall_10 + 0.1),
        recall_5=recall_5,
        recall_5_ci=(recall_5 - 0.1, recall_5 + 0.1),
        precision_10=0.5,
        cutoff=0.4,
        flagged_share=0.1,
        test_scores=[],
    )


def _passing_table():
    return comparison_table(
        [
            _result("dummy", "baseline", 0.03),
            _result("size_only_logreg", "baseline", 0.44),
            _result("logreg", "linear", 0.62),
            _result("linear_svc", "linear", 0.58),
            _result("random_forest", "non-linear", 0.55),
            _result("gradient_boosting", "non-linear", 0.53),
            _result("svc", "non-linear", 0.50),
        ]
    )


def test_comparison_table_shape_and_order():
    table = _passing_table()

    assert len(table) == 7
    assert list(table.columns) == COMPARISON_COLUMNS
    assert table["test_ap"].is_monotonic_decreasing
    assert table.iloc[0]["model"] == "logreg"


def test_check_success_criteria_passes_all_targets():
    results = check_success_criteria(_passing_table())

    assert results["best_model"] == "logreg"
    assert results["beats_baselines_ap"] is True
    assert results["recall10_ok"] is True
    assert results["recall5_ok"] is True
    assert results["best_test_ap"] == 0.62
    assert results["baseline_best_ap"] == 0.44
    assert results["best_recall_10"] == pytest.approx(0.855)
    assert results["best_recall_5"] == pytest.approx(0.704)


def test_check_success_criteria_fails_baseline_comparison():
    table = comparison_table(
        [
            _result("dummy", "baseline", 0.03),
            _result("size_only_logreg", "baseline", 0.44),
            _result("logreg", "linear", 0.40),
        ]
    )

    assert check_success_criteria(table)["beats_baselines_ap"] is False


def test_check_success_criteria_fails_recall_target():
    table = comparison_table([_result("dummy", "baseline", 0.03), _result("logreg", "linear", 0.62, recall_10=0.78)])

    assert check_success_criteria(table)["recall10_ok"] is False


def test_stretch_goal_can_fail_independently():
    table = comparison_table([_result("dummy", "baseline", 0.03), _result("logreg", "linear", 0.62, recall_5=0.60)])
    results = check_success_criteria(table)

    assert results["recall10_ok"] is True
    assert results["recall5_ok"] is False


def test_baseline_with_highest_ap_is_not_selected_as_best_model():
    table = comparison_table([_result("baseline", "baseline", 0.9), _result("logreg", "linear", 0.4)])

    assert check_success_criteria(table)["best_model"] == "logreg"


def test_training_summary_has_settings_and_training_scores_only():
    result = _result("logreg", "linear", 0.62)
    result = ModelResult(**{**result.__dict__, "best_params": {"clf__C": 0.1}, "oof_ap": 0.60, "train_ap": 0.65})
    spec = ModelSpec(
        name="logreg",
        family="linear",
        build_pipeline=lambda: None,
        param_grid={"clf__C": [0.01, 0.1, 1.0]},
        score_method="decision_function",
        tune_fraction=0.25,
    )

    table = training_summary([result], [spec], ["logreg"])

    assert list(table.columns) == ["model", "grid size", "tuned on", "chosen settings", "train AP", "out-of-fold AP"]
    row = table.iloc[0]
    assert (row["grid size"], row["tuned on"], row["chosen settings"]) == (3, "25% of rows", "C=0.1")
    assert (row["train AP"], row["out-of-fold AP"]) == (0.65, 0.60)


def test_training_summary_follows_the_requested_order_and_marks_untuned_models():
    results = [_result("dummy", "baseline", 0.03), _result("logreg", "linear", 0.62)]
    specs = [
        ModelSpec(
            name=r.name, family=r.family, build_pipeline=lambda: None, param_grid={}, score_method="predict_proba"
        )
        for r in results
    ]

    table = training_summary(results, specs, ["logreg", "dummy"])

    assert list(table["model"]) == ["logreg", "dummy"]
    assert list(table["chosen settings"]) == ["none", "none"]
    assert list(table["tuned on"]) == ["not tuned", "not tuned"]


def test_check_success_criteria_needs_a_baseline_and_a_model():
    table = _passing_table()
    with pytest.raises(ValueError, match="baseline"):
        check_success_criteria(table[table["family"] != "baseline"])
    with pytest.raises(ValueError, match="non-baseline"):
        check_success_criteria(table[table["family"] == "baseline"])
