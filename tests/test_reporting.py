import pytest

from src.contracts import ModelResult
from src.reporting import COMPARISON_COLUMNS, check_success_criteria, comparison_table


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
