import pytest

from scripts.baseline_check import main, recall_at_budget
from src.metrics import recall_at_budget as shared_recall_at_budget


def test_baseline_check_uses_shared_recall_metric():
    assert recall_at_budget is shared_recall_at_budget


@pytest.mark.integration
def test_main_prints_proposal_baseline_results(capsys):
    main()

    output = capsys.readouterr().out
    assert "fires: 27828, large: 932 (3.3%), small: 26896 (96.7%)" in output
    assert "average precision:           0.505" in output
    assert "recall when flagging top 10%: 74.4%" in output
    assert "recall when flagging top 5%:  59.1%" in output
