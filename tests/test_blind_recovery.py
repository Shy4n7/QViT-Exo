import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from blind_recovery_tess import matches, observable_transits

TRUTH = {"period": 4.0, "epoch": 1500.0, "duration": 0.1}


def test_only_the_right_period_at_the_right_time_counts():
    def found(period, epoch):
        return matches({"period": period, "epoch": epoch, "duration": 0.1}, TRUTH)
    assert found(4.001, 1508.02) == "exact"
    assert found(2.0, 1502.0) == "alias"
    assert found(8.0, 1504.0) == "alias"
    assert found(3.99, 1500.0 + 4.0 * 185) == "exact"
    assert found(4.0, 1501.5) == "none"
    assert found(3.0, 1500.0) == "none"


def test_observable_transits():
    assert observable_transits({"windows": "[[1499.0, 1509.0]]"}, TRUTH) == 3
    assert observable_transits({"windows": "[[1499.0, 1509.0], [2001.0, 2005.0]]"}, TRUTH) == 4
