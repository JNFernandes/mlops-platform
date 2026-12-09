"""Drift detection with Evidently."""

from mlops_platform.monitoring.drift import detect_drift


def test_no_drift_on_the_same_distribution(base_df, tmp_path):
    X = base_df.drop(columns=["target"])
    result = detect_drift(X.iloc[:100], X.iloc[100:], tmp_path / "report.html")
    assert not result.drifted
    assert result.report_path.exists()


def test_detects_shifted_columns(base_df, tmp_path):
    X = base_df.drop(columns=["target"])
    shifted = X.iloc[100:].copy()
    shifted[["f0", "f1"]] += 5  # move two of five columns far away

    result = detect_drift(X.iloc[:100], shifted, tmp_path / "report.html", share_threshold=0.3)

    assert result.drifted
    assert {"f0", "f1"} <= set(result.drifted_columns)
