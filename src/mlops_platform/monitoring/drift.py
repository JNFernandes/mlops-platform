"""Data drift: are production inputs still similar to the data the model was trained on?

For each column, Evidently runs a statistical test comparing the two distributions.
If too many columns changed, the model is seeing a different world than it learned from.
"""
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

log = logging.getLogger(__name__)


@dataclass
class DriftResult:
    drifted: bool
    share: float                 # fraction of columns that drifted
    drifted_columns: list[str]
    report_path: Path            # full visual report (HTML)


def _column_drifted(method: str, value: float, threshold: float) -> bool:
    # p-value tests (e.g. K-S): a SMALL value means drift.
    # Distance metrics (e.g. Wasserstein): a LARGE value means drift.
    return value < threshold if "p_value" in method else value >= threshold


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    report_path: Path,
    share_threshold: float = 0.3,
) -> DriftResult:
    columns = [c for c in reference.columns if c in current.columns]
    snapshot = Report([DataDriftPreset()]).run(
        current_data=current[columns], reference_data=reference[columns]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(report_path))

    drifted_columns = []
    for metric in snapshot.dict()["metrics"]:
        cfg = metric["config"]
        if cfg.get("type", "").endswith("ValueDrift"):  # one entry per column
            if _column_drifted(cfg["method"], float(metric["value"]), cfg["threshold"]):
                drifted_columns.append(cfg["column"])

    share = len(drifted_columns) / len(columns)
    result = DriftResult(share >= share_threshold, share, drifted_columns, report_path)
    log.info("Drift: %d/%d columns (%.0f%%) -> %s",
             len(drifted_columns), len(columns), share * 100,
             "DRIFT" if result.drifted else "ok")
    return result