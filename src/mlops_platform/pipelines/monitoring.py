"""Generic monitoring tasks. Every project reuses them."""

from pathlib import Path

import pandas as pd
from prefect import get_run_logger, task
from prefect.cache_policies import NO_CACHE

from mlops_platform.monitoring.drift import DriftResult, detect_drift


@task(cache_policy=NO_CACHE)
def check_drift(
    reference: pd.DataFrame, current: pd.DataFrame, report_path: Path, share_threshold: float
) -> DriftResult:
    result = detect_drift(reference, current, report_path, share_threshold)
    logger = get_run_logger()
    logger.info(
        "Drifted columns: %.0f%% (alarm at %.0f%%)", result.share * 100, share_threshold * 100
    )
    if result.drifted:
        logger.warning("DATA DRIFT in: %s", ", ".join(result.drifted_columns))
    logger.info("Report: %s", result.report_path)
    return result
