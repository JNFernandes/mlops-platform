"""Generic training pipeline built from Prefect tasks. Every project reuses it.

prepare_data -> train_candidate (x N) -> gate
"""

from collections.abc import Callable

from prefect import get_run_logger, task
from prefect.cache_policies import NO_CACHE

from mlops_platform.core.interfaces import BaseDataset, DataSplits, ModelAdapter
from mlops_platform.core.registry import GateResult, promote_best
from mlops_platform.core.tracking import train_and_track


# NO_CACHE: always re-run. Our inputs are Python objects Prefect can't fingerprint,
# and we WANT fresh data/training on every pipeline run.
@task(retries=2, retry_delay_seconds=10, cache_policy=NO_CACHE)
def prepare_data(dataset: BaseDataset) -> DataSplits:
    """Ingest -> validate -> split. Retried: data sources are the most common failure."""
    splits = dataset.run()
    get_run_logger().info("Data ready: train=%s test=%s", splits.train.name, splits.test.name)
    return splits


@task(cache_policy=NO_CACHE)
def train_candidate(dataset: BaseDataset, splits: DataSplits, model: ModelAdapter) -> str:
    """Train + track one model. Returns its MLflow run ID."""
    run_id = train_and_track(dataset, splits, model)
    get_run_logger().info("Trained %s -> MLflow run %s", model.name, run_id[:8])
    return run_id


@task(cache_policy=NO_CACHE)
def gate(
    run_ids: list[str],
    model_name: str,
    metric: str,
    higher_is_better: bool,
    min_delta: float,
    champion_score: float | None = None,
) -> GateResult:
    """Champion/challenger decision."""
    result = promote_best(run_ids, model_name, metric, higher_is_better, min_delta, champion_score)
    verdict = "PROMOTED" if result.promoted else "REJECTED"
    get_run_logger().info("%s v%s: %s", verdict, result.version, result.reason)
    return result


def run_training(
    dataset: BaseDataset,
    candidates: list[ModelAdapter],
    metric: str,
    higher_is_better: bool = True,
    min_delta: float = 0.0,
    model_name: str | None = None,
    score_champion: Callable[[DataSplits], float] | None = None,
) -> GateResult:
    """The standard training sequence. Call it from inside a project's @flow.

    score_champion: optional function that scores the CURRENT champion on the new splits'
    test data, so the gate compares champion and challengers on the same data. Use it
    when retraining on newer data (the champion's old score came from an older test set).
    """
    splits = prepare_data(dataset)
    run_ids = [train_candidate(dataset, splits, model) for model in candidates]
    champion_score = score_champion(splits) if score_champion is not None else None
    return gate(
        run_ids, model_name or dataset.name, metric, higher_is_better, min_delta, champion_score
    )