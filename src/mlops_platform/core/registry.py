"""Model registry + champion/challenger gate.

Flow:  best new run -> registered as a new version (@challenger)
       -> compared with the current @champion
       -> @champion moves to it only if it is better by more than `min_delta`.
"""

import logging
from dataclasses import dataclass

import mlflow
from mlflow.entities import Run
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from mlops_platform.config import settings

log = logging.getLogger(__name__)

CHAMPION = "champion"
CHALLENGER = "challenger"


@dataclass
class GateResult:
    promoted: bool
    version: str
    challenger_score: float
    champion_score: float | None
    reason: str


def _client() -> MlflowClient:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    return MlflowClient()


def _best_run(client: MlflowClient, run_ids: list[str], metric: str, higher_is_better: bool) -> Run:
    runs = [client.get_run(r) for r in run_ids]
    runs = [r for r in runs if metric in r.data.metrics]
    if not runs:
        raise ValueError(f"None of the runs logged the metric '{metric}'")
    pick = max if higher_is_better else min
    return pick(runs, key=lambda r: r.data.metrics[metric])


def _current_champion(client: MlflowClient, model_name: str):
    try:
        return client.get_model_version_by_alias(model_name, CHAMPION)
    except MlflowException:
        return None  # first ever run: model or alias doesn't exist yet


def _run_id_of(client: MlflowClient, mv) -> str | None:
    """Find the training run behind a model version (works with MLflow 2 and 3)."""
    if mv.tags.get("run_id"):
        return mv.tags["run_id"]
    if mv.run_id:
        return mv.run_id
    model_id = getattr(mv, "model_id", None)
    if not model_id and mv.source and mv.source.startswith("models:/m-"):
        model_id = mv.source.removeprefix("models:/")
    if model_id:
        try:
            run_id = mlflow.get_logged_model(model_id).source_run_id
            if run_id:
                return run_id
        except MlflowException:
            pass
    experiment_ids = [e.experiment_id for e in client.search_experiments()]
    runs = client.search_runs(
        experiment_ids, filter_string=f"tags.model_uri = '{mv.source}'", max_results=1
    )
    return runs[0].info.run_id if runs else None


def promote_best(
    run_ids: list[str],
    model_name: str,
    metric: str,
    higher_is_better: bool = True,
    min_delta: float = 0.0,
    champion_score: float | None = None,
) -> GateResult:
    """Register the best of `run_ids` and promote it if it beats the champion.

    champion_score: the champion's score on THIS batch's test data. Pass it when the test
    data changed since the champion was trained (e.g. retraining on newer months);
    otherwise the champion's score from its own training run is used.
    """
    client = _client()

    # 1. Challenger = best run of this batch
    best = _best_run(client, run_ids, metric, higher_is_better)
    score = best.data.metrics[metric]
    version = mlflow.register_model(best.data.tags["model_uri"], model_name).version
    client.set_model_version_tag(model_name, version, "run_id", best.info.run_id)
    client.set_registered_model_alias(model_name, CHALLENGER, version)
    log.info(
        "Registered %s v%s (%s, %s=%.4f) as @%s",
        model_name,
        version,
        best.data.tags.get("model"),
        metric,
        score,
        CHALLENGER,
    )

    # 2. Compare with the champion
    champ = _current_champion(client, model_name)
    rescored = champion_score is not None
    champ_score = champion_score
    if champ is None:
        promoted, reason = True, "no champion yet"
    else:
        champ_run_id = _run_id_of(client, champ)
        if champ_run_id is None:
            raise RuntimeError(f"Cannot find the training run of champion v{champ.version}")
        champ_run = client.get_run(champ_run_id)
        if not rescored:
            champ_score = champ_run.data.metrics.get(metric)
            if champ_run.data.tags.get("data_fingerprint") != best.data.tags.get(
                "data_fingerprint"
            ):
                log.warning("Champion was trained on different data: scores may not be comparable")
        if champ_score is None:
            promoted, reason = True, f"champion has no '{metric}'"
        else:
            gain = score - champ_score if higher_is_better else champ_score - score
            promoted = gain > min_delta
            reason = (
                f"{metric} {score:.4f} vs champion v{champ.version} {champ_score:.4f} "
                f"(gain {gain:+.4f}, needed > {min_delta})"
                + (" [champion re-scored on the same test data]" if rescored else "")
            )

    # 3. Decide, and record the decision on the version itself
    if promoted:
        client.set_registered_model_alias(model_name, CHAMPION, version)
        log.info("PROMOTED v%s to @%s: %s", version, CHAMPION, reason)
    else:
        log.info("REJECTED v%s, champion stays v%s: %s", version, champ.version, reason)

    client.set_model_version_tag(
        model_name, version, "gate_decision", "promoted" if promoted else "rejected"
    )
    client.set_model_version_tag(model_name, version, "gate_reason", reason)
    return GateResult(promoted, version, score, champ_score, reason)


def champion_version(model_name: str) -> str:
    """Version number currently holding the @champion alias (cheap: no model download)."""
    return str(_client().get_model_version_by_alias(model_name, CHAMPION).version)


def champion_uri(model_name: str) -> str:
    """URI of the current @champion's model files.

    The registry tells us WHICH version is champion; we then load it through its own
    model ID (models:/m-...), the same path MLflow uses when saving.
    """
    client = _client()
    mv = client.get_model_version_by_alias(model_name, CHAMPION)
    if mv.source.startswith("models:/m-"):
        return mv.source
    run_id = _run_id_of(client, mv)  # older versions: find the model via its run
    return client.get_run(run_id).data.tags["model_uri"]


def load_champion(model_name: str):
    """Load the current @champion as a generic MLflow model (has .predict())."""
    return mlflow.pyfunc.load_model(champion_uri(model_name))