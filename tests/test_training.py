"""Training, experiment tracking and the champion/challenger gate."""

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from mlops_platform.core.registry import load_champion, promote_best
from mlops_platform.core.tracking import train_and_track
from mlops_platform.models.sklearn_model import SklearnModel


def _train(dataset):
    splits = dataset.run()
    model = SklearnModel("logreg", LogisticRegression(max_iter=1000))
    return splits, train_and_track(dataset, splits, model)


def test_gate_promotes_first_model_then_rejects_a_tie(make_dataset):
    dataset = make_dataset()

    _, run_1 = _train(dataset)
    first = promote_best([run_1], dataset.name, metric="f1")
    assert first.promoted
    assert first.reason == "no champion yet"

    _, run_2 = _train(dataset)
    second = promote_best([run_2], dataset.name, metric="f1")
    assert not second.promoted  # same data + same model = tie -> champion stays


def test_champion_can_be_loaded_and_predicts(make_dataset):
    dataset = make_dataset()
    splits, run_id = _train(dataset)
    promote_best([run_id], dataset.name, metric="f1")

    X = pd.read_csv(splits.test).drop(columns=["target"])
    predictions = load_champion(dataset.name).predict(X)
    assert len(predictions) == len(X)


class ForgetfulModel(SklearnModel):
    """Simulates the Step 3 bug: an adapter that forgets to return its model URI."""

    def log_model(self):
        return None


def test_adapter_must_return_model_uri(make_dataset):
    dataset = make_dataset()
    splits = dataset.run()
    with pytest.raises(RuntimeError, match="must return the model URI"):
        train_and_track(dataset, splits, ForgetfulModel("broken", LogisticRegression()))
