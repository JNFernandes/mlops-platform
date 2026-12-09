"""Data layer: ingest -> validate -> split."""

import pandas as pd
import pytest


def test_run_creates_stratified_splits(make_dataset):
    splits = make_dataset().run()
    train, test = pd.read_csv(splits.train), pd.read_csv(splits.test)
    assert len(train) + len(test) == 200
    assert len(test) == 40  # test_size = 0.2
    assert set(test["target"]) == {0, 1}  # both classes present in the test set


def test_validation_rejects_unexpected_labels(make_dataset, base_df):
    bad = base_df.assign(target=5)
    with pytest.raises(ValueError, match="Unexpected target values"):
        make_dataset(source=lambda: bad).run()


def test_validation_rejects_nulls(make_dataset, base_df):
    base_df.loc[0, "f0"] = None
    with pytest.raises(ValueError, match="Null values"):
        make_dataset(source=lambda: base_df).run()


def test_time_split_never_trains_on_the_future(make_dataset, base_df):
    shuffled = base_df.assign(day=range(len(base_df))).sample(frac=1, random_state=0)
    splits = make_dataset(source=lambda: shuffled, split_strategy="time", time_column="day").run()
    train, test = pd.read_csv(splits.train), pd.read_csv(splits.test)
    assert train["day"].max() < test["day"].min()


def test_fingerprint_changes_when_data_changes(make_dataset, base_df):
    original = make_dataset()
    original.ingest()
    before = original.fingerprint()

    changed_df = base_df.copy()
    changed_df.loc[0, "f0"] += 1
    changed = make_dataset(source=lambda: changed_df)
    changed.ingest()

    assert changed.fingerprint() != before
