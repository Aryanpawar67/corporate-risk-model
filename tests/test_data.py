import zipfile

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from credit_risk import data
from credit_risk.model import FEATURES


@pytest.fixture
def frame():
    X, y = make_classification(n_samples=500, n_features=6, weights=[0.9], random_state=0)
    df = pd.DataFrame(X, columns=[f"Attr{i}" for i in range(1, 7)])
    df[data.TARGET] = y
    return df.sort_values(data.TARGET, ignore_index=True)  # sorted by class, like the real file


def test_read_arff_parses_columns_and_missing_values(tmp_path):
    path = tmp_path / "d.zip"
    text = "@relation r\n@attribute Attr1 numeric\n@attribute class {0,1}\n\n@data\n1.5,0\n?,1\n"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("x.arff", text)
    df = data.read_arff(path, "x.arff")
    assert list(df.columns) == ["Attr1", "class"]
    assert df["Attr1"].isna().tolist() == [False, True]
    assert df["class"].tolist() == [0, 1]


def test_splits_share_no_rows_even_when_raw_has_duplicates(frame):
    parts = data.split(data.clean(pd.concat([frame, frame.head(50)])))
    rows = [set(map(tuple, p.to_numpy())) for p in parts.values()]
    assert sum(map(len, rows)) == len(set.union(*rows)) == len(frame)


def test_split_is_stratified_and_not_ordered_by_class(frame):
    parts = data.split(frame)
    for part in parts.values():
        assert part[data.TARGET].mean() == pytest.approx(frame[data.TARGET].mean(), abs=0.01)
        assert not part[data.TARGET].is_monotonic_increasing


def test_split_and_hash_are_reproducible(frame):
    a, b = data.split(frame), data.split(frame)
    assert data.frame_hash(a["train"]) == data.frame_hash(b["train"])
    assert data.frame_hash(a["train"]) != data.frame_hash(data.split(frame, seed=1)["train"])


def test_clean_keeps_missing_values(frame):
    frame.loc[0, "Attr1"] = np.nan
    assert data.clean(frame)["Attr1"].isna().sum() == 1


def test_corrupt_download_is_rejected(tmp_path):
    path = tmp_path / "bad.zip"
    path.write_bytes(b"not the dataset")
    with pytest.raises(ValueError, match="SHA-256"):
        data.download(path)


def test_near_copies_are_dropped_and_bankrupt_label_wins():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(50, 20)), columns=[f"Attr{i}" for i in range(1, 21)])
    df[data.TARGET] = 0
    copy = df.loc[[3]].assign(Attr1=99.0, **{data.TARGET: 1})  # 19 of 20 values identical, opposite label
    cleaned = data.clean(pd.concat([df, copy]))
    assert len(cleaned) == 50
    assert cleaned[data.TARGET].sum() == 1


def test_shared_zeros_and_missing_values_do_not_make_rows_copies():
    df = pd.DataFrame(np.zeros((4, 20)))
    df.loc[2:, :] = np.nan
    assert len(set(data.statement_groups(df))) == 4


def test_leaky_column_is_removed_but_rows_are_unchanged(frame):
    with_leak = frame.rename(columns={"Attr6": "Attr27"})
    cleaned = data.clean(with_leak)
    assert "Attr27" not in cleaned
    pd.testing.assert_frame_equal(cleaned, data.clean(with_leak, drop_leaky=False).drop(columns="Attr27"))


def test_no_feature_offered_to_the_api_is_leaky():
    assert not set(data.LEAKY_COLUMNS) & set(FEATURES)
