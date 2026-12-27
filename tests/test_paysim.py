import hashlib
import json
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from restore_history import restore
from train import windows
from transactions import features, load


def test_paysim_windows():
    data = load("data/sample_transactions.csv")
    parts = windows(data, separate=True)
    assert len(parts) == 6
    assert np.array_equal(np.concatenate(parts), np.arange(len(data)))
    for a, b in zip(parts, parts[1:]):
        assert data.step.iloc[a].max() < data.step.iloc[b].min()


def test_hour_and_inference():
    frame = pd.DataFrame(
        dict(step=[1, 1, 25], type="TRANSFER", nameDest="C99", amount=4.0)
    )
    x = features(frame, hourly=True)
    np.testing.assert_allclose(x.log_previous_incoming, [0, 0, np.log(3)])
    np.testing.assert_allclose(x.hour_sin, x.hour_sin.iloc[0])
    pd.testing.assert_frame_equal(
        x.iloc[2:], features(frame.iloc[2:].assign(prior=2), hourly=True)
    )


def test_restore(tmp_path):
    path = tmp_path / "sample.zip"
    data = load("data/sample_transactions.csv")
    data.to_csv(path, index=False)
    manifest = dict(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        fraction=1,
        windows=[dict(rows=len(data))],
    )
    (tmp_path / "metrics.json").write_text(json.dumps(manifest))
    restore(path, tmp_path)
    with closing(sqlite3.connect(tmp_path / "history.db")) as db:
        assert db.execute("select count(*) from events").fetchone()[0] == len(data)
    with pytest.raises(FileExistsError):
        restore(path, tmp_path)
    (tmp_path / "history.db").unlink()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        restore(path, tmp_path)
