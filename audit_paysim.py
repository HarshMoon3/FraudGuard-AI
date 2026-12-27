"""Replay the frozen model and inspect time slices. Never refit on these results."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from evidence import Engine
from main import create_app
from train import logits, metrics
from transactions import Transaction, features


def audit(source, root):
    card = json.loads((root / "metrics.json").read_text())
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != card["sha256"]:
            raise ValueError("Wrong archive")
    if len(card["windows"]) != 6 or card["fraction"] != 1:
        raise ValueError("Requires a complete six-window run")
    start = card["windows"][-1]["start"]
    # Count history before the holdout independently of the training function.
    history = []
    held = []
    for chunk in pd.read_csv(
        source, chunksize=200000, usecols=[*Transaction.model_fields, "isFraud"]
    ):
        history.append(chunk.loc[chunk.step < start, "nameDest"])
        held.append(chunk.loc[chunk.step >= start].copy())
    d = pd.concat(held).sort_values("step", kind="stable")
    counts = pd.concat(history).value_counts()
    del history, held
    d["prior"] = d.nameDest.map(counts).fillna(0).astype(int)
    # The first within-hour cumulative position excludes all peers in that hour.
    position = d.groupby("nameDest", sort=False).cumcount()
    d["prior"] += position.groupby([d.nameDest, d.step], sort=False).transform("min")
    engine = Engine(root)
    x = features(d, hourly=True)
    p = engine.cal.predict_proba(logits(engine.model.predict_proba(x)[:, 1]))[:, 1]
    y = d.isFraud.to_numpy()
    threshold = engine.cuts[1]
    result = metrics(y, p, threshold)
    for k, v in card["test"].items():
        if not np.isclose(result[k], v, atol=1e-10, rtol=1e-9):
            raise ValueError(f"Metric mismatch for {k}")
    d["alert"] = p >= threshold
    d["caught"] = d.alert & d.isFraud.eq(1)
    d["day"] = (d.step - 1) // 24 + 1
    days = d.groupby("day").agg(
        rows=("step", "size"),
        frauds=("isFraud", "sum"),
        alerts=("alert", "sum"),
        caught=("caught", "sum"),
    )
    os.environ["FRAUD_RUN"] = str(root)
    client = TestClient(create_app())
    seen = 0
    for _, group in d.groupby(["isFraud", "alert"]):
        for idx in group.sample(min(len(group), 5), random_state=42).index:
            tx = d.loc[idx, list(Transaction.model_fields)].to_dict()
            r = client.post(
                "/investigate", json={**tx, "transaction_id": str(idx), "deep": True}
            )
            r.raise_for_status()
            report = r.json()
            prediction = report["prediction"]
            if prediction["prior_incoming"] != d.at[idx, "prior"] or not np.isclose(
                prediction["probability"], p[d.index.get_loc(idx)], atol=1e-7
            ):
                raise ValueError("Serving and batch predictions disagree")
            if (
                any(row["step"] >= tx["step"] for row in report["history"]["recent"])
                or not report["network"]
                or not report["policies"]
            ):
                raise ValueError("Incomplete or future evidence")
            seen += 1
    output = {
        "api_replays": seen,
        "recomputed_metrics": result,
        "by_simulation_day": days.reset_index().to_dict("records"),
    }
    (root / "audit.json").write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    audit(**vars(parser.parse_args()))
