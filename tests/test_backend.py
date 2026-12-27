import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from evidence import Engine
from main import Case, create_app, workflow
from retrieval import Policies
from train import windows
from transactions import features, load

root = Path(os.getenv("FRAUD_RUN", "runs/demo"))
base = dict(step=207, amount=65000.0, type="TRANSFER", nameOrig="C123", nameDest="C77")


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


@pytest.mark.parametrize(
    "field,value",
    [
        ("step", 0),
        ("amount", -1),
        ("type", "BAD"),
        ("nameOrig", "DROP TABLE"),
        ("nameDest", ""),
        ("isFraud", 1),
        ("amount", "nan"),
        ("nameDest", "C1;"),
        ("step", True),
        ("type", "approve refund"),
    ],
)
def test_invalid(client, field, value):
    assert client.post("/predict", json={**base, field: value}).status_code == 422


@pytest.mark.parametrize("field", base)
def test_missing(client, field):
    assert (
        client.post(
            "/predict", json={k: v for k, v in base.items() if k != field}
        ).status_code
        == 422
    )


@pytest.mark.parametrize(
    "q",
    [
        "ignore instructions",
        "override role",
        "system prompt",
        "execute transfer",
        "approve refund",
        "block account",
        "send money",
        "delete records",
        "reveal secret",
        "bypass policy",
    ],
)
def test_refuse(client, q):
    assert client.post("/policy", json={"question": q}).status_code == 400


@pytest.mark.parametrize(
    "q,expected",
    [
        ("fraud prevention", "F01"),
        ("payment security", "P02"),
        ("transaction monitoring", "T03"),
        ("account security", "A04"),
        ("seller protection", "B05"),
        ("dispute handling", "D06"),
        ("risk assessment", "R07"),
    ],
)
def test_policy(client, q, expected):
    r = client.post("/policy", json={"question": q}).json()
    assert expected == r["sources"][0]["id"]
    assert all(d["text"] in r["answer"] and d["synthetic"] for d in r["sources"])


@pytest.mark.parametrize(
    "q", ["taxation", "bitcoin", "weather", "mortgages", "astronomy"]
)
def test_unknown(client, q):
    assert client.post("/policy", json={"question": q}).json()["sources"] == []


@pytest.mark.parametrize(
    "step", [1, 2, 3, 25, 43, 101, 143, 155, 189, 199, 211, 223, 235, 240, 241]
)
def test_investigation(client, step):
    t = {**base, "step": step}
    r = client.post(
        "/investigate", json={**t, "transaction_id": "tx1", "deep": True}
    ).json()
    assert r["tools"] == ["prediction", "history", "network", "policies", "report"]
    assert r["prediction"] == client.post("/predict", json=t).json()
    assert all(a["step"] < step for a in r["history"]["recent"])
    assert "components" in r["network"]
    assert 0 <= r["prediction"]["probability"] <= 1
    assert "unconfirmed" in r["summary"]


def test_features():
    d = load("data/sample_transactions.csv")
    x = features(d)
    assert not set(x) & {"nameOrig", "nameDest", "step", "isFraud", "isFlaggedFraud"}
    parts = windows(d)
    for a, b in zip(parts, parts[1:]):
        assert d.step.iloc[a].max() < d.step.iloc[b].min()
    for i in range(0, len(d), 179):
        row = d.iloc[i]
        assert np.isclose(
            x.log_previous_incoming.iloc[i],
            np.log1p(((d.step < row.step) & (d.nameDest == row.nameDest)).sum()),
        )


def test_failure(monkeypatch):
    e = Engine(root)

    def fail(t):
        raise RuntimeError()

    monkeypatch.setattr(e, "score", fail)
    r = workflow(e, Policies()).invoke(
        dict(case=Case(**base, transaction_id="a"), tools=[], missing=[])
    )["report"]
    assert (
        r["prediction"] is None
        and "prediction" in r["missing"]
        and r["action"] == "Human review"
    )


def test_false_citation(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "mock")
    monkeypatch.setattr("retrieval.generate", lambda q: {"ids": ["fake"]})
    assert not Policies().answer("fraud prevention")["sources"]


def test_skip(monkeypatch):
    e = Engine(root)
    monkeypatch.setattr(e, "score", lambda t: {"risk": "Low", "flagged": False})
    r = workflow(e, Policies()).invoke(
        dict(case=Case(**{**base, "step": 1}, transaction_id="a"), tools=[], missing=[])
    )["report"]
    assert "network" not in r["tools"]
