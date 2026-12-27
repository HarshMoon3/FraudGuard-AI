"""PaySim input contract. The same feature function runs at fit and inference."""

from typing import Annotated, Literal, get_args

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

Kind = Literal["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
Account = Annotated[str, Field(pattern=r"^[CM][0-9]{1,20}$")]


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    step: int = Field(gt=0, le=10000000)
    type: Kind
    amount: float = Field(ge=0, le=1e15)
    nameOrig: Account
    nameDest: Account


def load(path, fraction=1.0):
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0,1]")
    chunks = []
    rng = np.random.default_rng(42)
    for c in pd.read_csv(
        path, chunksize=100000, usecols=[*Transaction.model_fields, "isFraud"]
    ):
        if c.isna().any().any():
            raise ValueError("Missing required transaction field")
        for key in ("nameOrig", "nameDest"):
            if not c[key].str.fullmatch(r"[CM][0-9]{1,20}").all():
                raise ValueError(key)
        if not (
            c.type.isin(get_args(Kind))
            & c.isFraud.isin([0, 1])
            & c.amount.between(0, 1e15)
            & c.step.between(1, 10000000)
            & (c.step % 1 == 0)
        ).all():
            raise ValueError("Invalid PaySim values")
        c["type"] = c.type.astype("category")
        chunks.append(c.loc[rng.random(len(c)) < fraction].copy())
    d = pd.concat(chunks).sort_values("step", kind="stable")
    d.index.name = "id"
    d["step"] = d.step.astype(int)
    return d


def features(d, *, hourly=False):
    x = pd.DataFrame(index=d.index)
    x["log_amount"] = np.log1p(d.amount)
    x["round_hundred"] = d.amount % 100 == 0
    for kind in get_args(Kind):
        x[kind] = d.type == kind
    # Aggregate first so two events within the same hour cannot see one another.
    if "prior" in d:
        counts = d.prior
    else:
        groups = d.groupby(["nameDest", "step"], sort=False).size()
        prior = groups.groupby(level=0).cumsum() - groups
        counts = prior.reindex(
            pd.MultiIndex.from_frame(d[["nameDest", "step"]])
        ).to_numpy()
    x["log_previous_incoming"] = np.log1p(counts)
    if hourly:
        # Periodic position only. Absolute step would memorize simulation age.
        angle = (d.step % 24) * (2 * np.pi / 24)
        x["hour_sin"] = np.sin(angle)
        x["hour_cos"] = np.cos(angle)
    return x.astype("float32")


def sample(n=24000):
    r = np.random.default_rng(12)
    step = np.arange(n) // 100 + 1
    kind = r.choice(get_args(Kind), n, p=[0.35, 0.19, 0.29, 0.15, 0.02])
    amount = r.lognormal(9, 1.7, n).round(2)
    dest = r.integers(1, 1501, n)
    risk = (
        -6
        + 2.3 * np.isin(kind, ["TRANSFER", "CASH_OUT"])
        + 1.9 * (amount > 60000)
        + 0.8 * (dest < 100)
    )
    fraud = r.random(n) < 1 / (1 + np.exp(-risk))
    a = r.lognormal(10, 2, n).round(2)
    b = r.lognormal(10, 2, n).round(2)
    return pd.DataFrame(
        dict(
            step=step,
            type=kind,
            amount=amount,
            nameOrig=["C" + str(i) for i in r.integers(1, 4001, n)],
            oldbalanceOrg=a,
            newbalanceOrig=(a - amount).clip(0).round(2),
            nameDest=["C" + str(i) for i in dest],
            oldbalanceDest=b,
            newbalanceDest=(b + amount).round(2),
            isFraud=fraud.astype(int),
            isFlaggedFraud=0,
        )
    )


if __name__ == "__main__":
    sample().to_csv("data/sample_transactions.csv", index=False)
