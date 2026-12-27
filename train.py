"""Run once per version. Reserve the final time window for the frozen winner."""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn import metrics as m
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from transactions import features, load


def windows(d, separate=False):
    # Row quantiles avoid allocating nearly empty late PaySim hours to validation.
    boundaries = (
        (0.45, 0.60, 0.72, 0.78, 0.84) if separate else (0.45, 0.60, 0.72, 0.84)
    )
    edges = d.step.to_numpy()[[int(len(d) * p) for p in boundaries]]
    parts = np.split(np.arange(len(d)), np.searchsorted(d.step, edges))
    if any(d.isFraud.iloc[i].nunique() != 2 for i in parts):
        raise ValueError(
            "Each chronological window needs both labels. Increase sample size."
        )
    return parts


def candidates(y):
    weight = np.sqrt((1 - y.mean()) / y.mean())
    yield (
        "linear",
        make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500)
        ),
    )
    yield (
        "forest",
        RandomForestClassifier(
            n_estimators=80,
            max_depth=14,
            min_samples_leaf=8,
            max_samples=min(200000, len(y)),
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=4 if len(y) > 100000 else 2,
        ),
    )
    for depth in (3, 6):
        yield (
            f"xgb{depth}",
            XGBClassifier(
                tree_method="hist",
                max_depth=depth,
                n_estimators=140,
                learning_rate=0.07,
                min_child_weight=8,
                reg_lambda=5,
                subsample=0.85,
                scale_pos_weight=weight,
                random_state=42,
                n_jobs=4 if len(y) > 100000 else 2,
            ),
        )


def logits(p):
    q = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(q / (1 - q)).reshape(-1, 1)


def thresholds(y, p, beta):
    precision, recall, t = m.precision_recall_curve(y, p)
    f = (1 + beta**2) * precision * recall / (beta**2 * precision + recall + 1e-12)
    high = float(t[f[:-1].argmax()])
    return [high / 2, high, (1 + high) / 2]


def metrics(y, p, t):
    z = p >= t
    tn, fp, fn, tp = m.confusion_matrix(y, z, labels=[0, 1]).ravel().tolist()
    return dict(
        accuracy=m.accuracy_score(y, z),
        precision=m.precision_score(y, z, zero_division=0),
        recall=m.recall_score(y, z),
        f1=m.f1_score(y, z),
        roc_auc=m.roc_auc_score(y, p),
        average_precision=m.average_precision_score(y, p),
        pr_auc=m.auc(*m.precision_recall_curve(y, p)[:2][::-1]),
        fpr=fp / (fp + tn),
        brier=m.brier_score_loss(y, p),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )


def contributions(model, x):
    if hasattr(model, "steps"):
        return shap.LinearExplainer(
            model[-1], (np.zeros(x.shape[1]), np.eye(x.shape[1]))
        ).shap_values(model[0].transform(x))
    v = shap.TreeExplainer(model).shap_values(x)
    return v[:, :, 1] if v.ndim == 3 else v


def train(path, out, fraction, beta, paysim=False):
    d = load(path, fraction)
    print("Validated rows, positives:", len(d), d.isFraud.sum(), flush=True)
    parts = windows(d, separate=paysim)
    fit, mine, tune, cal, test = *parts[:4], parts[-1]
    operating = parts[4] if paysim else cal
    x = features(d, hourly=paysim)
    print("Features ready", flush=True)
    y = d.isFraud.to_numpy()
    # Mine hard negatives out of time, using only the two training windows.
    pilot = dict(candidates(y[fit]))["xgb3"].fit(x.iloc[fit], y[fit])
    errors = pilot.predict_proba(x.iloc[mine])[:, 1]
    hard = mine[(errors >= np.quantile(errors, 0.95)) & (y[mine] == 0)]
    weights = np.ones(len(fit) + len(mine))
    weights[hard] = 2
    tr = np.r_[fit, mine]
    scores = {}
    best = -1
    models = dict(candidates(y[tr]))
    models["xgb_hard"] = dict(candidates(y[tr]))["xgb3"]
    for name, model in models.items():
        print("Training", name, flush=True)
        model.fit(
            x.iloc[tr],
            y[tr],
            **({"sample_weight": weights} if name == "xgb_hard" else {}),
        )
        raw = model.predict_proba(x.iloc[tune])[:, 1]
        scores[name] = metrics(y[tune], raw, 0.5)
        if scores[name]["average_precision"] > best:
            winner, best = name, scores[name]["average_precision"]
    model = models[winner]
    del models
    log = logits(model.predict_proba(x.iloc[cal])[:, 1])
    calibrator = LogisticRegression(C=100).fit(log, y[cal])
    if calibrator.coef_[0, 0] <= 0:
        raise ValueError("Unstable calibration. Inspect validation drift.")
    operating_log = logits(model.predict_proba(x.iloc[operating])[:, 1])
    cuts = thresholds(y[operating], calibrator.predict_proba(operating_log)[:, 1], beta)
    print("Selected", winner, "and locked threshold", cuts[1], flush=True)
    raw = model.predict_proba(x.iloc[test])[:, 1]
    p = calibrator.predict_proba(logits(raw))[:, 1]
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(
        source=Path(path).name,
        sha256=digest,
        fraction=fraction,
        windows=[
            dict(
                rows=len(i),
                frauds=int(y[i].sum()),
                start=int(d.step.iloc[i[0]]),
                end=int(d.step.iloc[i[-1]]),
            )
            for i in parts
        ],
        features=list(x.columns),
        hard_negatives=len(hard),
        validation=scores,
        winner=winner,
        beta=beta,
        cuts=cuts,
        test=metrics(y[test], p, cuts[1]),
        uncalibrated_brier=m.brier_score_loss(y[test], raw),
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    errors = d.iloc[test][["step", "type", "isFraud"]].assign(
        probability=p,
        fp=(p >= cuts[1]) & (y[test] == 0),
        fn=(p < cuts[1]) & (y[test] == 1),
    )
    errors.groupby("type", observed=True).agg(
        {"step": "size", "isFraud": "sum", "fp": "sum", "fn": "sum"}
    ).rename(columns={"step": "rows"}).to_csv(out / "errors.csv")
    fig, axes = plt.subplots(4, 2, figsize=(13, 17), layout="constrained")
    a, b, c, e, g, h, j, k = axes.flat
    d.isFraud.value_counts().plot.bar(ax=a, logy=True, title="Label counts • log scale")
    b.hist(np.log1p(d.amount), bins=60)
    b.set_title("Log(1 + amount)")
    d.groupby("type", observed=True).isFraud.mean().plot.bar(
        ax=c, title="Fraud share by type"
    )
    m.ConfusionMatrixDisplay.from_predictions(y[test], p >= cuts[1], ax=e)
    m.RocCurveDisplay.from_predictions(y[test], p, ax=g)
    m.PrecisionRecallDisplay.from_predictions(y[test], p, ax=h)
    pd.DataFrame(scores).loc["average_precision"].plot.bar(
        ax=j, title="Validation average precision"
    )
    sv = contributions(
        model,
        x.iloc[
            np.random.default_rng(42).choice(test, min(len(test), 200), replace=False)
        ],
    )
    pd.Series(abs(sv).mean(0), index=x.columns).sort_values().plot.barh(
        ax=k, title="Mean absolute SHAP • test sample"
    )
    fig.savefig(out / "evaluation.png")
    plt.close(fig)
    with sqlite3.connect(out / "history.db") as db:
        d[["step", "type", "amount", "nameOrig", "nameDest"]].to_sql(
            "events", db, chunksize=10000
        )
        for field in ["nameOrig", "nameDest"]:
            db.execute(f"CREATE INDEX {field} ON events({field},step)")
    joblib.dump((model, calibrator, cuts), out / "model.joblib")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("out", type=Path)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--beta", type=float, choices=[0.5, 1.0, 2.0], default=2.0)
    parser.add_argument(
        "--paysim",
        action="store_true",
        help="Use cyclic hours and a separate threshold window",
    )
    train(**vars(parser.parse_args()))
