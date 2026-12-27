import sqlite3
from contextlib import closing

import joblib
import networkx as nx
import pandas as pd

from train import contributions, logits
from transactions import features


class Engine:
    def __init__(self, root):
        self.uri = (root / "history.db").resolve().as_uri() + "?mode=ro"
        self.model, self.cal, self.cuts = joblib.load(root / "model.joblib")

    def score(self, t):
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            n = db.execute(
                "SELECT count(*) FROM events WHERE nameDest=? AND step<?",
                (t.nameDest, t.step),
            ).fetchone()[0]
        x = features(
            pd.DataFrame([{**t.model_dump(), "prior": n}]),
            hourly="hour_sin" in self.model.feature_names_in_,
        )
        p = float(
            self.cal.predict_proba(logits(self.model.predict_proba(x)[:, 1]))[0, 1]
        )
        v = contributions(self.model, x)[0]
        ranking = sorted(zip(x.columns, map(float, v)), key=lambda z: -abs(z[1]))
        level = sum(p >= c for c in self.cuts)
        reasons = [
            f"{k} {'increases' if val > 0 else 'decreases'} the raw score"
            for k, val in ranking[:3]
            if val
        ]
        return dict(
            probability=p,
            flagged=level >= 2,
            risk=["Low", "Medium", "High", "Critical"][level],
            prior_incoming=n,
            raw_shap=dict(ranking),
            explanation=". ".join(reasons),
        )

    def history(self, t):
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            rows = [
                dict(r)
                for r in db.execute(
                    """SELECT * FROM events WHERE step<? AND
            (nameOrig IN (?,?) OR nameDest IN (?,?)) ORDER BY step DESC,id DESC LIMIT 201""",
                    (t.step, t.nameOrig, t.nameDest, t.nameOrig, t.nameDest),
                )
            ]
        amounts = [r["amount"] for r in rows[:200] if r["nameOrig"] == t.nameOrig]
        mean = sum(amounts) / len(amounts) if amounts else None
        return dict(
            recent=rows[:200],
            truncated=len(rows) > 200,
            sender_mean=mean,
            above_triple_mean=bool(mean and t.amount > 3 * mean),
        )


def graph(t, history):
    g = nx.DiGraph()
    g.add_nodes_from([t.nameOrig, t.nameDest])
    for r in history["recent"]:
        a, b = r["nameOrig"], r["nameDest"]
        if not g.has_edge(a, b):
            g.add_edge(a, b, count=0, total=0.0)
        edge = g[a][b]
        edge["count"] += 1
        edge["total"] += r["amount"]
    rank = nx.pagerank(g, weight="count")
    groups = (
        nx.community.louvain_communities(g, weight="count", seed=42)
        if g.size()
        else [{a} for a in g]
    )
    return dict(
        links=[dict(sender=a, receiver=b, **e) for a, b, e in g.edges(data=True)],
        components=nx.number_weakly_connected_components(g),
        receiver_degree=nx.degree_centrality(g)[t.nameDest],
        receiver_in=g.in_degree(t.nameDest),
        sender_out=g.out_degree(t.nameOrig),
        receiver_rank=rank[t.nameDest],
        communities=[sorted(c) for c in groups],
        previous_pair=g.get_edge_data(t.nameOrig, t.nameDest, {}).get("count", 0),
        fan_in_review=g.in_degree(t.nameDest) >= 10,
    )
