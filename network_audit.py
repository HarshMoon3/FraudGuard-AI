"""Render one historical graph and measure overlap of review signals."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from benchmark import cases
from evidence import Engine, graph


def audit():
    root = Path(os.getenv("FRAUD_RUN", "runs/demo"))
    engine = Engine(root)
    records = []
    largest = -1
    for t, _ in cases():
        net = graph(t, engine.history(t))
        records.append(
            {
                "id": t.transaction_id,
                "score_alert": engine.score(t)["flagged"],
                "graph_alert": net["fan_in_review"] or net["previous_pair"] >= 3,
            }
        )
        if len(net["links"]) > largest:
            largest = len(net["links"])
            focus = t
            chosen = net
    g = nx.DiGraph()
    g.add_nodes_from([focus.nameOrig, focus.nameDest])
    for link in chosen["links"]:
        g.add_edge(link["sender"], link["receiver"], weight=link["count"])
    plt.figure(figsize=(9, 7))
    nx.draw_networkx(
        g,
        pos=nx.spring_layout(g, seed=42),
        font_size=7,
        node_color=[
            "#ffa44b" if a in (focus.nameOrig, focus.nameDest) else "#88cded" for a in g
        ],
        edge_color="#667788",
        node_size=500,
    )
    plt.title(
        f"Prior activity • case {focus.transaction_id} • orange marks queried accounts"
    )
    plt.savefig(root / "network.png")
    df = pd.DataFrame(records)
    print(pd.crosstab(df.score_alert, df.graph_alert).to_string())


if __name__ == "__main__":
    audit()
