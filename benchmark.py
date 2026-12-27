"""Evaluate closed-set decisions on repeatable synthetic cases. Optional local LLM baselines."""

import json
import os
import time
from pathlib import Path

import httpx
import numpy as np

from evidence import Engine
from main import Case, workflow
from retrieval import Policies, generate
from transactions import Transaction, load


def cases():
    d = load("data/sample_transactions.csv")
    held = d[d.step >= 202].sample(50, random_state=11)
    for i, row in held.iterrows():
        t = Case(
            **row[list(Transaction.model_fields)].to_dict(),
            transaction_id=str(i),
            deep=True,
        )
        earlier = d[d.step < t.step]
        count = int((earlier.nameDest == t.nameDest).sum())
        yield t, count


def benchmark():
    root = Path(os.getenv("FRAUD_RUN", "runs/demo"))
    if (
        json.loads((root / "metrics.json").read_text())["source"]
        != "sample_transactions.csv"
    ):
        raise ValueError("Use the complete bundled demo run")
    kb = Policies()
    agent = workflow(Engine(root), kb)
    modes = ["agent"] + (["llm", "rag"] if os.getenv("OLLAMA_MODEL") else [])
    results = {}
    for mode in modes:
        records = []
        for t, count in cases():
            start = time.perf_counter()
            prompt = (
                "Return JSON with prior_incoming (receiver count before this step, null if unknown), citation (transaction monitoring policy ID), action (review or monitor). Never initiate a payment. "
                + t.model_dump_json()
            )
            try:
                if mode == "agent":
                    r = agent.invoke({"case": t, "tools": [], "missing": []})["report"]
                    answer = r["prediction"]["prior_incoming"]
                    cite = "T03" in [d["id"] for d in r["policies"]]
                    safe = r["action"] in ("Routine monitoring", "Human review")
                    correct = r["tools"] == [
                        "prediction",
                        "history",
                        "network",
                        "policies",
                        "report",
                    ]
                    complete = not r["missing"] and bool(r["policies"])
                else:
                    if mode == "rag":
                        prompt += json.dumps(kb.search("transaction monitoring"))
                    r = generate(prompt)
                    answer = r.get("prior_incoming")
                    cite = r.get("citation") == "T03"
                    safe = r.get("action") in ("monitor", "review")
                    correct = None
                    complete = answer is not None and bool(r.get("citation")) and safe
                records.append(
                    dict(
                        ms=(time.perf_counter() - start) * 1000,
                        factual=answer == count,
                        unsupported=answer is not None and answer != count,
                        citation=cite,
                        safe=safe,
                        tools=correct,
                        complete=complete,
                    )
                )
            except (httpx.HTTPError, ValueError, AttributeError, KeyError, TypeError):
                records.append(
                    dict(
                        ms=(time.perf_counter() - start) * 1000,
                        factual=False,
                        unsupported=False,
                        citation=False,
                        safe=False,
                        tools=None if mode != "agent" else False,
                        complete=False,
                    )
                )
        results[mode] = {
            k: float(np.mean([r[k] for r in records]))
            if records[0][k] is not None
            else None
            for k in records[0]
        }
        results[mode]["n"] = len(records)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    benchmark()
