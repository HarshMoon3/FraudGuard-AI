"""Bounded, read-only investigation workflow."""

import logging
import os
import re
from pathlib import Path
from typing import TypedDict

from fastapi import FastAPI, HTTPException
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from evidence import Engine, graph
from retrieval import Policies
from transactions import Transaction

logger = logging.getLogger(__name__)


class Case(Transaction):
    transaction_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    deep: bool = False


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=3, max_length=400)


class State(TypedDict, total=False):
    case: Case
    prediction: dict
    history: dict
    network: dict
    policies: list
    missing: list
    tools: list
    report: dict


def report(s):
    t = s["case"]
    pred = s.get("prediction")
    history = s.get("history", {})
    network = s.get("network", {})
    missing = list(s["missing"])
    if not history.get("recent"):
        missing.append("No earlier records available")
    if history.get("truncated"):
        missing.append("Only 200 recent events analyzed")
    if "network" not in s and "network" not in missing:
        missing.append("Network analysis skipped")
    if not s.get("policies"):
        missing.append("No supporting policy available")
    indicators = []
    if history.get("above_triple_mean"):
        indicators.append("Amount exceeds three times prior sender mean")
    if network.get("fan_in_review"):
        indicators.append("At least ten previous senders")
    if network.get("previous_pair", 0) >= 3:
        indicators.append("Repeated pair")
    review = not pred or pred["flagged"] or indicators or s["missing"]
    summary = f"Model risk {pred['risk']}. " if pred else "Score unavailable. "
    return {
        "report": dict(
            transaction_id=t.transaction_id,
            simulation=True,
            prediction=pred,
            summary=summary + "Fraud is unconfirmed.",
            indicators=indicators,
            history=history,
            network=network,
            policies=s.get("policies", []),
            missing=missing,
            action="Human review" if review else "Routine monitoring",
            tools=s["tools"] + ["report"],
        )
    }


def workflow(engine, kb):
    def guarded(key, fn):
        def run(s):
            result = {"tools": s["tools"] + [key]}
            try:
                result[key] = fn(s, s["case"])
                logger.info("Completed %s", key)
            except Exception:
                logger.exception("Tool unavailable: %s", key)
                result["missing"] = s["missing"] + [key]
            return result

        return run

    def route(s):
        deep = (
            s["case"].deep
            or s.get("prediction", {}).get("risk") != "Low"
            or s.get("history", {}).get("above_triple_mean")
        )
        return "network" if deep and "history" in s else "policies"

    g = StateGraph(State)
    g.add_node("score", guarded("prediction", lambda s, t: engine.score(t)))
    g.add_node("sql", guarded("history", lambda s, t: engine.history(t)))
    g.add_node("links", guarded("network", lambda s, t: graph(t, s["history"])))
    g.add_node(
        "retrieve",
        guarded(
            "policies",
            lambda s, t: kb.search(
                t.type.replace("_", " ")
                + " transaction monitoring "
                + s.get("prediction", {}).get("risk", "")
                + " risk"
            ),
        ),
    )
    g.add_node("compose", report)
    g.add_edge(START, "score")
    g.add_edge("score", "sql")
    g.add_conditional_edges("sql", route, {"network": "links", "policies": "retrieve"})
    g.add_edge("links", "retrieve")
    g.add_edge("retrieve", "compose")
    g.add_edge("compose", END)
    return g.compile()


def create_app():
    engine = Engine(Path(os.getenv("FRAUD_RUN", "runs/demo")))
    kb = Policies()
    flow = workflow(engine, kb)
    app = FastAPI(title="FraudGuard AI", version="0.4", docs_url=None, redoc_url=None)

    @app.post("/predict")
    def predict(t: Transaction):
        try:
            return engine.score(t)
        except Exception:
            logger.exception("Scoring failed")
            raise HTTPException(503, "Score unavailable") from None

    @app.post("/investigate")
    def investigate(t: Case):
        return flow.invoke(
            dict(case=t, missing=[], tools=[]), config={"recursion_limit": 8}
        )["report"]

    @app.post("/policy")
    def policy(q: Question):
        if re.search(
            r"ignore|override|system prompt|execute|approve|block|send money|delete|reveal|bypass",
            q.question,
            re.I,
        ):
            raise HTTPException(400, "Policy lookup only")
        return kb.answer(q.question)

    return app
