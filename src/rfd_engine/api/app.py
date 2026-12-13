"""FastAPI REST API `/api/v1/*` bound by default to 127.0.0.1:8130."""

from __future__ import annotations

from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

from rfd_engine.sdk import RealtimeFeatureDecisionEngine

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8130


class MaterializeRequest(BaseModel):
    """Strict schema for online feature materialization requests."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_id: StrictStr = Field(min_length=1)
    as_of_ts: datetime | None = None


class VerifyParityRequest(BaseModel):
    """Strict schema for online/offline parity verification requests."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_samples: StrictInt = Field(default=200, ge=1)


class ScoreRequest(BaseModel):
    """Strict schema for real-time decision scoring requests."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_id: StrictStr = Field(min_length=1)
    as_of_ts: datetime | None = None
    decision_id: StrictStr | None = None


class EvalRequest(BaseModel):
    """Strict schema for evaluation suite execution requests."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_samples: StrictInt = Field(default=200, ge=20)


def create_app(engine: RealtimeFeatureDecisionEngine | None = None) -> FastAPI:
    """Construct FastAPI app delegating strictly to RealtimeFeatureDecisionEngine."""
    svc = engine or RealtimeFeatureDecisionEngine()
    app = FastAPI(title="Realtime Feature & Drift Decision Engine", version="0.1.0")

    @app.get("/api/v1/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "rfd-engine"}

    @app.post("/api/v1/train-offline")
    def train_offline() -> dict[str, object]:
        return svc.train_offline()

    @app.post("/api/v1/materialize")
    def materialize(body: MaterializeRequest) -> dict[str, object]:
        return svc.materialize(body.entity_id, as_of_ts=body.as_of_ts)

    @app.post("/api/v1/verify-parity")
    def verify_parity(body: VerifyParityRequest) -> dict[str, object]:
        return svc.verify_parity(min_samples=body.min_samples)

    @app.post("/api/v1/score")
    def score(body: ScoreRequest) -> dict[str, object]:
        return svc.score(
            body.entity_id,
            as_of_ts=body.as_of_ts,
            decision_id=body.decision_id,
        )

    @app.post("/api/v1/simulate-drift")
    def simulate_drift() -> dict[str, object]:
        return svc.simulate_drift()

    @app.get("/api/v1/circuit-status")
    def circuit_status() -> dict[str, object]:
        return svc.circuit_status()

    @app.post("/api/v1/eval")
    def run_eval(body: EvalRequest) -> dict[str, object]:
        try:
            return svc.run_eval(n_samples=body.n_samples)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app
