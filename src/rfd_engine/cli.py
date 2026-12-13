"""Typer CLI `rfd` delegating strictly to RealtimeFeatureDecisionEngine."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

from rfd_engine.sdk import RealtimeFeatureDecisionEngine

app = typer.Typer(name="rfd", no_args_is_help=True, add_completion=False)

StateDirOpt = Annotated[Path | None, typer.Option("--state-dir")]
SeedOpt = Annotated[int, typer.Option("--seed")]


def _engine(state_dir: Path | None, seed: int) -> RealtimeFeatureDecisionEngine:
    return RealtimeFeatureDecisionEngine(state_dir=state_dir, seed=seed)


def _emit(payload: dict[str, object]) -> None:
    typer.echo(json.dumps(payload, indent=2))


@app.command("train-offline")
def train_offline(state_dir: StateDirOpt = None, seed: SeedOpt = 42) -> None:
    """Train offline Champion and Shadow Challenger models from ASOF features."""
    _emit(_engine(state_dir, seed).train_offline())


@app.command("materialize")
def materialize(
    entity_id: Annotated[str, typer.Option("--entity-id")],
    as_of_ts: Annotated[str | None, typer.Option("--as-of-ts")] = None,
    state_dir: StateDirOpt = None,
    seed: SeedOpt = 42,
) -> None:
    """Materialize online features for an entity with configured TTL."""
    parsed_ts = datetime.fromisoformat(as_of_ts) if as_of_ts else None
    _emit(_engine(state_dir, seed).materialize(entity_id, as_of_ts=parsed_ts))


@app.command("verify-parity")
def verify_parity(
    min_samples: Annotated[int, typer.Option("--min-samples")] = 200,
    state_dir: StateDirOpt = None,
    seed: SeedOpt = 42,
) -> None:
    """Verify 0.0% online/offline feature parity."""
    _emit(_engine(state_dir, seed).verify_parity(min_samples=min_samples))


@app.command("score")
def score(
    entity_id: Annotated[str, typer.Option("--entity-id")],
    as_of_ts: Annotated[str | None, typer.Option("--as-of-ts")] = None,
    decision_id: Annotated[str | None, typer.Option("--decision-id")] = None,
    state_dir: StateDirOpt = None,
    seed: SeedOpt = 42,
) -> None:
    """Score entity with Champion/Shadow + Top-3 SHAP PT-BR or fallback engine."""
    parsed_ts = datetime.fromisoformat(as_of_ts) if as_of_ts else None
    _emit(
        _engine(state_dir, seed).score(
            entity_id,
            as_of_ts=parsed_ts,
            decision_id=decision_id,
        )
    )


@app.command("simulate-drift")
def simulate_drift(state_dir: StateDirOpt = None, seed: SeedOpt = 42) -> None:
    """Evaluate drift batch and trigger DriftCircuitBreaker when thresholds breach."""
    _emit(_engine(state_dir, seed).simulate_drift())


@app.command("circuit-status")
def circuit_status(state_dir: StateDirOpt = None, seed: SeedOpt = 42) -> None:
    """Display low-cardinality DriftCircuitBreaker status."""
    _emit(_engine(state_dir, seed).circuit_status())


@app.command("eval")
def run_eval(
    n_samples: Annotated[int, typer.Option("--n-samples")] = 200,
    state_dir: StateDirOpt = None,
    seed: SeedOpt = 42,
) -> None:
    """Run deterministic end-to-end eval suite."""
    _emit(_engine(state_dir, seed).run_eval(n_samples=n_samples))
