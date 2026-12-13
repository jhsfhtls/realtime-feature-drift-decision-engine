"""Adversarial tests proving 0.0% future leakage against T+1s fraud injection."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from rfd_engine.features import (
    InMemoryOnlineStore,
    OfflineDuckDbStore,
    PointInTimeFeatureCompiler,
    TemporalLeakageViolationError,
    compute_point_in_time_vector,
)
from rfd_engine.shield.contracts import ObservationPoint, TransactionEvent

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = REPO_ROOT / "catalog" / "feature_views.yaml"


def _make_event(
    tx_id: str,
    entity_id: str,
    device_id: str,
    event_ts: datetime,
    amount: str,
    *,
    is_fraud: int = 0,
) -> TransactionEvent:
    return TransactionEvent.model_validate(
        {
            "tx_id": tx_id,
            "entity_id": entity_id,
            "device_id": device_id,
            "event_ts": event_ts,
            "amount_decimal": amount,
            "channel": "card",
            "is_fraud": is_fraud,
        }
    )


def test_t_plus_1s_future_fraud_injection_causes_zero_leakage() -> None:
    compiler = PointInTimeFeatureCompiler.from_yaml(CATALOG_PATH)
    decision_ts = datetime(2026, 2, 10, 15, 30, 0, tzinfo=UTC)

    clean_events = [
        _make_event("tx_p1", "ent_42", "dev_1", decision_ts - timedelta(minutes=20), "120.0000"),
        _make_event("tx_p2", "ent_42", "dev_1", decision_ts - timedelta(hours=5), "80.5000"),
    ]
    t_plus_1s_fraud = _make_event(
        "tx_future_fraud",
        "ent_42",
        "dev_attacker_999",
        decision_ts + timedelta(seconds=1),
        "999999.9999",
        is_fraud=1,
    )
    poisoned_events = [*clean_events, t_plus_1s_fraud]
    obs = [ObservationPoint(entity_id="ent_42", decision_ts=decision_ts, label=0)]

    offline_store = OfflineDuckDbStore(compiler)
    clean_offline = offline_store.compute_historical_features(clean_events, obs)
    poisoned_offline = offline_store.compute_historical_features(poisoned_events, obs)

    assert clean_offline == poisoned_offline
    assert poisoned_offline[0].last_event_ts is not None
    assert poisoned_offline[0].last_event_ts <= decision_ts

    online_store = InMemoryOnlineStore(compiler, clock=lambda: decision_ts)
    clean_online = online_store.materialize_entity("ent_42", decision_ts, clean_events)
    poisoned_online = online_store.materialize_entity("ent_42", decision_ts, poisoned_events)

    assert clean_online.vector == poisoned_online.vector
    assert poisoned_online.vector == clean_offline[0]


def test_strict_future_leakage_assertion_raises_on_future_event() -> None:
    compiler = PointInTimeFeatureCompiler.from_yaml(CATALOG_PATH)
    decision_ts = datetime(2026, 2, 10, 15, 30, 0, tzinfo=UTC)
    future_event = _make_event(
        "tx_future",
        "ent_42",
        "dev_99",
        decision_ts + timedelta(seconds=1),
        "500.0000",
        is_fraud=1,
    )

    with pytest.raises(TemporalLeakageViolationError):
        compute_point_in_time_vector(
            compiler.spec,
            "ent_42",
            decision_ts,
            [future_event],
            enforce_no_future=True,
        )
