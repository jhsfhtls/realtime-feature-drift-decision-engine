"""Unit tests for PointInTimeFeatureCompiler, OfflineDuckDbStore, and OnlineFeatureStores."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from rfd_engine.features import (
    InMemoryOnlineStore,
    OfflineDuckDbStore,
    OnlineStoreUnavailableError,
    PointInTimeFeatureCompiler,
    RedisOnlineStore,
    StaleFeatureError,
)
from rfd_engine.shield.contracts import ObservationPoint, TransactionEvent

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = REPO_ROOT / "catalog" / "feature_views.yaml"


def _tx(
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
            "channel": "pix",
            "is_fraud": is_fraud,
        }
    )


def test_compiler_and_window_boundary_parity() -> None:
    compiler = PointInTimeFeatureCompiler.from_yaml(CATALOG_PATH)
    offline_plan = compiler.compile_offline_sql()
    online_plan = compiler.compile_online_plan()

    assert "ASOF LEFT JOIN" in offline_plan.sql
    assert "<=" in offline_plan.sql
    assert online_plan.ttl_seconds == 86400

    decision_ts = datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC)
    events = [
        # Exactly 1h ago -> excluded from 1h window (window_start < event_ts <= decision_ts)
        _tx("tx_1", "ent_1", "dev_a", decision_ts - timedelta(hours=1), "10.0000"),
        # 59m59s ago -> included in 1h, 24h, 7d, 30d
        _tx("tx_2", "ent_1", "dev_b", decision_ts - timedelta(seconds=3599), "10.1235"),
        # Exactly at decision_ts -> included in all windows
        _tx("tx_3", "ent_1", "dev_c", decision_ts, "10.1236"),
        # Tie-breaker average check: 3 events in 30d -> sum = 30.2471 / 3 = 10.082366... -> 10.0824
    ]
    obs = [
        ObservationPoint(entity_id="ent_1", decision_ts=decision_ts, label=0),
        ObservationPoint(entity_id="ent_missing", decision_ts=decision_ts, label=0),
    ]

    offline_vectors = OfflineDuckDbStore(compiler).compute_historical_features(events, obs)
    assert len(offline_vectors) == 2

    ent_vec = offline_vectors[0]
    assert ent_vec.tx_count_1h == 2
    assert ent_vec.tx_sum_24h_decimal == Decimal("30.2471")
    assert ent_vec.distinct_devices_7d == 3
    assert ent_vec.avg_ticket_30d_decimal == Decimal("10.0824")
    assert ent_vec.last_event_ts == decision_ts

    empty_vec = offline_vectors[1]
    assert empty_vec.tx_count_1h == 0
    assert empty_vec.tx_sum_24h_decimal == Decimal("0.0000")
    assert empty_vec.distinct_devices_7d == 0
    assert empty_vec.avg_ticket_30d_decimal == Decimal("0.0000")
    assert empty_vec.last_event_ts is None

    online = InMemoryOnlineStore(compiler, clock=lambda: decision_ts)
    record = online.materialize_entity("ent_1", decision_ts, events)
    assert record.vector == ent_vec


def test_in_memory_online_store_ttl_expiration() -> None:
    compiler = PointInTimeFeatureCompiler.from_yaml(CATALOG_PATH)
    t0 = datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC)
    events = [_tx("tx_1", "ent_1", "dev_a", t0, "100.0000")]

    store = InMemoryOnlineStore(compiler, clock=lambda: t0)
    store.materialize_entity("ent_1", t0, events)

    fresh = store.get_online_features("ent_1", now=t0 + timedelta(seconds=86400))
    assert fresh.vector.tx_count_1h == 1
    with pytest.raises(StaleFeatureError):
        store.get_online_features("ent_1", now=t0 + timedelta(seconds=86401))


class _FakeRedisClient:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.hashes: dict[str, dict[str, str]] = {}
        self.ttls: dict[str, int] = {}

    def hset(self, name: str, mapping: Mapping[str, str]) -> int:
        if self.fail:
            raise RedisConnectionError("redis down")
        self.hashes[name] = dict(mapping)
        return len(mapping)

    def expire(self, name: str, time: int) -> bool:
        if self.fail:
            raise RedisConnectionError("redis down")
        self.ttls[name] = time
        return True

    def hgetall(self, name: str) -> dict[bytes, bytes]:
        if self.fail:
            raise RedisConnectionError("redis down")
        data = self.hashes.get(name, {})
        return {k.encode("utf-8"): v.encode("utf-8") for k, v in data.items()}

    def ping(self) -> bool:
        if self.fail:
            raise RedisConnectionError("redis down")
        return True


def test_redis_online_store_hash_tag_ttl_and_unavailable() -> None:
    compiler = PointInTimeFeatureCompiler.from_yaml(CATALOG_PATH)
    t0 = datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC)
    events = [_tx("tx_1", "ent_9", "dev_a", t0, "250.5000")]

    fake = _FakeRedisClient()
    store = RedisOnlineStore(compiler, fake, clock=lambda: t0)
    assert store.is_available() is True

    written = store.materialize_entity("ent_9", t0, events)
    assert fake.ttls["rfd:{ent_9}:features"] == 86400
    loaded = store.get_online_features("ent_9", now=t0 + timedelta(seconds=10))
    assert loaded == written

    broken_store = RedisOnlineStore(compiler, _FakeRedisClient(fail=True), clock=lambda: t0)
    assert broken_store.is_available() is False
    with pytest.raises(OnlineStoreUnavailableError):
        broken_store.get_online_features("ent_9")
