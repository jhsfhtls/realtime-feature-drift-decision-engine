"""Adversarial tests for TTL staleness and Redis outage fail-safe circuit breaker."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from redis.exceptions import ConnectionError as RedisConnectionError

from rfd_engine.features import (
    InMemoryOnlineStore,
    PointInTimeFeatureCompiler,
    RedisOnlineStore,
)
from rfd_engine.features.reducers import FeatureVector
from rfd_engine.monitoring import DecisionAuditLedger, DriftCircuitBreaker
from rfd_engine.serving import DecisionServingRuntime
from rfd_engine.shield.contracts import TransactionEvent, load_drift_fallback_spec

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURE_SPEC = REPO_ROOT / "catalog" / "feature_views.yaml"
DRIFT_SPEC = REPO_ROOT / "catalog" / "drift_and_fallback_rules.yaml"


class _BrokenRedisClient:
    def hset(self, name: str, mapping: Mapping[str, str]) -> int:
        raise RedisConnectionError("redis unreachable")

    def expire(self, name: str, time: int) -> bool:
        raise RedisConnectionError("redis unreachable")

    def hgetall(self, name: str) -> dict[bytes, bytes]:
        raise RedisConnectionError("redis unreachable")

    def ping(self) -> bool:
        raise RedisConnectionError("redis unreachable")


def _trained_runtime() -> DecisionServingRuntime:
    spec = load_drift_fallback_spec(DRIFT_SPEC)
    rt = DecisionServingRuntime(spec, seed=42)
    base = datetime(2026, 2, 1, 0, 0, 0, tzinfo=UTC)
    vectors: list[FeatureVector] = []
    labels: list[int] = []
    for i in range(40):
        fraud = 1 if i % 5 == 0 else 0
        vectors.append(
            FeatureVector(
                entity_id=f"ent_{i}",
                as_of_ts=base + timedelta(minutes=i),
                tx_count_1h=15 if fraud else 1,
                tx_sum_24h_decimal=Decimal("8000.0000") if fraud else Decimal("120.0000"),
                distinct_devices_7d=5 if fraud else 1,
                avg_ticket_30d_decimal=Decimal("1800.0000") if fraud else Decimal("90.0000"),
                last_event_ts=base + timedelta(minutes=i),
            )
        )
        labels.append(fraud)
    rt.train_offline(vectors, labels)
    return rt


def test_circuit_breaker_opens_on_stale_ttl_and_logs_to_ledger(tmp_path: Path) -> None:
    compiler = PointInTimeFeatureCompiler.from_yaml(FEATURE_SPEC)
    runtime = _trained_runtime()
    ledger = DecisionAuditLedger(tmp_path / "ttl_audit.sqlite3", repo_root=REPO_ROOT)

    t0 = datetime(2026, 2, 10, 12, 0, 0, tzinfo=UTC)
    store = InMemoryOnlineStore(compiler, clock=lambda: t0)
    store.materialize_entity(
        "ent_stale",
        t0,
        [
            TransactionEvent.model_validate(
                {
                    "tx_id": "tx_1",
                    "entity_id": "ent_stale",
                    "device_id": "dev_1",
                    "event_ts": t0 - timedelta(minutes=5),
                    "amount_decimal": "200.0000",
                    "channel": "pix",
                    "is_fraud": 0,
                }
            )
        ],
    )

    breaker = DriftCircuitBreaker()
    result = breaker.decide(
        entity_id="ent_stale",
        online_store=store,
        runtime=runtime,
        ledger=ledger,
        now=t0 + timedelta(seconds=86401),
    )

    assert result.decision_source == "FALLBACK_RULE_ENGINE"
    assert result.audit_hash is not None
    assert breaker.status().state == "CIRCUIT_OPEN_FALLBACK"
    assert ledger.verify_chain() == (True, 1)


def test_circuit_breaker_opens_on_redis_unavailable(tmp_path: Path) -> None:
    compiler = PointInTimeFeatureCompiler.from_yaml(FEATURE_SPEC)
    runtime = _trained_runtime()
    ledger = DecisionAuditLedger(tmp_path / "redis_down_audit.sqlite3", repo_root=REPO_ROOT)

    broken_store = RedisOnlineStore(compiler, _BrokenRedisClient())
    breaker = DriftCircuitBreaker()
    t0 = datetime(2026, 2, 10, 12, 0, 0, tzinfo=UTC)
    high_risk_fallback = FeatureVector(
        entity_id="ent_down",
        as_of_ts=t0,
        tx_count_1h=14,
        tx_sum_24h_decimal=Decimal("3000.0000"),
        distinct_devices_7d=2,
        avg_ticket_30d_decimal=Decimal("250.0000"),
        last_event_ts=t0,
    )

    result = breaker.decide(
        entity_id="ent_down",
        online_store=broken_store,
        runtime=runtime,
        ledger=ledger,
        now=t0,
        fallback_vector=high_risk_fallback,
    )

    assert result.decision_source == "FALLBACK_RULE_ENGINE"
    assert result.action == "BLOCK_HIGH_VELOCITY"
    assert breaker.status().state == "CIRCUIT_OPEN_FALLBACK"
    assert ledger.verify_chain() == (True, 1)
