"""Online feature store implementations (deterministic in-memory and Redis 7)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from redis.exceptions import RedisError

from rfd_engine.features.compiler import PointInTimeFeatureCompiler
from rfd_engine.features.reducers import (
    FeatureVector,
    compute_point_in_time_vector,
    normalize_utc,
)
from rfd_engine.shield.contracts import TransactionEvent
from rfd_engine.shield.decimal_utils import to_decimal_18_4


class StaleFeatureError(RuntimeError):
    """Raised when an entity feature record is missing or past its TTL expiration."""


class OnlineStoreUnavailableError(RuntimeError):
    """Raised when the online Redis store is unreachable or fails."""


@dataclass(frozen=True)
class OnlineFeatureRecord:
    """Materialized online feature vector accompanied by TTL metadata."""

    vector: FeatureVector
    materialized_at: datetime
    expires_at: datetime


class OnlineFeatureStore(Protocol):
    """Protocol shared by embedded in-memory and Redis online feature stores."""

    def materialize_entity(
        self,
        entity_id: str,
        decision_ts: datetime,
        events: Sequence[TransactionEvent],
        *,
        enforce_no_future: bool = False,
    ) -> OnlineFeatureRecord:
        """Compute and persist point-in-time features for entity_id with TTL."""

    def get_online_features(
        self,
        entity_id: str,
        *,
        now: datetime | None = None,
    ) -> OnlineFeatureRecord:
        """Fetch materialized features or raise StaleFeatureError / OnlineStoreUnavailableError."""

    def is_available(self) -> bool:
        """Check whether the online store backend is reachable."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


class InMemoryOnlineStore:
    """Zero-cost deterministic online store for local development and CI tests."""

    def __init__(
        self,
        compiler: PointInTimeFeatureCompiler,
        *,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._compiler = compiler
        self._clock = clock
        self._store: dict[str, OnlineFeatureRecord] = {}

    def materialize_entity(
        self,
        entity_id: str,
        decision_ts: datetime,
        events: Sequence[TransactionEvent],
        *,
        enforce_no_future: bool = False,
    ) -> OnlineFeatureRecord:
        plan = self._compiler.compile_online_plan()
        vector = compute_point_in_time_vector(
            self._compiler.spec,
            entity_id,
            decision_ts,
            events,
            enforce_no_future=enforce_no_future,
        )
        materialized_at = vector.as_of_ts
        expires_at = materialized_at + timedelta(seconds=plan.ttl_seconds)
        record = OnlineFeatureRecord(
            vector=vector,
            materialized_at=materialized_at,
            expires_at=expires_at,
        )
        self._store[entity_id] = record
        return record

    def get_online_features(
        self,
        entity_id: str,
        *,
        now: datetime | None = None,
    ) -> OnlineFeatureRecord:
        record = self._store.get(entity_id)
        if record is None:
            raise StaleFeatureError(f"No online features materialized for {entity_id}.")
        current_ts = normalize_utc(now if now is not None else self._clock())
        if current_ts > record.expires_at:
            raise StaleFeatureError(
                f"Online features for {entity_id} expired at {record.expires_at.isoformat()}."
            )
        return record

    def is_available(self) -> bool:
        return True


class RedisClientProtocol(Protocol):
    """Minimal subset of redis.Redis methods used by RedisOnlineStore."""

    def hset(self, name: str, mapping: Mapping[str, str]) -> Any: ...
    def expire(self, name: str, time: int) -> Any: ...
    def hgetall(self, name: str) -> Any: ...
    def ping(self) -> Any: ...


class RedisOnlineStore:
    """Redis 7 online store using {entity_id} hash tags and strict TTL enforcement (POP_T_044)."""

    def __init__(
        self,
        compiler: PointInTimeFeatureCompiler,
        client: RedisClientProtocol,
        *,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._compiler = compiler
        self._client = client
        self._clock = clock

    @staticmethod
    def _entity_key(entity_id: str) -> str:
        return f"rfd:{{{entity_id}}}:features"

    def materialize_entity(
        self,
        entity_id: str,
        decision_ts: datetime,
        events: Sequence[TransactionEvent],
        *,
        enforce_no_future: bool = False,
    ) -> OnlineFeatureRecord:
        plan = self._compiler.compile_online_plan()
        vector = compute_point_in_time_vector(
            self._compiler.spec,
            entity_id,
            decision_ts,
            events,
            enforce_no_future=enforce_no_future,
        )
        materialized_at = vector.as_of_ts
        expires_at = materialized_at + timedelta(seconds=plan.ttl_seconds)
        payload: dict[str, str] = {
            "entity_id": vector.entity_id,
            "as_of_ts": vector.as_of_ts.isoformat(),
            "tx_count_1h": str(vector.tx_count_1h),
            "tx_sum_24h_decimal": str(vector.tx_sum_24h_decimal),
            "distinct_devices_7d": str(vector.distinct_devices_7d),
            "avg_ticket_30d_decimal": str(vector.avg_ticket_30d_decimal),
            "last_event_ts": vector.last_event_ts.isoformat() if vector.last_event_ts else "",
            "materialized_at": materialized_at.isoformat(),
            "expires_at": expires_at.isoformat(),
        }
        key = self._entity_key(entity_id)
        try:
            self._client.hset(key, mapping=payload)
            self._client.expire(key, plan.ttl_seconds)
        except RedisError as exc:
            raise OnlineStoreUnavailableError(f"Redis materialization failed: {exc}") from exc

        return OnlineFeatureRecord(
            vector=vector,
            materialized_at=materialized_at,
            expires_at=expires_at,
        )

    def get_online_features(
        self,
        entity_id: str,
        *,
        now: datetime | None = None,
    ) -> OnlineFeatureRecord:
        key = self._entity_key(entity_id)
        try:
            raw: dict[object, object] = self._client.hgetall(key)
        except RedisError as exc:
            raise OnlineStoreUnavailableError(f"Redis read failed: {exc}") from exc

        if not raw:
            raise StaleFeatureError(f"No online features found in Redis for {entity_id}.")

        decoded = {_decode(k): _decode(v) for k, v in raw.items()}
        expires_at = normalize_utc(datetime.fromisoformat(decoded["expires_at"]))
        current_ts = normalize_utc(now if now is not None else self._clock())
        if current_ts > expires_at:
            raise StaleFeatureError(
                f"Redis features for {entity_id} expired at {expires_at.isoformat()}."
            )

        last_raw = decoded.get("last_event_ts", "")
        last_event_ts = normalize_utc(datetime.fromisoformat(last_raw)) if last_raw else None
        vector = FeatureVector(
            entity_id=decoded["entity_id"],
            as_of_ts=normalize_utc(datetime.fromisoformat(decoded["as_of_ts"])),
            tx_count_1h=int(decoded["tx_count_1h"]),
            tx_sum_24h_decimal=to_decimal_18_4(decoded["tx_sum_24h_decimal"]),
            distinct_devices_7d=int(decoded["distinct_devices_7d"]),
            avg_ticket_30d_decimal=to_decimal_18_4(decoded["avg_ticket_30d_decimal"]),
            last_event_ts=last_event_ts,
        )
        return OnlineFeatureRecord(
            vector=vector,
            materialized_at=normalize_utc(datetime.fromisoformat(decoded["materialized_at"])),
            expires_at=expires_at,
        )

    def is_available(self) -> bool:
        try:
            return bool(self._client.ping())
        except RedisError:
            return False


def _decode(val: object) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8")
    return str(val)
