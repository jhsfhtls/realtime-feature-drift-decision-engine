"""Offline DuckDB feature store executing strict ASOF Point-in-Time queries."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import duckdb

from rfd_engine.features.compiler import PointInTimeFeatureCompiler
from rfd_engine.features.reducers import (
    FeatureVector,
    TemporalLeakageViolationError,
    normalize_utc,
)
from rfd_engine.shield.contracts import ObservationPoint, TransactionEvent
from rfd_engine.shield.decimal_utils import safe_divide_decimal_18_4, to_decimal_18_4
from rfd_engine.shield.path_shield import ClientPathShield


def _load_events_table(
    conn: duckdb.DuckDBPyConnection,
    events: Sequence[TransactionEvent] | Path,
) -> None:
    if isinstance(events, Path):
        conn.execute(
            "CREATE TABLE events AS SELECT * FROM read_parquet(?) ORDER BY entity_id, event_ts",
            [events.as_posix()],
        )
        return

    conn.execute(
        """
        CREATE TABLE events (
            tx_id VARCHAR,
            entity_id VARCHAR,
            device_id VARCHAR,
            event_ts TIMESTAMPTZ,
            amount_decimal DECIMAL(18, 4),
            channel VARCHAR,
            is_fraud INTEGER
        )
        """
    )
    if events:
        sorted_events = sorted(events, key=lambda e: (e.entity_id, e.event_ts, e.tx_id))
        conn.executemany(
            "INSERT INTO events VALUES (?, ?, ?, ?, CAST(? AS DECIMAL(18, 4)), ?, ?)",
            [
                (
                    e.tx_id,
                    e.entity_id,
                    e.device_id,
                    e.event_ts,
                    str(e.amount_decimal),
                    e.channel,
                    e.is_fraud,
                )
                for e in sorted_events
            ],
        )


def _load_observations_table(
    conn: duckdb.DuckDBPyConnection,
    observations: Sequence[ObservationPoint] | Path,
) -> None:
    if isinstance(observations, Path):
        conn.execute(
            """
            CREATE TABLE observations AS
            SELECT
                ROW_NUMBER() OVER () - 1 AS obs_idx,
                entity_id,
                decision_ts
            FROM read_parquet(?)
            """,
            [observations.as_posix()],
        )
        return

    conn.execute(
        """
        CREATE TABLE observations (
            obs_idx BIGINT,
            entity_id VARCHAR,
            decision_ts TIMESTAMPTZ
        )
        """
    )
    if observations:
        conn.executemany(
            "INSERT INTO observations VALUES (?, ?, ?)",
            [(idx, obs.entity_id, obs.decision_ts) for idx, obs in enumerate(observations)],
        )


class OfflineDuckDbStore:
    """Computes zero-leakage point-in-time historical feature vectors using DuckDB ASOF JOIN."""

    def __init__(self, compiler: PointInTimeFeatureCompiler) -> None:
        self._compiler = compiler

    def compute_historical_features(
        self,
        events: Sequence[TransactionEvent] | Path,
        observations: Sequence[ObservationPoint] | Path,
    ) -> list[FeatureVector]:
        """Execute ASOF Point-in-Time feature generation over historical events."""
        plan = self._compiler.compile_offline_sql()
        conn = duckdb.connect(":memory:")
        try:
            conn.execute("SET TimeZone='UTC'")
            _load_events_table(conn, events)
            _load_observations_table(conn, observations)
            cursor = conn.execute(plan.sql)
            columns = [desc[0] for desc in (cursor.description or [])]
            rows = cursor.fetchall()
        finally:
            conn.close()

        col_idx = {name: i for i, name in enumerate(columns)}
        vectors: list[FeatureVector] = []
        for row in rows:
            entity_id = str(row[col_idx["entity_id"]])
            decision_ts = normalize_utc(_coerce_utc_datetime(row[col_idx["decision_ts"]]))
            raw_last = row[col_idx["last_event_ts"]]
            last_event_ts = (
                normalize_utc(_coerce_utc_datetime(raw_last)) if raw_last is not None else None
            )
            if last_event_ts is not None and last_event_ts > decision_ts:
                raise TemporalLeakageViolationError(
                    f"Offline ASOF invariant violated for {entity_id}: "
                    f"{last_event_ts.isoformat()} > {decision_ts.isoformat()}"
                )

            tx_count_1h = int(row[col_idx["tx_count_1h"]])
            tx_sum_24h = to_decimal_18_4(str(row[col_idx["tx_sum_24h_decimal"]]))
            distinct_devices_7d = int(row[col_idx["distinct_devices_7d"]])
            avg_sum = to_decimal_18_4(str(row[col_idx["avg_ticket_30d_decimal__sum"]]))
            avg_cnt = int(row[col_idx["avg_ticket_30d_decimal__cnt"]])
            avg_ticket_30d = safe_divide_decimal_18_4(avg_sum, avg_cnt)

            vectors.append(
                FeatureVector(
                    entity_id=entity_id,
                    as_of_ts=decision_ts,
                    tx_count_1h=tx_count_1h,
                    tx_sum_24h_decimal=tx_sum_24h,
                    distinct_devices_7d=distinct_devices_7d,
                    avg_ticket_30d_decimal=avg_ticket_30d,
                    last_event_ts=last_event_ts,
                )
            )
        return vectors

    def export_training_parquet(
        self,
        vectors: Sequence[FeatureVector],
        labels: Sequence[int],
        dest_path: Path,
        *,
        repo_root: Path,
    ) -> Path:
        """Export materialized point-in-time vectors and labels to an isolated Parquet file."""
        if len(vectors) != len(labels):
            raise ValueError("vectors and labels must have identical length.")

        safe_dest = ClientPathShield.validate_output_path(dest_path, repo_root=repo_root)
        safe_dest.parent.mkdir(parents=True, exist_ok=True)

        conn = duckdb.connect(":memory:")
        try:
            conn.execute(
                """
                CREATE TABLE training_features (
                    entity_id VARCHAR,
                    as_of_ts TIMESTAMPTZ,
                    tx_count_1h BIGINT,
                    tx_sum_24h_decimal DECIMAL(18, 4),
                    distinct_devices_7d BIGINT,
                    avg_ticket_30d_decimal DECIMAL(18, 4),
                    label INTEGER
                )
                """
            )
            if vectors:
                conn.executemany(
                    "INSERT INTO training_features VALUES "
                    "(?, ?, ?, CAST(? AS DECIMAL(18, 4)), ?, CAST(? AS DECIMAL(18, 4)), ?)",
                    [
                        (
                            vec.entity_id,
                            vec.as_of_ts,
                            vec.tx_count_1h,
                            str(vec.tx_sum_24h_decimal),
                            vec.distinct_devices_7d,
                            str(vec.avg_ticket_30d_decimal),
                            int(label),
                        )
                        for vec, label in zip(vectors, labels, strict=True)
                    ],
                )
            conn.execute("COPY training_features TO ? (FORMAT PARQUET)", [safe_dest.as_posix()])
        finally:
            conn.close()

        return safe_dest


def _coerce_utc_datetime(value: object) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    raise TypeError(f"Expected datetime from DuckDB, got {type(value).__name__}")


def feature_vector_to_decimal_map(vector: FeatureVector) -> dict[str, Decimal | int]:
    """Return canonical numeric map for downstream parity or model evaluation."""
    return {
        "tx_count_1h": vector.tx_count_1h,
        "tx_sum_24h_decimal": vector.tx_sum_24h_decimal,
        "distinct_devices_7d": vector.distinct_devices_7d,
        "avg_ticket_30d_decimal": vector.avg_ticket_30d_decimal,
    }
