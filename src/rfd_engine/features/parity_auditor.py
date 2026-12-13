"""SkewParityAuditor proving 0.0% online/offline divergence over 10,000+ replay samples."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal, cast

import duckdb

from rfd_engine.features.compiler import PointInTimeFeatureCompiler
from rfd_engine.features.offline_store import OfflineDuckDbStore
from rfd_engine.features.online_store import InMemoryOnlineStore, OnlineFeatureStore
from rfd_engine.features.reducers import FeatureVector, normalize_utc
from rfd_engine.shield.contracts import ObservationPoint, TransactionEvent
from rfd_engine.shield.decimal_utils import safe_divide_decimal_18_4, to_decimal_18_4

FEATURE_FIELDS: tuple[str, ...] = (
    "tx_count_1h",
    "tx_sum_24h_decimal",
    "distinct_devices_7d",
    "avg_ticket_30d_decimal",
)


class ParityViolationError(ValueError):
    """Raised when online/offline feature parity fails the promotion gate."""


@dataclass(frozen=True)
class ParityMismatch:
    """Single feature mismatch observed during online/offline replay."""

    sample_index: int
    entity_id: str
    as_of_ts: datetime
    feature_name: str
    offline_value: str
    online_value: str
    abs_delta: Decimal


@dataclass(frozen=True)
class ParityAuditReport:
    """Summary report for online vs offline feature parity replay."""

    view_name: str
    total_samples: int
    mismatch_count: int
    skew_rate: Decimal
    max_abs_delta: Decimal
    per_feature_max_delta: dict[str, Decimal]
    min_samples_required: int
    approved: bool
    sample_mismatches: tuple[ParityMismatch, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize report fields to JSON-safe primitives."""
        return {
            "view_name": self.view_name,
            "total_samples": self.total_samples,
            "mismatch_count": self.mismatch_count,
            "skew_rate": str(self.skew_rate),
            "max_abs_delta": str(self.max_abs_delta),
            "per_feature_max_delta": {
                k: str(v) for k, v in self.per_feature_max_delta.items()
            },
            "min_samples_required": self.min_samples_required,
            "approved": self.approved,
            "sample_mismatches": [
                {
                    "sample_index": m.sample_index,
                    "entity_id": m.entity_id,
                    "as_of_ts": m.as_of_ts.isoformat(),
                    "feature_name": m.feature_name,
                    "offline_value": m.offline_value,
                    "online_value": m.online_value,
                    "abs_delta": str(m.abs_delta),
                }
                for m in self.sample_mismatches
            ],
        }


def _coerce_utc(value: object) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    raise TypeError(f"Expected datetime, got {type(value).__name__}")


def _to_decimal_value(value: int | Decimal) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return to_decimal_18_4(value)


class SkewParityAuditor:
    """Replays observations across OfflineDuckDbStore and OnlineFeatureStore to prove 0.0% skew."""

    def __init__(
        self,
        compiler: PointInTimeFeatureCompiler,
        *,
        offline_store: OfflineDuckDbStore | None = None,
        online_store: OnlineFeatureStore | None = None,
    ) -> None:
        self._compiler = compiler
        self._offline_store = offline_store or OfflineDuckDbStore(compiler)
        self._online_store = online_store or InMemoryOnlineStore(compiler)

    def audit(
        self,
        events: Sequence[TransactionEvent],
        observations: Sequence[ObservationPoint],
        *,
        min_samples: int = 1,
    ) -> ParityAuditReport:
        """Audit exact online/offline parity across all observation points."""
        if min_samples < 1:
            raise ValueError("min_samples must be at least 1.")

        total_samples = len(observations)
        per_feature_max: dict[str, Decimal] = {
            name: Decimal("0.0000") for name in FEATURE_FIELDS
        }
        if total_samples == 0:
            return ParityAuditReport(
                view_name=self._compiler.spec.view_name,
                total_samples=0,
                mismatch_count=0,
                skew_rate=Decimal("0.0000"),
                max_abs_delta=Decimal("0.0000"),
                per_feature_max_delta=per_feature_max,
                min_samples_required=min_samples,
                approved=False,
                sample_mismatches=(),
            )

        offline_vectors = self._offline_store.compute_historical_features(events, observations)

        events_by_entity: dict[str, list[TransactionEvent]] = {}
        for event in events:
            events_by_entity.setdefault(event.entity_id, []).append(event)

        ts_index_by_entity: dict[str, list[datetime]] = {}
        for entity_id, ent_events in events_by_entity.items():
            ent_events.sort(key=lambda e: (e.event_ts, e.tx_id))
            ts_index_by_entity[entity_id] = [e.event_ts for e in ent_events]

        mismatch_count = 0
        max_abs_delta = Decimal("0.0000")
        mismatches: list[ParityMismatch] = []

        for idx, obs in enumerate(observations):
            obs_ts = normalize_utc(obs.decision_ts)
            ent_events = events_by_entity.get(obs.entity_id, [])
            ent_ts = ts_index_by_entity.get(obs.entity_id, [])
            right = bisect_right(ent_ts, obs_ts)
            entity_slice = ent_events[:right]

            self._online_store.materialize_entity(
                obs.entity_id,
                obs_ts,
                entity_slice,
                enforce_no_future=True,
            )
            online_vec = self._online_store.get_online_features(
                obs.entity_id,
                now=obs_ts,
            ).vector
            offline_vec = offline_vectors[idx]

            row_has_mismatch, row_max = self._compare_vectors(
                idx,
                offline_vec,
                online_vec,
                per_feature_max,
                mismatches,
            )
            if row_has_mismatch:
                mismatch_count += 1
            if row_max > max_abs_delta:
                max_abs_delta = row_max

        skew_rate = safe_divide_decimal_18_4(Decimal(mismatch_count), total_samples)
        approved = (
            mismatch_count == 0
            and max_abs_delta == Decimal("0.0000")
            and total_samples >= min_samples
        )
        return ParityAuditReport(
            view_name=self._compiler.spec.view_name,
            total_samples=total_samples,
            mismatch_count=mismatch_count,
            skew_rate=skew_rate,
            max_abs_delta=max_abs_delta,
            per_feature_max_delta=per_feature_max,
            min_samples_required=min_samples,
            approved=approved,
            sample_mismatches=tuple(mismatches),
        )

    @staticmethod
    def _compare_vectors(
        idx: int,
        off: FeatureVector,
        on: FeatureVector,
        per_feature_max: dict[str, Decimal],
        mismatches: list[ParityMismatch],
    ) -> tuple[bool, Decimal]:
        row_mismatch = False
        row_max = Decimal("0.0000")

        for field_name in FEATURE_FIELDS:
            off_raw = cast(int | Decimal, getattr(off, field_name))
            on_raw = cast(int | Decimal, getattr(on, field_name))
            delta = to_decimal_18_4(abs(_to_decimal_value(off_raw) - _to_decimal_value(on_raw)))
            if delta > per_feature_max[field_name]:
                per_feature_max[field_name] = delta
            if delta > row_max:
                row_max = delta
            if off_raw != on_raw:
                row_mismatch = True
                if len(mismatches) < 20:
                    mismatches.append(
                        ParityMismatch(
                            sample_index=idx,
                            entity_id=off.entity_id,
                            as_of_ts=off.as_of_ts,
                            feature_name=field_name,
                            offline_value=str(off_raw),
                            online_value=str(on_raw),
                            abs_delta=delta,
                        )
                    )

        if off.last_event_ts != on.last_event_ts:
            row_mismatch = True
            if len(mismatches) < 20:
                mismatches.append(
                    ParityMismatch(
                        sample_index=idx,
                        entity_id=off.entity_id,
                        as_of_ts=off.as_of_ts,
                        feature_name="last_event_ts",
                        offline_value=off.last_event_ts.isoformat() if off.last_event_ts else "",
                        online_value=on.last_event_ts.isoformat() if on.last_event_ts else "",
                        abs_delta=Decimal("0.0000"),
                    )
                )

        return row_mismatch, row_max

    def audit_from_parquet(
        self,
        events_parquet: Path,
        observations_parquet: Path,
        *,
        min_samples: int = 10000,
    ) -> ParityAuditReport:
        """Load Parquet events and observations and run full online/offline parity replay."""
        conn = duckdb.connect(":memory:")
        try:
            conn.execute("SET TimeZone='UTC'")
            ev_rows = conn.execute(
                """
                SELECT
                    tx_id,
                    entity_id,
                    device_id,
                    event_ts,
                    CAST(amount_decimal AS VARCHAR) AS amount_str,
                    channel,
                    is_fraud
                FROM read_parquet(?)
                """,
                [events_parquet.as_posix()],
            ).fetchall()
            obs_rows = conn.execute(
                """
                SELECT entity_id, decision_ts, label
                FROM read_parquet(?)
                """,
                [observations_parquet.as_posix()],
            ).fetchall()
        finally:
            conn.close()

        events = [
            TransactionEvent(
                tx_id=str(row[0]),
                entity_id=str(row[1]),
                device_id=str(row[2]),
                event_ts=_coerce_utc(row[3]),
                amount_decimal=to_decimal_18_4(str(row[4])),
                channel=cast(Literal["pix", "card", "ted", "boleto"], str(row[5])),
                is_fraud=cast(Literal[0, 1], int(row[6])),
            )
            for row in ev_rows
        ]
        observations = [
            ObservationPoint(
                entity_id=str(row[0]),
                decision_ts=_coerce_utc(row[1]),
                label=cast(Literal[0, 1], int(row[2])),
            )
            for row in obs_rows
        ]
        return self.audit(events, observations, min_samples=min_samples)

    @staticmethod
    def assert_promotion_gate(report: ParityAuditReport) -> None:
        """Raise ParityViolationError unless skew == 0.0% and sample threshold is satisfied."""
        if not report.approved:
            raise ParityViolationError(
                f"Parity promotion gate failed for {report.view_name}: "
                f"samples={report.total_samples} (min={report.min_samples_required}), "
                f"mismatches={report.mismatch_count}, max_abs_delta={report.max_abs_delta}"
            )
