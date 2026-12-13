"""Pure point-in-time feature reduction logic shared across offline and online paths."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from rfd_engine.shield.contracts import FeatureViewSpec, TransactionEvent
from rfd_engine.shield.decimal_utils import safe_divide_decimal_18_4, to_decimal_18_4


class TemporalLeakageViolationError(ValueError):
    """Raised when a future event (event_ts > decision_ts) violates ASOF guarantees."""


@dataclass(frozen=True)
class FeatureVector:
    """Canonical point-in-time feature vector for a single entity observation."""

    entity_id: str
    as_of_ts: datetime
    tx_count_1h: int
    tx_sum_24h_decimal: Decimal
    distinct_devices_7d: int
    avg_ticket_30d_decimal: Decimal
    last_event_ts: datetime | None


def normalize_utc(ts: datetime) -> datetime:
    """Ensure datetime is timezone-aware and normalized to UTC."""
    if ts.tzinfo is None:
        raise ValueError("Timestamp must be timezone-aware (UTC).")
    return ts.astimezone(UTC)


def assert_no_future_leakage(
    events: Sequence[TransactionEvent],
    decision_ts: datetime,
) -> None:
    """Verify no event occurs after decision_ts (strict ASOF <= guarantee)."""
    decision_utc = normalize_utc(decision_ts)
    for event in events:
        if event.event_ts > decision_utc:
            raise TemporalLeakageViolationError(
                f"Future event {event.tx_id} at {event.event_ts.isoformat()} "
                f"exceeds decision_ts {decision_utc.isoformat()}."
            )


def compute_point_in_time_vector(
    spec: FeatureViewSpec,
    entity_id: str,
    decision_ts: datetime,
    events: Sequence[TransactionEvent],
    *,
    enforce_no_future: bool = False,
) -> FeatureVector:
    """Compute exact point-in-time features in DECIMAL(18,4) with zero future leakage."""
    decision_utc = normalize_utc(decision_ts)
    if enforce_no_future:
        assert_no_future_leakage(events, decision_utc)

    eligible = [
        event
        for event in events
        if event.entity_id == entity_id and event.event_ts <= decision_utc
    ]
    last_event_ts = max((event.event_ts for event in eligible), default=None)

    int_values: dict[str, int] = {}
    dec_values: dict[str, Decimal] = {}

    for feat in spec.features:
        window_start = decision_utc - timedelta(seconds=feat.window_seconds)
        window_events = [
            event for event in eligible if window_start < event.event_ts <= decision_utc
        ]
        if feat.aggregation == "count":
            int_values[feat.name] = len(window_events)
        elif feat.aggregation == "count_distinct":
            int_values[feat.name] = len(
                {getattr(event, feat.source_field) for event in window_events}
            )
        elif feat.aggregation == "sum_decimal":
            total = sum((event.amount_decimal for event in window_events), Decimal("0.0000"))
            dec_values[feat.name] = to_decimal_18_4(total)
        elif feat.aggregation == "avg_decimal":
            total = sum((event.amount_decimal for event in window_events), Decimal("0.0000"))
            dec_values[feat.name] = safe_divide_decimal_18_4(total, len(window_events))

    return FeatureVector(
        entity_id=entity_id,
        as_of_ts=decision_utc,
        tx_count_1h=int_values.get("tx_count_1h", 0),
        tx_sum_24h_decimal=dec_values.get("tx_sum_24h_decimal", Decimal("0.0000")),
        distinct_devices_7d=int_values.get("distinct_devices_7d", 0),
        avg_ticket_30d_decimal=dec_values.get("avg_ticket_30d_decimal", Decimal("0.0000")),
        last_event_ts=last_event_ts,
    )
