"""Unit and 10,000+ sample replay tests for SkewParityAuditor."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from scripts.generate_temporal_events import generate_temporal_dataset

from rfd_engine.features import (
    FeatureVector,
    InMemoryOnlineStore,
    OnlineFeatureRecord,
    ParityViolationError,
    PointInTimeFeatureCompiler,
    SkewParityAuditor,
)
from rfd_engine.shield.contracts import ObservationPoint, TransactionEvent

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = REPO_ROOT / "catalog" / "feature_views.yaml"


class _SkewedOnlineStore(InMemoryOnlineStore):
    """Test double injecting a 0.0001 decimal skew into tx_sum_24h_decimal."""

    def get_online_features(
        self,
        entity_id: str,
        *,
        now: datetime | None = None,
    ) -> OnlineFeatureRecord:
        record = super().get_online_features(entity_id, now=now)
        skewed_vec = FeatureVector(
            entity_id=record.vector.entity_id,
            as_of_ts=record.vector.as_of_ts,
            tx_count_1h=record.vector.tx_count_1h,
            tx_sum_24h_decimal=record.vector.tx_sum_24h_decimal + Decimal("0.0001"),
            distinct_devices_7d=record.vector.distinct_devices_7d,
            avg_ticket_30d_decimal=record.vector.avg_ticket_30d_decimal,
            last_event_ts=record.vector.last_event_ts,
        )
        return OnlineFeatureRecord(
            vector=skewed_vec,
            materialized_at=record.materialized_at,
            expires_at=record.expires_at,
        )


def _sample_events(t0: datetime) -> list[TransactionEvent]:
    return [
        TransactionEvent.model_validate(
            {
                "tx_id": "tx_1",
                "entity_id": "ent_1",
                "device_id": "dev_1",
                "event_ts": t0 - timedelta(minutes=10),
                "amount_decimal": "150.2500",
                "channel": "pix",
                "is_fraud": 0,
            }
        )
    ]


def test_skew_parity_auditor_10500_replay_zero_skew(tmp_path: Path) -> None:
    compiler = PointInTimeFeatureCompiler.from_yaml(CATALOG_PATH)
    generate_temporal_dataset(
        tmp_path,
        seed=42,
        n_entities=200,
        days=45,
        n_observations=10500,
        include_drift=False,
    )

    auditor = SkewParityAuditor(compiler)
    report = auditor.audit_from_parquet(
        tmp_path / "events.parquet",
        tmp_path / "observations.parquet",
        min_samples=10000,
    )

    assert report.total_samples == 10500
    assert report.mismatch_count == 0
    assert report.skew_rate == Decimal("0.0000")
    assert report.max_abs_delta == Decimal("0.0000")
    assert report.approved is True
    assert report.sample_mismatches == ()
    auditor.assert_promotion_gate(report)


def test_skew_parity_auditor_detects_0_0001_skew() -> None:
    compiler = PointInTimeFeatureCompiler.from_yaml(CATALOG_PATH)
    t0 = datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC)
    events: Sequence[TransactionEvent] = _sample_events(t0)
    obs = [ObservationPoint(entity_id="ent_1", decision_ts=t0, label=0)]

    auditor = SkewParityAuditor(
        compiler,
        online_store=_SkewedOnlineStore(compiler, clock=lambda: t0),
    )
    report = auditor.audit(events, obs, min_samples=1)

    assert report.approved is False
    assert report.mismatch_count == 1
    assert report.max_abs_delta == Decimal("0.0001")
    assert report.per_feature_max_delta["tx_sum_24h_decimal"] == Decimal("0.0001")
    assert len(report.sample_mismatches) == 1
    with pytest.raises(ParityViolationError):
        auditor.assert_promotion_gate(report)


def test_skew_parity_auditor_enforces_min_samples() -> None:
    compiler = PointInTimeFeatureCompiler.from_yaml(CATALOG_PATH)
    t0 = datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC)
    events = _sample_events(t0)
    obs = [ObservationPoint(entity_id="ent_1", decision_ts=t0, label=0)]

    auditor = SkewParityAuditor(compiler)
    report = auditor.audit(events, obs, min_samples=100)

    assert report.mismatch_count == 0
    assert report.approved is False
    with pytest.raises(ParityViolationError):
        auditor.assert_promotion_gate(report)
