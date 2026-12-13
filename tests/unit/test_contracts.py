"""Unit tests for declarative YAML contracts and strict event schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from rfd_engine.shield.contracts import (
    ObservationPoint,
    TransactionEvent,
    load_drift_fallback_spec,
    load_feature_view_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_load_catalog_feature_views_and_drift_rules() -> None:
    fv = load_feature_view_spec(REPO_ROOT / "catalog" / "feature_views.yaml")
    assert fv.point_in_time_policy == "strict_lte"
    assert fv.decimal_precision == 18
    assert fv.decimal_scale == 4
    assert len(fv.features) == 4
    assert {f.name for f in fv.features} == {
        "tx_count_1h",
        "tx_sum_24h_decimal",
        "distinct_devices_7d",
        "avg_ticket_30d_decimal",
    }

    drift = load_drift_fallback_spec(REPO_ROOT / "catalog" / "drift_and_fallback_rules.yaml")
    assert drift.drift_thresholds.psi_warning == Decimal("0.1000")
    assert drift.drift_thresholds.psi_critical == Decimal("0.2500")
    assert set(drift.shap_reason_templates_pt_br) == {
        "tx_count_1h",
        "tx_sum_24h_decimal",
        "distinct_devices_7d",
        "avg_ticket_30d_decimal",
    }


def test_transaction_event_rejects_float_extra_and_naive_datetime() -> None:
    with pytest.raises(ValidationError):
        TransactionEvent.model_validate(
            {
                "tx_id": "tx_1",
                "entity_id": "ent_1",
                "device_id": "dev_1",
                "event_ts": datetime(2026, 1, 1, tzinfo=UTC),
                "amount_decimal": 12.34,
                "channel": "pix",
                "is_fraud": 0,
            }
        )

    with pytest.raises(ValidationError):
        ObservationPoint(
            entity_id="ent_1",
            decision_ts=datetime(2026, 1, 1),
            label=0,
        )

    with pytest.raises(ValidationError):
        ObservationPoint.model_validate(
            {
                "entity_id": "ent_1",
                "decision_ts": datetime(2026, 1, 1, tzinfo=UTC),
                "label": 0,
                "unexpected": "extra_field",
            }
        )
