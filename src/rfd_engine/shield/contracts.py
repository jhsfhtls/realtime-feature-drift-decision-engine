"""Strict Pydantic v2 contracts for feature views, drift policies, and events."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from rfd_engine.shield.decimal_utils import to_decimal_18_4


def _ensure_utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("Timestamp must be timezone-aware (UTC).")
    return value.astimezone(UTC)


def _validate_decimal_field(value: Any) -> Decimal:
    try:
        return to_decimal_18_4(value)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc


class FeatureDefinition(BaseModel):
    """Single feature window specification inside a declarative FeatureView."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    aggregation: Literal["count", "sum_decimal", "count_distinct", "avg_decimal"]
    window_seconds: int = Field(gt=0)
    dtype: Literal["INT64", "DECIMAL(18,4)"]
    source_field: str = Field(min_length=1)
    description: str = Field(min_length=1)


class FeatureViewSpec(BaseModel):
    """Single-spec declarative contract shared by offline and online feature stores."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1)
    view_name: str = Field(min_length=1)
    entity_key: str = Field(min_length=1)
    timestamp_field: str = Field(min_length=1)
    point_in_time_policy: Literal["strict_lte"]
    decimal_precision: Literal[18]
    decimal_scale: Literal[4]
    rounding_mode: Literal["ROUND_HALF_EVEN"]
    ttl_seconds: int = Field(gt=0)
    features: tuple[FeatureDefinition, ...] = Field(min_length=1)


class DriftThresholds(BaseModel):
    """Statistical drift and online staleness thresholds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    psi_warning: Decimal
    psi_critical: Decimal
    ks_p_value_critical: Decimal
    max_staleness_seconds: int = Field(gt=0)

    @field_validator("psi_warning", "psi_critical", "ks_p_value_critical", mode="before")
    @classmethod
    def _validate_decimal(cls, value: Any) -> Decimal:
        return _validate_decimal_field(value)


class FallbackRule(BaseModel):
    """Deterministic fallback rule evaluated when DriftCircuitBreaker is open."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: str = Field(min_length=1)
    feature: str = Field(min_length=1)
    operator: Literal[">=", ">", "<=", "<", "=="]
    threshold: Decimal
    action: str = Field(min_length=1)
    reason_pt_br: str = Field(min_length=1)

    @field_validator("threshold", mode="before")
    @classmethod
    def _validate_threshold(cls, value: Any) -> Decimal:
        return _validate_decimal_field(value)


class FallbackPolicy(BaseModel):
    """Ordered fallback ruleset with a deterministic default action."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    default_action: str = Field(min_length=1)
    rules: tuple[FallbackRule, ...] = Field(min_length=1)


class ShapReasonTemplate(BaseModel):
    """LGPD Art. 20 human-readable PT-BR templates for SHAP feature contributions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    positive_risk: str = Field(min_length=1)
    negative_risk: str = Field(min_length=1)


class DriftAndFallbackSpec(BaseModel):
    """Declarative drift thresholds, deterministic fallback rules, and PT-BR templates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1)
    drift_thresholds: DriftThresholds
    fallback_policy: FallbackPolicy
    shap_reason_templates_pt_br: dict[str, ShapReasonTemplate]


class TransactionEvent(BaseModel):
    """Canonical synthetic transaction event with strict DECIMAL(18,4) amount."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tx_id: str = Field(min_length=1)
    entity_id: str = Field(min_length=1)
    device_id: str = Field(min_length=1)
    event_ts: datetime
    amount_decimal: Decimal
    channel: Literal["pix", "card", "ted", "boleto"]
    is_fraud: Literal[0, 1]

    @field_validator("amount_decimal", mode="before")
    @classmethod
    def _validate_amount(cls, value: Any) -> Decimal:
        return _validate_decimal_field(value)

    @field_validator("event_ts")
    @classmethod
    def _validate_event_ts(cls, value: datetime) -> datetime:
        return _ensure_utc_datetime(value)


class ObservationPoint(BaseModel):
    """Point-in-time decision observation used for offline training and parity replay."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_id: str = Field(min_length=1)
    decision_ts: datetime
    label: Literal[0, 1]

    @field_validator("decision_ts")
    @classmethod
    def _validate_decision_ts(cls, value: datetime) -> datetime:
        return _ensure_utc_datetime(value)


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping at root of {path}")
    return {str(k): v for k, v in loaded.items()}


def load_feature_view_spec(path: Path) -> FeatureViewSpec:
    """Load and validate catalog/feature_views.yaml."""
    return FeatureViewSpec.model_validate(_load_yaml_mapping(path))


def load_drift_fallback_spec(path: Path) -> DriftAndFallbackSpec:
    """Load and validate catalog/drift_and_fallback_rules.yaml."""
    return DriftAndFallbackSpec.model_validate(_load_yaml_mapping(path))
