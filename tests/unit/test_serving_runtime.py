"""Unit and P95 latency tests for DecisionServingRuntime, SHAP, and PolicyEngine."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from rfd_engine.features.reducers import FeatureVector
from rfd_engine.serving import (
    DecisionServingRuntime,
    DeterministicPolicyEngine,
)
from rfd_engine.shield.contracts import load_drift_fallback_spec

REPO_ROOT = Path(__file__).resolve().parents[2]
DRIFT_SPEC_PATH = REPO_ROOT / "catalog" / "drift_and_fallback_rules.yaml"


def _synthetic_vectors(n: int = 600) -> tuple[list[FeatureVector], list[int]]:
    base = datetime(2026, 2, 1, 0, 0, 0, tzinfo=UTC)
    vectors: list[FeatureVector] = []
    labels: list[int] = []
    for i in range(n):
        is_fraud = 1 if i % 15 == 0 else 0
        tx_1h = 10 + (i % 6) if is_fraud else (i % 4)
        sum_24h = Decimal(f"{4000 + (i % 5) * 1200}.0000") if is_fraud else Decimal("250.0000")
        dev_7d = 4 if is_fraud else 1
        avg_30d = Decimal("1800.0000") if is_fraud else Decimal("120.0000")
        vectors.append(
            FeatureVector(
                entity_id=f"ent_{i % 50:03d}",
                as_of_ts=base + timedelta(minutes=i),
                tx_count_1h=tx_1h,
                tx_sum_24h_decimal=sum_24h,
                distinct_devices_7d=dev_7d,
                avg_ticket_30d_decimal=avg_30d,
                last_event_ts=base + timedelta(minutes=i),
            )
        )
        labels.append(is_fraud)
    return vectors, labels


def test_serving_runtime_train_shap_efficiency_and_p95_under_15ms() -> None:
    spec = load_drift_fallback_spec(DRIFT_SPEC_PATH)
    runtime = DecisionServingRuntime(spec, seed=42)
    vectors, labels = _synthetic_vectors(600)

    bundle = runtime.train_offline(vectors, labels)
    assert bundle.train_samples + bundle.val_samples == 600
    assert bundle.pr_auc_champion >= Decimal("0.5000")

    risky_vec = vectors[0]
    shap_map, expected_lo, pred_lo = runtime.compute_shap_contributions(risky_vec)
    assert abs((expected_lo + sum(shap_map.values())) - pred_lo) < 1e-9

    latencies: list[Decimal] = []
    sample_result = runtime.score(risky_vec)
    assert sample_result.decision_source == "CHAMPION_MODEL"
    assert sample_result.shadow_challenger_score is not None
    assert len(sample_result.reason_codes) == 3
    assert all(rc.message_pt_br for rc in sample_result.reason_codes)

    for idx in range(200):
        res = runtime.score(vectors[idx % len(vectors)])
        latencies.append(res.latency_ms)

    latencies.sort()
    p95_ms = latencies[int(len(latencies) * 0.95) - 1]
    assert p95_ms < Decimal("15.0000")


def test_deterministic_policy_engine_rules() -> None:
    spec = load_drift_fallback_spec(DRIFT_SPEC_PATH)
    engine = DeterministicPolicyEngine(spec.fallback_policy)
    t0 = datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC)

    high_vel = FeatureVector("e1", t0, 12, Decimal("100.0000"), 1, Decimal("50.0000"), t0)
    assert engine.evaluate(high_vel).action == "BLOCK_HIGH_VELOCITY"

    high_amt = FeatureVector("e2", t0, 2, Decimal("15000.0000"), 1, Decimal("50.0000"), t0)
    assert engine.evaluate(high_amt).action == "REVIEW_HIGH_AMOUNT"

    multi_dev = FeatureVector("e3", t0, 2, Decimal("500.0000"), 4, Decimal("50.0000"), t0)
    assert engine.evaluate(multi_dev).action == "REVIEW_MULTI_DEVICE"

    safe_vec = FeatureVector("e4", t0, 1, Decimal("200.0000"), 1, Decimal("100.0000"), t0)
    assert engine.evaluate(safe_vec).action == "APPROVE_LOW_RISK"
