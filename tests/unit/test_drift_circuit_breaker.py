"""Unit tests for PsiKsDriftDetector, DriftCircuitBreaker, and eval suite."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from rfd_engine.evals import export_eval_report, run_engine_eval_suite
from rfd_engine.features import InMemoryOnlineStore, PointInTimeFeatureCompiler
from rfd_engine.features.reducers import FeatureVector
from rfd_engine.monitoring import DriftCircuitBreaker, PsiKsDriftDetector
from rfd_engine.serving import DecisionServingRuntime
from rfd_engine.shield.contracts import TransactionEvent, load_drift_fallback_spec

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURE_SPEC = REPO_ROOT / "catalog" / "feature_views.yaml"
DRIFT_SPEC = REPO_ROOT / "catalog" / "drift_and_fallback_rules.yaml"


def _make_batch(n: int, *, shifted: bool) -> tuple[list[FeatureVector], list[int]]:
    base = datetime(2026, 2, 1, 0, 0, 0, tzinfo=UTC)
    vectors: list[FeatureVector] = []
    labels: list[int] = []
    for i in range(n):
        is_fraud = 1 if i % 10 == 0 else 0
        if shifted:
            tx_1h = 10 + (i % 5)
            sum_24h = Decimal(f"{6000 + (i % 7) * 800}.0000")
            dev_7d = 4 + (i % 3)
            avg_30d = Decimal(f"{2500 + (i % 6) * 300}.0000")
        else:
            tx_1h = 1 + (i % 3) if not is_fraud else 9
            sum_24h = (
                Decimal(f"{150 + (i % 5) * 40}.0000")
                if not is_fraud
                else Decimal("5200.0000")
            )
            dev_7d = 1 if not is_fraud else 4
            avg_30d = (
                Decimal(f"{110 + (i % 4) * 20}.0000")
                if not is_fraud
                else Decimal("1500.0000")
            )
        vectors.append(
            FeatureVector(
                entity_id=f"ent_{i % 20:03d}",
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


def test_drift_detector_and_circuit_breaker_flow() -> None:
    drift_spec = load_drift_fallback_spec(DRIFT_SPEC)
    compiler = PointInTimeFeatureCompiler.from_yaml(FEATURE_SPEC)
    detector = PsiKsDriftDetector(drift_spec.drift_thresholds)
    breaker = DriftCircuitBreaker(view_name=compiler.spec.view_name)

    baseline, labels = _make_batch(120, shifted=False)
    stable_current, _ = _make_batch(120, shifted=False)
    shifted_current, _ = _make_batch(120, shifted=True)

    healthy_report = detector.evaluate_vectors(baseline, stable_current)
    assert healthy_report.overall_status == "HEALTHY"
    assert healthy_report.max_psi < Decimal("0.1000")

    snap_ok = breaker.evaluate_drift(healthy_report)
    assert snap_ok.state == "HEALTHY"
    assert "entity_id" not in snap_ok.telemetry_labels
    assert "user_id" not in snap_ok.telemetry_labels

    runtime = DecisionServingRuntime(drift_spec, seed=42)
    runtime.train_offline(baseline, labels)
    t0 = datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC)
    online = InMemoryOnlineStore(compiler, clock=lambda: t0)
    online.materialize_entity(
        "ent_001",
        t0,
        [
            TransactionEvent.model_validate(
                {
                    "tx_id": "tx_ok",
                    "entity_id": "ent_001",
                    "device_id": "dev_1",
                    "event_ts": t0 - timedelta(minutes=5),
                    "amount_decimal": "120.0000",
                    "channel": "pix",
                    "is_fraud": 0,
                }
            )
        ],
    )

    ml_decision = breaker.decide(entity_id="ent_001", online_store=online, runtime=runtime, now=t0)
    assert ml_decision.decision_source == "CHAMPION_MODEL"

    critical_report = detector.evaluate_vectors(baseline, shifted_current)
    assert critical_report.overall_status == "CRITICAL_DRIFT"
    assert critical_report.max_psi >= Decimal("0.2500")

    snap_open = breaker.evaluate_drift(critical_report)
    assert snap_open.state == "CIRCUIT_OPEN_FALLBACK"
    assert snap_open.opened_count == 1

    fb_decision = breaker.decide(entity_id="ent_001", online_store=online, runtime=runtime, now=t0)
    assert fb_decision.decision_source == "FALLBACK_RULE_ENGINE"
    assert breaker.status().fallback_decisions_count == 1


def test_eval_suite_runs_and_exports_json(tmp_path: Path) -> None:
    result = run_engine_eval_suite(
        FEATURE_SPEC,
        DRIFT_SPEC,
        tmp_path / "eval_run",
        repo_root=REPO_ROOT,
        seed=42,
        n_samples=200,
    )
    assert result.passed is True
    assert result.parity_approved is True
    assert result.skew_rate == Decimal("0.0000")
    assert result.p95_latency_ms < Decimal("15.0000")
    assert result.drift_circuit_opened is True
    assert result.ledger_chain_valid is True

    report_path = export_eval_report(
        result,
        tmp_path / "eval_report.json",
        repo_root=REPO_ROOT,
    )
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded["passed"] is True
    assert loaded["skew_rate"] == "0.0000"
