"""Adversarial tests verifying SHA-256 hash-chain tamper detection on SQLite WAL ledger."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from rfd_engine.features.reducers import FeatureVector
from rfd_engine.monitoring import DecisionAuditLedger, LedgerIntegrityError
from rfd_engine.serving import DecisionServingRuntime
from rfd_engine.shield.contracts import load_drift_fallback_spec

REPO_ROOT = Path(__file__).resolve().parents[2]
DRIFT_SPEC_PATH = REPO_ROOT / "catalog" / "drift_and_fallback_rules.yaml"


def test_audit_ledger_detects_sqlite_row_tampering(tmp_path: Path) -> None:
    spec = load_drift_fallback_spec(DRIFT_SPEC_PATH)
    runtime = DecisionServingRuntime(spec, seed=42)

    base = datetime(2026, 2, 1, 0, 0, 0, tzinfo=UTC)
    vectors: list[FeatureVector] = []
    labels: list[int] = []
    for i in range(60):
        fraud = 1 if i % 6 == 0 else 0
        vectors.append(
            FeatureVector(
                entity_id=f"ent_{i}",
                as_of_ts=base + timedelta(minutes=i),
                tx_count_1h=15 if fraud else 1,
                tx_sum_24h_decimal=Decimal("8000.0000") if fraud else Decimal("100.0000"),
                distinct_devices_7d=5 if fraud else 1,
                avg_ticket_30d_decimal=Decimal("2000.0000") if fraud else Decimal("80.0000"),
                last_event_ts=base + timedelta(minutes=i),
            )
        )
        labels.append(fraud)

    runtime.train_offline(vectors, labels)
    ledger = DecisionAuditLedger(tmp_path / "audit.sqlite3", repo_root=REPO_ROOT)

    for idx in range(4):
        res = runtime.score(vectors[idx], ledger=ledger, decision_id=f"dec_test_{idx}")
        assert res.audit_hash is not None

    fb_res = runtime.score_fallback(vectors[0], ledger=ledger, decision_id="dec_fb_1")
    assert fb_res.decision_source == "FALLBACK_RULE_ENGINE"
    assert fb_res.audit_hash is not None

    ok, count = ledger.verify_chain()
    assert ok is True
    assert count == 5
    assert len(ledger.fetch_recent(limit=2)) == 2

    conn = sqlite3.connect((tmp_path / "audit.sqlite3").as_posix())
    try:
        conn.execute("UPDATE decision_audit_ledger SET action = 'TAMPERED' WHERE seq_id = 2")
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(LedgerIntegrityError):
        ledger.verify_chain()
