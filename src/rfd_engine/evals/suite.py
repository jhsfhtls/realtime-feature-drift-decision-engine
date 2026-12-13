"""End-to-end deterministic eval suite for parity, latency, drift breaker, and audit ledger."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import duckdb
from scripts.generate_temporal_events import generate_temporal_dataset

from rfd_engine.features import (
    InMemoryOnlineStore,
    OfflineDuckDbStore,
    PointInTimeFeatureCompiler,
    SkewParityAuditor,
)
from rfd_engine.monitoring import (
    DecisionAuditLedger,
    DriftCircuitBreaker,
    PsiKsDriftDetector,
)
from rfd_engine.serving import DecisionServingRuntime
from rfd_engine.shield.contracts import ObservationPoint, load_drift_fallback_spec
from rfd_engine.shield.path_shield import ClientPathShield


@dataclass(frozen=True)
class EvalSuiteResult:
    """Consolidated evaluation metrics compatible with C.O.R.E. eval reporting."""

    seed: int
    parity_approved: bool
    skew_rate: Decimal
    max_abs_delta: Decimal
    p95_latency_ms: Decimal
    drift_psi_max: Decimal
    drift_circuit_opened: bool
    ledger_chain_valid: bool
    ledger_entries: int
    passed: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize evaluation suite summary into JSON-safe dictionary."""
        return {
            "seed": self.seed,
            "parity_approved": self.parity_approved,
            "skew_rate": str(self.skew_rate),
            "max_abs_delta": str(self.max_abs_delta),
            "p95_latency_ms": str(self.p95_latency_ms),
            "drift_psi_max": str(self.drift_psi_max),
            "drift_circuit_opened": self.drift_circuit_opened,
            "ledger_chain_valid": self.ledger_chain_valid,
            "ledger_entries": self.ledger_entries,
            "passed": self.passed,
        }


def _load_labels_and_drift_obs(
    obs_parquet: Path,
    drift_parquet: Path,
) -> tuple[list[int], list[ObservationPoint]]:
    conn = duckdb.connect(":memory:")
    try:
        conn.execute("SET TimeZone='UTC'")
        labels = [
            int(row[0])
            for row in conn.execute("SELECT label FROM read_parquet(?)", [obs_parquet.as_posix()])
            .fetchall()
        ]
        drift_obs_rows = conn.execute(
            """
            SELECT DISTINCT entity_id, MAX(event_ts) AS max_ts
            FROM read_parquet(?)
            GROUP BY entity_id
            ORDER BY entity_id
            """,
            [drift_parquet.as_posix()],
        ).fetchall()
    finally:
        conn.close()

    drift_obs: list[ObservationPoint] = []
    for entity_id, raw_ts in drift_obs_rows:
        ts = (
            raw_ts.replace(tzinfo=UTC)
            if isinstance(raw_ts, datetime) and raw_ts.tzinfo is None
            else raw_ts.astimezone(UTC)
        )
        drift_obs.append(ObservationPoint(entity_id=str(entity_id), decision_ts=ts, label=1))
    return labels, drift_obs


def run_engine_eval_suite(
    feature_spec_path: Path,
    drift_spec_path: Path,
    work_dir: Path,
    *,
    repo_root: Path,
    seed: int = 42,
    n_samples: int = 200,
) -> EvalSuiteResult:
    """Execute deterministic end-to-end eval covering parity, P95 latency, drift, and ledger."""
    safe_dir = ClientPathShield.validate_output_path(work_dir, repo_root=repo_root)
    dataset_dir = safe_dir / "datasets"
    generate_temporal_dataset(
        dataset_dir,
        seed=seed,
        n_entities=40,
        days=20,
        n_observations=n_samples,
        include_drift=True,
        repo_root=repo_root,
    )

    events_pq = dataset_dir / "events.parquet"
    obs_pq = dataset_dir / "observations.parquet"
    drift_pq = dataset_dir / "drift_events.parquet"

    compiler = PointInTimeFeatureCompiler.from_yaml(feature_spec_path)
    drift_spec = load_drift_fallback_spec(drift_spec_path)

    parity = SkewParityAuditor(compiler).audit_from_parquet(
        events_pq,
        obs_pq,
        min_samples=n_samples,
    )

    offline = OfflineDuckDbStore(compiler)
    baseline_vectors = offline.compute_historical_features(events_pq, obs_pq)
    labels, drift_obs = _load_labels_and_drift_obs(obs_pq, drift_pq)

    runtime = DecisionServingRuntime(drift_spec, seed=seed)
    runtime.train_offline(baseline_vectors, labels)

    latencies = sorted(
        runtime.score(baseline_vectors[i % len(baseline_vectors)]).latency_ms
        for i in range(200)
    )
    p95_ms = latencies[int(len(latencies) * 0.95) - 1]

    drift_vectors = offline.compute_historical_features(drift_pq, drift_obs)
    detector = PsiKsDriftDetector(drift_spec.drift_thresholds)
    drift_report = detector.evaluate_vectors(baseline_vectors, drift_vectors)

    breaker = DriftCircuitBreaker(view_name=compiler.spec.view_name)
    snap = breaker.evaluate_drift(drift_report)

    ledger = DecisionAuditLedger(safe_dir / "eval_ledger.sqlite3", repo_root=repo_root)
    online_store = InMemoryOnlineStore(compiler)
    breaker.decide(
        entity_id=baseline_vectors[0].entity_id,
        online_store=online_store,
        runtime=runtime,
        ledger=ledger,
        now=baseline_vectors[0].as_of_ts,
        fallback_vector=baseline_vectors[0],
    )
    chain_valid, chain_count = ledger.verify_chain()

    passed = (
        parity.approved
        and p95_ms < Decimal("15.0000")
        and snap.state == "CIRCUIT_OPEN_FALLBACK"
        and chain_valid
        and chain_count >= 1
    )
    return EvalSuiteResult(
        seed=seed,
        parity_approved=parity.approved,
        skew_rate=parity.skew_rate,
        max_abs_delta=parity.max_abs_delta,
        p95_latency_ms=p95_ms,
        drift_psi_max=drift_report.max_psi,
        drift_circuit_opened=snap.state == "CIRCUIT_OPEN_FALLBACK",
        ledger_chain_valid=chain_valid,
        ledger_entries=chain_count,
        passed=passed,
    )


def export_eval_report(
    result: EvalSuiteResult,
    dest_path: Path,
    *,
    repo_root: Path,
) -> Path:
    """Persist evaluation suite report as UTF-8 LF JSON outside the public repository."""
    safe_dest = ClientPathShield.validate_output_path(dest_path, repo_root=repo_root)
    safe_dest.parent.mkdir(parents=True, exist_ok=True)
    safe_dest.write_text(
        json.dumps(result.to_dict(), indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return safe_dest
