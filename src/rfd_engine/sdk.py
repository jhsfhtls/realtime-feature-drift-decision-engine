"""Canonical Python SDK facade for realtime-feature-drift-decision-engine."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, cast

import duckdb
from scripts.generate_temporal_events import generate_temporal_dataset

from rfd_engine.evals import export_eval_report, run_engine_eval_suite
from rfd_engine.features import (
    FeatureVector,
    InMemoryOnlineStore,
    OfflineDuckDbStore,
    OnlineFeatureRecord,
    PointInTimeFeatureCompiler,
    SkewParityAuditor,
)
from rfd_engine.features.reducers import normalize_utc
from rfd_engine.monitoring import (
    DecisionAuditLedger,
    DriftCircuitBreaker,
    PsiKsDriftDetector,
)
from rfd_engine.serving import DecisionServingRuntime
from rfd_engine.shield.contracts import (
    ObservationPoint,
    TransactionEvent,
    load_drift_fallback_spec,
)
from rfd_engine.shield.decimal_utils import to_decimal_18_4
from rfd_engine.shield.path_shield import ClientPathShield

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


def _coerce_utc(value: object) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    raise TypeError(f"Expected datetime, got {type(value).__name__}")


class RealtimeFeatureDecisionEngine:
    """Canonical facade shared across Python SDK, Typer CLI, FastAPI REST, and MCP."""

    def __init__(
        self,
        *,
        state_dir: Path | None = None,
        feature_spec_path: Path | None = None,
        drift_spec_path: Path | None = None,
        repo_root: Path | None = None,
        seed: int = 42,
    ) -> None:
        self._repo_root = (repo_root or DEFAULT_REPO_ROOT).resolve()
        if state_dir is None:
            self._state_dir = ClientPathShield.default_state_dir(repo_root=self._repo_root)
        else:
            self._state_dir = ClientPathShield.validate_output_path(
                state_dir,
                repo_root=self._repo_root,
            )
        self._state_dir.mkdir(parents=True, exist_ok=True)
        self._seed = seed

        feat_path = feature_spec_path or (self._repo_root / "catalog" / "feature_views.yaml")
        drift_path = drift_spec_path or (
            self._repo_root / "catalog" / "drift_and_fallback_rules.yaml"
        )
        self._feature_spec_path = feat_path
        self._drift_spec_path = drift_path

        self._compiler = PointInTimeFeatureCompiler.from_yaml(feat_path)
        self._drift_spec = load_drift_fallback_spec(drift_path)
        self._offline_store = OfflineDuckDbStore(self._compiler)
        self._online_store = InMemoryOnlineStore(self._compiler)
        self._runtime = DecisionServingRuntime(self._drift_spec, seed=seed)
        self._detector = PsiKsDriftDetector(self._drift_spec.drift_thresholds)
        self._breaker = DriftCircuitBreaker(view_name=self._compiler.spec.view_name)
        self._ledger = DecisionAuditLedger(
            self._state_dir / "decision_audit_ledger.sqlite3",
            repo_root=self._repo_root,
        )

        self._events: list[TransactionEvent] | None = None
        self._observations: list[ObservationPoint] | None = None
        self._baseline_vectors: list[FeatureVector] | None = None
        self._logical_clock: datetime | None = None
        self._restore_online_snapshot()

    @property
    def state_dir(self) -> Path:
        """Return isolated runtime state directory."""
        return self._state_dir

    @property
    def ledger(self) -> DecisionAuditLedger:
        """Return tamper-evident SQLite WAL decision audit ledger."""
        return self._ledger

    def _dataset_dir(self) -> Path:
        return self._state_dir / "datasets"

    def _snapshot_path(self) -> Path:
        return self._state_dir / "online_snapshot.json"

    def _restore_online_snapshot(self) -> None:
        snap_file = self._snapshot_path()
        if not snap_file.is_file():
            return
        raw = json.loads(snap_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return
        for ent_id, item in raw.items():
            as_of = normalize_utc(datetime.fromisoformat(str(item["as_of_ts"])))
            last_raw = str(item.get("last_event_ts", ""))
            last_ts = normalize_utc(datetime.fromisoformat(last_raw)) if last_raw else None
            vec = FeatureVector(
                entity_id=str(ent_id),
                as_of_ts=as_of,
                tx_count_1h=int(item["tx_count_1h"]),
                tx_sum_24h_decimal=to_decimal_18_4(str(item["tx_sum_24h_decimal"])),
                distinct_devices_7d=int(item["distinct_devices_7d"]),
                avg_ticket_30d_decimal=to_decimal_18_4(str(item["avg_ticket_30d_decimal"])),
                last_event_ts=last_ts,
            )
            expires = normalize_utc(datetime.fromisoformat(str(item["expires_at"])))
            self._online_store._store[str(ent_id)] = OnlineFeatureRecord(
                vector=vec,
                materialized_at=as_of,
                expires_at=expires,
            )
            self._logical_clock = as_of

    def _persist_online_snapshot(self, record: OnlineFeatureRecord) -> None:
        snap_file = self._snapshot_path()
        data: dict[str, dict[str, object]] = {}
        if snap_file.is_file():
            loaded = json.loads(snap_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        vec = record.vector
        data[vec.entity_id] = {
            "as_of_ts": vec.as_of_ts.isoformat(),
            "tx_count_1h": vec.tx_count_1h,
            "tx_sum_24h_decimal": str(vec.tx_sum_24h_decimal),
            "distinct_devices_7d": vec.distinct_devices_7d,
            "avg_ticket_30d_decimal": str(vec.avg_ticket_30d_decimal),
            "last_event_ts": vec.last_event_ts.isoformat() if vec.last_event_ts else "",
            "expires_at": record.expires_at.isoformat(),
        }
        snap_file.write_text(
            json.dumps(data, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    def ensure_dataset(
        self,
        *,
        n_entities: int = 40,
        days: int = 20,
        n_observations: int = 200,
    ) -> Path:
        """Ensure deterministic synthetic Parquet files exist inside state_dir/datasets."""
        ds_dir = self._dataset_dir()
        required = ("events.parquet", "observations.parquet", "drift_events.parquet")
        if all((ds_dir / name).is_file() for name in required):
            return ds_dir
        generate_temporal_dataset(
            ds_dir,
            seed=self._seed,
            n_entities=n_entities,
            days=days,
            n_observations=n_observations,
            include_drift=True,
            repo_root=self._repo_root,
        )
        return ds_dir

    def _load_events_and_obs(self) -> tuple[list[TransactionEvent], list[ObservationPoint]]:
        if self._events is not None and self._observations is not None:
            return self._events, self._observations

        ds_dir = self.ensure_dataset()
        conn = duckdb.connect(":memory:")
        try:
            conn.execute("SET TimeZone='UTC'")
            ev_rows = conn.execute(
                """
                SELECT
                    tx_id, entity_id, device_id, event_ts,
                    CAST(amount_decimal AS VARCHAR), channel, is_fraud
                FROM read_parquet(?)
                """,
                [(ds_dir / "events.parquet").as_posix()],
            ).fetchall()
            obs_rows = conn.execute(
                "SELECT entity_id, decision_ts, label FROM read_parquet(?)",
                [(ds_dir / "observations.parquet").as_posix()],
            ).fetchall()
        finally:
            conn.close()

        self._events = [
            TransactionEvent(
                tx_id=str(r[0]),
                entity_id=str(r[1]),
                device_id=str(r[2]),
                event_ts=_coerce_utc(r[3]),
                amount_decimal=to_decimal_18_4(str(r[4])),
                channel=cast(Literal["pix", "card", "ted", "boleto"], str(r[5])),
                is_fraud=cast(Literal[0, 1], int(r[6])),
            )
            for r in ev_rows
        ]
        self._observations = [
            ObservationPoint(
                entity_id=str(r[0]),
                decision_ts=_coerce_utc(r[1]),
                label=cast(Literal[0, 1], int(r[2])),
            )
            for r in obs_rows
        ]
        return self._events, self._observations

    def train_offline(self) -> dict[str, object]:
        """Compute historical ASOF vectors and train Champion/Shadow Challenger."""
        events, observations = self._load_events_and_obs()
        vectors = self._offline_store.compute_historical_features(events, observations)
        labels = [obs.label for obs in observations]
        bundle = self._runtime.train_offline(vectors, labels)
        self._baseline_vectors = vectors
        return {
            "champion_version": bundle.champion_version,
            "shadow_version": bundle.shadow_version,
            "pr_auc_champion": str(bundle.pr_auc_champion),
            "pr_auc_shadow": str(bundle.pr_auc_shadow),
            "train_samples": bundle.train_samples,
            "val_samples": bundle.val_samples,
        }

    def materialize(
        self,
        entity_id: str,
        *,
        as_of_ts: datetime | None = None,
    ) -> dict[str, object]:
        """Materialize point-in-time online features for entity_id with TTL."""
        events, _ = self._load_events_and_obs()
        target_ts = (
            normalize_utc(as_of_ts)
            if as_of_ts is not None
            else max((e.event_ts for e in events), default=datetime.now(UTC))
        )
        entity_events = [
            e for e in events if e.entity_id == entity_id and e.event_ts <= target_ts
        ]
        record = self._online_store.materialize_entity(
            entity_id,
            target_ts,
            entity_events,
            enforce_no_future=True,
        )
        self._logical_clock = target_ts
        self._persist_online_snapshot(record)
        vec = record.vector
        return {
            "entity_id": vec.entity_id,
            "as_of_ts": vec.as_of_ts.isoformat(),
            "expires_at": record.expires_at.isoformat(),
            "tx_count_1h": vec.tx_count_1h,
            "tx_sum_24h_decimal": str(vec.tx_sum_24h_decimal),
            "distinct_devices_7d": vec.distinct_devices_7d,
            "avg_ticket_30d_decimal": str(vec.avg_ticket_30d_decimal),
        }

    def verify_parity(self, *, min_samples: int = 200) -> dict[str, object]:
        """Audit 0.0% online/offline parity across Parquet dataset."""
        ds_dir = self.ensure_dataset(n_observations=max(200, min_samples))
        report = SkewParityAuditor(self._compiler).audit_from_parquet(
            ds_dir / "events.parquet",
            ds_dir / "observations.parquet",
            min_samples=min_samples,
        )
        return report.to_dict()

    def score(
        self,
        entity_id: str,
        *,
        as_of_ts: datetime | None = None,
        decision_id: str | None = None,
    ) -> dict[str, object]:
        """Score entity online using Champion + Shadow + SHAP or DriftCircuitBreaker fallback."""
        if not self._runtime.is_trained:
            self.train_offline()

        if as_of_ts is not None:
            eval_ts = normalize_utc(as_of_ts)
        elif self._logical_clock is not None:
            eval_ts = self._logical_clock
        else:
            events, _ = self._load_events_and_obs()
            eval_ts = max((e.event_ts for e in events), default=datetime.now(UTC))

        result = self._breaker.decide(
            entity_id=entity_id,
            online_store=self._online_store,
            runtime=self._runtime,
            ledger=self._ledger,
            now=eval_ts,
            decision_id=decision_id,
        )
        return result.to_dict()

    def simulate_drift(self) -> dict[str, object]:
        """Evaluate drift dataset against baseline and update DriftCircuitBreaker."""
        if self._baseline_vectors is None:
            self.train_offline()
        assert self._baseline_vectors is not None
        ds_dir = self.ensure_dataset()
        conn = duckdb.connect(":memory:")
        try:
            conn.execute("SET TimeZone='UTC'")
            drift_rows = conn.execute(
                """
                SELECT DISTINCT entity_id, MAX(event_ts)
                FROM read_parquet(?)
                GROUP BY entity_id
                ORDER BY entity_id
                """,
                [(ds_dir / "drift_events.parquet").as_posix()],
            ).fetchall()
        finally:
            conn.close()

        drift_obs = [
            ObservationPoint(
                entity_id=str(r[0]),
                decision_ts=_coerce_utc(r[1]) + timedelta(seconds=0),
                label=1,
            )
            for r in drift_rows
        ]
        drift_vectors = self._offline_store.compute_historical_features(
            ds_dir / "drift_events.parquet",
            drift_obs,
        )
        report = self._detector.evaluate_vectors(self._baseline_vectors, drift_vectors)
        snap = self._breaker.evaluate_drift(report)
        return {
            "drift_report": report.to_dict(),
            "circuit_status": snap.to_dict(),
        }

    def circuit_status(self) -> dict[str, object]:
        """Return current low-cardinality DriftCircuitBreaker status."""
        return self._breaker.status().to_dict()

    def explain_decision(
        self,
        *,
        entity_id: str | None = None,
        decision_id: str | None = None,
    ) -> dict[str, object]:
        """Read-only lookup of a persisted decision and its LGPD Art. 20 SHAP reason codes."""
        rows = self._ledger.fetch_recent(limit=100)
        for row in rows:
            if decision_id is not None and row["decision_id"] == decision_id:
                return _format_ledger_explanation(row)
            if entity_id is not None and row["entity_id"] == entity_id:
                return _format_ledger_explanation(row)
        raise LookupError("No matching decision found in DecisionAuditLedger.")

    def run_eval(self, *, n_samples: int = 200) -> dict[str, object]:
        """Run deterministic end-to-end evaluation suite and export JSON report."""
        result = run_engine_eval_suite(
            self._feature_spec_path,
            self._drift_spec_path,
            self._state_dir / "eval_work",
            repo_root=self._repo_root,
            seed=self._seed,
            n_samples=n_samples,
        )
        export_eval_report(
            result,
            self._state_dir / "eval_report.json",
            repo_root=self._repo_root,
        )
        return result.to_dict()


def _format_ledger_explanation(row: dict[str, object]) -> dict[str, object]:
    shadow_raw = str(row["shadow_score"])
    return {
        "decision_id": row["decision_id"],
        "entity_id": row["entity_id"],
        "as_of_ts": row["as_of_ts"],
        "decision_source": row["decision_source"],
        "action": row["action"],
        "champion_score": row["champion_score"],
        "shadow_challenger_score": None if shadow_raw == "NONE" else shadow_raw,
        "reason_codes": json.loads(str(row["reason_codes_json"])),
        "audit_hash": row["record_hash"],
    }
