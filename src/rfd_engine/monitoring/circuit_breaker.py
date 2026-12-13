"""DriftCircuitBreaker routing degraded or drifted requests to DeterministicPolicyEngine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal

from rfd_engine.features.online_store import (
    OnlineFeatureStore,
    OnlineStoreUnavailableError,
    StaleFeatureError,
)
from rfd_engine.features.reducers import FeatureVector, normalize_utc
from rfd_engine.monitoring.audit_ledger import DecisionAuditLedger
from rfd_engine.monitoring.drift_detector import DriftReport
from rfd_engine.serving.runtime import DecisionResult, DecisionServingRuntime

CircuitState = Literal["HEALTHY", "WARNING_DRIFT_MONITOR", "CIRCUIT_OPEN_FALLBACK"]


@dataclass(frozen=True)
class CircuitStatusSnapshot:
    """Low-cardinality circuit breaker state snapshot aligned with POP_T_048."""

    state: CircuitState
    reason_pt_br: str
    max_psi: Decimal
    min_ks_p_value: Decimal
    opened_count: int
    fallback_decisions_count: int
    telemetry_labels: dict[str, str]

    def to_dict(self) -> dict[str, object]:
        """Serialize snapshot to JSON-compatible dictionary."""
        return {
            "state": self.state,
            "reason_pt_br": self.reason_pt_br,
            "max_psi": str(self.max_psi),
            "min_ks_p_value": str(self.min_ks_p_value),
            "opened_count": self.opened_count,
            "fallback_decisions_count": self.fallback_decisions_count,
            "telemetry_labels": dict(self.telemetry_labels),
        }


class DriftCircuitBreaker:
    """Automatic SRE circuit breaker reacting to PSI/KS drift, TTL staleness, or Redis loss."""

    def __init__(self, view_name: str = "transaction_risk_features") -> None:
        self._view_name = view_name
        self._state: CircuitState = "HEALTHY"
        self._reason_pt_br = "Operacao nominal: features atualizadas e sem drift critico."
        self._max_psi = Decimal("0.0000")
        self._min_ks_p_value = Decimal("1.0000")
        self._opened_count = 0
        self._fallback_decisions_count = 0

    def _labels(self) -> dict[str, str]:
        return {
            "service": "rfd-engine",
            "view_name": self._view_name,
            "circuit_state": self._state,
        }

    def status(self) -> CircuitStatusSnapshot:
        """Return current low-cardinality circuit breaker status snapshot."""
        return CircuitStatusSnapshot(
            state=self._state,
            reason_pt_br=self._reason_pt_br,
            max_psi=self._max_psi,
            min_ks_p_value=self._min_ks_p_value,
            opened_count=self._opened_count,
            fallback_decisions_count=self._fallback_decisions_count,
            telemetry_labels=self._labels(),
        )

    def open_circuit(self, reason_pt_br: str) -> CircuitStatusSnapshot:
        """Transition circuit to CIRCUIT_OPEN_FALLBACK."""
        if self._state != "CIRCUIT_OPEN_FALLBACK":
            self._opened_count += 1
        self._state = "CIRCUIT_OPEN_FALLBACK"
        self._reason_pt_br = reason_pt_br
        return self.status()

    def reset(self) -> CircuitStatusSnapshot:
        """Reset circuit breaker back to HEALTHY after remediation."""
        self._state = "HEALTHY"
        self._reason_pt_br = "Circuito rearmado manualmente apos normalizacao."
        self._max_psi = Decimal("0.0000")
        self._min_ks_p_value = Decimal("1.0000")
        return self.status()

    def evaluate_drift(self, report: DriftReport) -> CircuitStatusSnapshot:
        """Update circuit state based on a PsiKsDriftDetector report."""
        self._max_psi = report.max_psi
        self._min_ks_p_value = report.min_ks_p_value

        if report.overall_status == "CRITICAL_DRIFT":
            return self.open_circuit(
                f"Drift critico detectado (PSI={report.max_psi}, "
                f"KS p-value={report.min_ks_p_value}); fallback deterministico ativo."
            )

        if self._state == "CIRCUIT_OPEN_FALLBACK":
            return self.status()

        if report.overall_status == "WARNING_DRIFT_MONITOR":
            self._state = "WARNING_DRIFT_MONITOR"
            self._reason_pt_br = (
                f"Alerta moderado de drift (PSI={report.max_psi}); monitoramento reforcado."
            )
        else:
            self._state = "HEALTHY"
            self._reason_pt_br = "Operacao nominal: distribuicoes estaveis."
        return self.status()

    def decide(
        self,
        *,
        entity_id: str,
        online_store: OnlineFeatureStore,
        runtime: DecisionServingRuntime,
        ledger: DecisionAuditLedger | None = None,
        now: datetime | None = None,
        fallback_vector: FeatureVector | None = None,
        decision_id: str | None = None,
    ) -> DecisionResult:
        """Fetch online features and serve Champion ML or fallback on drift/TTL/outage."""
        current_ts = normalize_utc(now if now is not None else datetime.now(UTC))
        try:
            record = online_store.get_online_features(entity_id, now=current_ts)
            vector = record.vector
        except (StaleFeatureError, OnlineStoreUnavailableError) as exc:
            self.open_circuit(
                f"Disjuntor aberto por falha ou expiracao na camada online: {exc}"
            )
            self._fallback_decisions_count += 1
            safe_vec = fallback_vector or FeatureVector(
                entity_id=entity_id,
                as_of_ts=current_ts,
                tx_count_1h=0,
                tx_sum_24h_decimal=Decimal("0.0000"),
                distinct_devices_7d=0,
                avg_ticket_30d_decimal=Decimal("0.0000"),
                last_event_ts=None,
            )
            return runtime.score_fallback(safe_vec, ledger=ledger, decision_id=decision_id)

        if self._state == "CIRCUIT_OPEN_FALLBACK":
            self._fallback_decisions_count += 1
            return runtime.score_fallback(vector, ledger=ledger, decision_id=decision_id)

        return runtime.score(vector, ledger=ledger, decision_id=decision_id)
