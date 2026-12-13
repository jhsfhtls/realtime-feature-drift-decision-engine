"""Sub-15ms Champion/Shadow Challenger serving runtime with exact SHAP PT-BR explanations."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Literal

import numpy as np
import numpy.typing as npt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from rfd_engine.features.reducers import FeatureVector
from rfd_engine.monitoring.audit_ledger import DecisionAuditLedger, LedgerEntry
from rfd_engine.serving.policy_engine import DeterministicPolicyEngine
from rfd_engine.shield.contracts import DriftAndFallbackSpec
from rfd_engine.shield.decimal_utils import to_decimal_18_4

FEATURE_ORDER: tuple[str, ...] = (
    "tx_count_1h",
    "tx_sum_24h_decimal",
    "distinct_devices_7d",
    "avg_ticket_30d_decimal",
)


@dataclass(frozen=True)
class ReasonCode:
    """LGPD Art. 20 human-readable feature attribution driver."""

    feature: str
    contribution: Decimal
    direction: Literal["INCREASES_RISK", "DECREASES_RISK"]
    message_pt_br: str

    def to_dict(self) -> dict[str, str]:
        """Serialize reason code into JSON-safe strings."""
        return {
            "feature": self.feature,
            "contribution": str(self.contribution),
            "direction": self.direction,
            "message_pt_br": self.message_pt_br,
        }


@dataclass(frozen=True)
class DecisionResult:
    """Decision serving response including Champion/Shadow scores, latency, and SHAP reasons."""

    decision_id: str
    entity_id: str
    as_of_ts: datetime
    decision_source: Literal["CHAMPION_MODEL", "FALLBACK_RULE_ENGINE"]
    action: str
    champion_score: Decimal
    shadow_challenger_score: Decimal | None
    latency_ms: Decimal
    reason_codes: tuple[ReasonCode, ...]
    model_version: str
    shadow_version: str | None
    audit_hash: str | None

    def to_dict(self) -> dict[str, object]:
        """Serialize decision result for SDK, CLI, REST, and MCP parity."""
        return {
            "decision_id": self.decision_id,
            "entity_id": self.entity_id,
            "as_of_ts": self.as_of_ts.isoformat(),
            "decision_source": self.decision_source,
            "action": self.action,
            "champion_score": str(self.champion_score),
            "shadow_challenger_score": (
                str(self.shadow_challenger_score)
                if self.shadow_challenger_score is not None
                else None
            ),
            "latency_ms": str(self.latency_ms),
            "reason_codes": [rc.to_dict() for rc in self.reason_codes],
            "model_version": self.model_version,
            "shadow_version": self.shadow_version,
            "audit_hash": self.audit_hash,
        }


@dataclass(frozen=True)
class TrainedModelBundle:
    """Summary of offline temporal-split training for Champion and Shadow Challenger."""

    champion_version: str
    shadow_version: str
    pr_auc_champion: Decimal
    pr_auc_shadow: Decimal
    train_samples: int
    val_samples: int


def _vector_to_array(vector: FeatureVector) -> npt.NDArray[np.float64]:
    return np.array(
        [
            [
                float(vector.tx_count_1h),
                float(vector.tx_sum_24h_decimal),
                float(vector.distinct_devices_7d),
                float(vector.avg_ticket_30d_decimal),
            ]
        ],
        dtype=np.float64,
    )


def _vectors_to_matrix(vectors: Sequence[FeatureVector]) -> npt.NDArray[np.float64]:
    rows = [
        [
            float(v.tx_count_1h),
            float(v.tx_sum_24h_decimal),
            float(v.distinct_devices_7d),
            float(v.avg_ticket_30d_decimal),
        ]
        for v in vectors
    ]
    return np.array(rows, dtype=np.float64)


class DecisionServingRuntime:
    """Sub-15ms Champion/Shadow Challenger runtime with closed-form SHAP and fallback."""

    def __init__(self, drift_spec: DriftAndFallbackSpec, *, seed: int = 42) -> None:
        self._drift_spec = drift_spec
        self._seed = seed
        self._policy_engine = DeterministicPolicyEngine(drift_spec.fallback_policy)
        self._scaler: StandardScaler | None = None
        self._champion: LogisticRegression | None = None
        self._shadow: LogisticRegression | None = None
        self._champion_version = "champion-lr-v1"
        self._shadow_version = "shadow-balanced-lr-v1"

    @property
    def is_trained(self) -> bool:
        """Return True when both Champion and Shadow Challenger models are warm."""
        return self._scaler is not None and self._champion is not None and self._shadow is not None

    def train_offline(
        self,
        vectors: Sequence[FeatureVector],
        labels: Sequence[int],
    ) -> TrainedModelBundle:
        """Train Champion and Shadow Challenger using strict chronological 80/20 split."""
        if len(vectors) != len(labels):
            raise ValueError("vectors and labels must have the same length.")
        if len(vectors) < 10:
            raise ValueError("At least 10 samples are required for temporal training.")

        ordered = sorted(
            zip(vectors, labels, strict=True),
            key=lambda item: item[0].as_of_ts,
        )
        ordered_vectors = [v for v, _ in ordered]
        ordered_labels = [int(lbl) for _, lbl in ordered]

        split_idx = max(5, int(len(ordered_vectors) * 0.8))
        if split_idx >= len(ordered_vectors):
            split_idx = len(ordered_vectors) - 1

        x_all = _vectors_to_matrix(ordered_vectors)
        y_all = np.array(ordered_labels, dtype=np.int64)

        x_train, y_train = x_all[:split_idx], y_all[:split_idx]
        x_val, y_val = x_all[split_idx:], y_all[split_idx:]

        if len(np.unique(y_train)) < 2:
            raise ValueError("Training split must contain both positive and negative classes.")

        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(x_train)
        x_val_scaled = scaler.transform(x_val)

        champion = LogisticRegression(max_iter=200, random_state=self._seed)
        champion.fit(x_train_scaled, y_train)

        shadow = LogisticRegression(
            alpha=4.0,
            class_weight="balanced",
            max_iter=200,
            random_state=self._seed,
        )
        shadow.fit(x_train_scaled, y_train)

        # Pre-warm inference path to prevent first-request cold start latency.
        _ = champion.predict_proba(x_train_scaled[:1])
        _ = shadow.predict_proba(x_train_scaled[:1])

        self._scaler = scaler
        self._champion = champion
        self._shadow = shadow

        champ_pr = (
            float(average_precision_score(y_val, champion.predict_proba(x_val_scaled)[:, 1]))
            if len(np.unique(y_val)) == 2
            else 0.0
        )
        shadow_pr = (
            float(average_precision_score(y_val, shadow.predict_proba(x_val_scaled)[:, 1]))
            if len(np.unique(y_val)) == 2
            else 0.0
        )

        return TrainedModelBundle(
            champion_version=self._champion_version,
            shadow_version=self._shadow_version,
            pr_auc_champion=to_decimal_18_4(f"{champ_pr:.6f}"),
            pr_auc_shadow=to_decimal_18_4(f"{shadow_pr:.6f}"),
            train_samples=len(x_train),
            val_samples=len(x_val),
        )

    def compute_shap_contributions(
        self,
        vector: FeatureVector,
    ) -> tuple[dict[str, float], float, float]:
        """Compute exact closed-form Shapley contributions over standardized log-odds."""
        if self._scaler is None or self._champion is None:
            raise RuntimeError("DecisionServingRuntime must be trained before computing SHAP.")

        x_raw = _vector_to_array(vector)
        z = self._scaler.transform(x_raw)[0]
        weights = self._champion.coef_[0]
        expected_log_odds = float(self._champion.intercept_[0])
        contributions = {
            feat: float(weights[idx] * z[idx]) for idx, feat in enumerate(FEATURE_ORDER)
        }
        predicted_log_odds = expected_log_odds + sum(contributions.values())
        return contributions, expected_log_odds, predicted_log_odds

    def _build_top3_reasons(self, shap_map: dict[str, float]) -> tuple[ReasonCode, ...]:
        ranked = sorted(shap_map.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
        templates = self._drift_spec.shap_reason_templates_pt_br
        reasons: list[ReasonCode] = []
        for feat_name, phi in ranked:
            direction: Literal["INCREASES_RISK", "DECREASES_RISK"] = (
                "INCREASES_RISK" if phi >= 0.0 else "DECREASES_RISK"
            )
            tpl = templates[feat_name]
            msg = tpl.positive_risk if phi >= 0.0 else tpl.negative_risk
            reasons.append(
                ReasonCode(
                    feature=feat_name,
                    contribution=to_decimal_18_4(f"{phi:.6f}"),
                    direction=direction,
                    message_pt_br=msg,
                )
            )
        return tuple(reasons)

    def score(
        self,
        vector: FeatureVector,
        *,
        ledger: DecisionAuditLedger | None = None,
        decision_id: str | None = None,
    ) -> DecisionResult:
        """Score entity features with Champion + Shadow Challenger and Top-3 SHAP."""
        if self._scaler is None or self._champion is None or self._shadow is None:
            raise RuntimeError("DecisionServingRuntime must be trained before scoring.")

        start = time.perf_counter()
        x_scaled = self._scaler.transform(_vector_to_array(vector))
        champ_prob = float(self._champion.predict_proba(x_scaled)[0, 1])
        shadow_prob = float(self._shadow.predict_proba(x_scaled)[0, 1])
        champ_score = to_decimal_18_4(f"{champ_prob:.6f}")
        shadow_score = to_decimal_18_4(f"{shadow_prob:.6f}")

        if champ_score >= Decimal("0.7000"):
            action = "BLOCK"
        elif champ_score >= Decimal("0.4000"):
            action = "REVIEW"
        else:
            action = "APPROVE"

        shap_map, _, _ = self.compute_shap_contributions(vector)
        reason_codes = self._build_top3_reasons(shap_map)
        elapsed_ms = to_decimal_18_4(f"{(time.perf_counter() - start) * 1000.0:.6f}")

        dec_id = decision_id or f"dec_{uuid.uuid4().hex[:16]}"
        audit_hash: str | None = None
        if ledger is not None:
            audit_hash = ledger.append(
                LedgerEntry(
                    decision_id=dec_id,
                    entity_id=vector.entity_id,
                    as_of_ts=vector.as_of_ts.isoformat(),
                    decision_source="CHAMPION_MODEL",
                    action=action,
                    champion_score=str(champ_score),
                    shadow_score=str(shadow_score),
                    reason_codes_json=json.dumps([rc.to_dict() for rc in reason_codes]),
                )
            )

        return DecisionResult(
            decision_id=dec_id,
            entity_id=vector.entity_id,
            as_of_ts=vector.as_of_ts,
            decision_source="CHAMPION_MODEL",
            action=action,
            champion_score=champ_score,
            shadow_challenger_score=shadow_score,
            latency_ms=elapsed_ms,
            reason_codes=reason_codes,
            model_version=self._champion_version,
            shadow_version=self._shadow_version,
            audit_hash=audit_hash,
        )

    def score_fallback(
        self,
        vector: FeatureVector,
        *,
        ledger: DecisionAuditLedger | None = None,
        decision_id: str | None = None,
    ) -> DecisionResult:
        """Evaluate DeterministicPolicyEngine safely when circuit breaker is open."""
        start = time.perf_counter()
        fb = self._policy_engine.evaluate(vector)
        elapsed_ms = to_decimal_18_4(f"{(time.perf_counter() - start) * 1000.0:.6f}")
        direction: Literal["INCREASES_RISK", "DECREASES_RISK"] = (
            "INCREASES_RISK"
            if fb.score_decimal >= Decimal("0.5000")
            else "DECREASES_RISK"
        )
        reason = ReasonCode(
            feature=fb.rule_id,
            contribution=fb.score_decimal,
            direction=direction,
            message_pt_br=fb.reason_pt_br,
        )
        reason_codes = (reason,)
        dec_id = decision_id or f"dec_{uuid.uuid4().hex[:16]}"
        audit_hash: str | None = None
        if ledger is not None:
            audit_hash = ledger.append(
                LedgerEntry(
                    decision_id=dec_id,
                    entity_id=vector.entity_id,
                    as_of_ts=vector.as_of_ts.isoformat(),
                    decision_source="FALLBACK_RULE_ENGINE",
                    action=fb.action,
                    champion_score=str(fb.score_decimal),
                    shadow_score="NONE",
                    reason_codes_json=json.dumps([rc.to_dict() for rc in reason_codes]),
                )
            )

        return DecisionResult(
            decision_id=dec_id,
            entity_id=vector.entity_id,
            as_of_ts=vector.as_of_ts,
            decision_source="FALLBACK_RULE_ENGINE",
            action=fb.action,
            champion_score=fb.score_decimal,
            shadow_challenger_score=None,
            latency_ms=elapsed_ms,
            reason_codes=reason_codes,
            model_version="deterministic-fallback-v1",
            shadow_version=None,
            audit_hash=audit_hash,
        )
