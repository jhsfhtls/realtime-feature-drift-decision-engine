"""Deterministic fallback policy engine used when DriftCircuitBreaker opens."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from rfd_engine.features.reducers import FeatureVector
from rfd_engine.shield.contracts import FallbackPolicy
from rfd_engine.shield.decimal_utils import to_decimal_18_4


@dataclass(frozen=True)
class FallbackDecision:
    """Auditable deterministic decision emitted by FallbackPolicy evaluation."""

    action: str
    rule_id: str
    reason_pt_br: str
    score_decimal: Decimal


def _compare_decimal(lhs: Decimal, operator: str, rhs: Decimal) -> bool:
    if operator == ">=":
        return lhs >= rhs
    if operator == ">":
        return lhs > rhs
    if operator == "<=":
        return lhs <= rhs
    if operator == "<":
        return lhs < rhs
    if operator == "==":
        return lhs == rhs
    raise ValueError(f"Unsupported fallback operator: {operator}")


class DeterministicPolicyEngine:
    """Evaluates ordered DECIMAL(18,4) fallback rules when ML serving is degraded."""

    def __init__(self, policy: FallbackPolicy) -> None:
        self._policy = policy

    def evaluate(self, vector: FeatureVector) -> FallbackDecision:
        """Evaluate feature vector deterministically against configured rules."""
        for rule in self._policy.rules:
            raw_val = getattr(vector, rule.feature)
            lhs = raw_val if isinstance(raw_val, Decimal) else to_decimal_18_4(int(raw_val))
            if _compare_decimal(lhs, rule.operator, rule.threshold):
                score = (
                    Decimal("0.9500")
                    if rule.action.startswith("BLOCK")
                    else Decimal("0.6000")
                )
                return FallbackDecision(
                    action=rule.action,
                    rule_id=rule.rule_id,
                    reason_pt_br=rule.reason_pt_br,
                    score_decimal=score,
                )

        return FallbackDecision(
            action=self._policy.default_action,
            rule_id="FB_DEFAULT",
            reason_pt_br=(
                "Aprovacao padrao em contingencia: nenhum limiar de risco foi excedido."
            ),
            score_decimal=Decimal("0.1000"),
        )
