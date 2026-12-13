# ADR-004: Sub-15ms Serving, Shadow Challenger & LGPD Art. 20 SHAP

- **Status:** Accepted
- **Date:** 2026-12-13

## Context
Automated fraud/risk decisions require low serving latency (`P95 < 15ms`), safe model comparison in production, and clear explanations in Portuguese under LGPD Art. 20.

## Decision
Serve predictions from a pre-warmed `Champion` model while evaluating a `Shadow Challenger` in parallel without altering the returned decision. Compute exact closed-form Shapley contributions and map the top-3 drivers to `catalog/drift_and_fallback_rules.yaml` PT-BR templates.

## Consequences
- Every automated decision includes up to 3 auditable PT-BR `ReasonCode` entries.
- Shadow discrepancies are logged for offline promotion review without user-facing latency impact.
