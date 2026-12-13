# ADR-002: Strict ASOF Anti-Future-Leakage Barrier

- **Status:** Accepted
- **Date:** 2026-12-13

## Context
Standard relational joins on `entity_id` accidentally pull future transactions (`event_ts > decision_ts`), inflating offline metrics while failing in production.

## Decision
Enforce `event_ts <= decision_ts` (`point_in_time_policy: strict_lte`) across all historical feature queries and raise `TemporalLeakageViolationError` whenever a future event enters a feature window.

## Consequences
- Adversarial tests inject a fraudulent event at `decision_ts + 1s` and require `FutureLeakageRows == 0`.
- Window boundaries are `(decision_ts - window_seconds, decision_ts]`.
