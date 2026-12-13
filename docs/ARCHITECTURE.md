# Architecture Overview

This repository implements an offline-first, 100% stateless real-time ML feature and decision governance platform aligned with C.O.R.E. operational standards:

- `POP_T_128`: Dual Offline/Online Feature Store with strict `ASOF` Point-in-Time correctness.
- `POP_T_056`: MLOps Champion/Shadow Challenger, PR-AUC evaluation, and `PSI`/`KS` drift monitoring.
- `POP_T_024`: Local SHAP explainability translated into human-readable LGPD Art. 20 reason codes.
- `POP_T_044` & `POP_T_036`: Redis TTL enforcement, hash-tag co-location, and SRE Circuit Breaker fail-safe fallback.
- `POP_T_048`: Low-cardinality OpenTelemetry observability (never emitting `entity_id` in metric labels).
- `POP_B_180`: Exact `DECIMAL(18,4)` (`ROUND_HALF_EVEN`) arithmetic without IEEE 754 `float` drift.
- `POP_T_154`: `ClientPathShield` isolating runtime datasets/ledgers in `~/.rfd-engine/` and real client deliverables in `../operations/Clientes/<Cliente>/`.

```mermaid
flowchart TD
    EVT["Synthetic Event Stream seed=42<br/>Timestamp + DECIMAL 18,4"] --> COMP["PointInTimeFeatureCompiler<br/>Single YAML Contract"]
    COMP --> OFF[("Offline Store<br/>DuckDB ASOF &lt;= ts")]
    COMP --> ONL[("Online Store<br/>Redis 7 / Local Store TTL")]
    OFF --> PAR{"SkewParityAuditor<br/>10k+ Replay"}
    ONL --> PAR
    PAR -- "0.0% Skew" --> SRV["DecisionServingRuntime<br/>Champion + Shadow + Top-3 SHAP"]
    ONL --> MON["PSI/KS Monitor + TTL Guard"]
    MON -- "PSI >= 0.25 or Stale" --> CB["DriftCircuitBreaker OPEN<br/>DeterministicPolicyEngine"]
    MON -- "Healthy" --> SRV
    SRV --> LED[("DecisionAuditLedger<br/>SQLite WAL SHA-256 Chain")]
    CB --> LED
```
