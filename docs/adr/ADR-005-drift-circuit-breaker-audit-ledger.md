# ADR-005: Drift Circuit Breaker & SQLite WAL Hash-Chain Ledger

- **Status:** Accepted
- **Date:** 2026-12-13

## Context
Serving stale online features or scored predictions under severe distribution shift leads to silent accuracy collapse.

## Decision
Monitor feature windows via `PSI` and `Kolmogorov-Smirnov` tests alongside strict Redis/store `TTL` staleness checks. When `PSI >= 0.25`, `KS p_value < 0.01`, `feature_age > ttl_seconds`, or the online store is unreachable, open `DriftCircuitBreaker` to `CIRCUIT_OPEN_FALLBACK` and route decisions to `DeterministicPolicyEngine`. Record all decisions in a `SQLite WAL` ledger chained with `SHA-256` hashes.

## Consequences
- Decisions remain deterministic and auditable even during data drift or online store outages.
- Tampering with historical ledger rows breaks hash-chain verification.
