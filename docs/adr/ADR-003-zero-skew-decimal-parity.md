# ADR-003: Zero-Skew Parity in DECIMAL(18,4)

- **Status:** Accepted
- **Date:** 2026-12-13

## Context
Binary floating-point (`float`) arithmetic introduces rounding discrepancies between batch SQL engines (DuckDB) and online Python reducers.

## Decision
Represent all monetary/ratio features in `DECIMAL(18,4)` using `ROUND_HALF_EVEN` (`POP_B_180`). Compute averages explicitly as `SUM(amount) / COUNT(*)` quantized to 4 decimal places in both DuckDB and Python.

## Consequences
- `SkewParityAuditor` enforces `max_abs_delta == Decimal("0.0000")` and `mismatch_count == 0` over `10,000+` replay points.
- `TransactionEvent` explicitly rejects raw `float` inputs.
