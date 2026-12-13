# ADR-001: Single-Spec Feature Compiler

- **Status:** Accepted
- **Date:** 2026-12-13

## Context
Duplicating feature formulas across offline SQL pipelines and online Python services causes silent training-serving skew.

## Decision
Define all entity keys, sliding windows, TTLs, and `DECIMAL(18,4)` aggregations once in `catalog/feature_views.yaml`. Both the offline DuckDB generator and the online incremental materializer compile from this single declarative contract.

## Consequences
- Any feature change updates one YAML contract and requires passing parity verification before promotion.
- Runtime feature transformations outside the declarative catalog are prohibited.
