# realtime-feature-drift-decision-engine

> **Open-Core Real-Time ML Feature Platform & Decision Governance Engine:** Single-Spec Offline (`DuckDB ASOF`) & Online (`Redis`) Feature Compiler, Zero Future Leakage (`event_ts <= decision_ts`), `0.0%` Training-Serving Skew in `DECIMAL(18,4)`, Sub-15ms Champion/Shadow Scoring with Top-3 SHAP Reasons, and `PSI`/`KS` Drift Circuit Breaker (`Python`, `DuckDB`, `Redis`, `SHAP`, `FastAPI`, `MCP`).

---

## 1. Key Guarantees

- **Single-Spec Feature Compiler (`catalog/feature_views.yaml`):** Compiles identical feature definitions for both Offline batch training (`DuckDB ASOF JOIN`) and Online low-latency serving (`Redis` / embedded deterministic store).
- **Zero Future Leakage (`event_ts <= decision_ts`):** Enforced structurally at query compilation and verified against adversarial `T+1s` future-timestamp injection.
- **Zero Training-Serving Skew (`0.0%`):** Audited across `10,000+` deterministic replay points using strict `DECIMAL(18,4)` (`ROUND_HALF_EVEN`) arithmetic (`SkewParityAuditor`).
- **Sub-15ms Explainable Serving & Drift Circuit Breaker:** Serves Champion + Shadow Challenger models with LGPD Art. 20 Top-3 SHAP reason codes (`PT-BR`), monitored by a `PSI`/`KS` + TTL staleness circuit breaker that fails over to a `DeterministicPolicyEngine` backed by a `SHA-256` hash-chained `SQLite WAL` audit ledger.

---

## 2. Architecture

```mermaid
flowchart TD
    SPEC["catalog/feature_views.yaml (Single-Spec Compiler)"] --> OFF["Offline DuckDB Store (ASOF JOIN <= decision_ts)"]
    SPEC --> ONL["Online Feature Store (Redis / Embedded Store)"]
    OFF --> PAR{"SkewParityAuditor (10k+ Replay Points == 0.0% Skew)"}
    ONL --> PAR
    ONL --> SRV["Sub-15ms DecisionRuntime (Champion + Shadow + Top-3 SHAP)"]
    ONL --> DRF["PSI / KS + TTL DriftCircuitBreaker"]
    DRF -- "Healthy" --> SRV
    DRF -- "Drift / Stale" --> FB["DeterministicPolicyEngine Fallback"]
    SRV --> LED[("DecisionAuditLedger (SQLite WAL SHA-256)")]
    FB --> LED
    LED --> IFACES["SDK | CLI rfd | FastAPI 127.0.0.1:8130 | rfd-mcp"]
```

---

## 3. Quickstart & Verification Gates

```powershell
# Windows PowerShell: bootstrap .venv, seed ~/.rfd-engine/datasets, run smoke checks
.\scripts\bootstrap.ps1

# Linux / macOS
./scripts/bootstrap.sh

# Full test suite with >= 90% coverage gate
.venv\Scripts\pytest.exe --cov=rfd_engine --cov-report=term-missing --cov-fail-under=90 -v
```

### 4-Interface Parity (`SDK == CLI == FastAPI == MCP`)

- **Python SDK (`RealtimeFeatureDecisionEngine`):** Programmatic access to offline ASOF training, online materialization, skew verification, scoring, drift simulation, and evals.
- **Typer CLI (`rfd`):** `rfd train-offline`, `rfd materialize`, `rfd verify-parity`, `rfd score`, `rfd simulate-drift`, `rfd circuit-status`, `rfd eval`.
- **FastAPI REST (`127.0.0.1:8130`):** `GET /api/v1/health`, `POST /api/v1/train-offline`, `POST /api/v1/materialize`, `POST /api/v1/verify-parity`, `POST /api/v1/score`, `POST /api/v1/simulate-drift`, `GET /api/v1/circuit-status`, `POST /api/v1/eval`.
- **Read-Only MCP Server (`rfd-mcp` stdio):** Exposes `rfd_circuit_status`, `rfd_verify_parity`, `rfd_simulate_drift`, and `rfd_explain_decision` wrapped inside `<untrusted_data>`.

---

## 4. Repository Map

| Path | Purpose |
| :--- | :--- |
| [`docs/`](docs/) | `ARCHITECTURE.md` and `ADR-001..005` (Single-Spec Compiler, ASOF Anti-Leakage, Zero-Skew Parity, SHAP Explanations, Circuit Breaker) |
| [`catalog/`](catalog/) | Declarative `feature_views.yaml` and `drift_and_fallback_rules.yaml` |
| [`src/rfd_engine/`](src/rfd_engine/) | Feature compiler, offline/online stores, parity auditor, serving runtime, drift breaker, SDK, CLI, FastAPI, and `rfd-mcp` |
| [`scripts/`](scripts/) & [`tests/`](tests/) | Environment bootstrap, deterministic temporal event generator (`seed=42`), and `>= 90%` coverage test suite |

---

## 5. Stateless Design & Security

- Zero production customer data or live credentials exist in Git; synthetic datasets, materialized state, and decision ledgers isolate cleanly inside `~/.rfd-engine/`.
- Built-in LGPD Art. 20 explainability (human-readable reason codes) and immutable `SHA-256` decision logs ensure full auditability for automated scoring flows.
