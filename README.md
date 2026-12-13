# realtime-feature-drift-decision-engine

Open-Core Real-Time ML Feature Platform & Decision Governance Engine featuring:
- **Single-Spec Feature Compiler** (`catalog/feature_views.yaml`) driving both Offline (`DuckDB ASOF JOIN`) and Online (`Redis 7` / embedded deterministic store).
- **Zero Future Leakage** (`event_ts <= decision_ts`) enforced structurally and verified against `T+1s` adversarial injection.
- **Zero Training-Serving Skew** (`0.0%` divergence in `DECIMAL(18,4)` `ROUND_HALF_EVEN` across `10,000+` replay points).
- **Sub-15ms Decision Serving** with Champion/Shadow Challenger + Top-3 SHAP Reason Codes (LGPD Art. 20).
- **Drift Circuit Breaker** (`PSI` / `KS` + TTL staleness) falling back deterministically to `DeterministicPolicyEngine` with SHA-256 hash-chain audit ledger (`SQLite WAL`).

## 4-Interface Parity (`SDK == CLI == REST == MCP`)

- **Python SDK:** `from rfd_engine import RealtimeFeatureDecisionEngine`
- **Typer CLI (`rfd`):** `rfd train-offline`, `rfd materialize`, `rfd verify-parity`, `rfd score`, `rfd simulate-drift`, `rfd circuit-status`, `rfd eval`
- **FastAPI REST (`127.0.0.1:8130`):** `/api/v1/health`, `/api/v1/train-offline`, `/api/v1/materialize`, `/api/v1/verify-parity`, `/api/v1/score`, `/api/v1/simulate-drift`, `/api/v1/circuit-status`, `/api/v1/eval`
- **Read-Only MCP (`rfd-mcp`):** `stdio` JSON-RPC 2.0 exposing `rfd_circuit_status`, `rfd_verify_parity`, `rfd_simulate_drift`, `rfd_explain_decision` wrapped in `<untrusted_data>`

## Bootstrap & Quality Gates (Local `.venv`)

```powershell
# Windows PowerShell: create .venv, install pinned deps, seed ~/.rfd-engine/datasets, run smoke checks
.\scripts\bootstrap.ps1

# Linux / macOS
./scripts/bootstrap.sh

# Full test suite with >= 90% coverage gate
.venv\Scripts\pytest.exe --cov=rfd_engine --cov-report=term-missing --cov-fail-under=90 -v
```

## Implementation Roadmap

- [x] **Phase 00:** Foundation, ADRs, YAML contracts, `ClientPathShield`, `DECIMAL(18,4)` utils, deterministic temporal generator (`seed=42`)
- [x] **Phase 01:** `PointInTimeFeatureCompiler`, `OfflineDuckDbStore`, `OnlineFeatureStore`, `T+1s` anti-leakage gate
- [x] **Phase 02:** `SkewParityAuditor` (`10,000+` replay parity `0.0000`)
- [x] **Phase 03:** `DecisionServingRuntime`, Shadow Challenger, Top-3 SHAP PT-BR, `DecisionAuditLedger`
- [x] **Phase 04:** `PsiKsDriftDetector`, `DriftCircuitBreaker`, Fallback Policy Engine, Evals export
- [x] **Phase 05:** 4-Interface Parity (`SDK == CLI == FastAPI == MCP`), `>= 90%` coverage
- [x] **Phase 06:** Bootstrap scripts & C.O.R.E. integration (`POP_T_205`)
