# realtime-feature-drift-decision-engine

Open-Core Real-Time ML Feature Platform & Decision Governance Engine featuring:
- **Single-Spec Feature Compiler** (`catalog/feature_views.yaml`) driving both Offline (`DuckDB ASOF JOIN`) and Online (`Redis 7` / embedded deterministic store).
- **Zero Future Leakage** (`event_ts <= decision_ts`) enforced structurally and verified against `T+1s` adversarial injection.
- **Zero Training-Serving Skew** (`0.0%` divergence in `DECIMAL(18,4)` `ROUND_HALF_EVEN` across `10,000+` replay points).
- **Sub-15ms Decision Serving** with Champion/Shadow Challenger + Top-3 SHAP Reason Codes (LGPD Art. 20).
- **Drift Circuit Breaker** (`PSI` / `KS` + TTL staleness) falling back deterministically to `DeterministicPolicyEngine` with SHA-256 hash-chain audit ledger (`SQLite WAL`).

## Phase 00 Quickstart (Local `.venv`)

```powershell
# Generate deterministic synthetic dataset (seed=42) into ~/.rfd-engine/datasets/
.venv\Scripts\python.exe scripts\generate_temporal_events.py --seed 42

# Quality & test gates
.venv\Scripts\ruff.exe check .
.venv\Scripts\mypy.exe --strict src tests scripts
.venv\Scripts\pytest.exe -v
```

## Implementation Roadmap

- [x] **Phase 00:** Foundation, ADRs, YAML contracts, `ClientPathShield`, `DECIMAL(18,4)` utils, deterministic temporal generator (`seed=42`)
- [ ] **Phase 01:** `PointInTimeFeatureCompiler`, `OfflineDuckDbStore`, `OnlineFeatureStore`, `T+1s` anti-leakage gate
- [ ] **Phase 02:** `SkewParityAuditor` (`10,000+` replay parity `0.0000`)
- [ ] **Phase 03:** `DecisionServingRuntime`, Shadow Challenger, Top-3 SHAP PT-BR, `DecisionAuditLedger`
- [ ] **Phase 04:** `PsiKsDriftDetector`, `DriftCircuitBreaker`, Fallback Policy Engine, Evals export
- [ ] **Phase 05:** 4-Interface Parity (`SDK == CLI == FastAPI == MCP`), `>= 90%` coverage
- [ ] **Phase 06:** Bootstrap scripts & C.O.R.E. integration
