#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  echo "[rfd-bootstrap] Creating isolated .venv..."
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

echo "[rfd-bootstrap] Installing pinned dependencies from pyproject.toml..."
"${VENV_DIR}/bin/python" -m pip install --upgrade pip
"${VENV_DIR}/bin/pip" install -e "${REPO_ROOT}[dev]"

DATASET_DIR="${HOME}/.rfd-engine/datasets"
mkdir -p "${DATASET_DIR}"

echo "[rfd-bootstrap] Generating deterministic synthetic dataset (seed=42)..."
"${VENV_DIR}/bin/python" "${REPO_ROOT}/scripts/generate_temporal_events.py" --seed 42 --output-dir "${DATASET_DIR}"

echo "[rfd-bootstrap] Running quality & smoke checks..."
cd "${REPO_ROOT}"
"${VENV_DIR}/bin/ruff" check .
"${VENV_DIR}/bin/mypy" --strict src tests scripts
"${VENV_DIR}/bin/pytest" tests/unit/test_contracts.py -q

echo "[rfd-bootstrap] Bootstrap complete. State isolated at ${HOME}/.rfd-engine"
