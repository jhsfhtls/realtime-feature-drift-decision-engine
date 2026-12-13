"""Unit tests for ClientPathShield stateless isolation (POP_T_154)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rfd_engine.shield.path_shield import ClientPathShield, PathShieldViolationError


def test_path_shield_blocks_repo_and_core_writes(tmp_path: Path) -> None:
    repo_root = tmp_path / "realtime-feature-drift-decision-engine"
    core_root = tmp_path / "core"
    repo_root.mkdir()
    core_root.mkdir()

    with pytest.raises(PathShieldViolationError):
        ClientPathShield.validate_output_path(
            repo_root / "data" / "events.parquet",
            repo_root=repo_root,
            core_root=core_root,
        )

    with pytest.raises(PathShieldViolationError):
        ClientPathShield.validate_output_path(
            core_root / "docs" / "leak.md",
            repo_root=repo_root,
            core_root=core_root,
        )


def test_path_shield_allows_external_state_and_valid_client_dir(tmp_path: Path) -> None:
    repo_root = tmp_path / "realtime-feature-drift-decision-engine"
    core_root = tmp_path / "core"
    external_state = tmp_path / ".rfd-engine" / "datasets"
    client_out = tmp_path / "operations" / "Clientes" / "AcmeCorp" / "report.json"

    resolved_state = ClientPathShield.validate_output_path(
        external_state,
        repo_root=repo_root,
        core_root=core_root,
    )
    assert resolved_state == external_state.resolve()

    resolved_client = ClientPathShield.validate_output_path(
        client_out,
        repo_root=repo_root,
        core_root=core_root,
        is_client_deliverable=True,
    )
    assert resolved_client == client_out.resolve()

    with pytest.raises(PathShieldViolationError):
        ClientPathShield.validate_output_path(
            tmp_path / "random_dir" / "report.json",
            repo_root=repo_root,
            core_root=core_root,
            is_client_deliverable=True,
        )
