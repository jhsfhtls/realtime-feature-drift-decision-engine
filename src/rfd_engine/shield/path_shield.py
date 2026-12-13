"""ClientPathShield enforcing POP_T_154 stateless repository isolation."""

from __future__ import annotations

import os
from pathlib import Path


class PathShieldViolationError(ValueError):
    """Raised when an output path violates stateless repository or client isolation."""


def _is_within(target: Path, parent: Path) -> bool:
    """Return True if target is identical to or nested inside parent."""
    return target == parent or parent in target.parents


class ClientPathShield:
    """Enforces isolation of runtime artifacts (~/.rfd-engine) and client deliverables."""

    @staticmethod
    def default_state_dir(
        repo_root: Path | None = None,
        core_root: Path | None = None,
    ) -> Path:
        """Resolve runtime state root (~/.rfd-engine or RFD_ENGINE_HOME) outside repo/core."""
        env_home = os.environ.get("RFD_ENGINE_HOME")
        candidate = Path(env_home).expanduser() if env_home else Path.home() / ".rfd-engine"
        resolved = candidate.resolve()

        if repo_root is not None and _is_within(resolved, repo_root.expanduser().resolve()):
            raise PathShieldViolationError(
                f"Runtime state directory cannot reside inside repository: {resolved}"
            )
        if core_root is not None and _is_within(resolved, core_root.expanduser().resolve()):
            raise PathShieldViolationError(
                f"Runtime state directory cannot reside inside core repository: {resolved}"
            )
        return resolved

    @staticmethod
    def validate_output_path(
        path: Path,
        *,
        repo_root: Path,
        is_client_deliverable: bool = False,
        core_root: Path | None = None,
    ) -> Path:
        """Validate that an output path never writes runtime or client data into public repos."""
        target = path.expanduser().resolve()
        repo_resolved = repo_root.expanduser().resolve()
        core_resolved = (core_root or (repo_resolved.parent / "core")).expanduser().resolve()

        if _is_within(target, repo_resolved):
            raise PathShieldViolationError(
                f"Refusing to write runtime/client data inside public repository: {target}"
            )
        if _is_within(target, core_resolved):
            raise PathShieldViolationError(
                f"Refusing to write runtime/client data inside core repository: {target}"
            )

        if is_client_deliverable:
            parts = target.parts
            if "operations" not in parts:
                raise PathShieldViolationError(
                    "Client deliverable must be routed under "
                    f"operations/Clientes/<Cliente>/: {target}"
                )
            op_idx = parts.index("operations")
            has_client_folder = (
                len(parts) > op_idx + 2
                and parts[op_idx + 1] == "Clientes"
                and bool(parts[op_idx + 2].strip())
            )
            if not has_client_folder:
                raise PathShieldViolationError(
                    f"Client deliverable must target operations/Clientes/<Cliente>/: {target}"
                )

        return target
