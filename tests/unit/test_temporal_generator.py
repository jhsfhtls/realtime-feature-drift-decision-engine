"""Unit tests for deterministic temporal event generator (seed=42)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from scripts.generate_temporal_events import generate_temporal_dataset


def test_temporal_generator_is_bit_deterministic_and_creates_drift(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    manifest_a = generate_temporal_dataset(
        dir_a,
        seed=42,
        n_entities=25,
        days=20,
        n_observations=250,
        include_drift=True,
    )
    manifest_b = generate_temporal_dataset(
        dir_b,
        seed=42,
        n_entities=25,
        days=20,
        n_observations=250,
        include_drift=True,
    )

    assert manifest_a == manifest_b
    assert manifest_a.observations_count == 250
    assert manifest_a.drift_events_count >= 200
    assert (dir_a / "events.parquet").is_file()
    assert (dir_a / "observations.parquet").is_file()
    assert (dir_a / "drift_events.parquet").is_file()
    assert (dir_a / "manifest.json").is_file()

    baseline_mean = Decimal(manifest_a.baseline_mean_amount)
    drift_mean = Decimal(manifest_a.drift_mean_amount)
    assert drift_mean > baseline_mean * Decimal("2")
