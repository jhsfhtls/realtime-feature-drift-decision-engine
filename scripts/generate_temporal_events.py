"""Deterministic synthetic temporal event and drift dataset generator (seed=42)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal

import duckdb

from rfd_engine.shield.decimal_utils import safe_divide_decimal_18_4, to_decimal_18_4
from rfd_engine.shield.path_shield import ClientPathShield

BASE_TIMESTAMP = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
CHANNELS: tuple[Literal["pix", "card", "ted", "boleto"], ...] = (
    "pix",
    "card",
    "ted",
    "boleto",
)
REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DatasetManifest:
    """Deterministic manifest summary for generated temporal datasets."""

    seed: int
    n_entities: int
    days: int
    events_count: int
    observations_count: int
    drift_events_count: int
    baseline_mean_amount: str
    drift_mean_amount: str
    events_sha256: str
    observations_sha256: str
    drift_events_sha256: str

    def to_dict(self) -> dict[str, object]:
        """Serialize manifest fields into a JSON-compatible dictionary."""
        return {
            "seed": self.seed,
            "n_entities": self.n_entities,
            "days": self.days,
            "events_count": self.events_count,
            "observations_count": self.observations_count,
            "drift_events_count": self.drift_events_count,
            "baseline_mean_amount": self.baseline_mean_amount,
            "drift_mean_amount": self.drift_mean_amount,
            "events_sha256": self.events_sha256,
            "observations_sha256": self.observations_sha256,
            "drift_events_sha256": self.drift_events_sha256,
        }


def _cents_to_decimal_str(cents: int) -> str:
    return str(safe_divide_decimal_18_4(to_decimal_18_4(cents), 100))


def _hash_records(rows: list[tuple[object, ...]]) -> str:
    hasher = hashlib.sha256()
    for row in rows:
        line = "|".join(str(item) for item in row) + "\n"
        hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()


def _write_events_parquet(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    rows: list[tuple[str, str, str, datetime, str, str, int]],
    dest_path: Path,
) -> None:
    conn.execute(
        f"""
        CREATE TABLE {table_name} (
            tx_id VARCHAR,
            entity_id VARCHAR,
            device_id VARCHAR,
            event_ts TIMESTAMPTZ,
            amount_decimal DECIMAL(18, 4),
            channel VARCHAR,
            is_fraud INTEGER
        )
        """
    )
    if rows:
        conn.executemany(
            f"INSERT INTO {table_name} VALUES (?, ?, ?, ?, CAST(? AS DECIMAL(18, 4)), ?, ?)",
            rows,
        )
    conn.execute(f"COPY {table_name} TO ? (FORMAT PARQUET)", [dest_path.as_posix()])


def _write_observations_parquet(
    conn: duckdb.DuckDBPyConnection,
    rows: list[tuple[str, datetime, int]],
    dest_path: Path,
) -> None:
    conn.execute(
        """
        CREATE TABLE observations (
            entity_id VARCHAR,
            decision_ts TIMESTAMPTZ,
            label INTEGER
        )
        """
    )
    if rows:
        conn.executemany("INSERT INTO observations VALUES (?, ?, ?)", rows)
    conn.execute("COPY observations TO ? (FORMAT PARQUET)", [dest_path.as_posix()])


def generate_temporal_dataset(
    output_dir: Path,
    *,
    seed: int = 42,
    n_entities: int = 200,
    days: int = 45,
    n_observations: int = 10500,
    include_drift: bool = True,
    repo_root: Path = REPO_ROOT,
) -> DatasetManifest:
    """Generate deterministic baseline events, observation points, and drift events."""
    if n_entities <= 0 or days <= 0 or n_observations <= 0:
        raise ValueError("n_entities, days, and n_observations must be positive integers.")

    safe_dir = ClientPathShield.validate_output_path(output_dir, repo_root=repo_root)
    safe_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    entities = [f"ent_{idx:05d}" for idx in range(1, n_entities + 1)]
    total_seconds = days * 86400
    n_events = max(n_entities * days * 2, 1000)

    event_rows: list[tuple[str, str, str, datetime, str, str, int]] = []
    baseline_sum = Decimal("0.0000")

    for idx in range(1, n_events + 1):
        entity_id = entities[rng.randrange(n_entities)]
        offset_s = rng.randrange(total_seconds)
        event_ts = BASE_TIMESTAMP + timedelta(seconds=offset_s)
        is_fraud = 1 if rng.randrange(1000) < 25 else 0
        if is_fraud == 1:
            cents = rng.randint(250000, 950000)
            device_id = f"dev_{entity_id[-5:]}_spike_{rng.randint(1, 5)}"
        else:
            cents = rng.randint(3500, 85000)
            device_id = f"dev_{entity_id[-5:]}_{rng.randint(1, 2)}"
        amount_str = _cents_to_decimal_str(cents)
        baseline_sum += to_decimal_18_4(amount_str)
        channel = CHANNELS[rng.randrange(len(CHANNELS))]
        event_rows.append(
            (f"tx_{idx:08d}", entity_id, device_id, event_ts, amount_str, channel, is_fraud)
        )

    event_rows.sort(key=lambda r: (r[3], r[0]))

    obs_start_s = max(1, days - 15) * 86400
    obs_span_s = max(1, total_seconds - obs_start_s)
    obs_rows: list[tuple[str, datetime, int]] = []
    fraud_timestamps: dict[str, list[datetime]] = {}
    for _, entity_id, _, ts, _, _, is_fraud in event_rows:
        if is_fraud == 1:
            fraud_timestamps.setdefault(entity_id, []).append(ts)

    for _ in range(n_observations):
        entity_id = entities[rng.randrange(n_entities)]
        decision_ts = BASE_TIMESTAMP + timedelta(seconds=obs_start_s + rng.randrange(obs_span_s))
        window_start = decision_ts - timedelta(hours=24)
        has_recent_fraud = any(
            window_start < ts <= decision_ts for ts in fraud_timestamps.get(entity_id, [])
        )
        label = 1 if has_recent_fraud else 0
        obs_rows.append((entity_id, decision_ts, label))

    obs_rows.sort(key=lambda r: (r[1], r[0]))

    drift_rows: list[tuple[str, str, str, datetime, str, str, int]] = []
    drift_sum = Decimal("0.0000")
    if include_drift:
        n_drift = max(200, n_entities * 5)
        drift_start_s = total_seconds
        for idx in range(1, n_drift + 1):
            entity_id = entities[rng.randrange(n_entities)]
            event_ts = BASE_TIMESTAMP + timedelta(seconds=drift_start_s + rng.randrange(2 * 86400))
            cents = rng.randint(220000, 780000)
            amount_str = _cents_to_decimal_str(cents)
            drift_sum += to_decimal_18_4(amount_str)
            device_id = f"dev_{entity_id[-5:]}_drift_{rng.randint(1, 6)}"
            channel = CHANNELS[rng.randrange(len(CHANNELS))]
            is_fraud = 1 if rng.randrange(1000) < 180 else 0
            drift_rows.append(
                (
                    f"tx_drift_{idx:08d}",
                    entity_id,
                    device_id,
                    event_ts,
                    amount_str,
                    channel,
                    is_fraud,
                )
            )
        drift_rows.sort(key=lambda r: (r[3], r[0]))

    conn = duckdb.connect(":memory:")
    try:
        _write_events_parquet(conn, "events", event_rows, safe_dir / "events.parquet")
        _write_observations_parquet(conn, obs_rows, safe_dir / "observations.parquet")
        _write_events_parquet(conn, "drift_events", drift_rows, safe_dir / "drift_events.parquet")
    finally:
        conn.close()

    manifest = DatasetManifest(
        seed=seed,
        n_entities=n_entities,
        days=days,
        events_count=len(event_rows),
        observations_count=len(obs_rows),
        drift_events_count=len(drift_rows),
        baseline_mean_amount=str(safe_divide_decimal_18_4(baseline_sum, len(event_rows))),
        drift_mean_amount=str(safe_divide_decimal_18_4(drift_sum, len(drift_rows))),
        events_sha256=_hash_records(list(event_rows)),
        observations_sha256=_hash_records(list(obs_rows)),
        drift_events_sha256=_hash_records(list(drift_rows)),
    )
    (safe_dir / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main() -> int:
    """CLI entrypoint for generating synthetic temporal datasets."""
    parser = argparse.ArgumentParser(
        description="Generate deterministic synthetic temporal events."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ClientPathShield.default_state_dir(repo_root=REPO_ROOT) / "datasets",
    )
    parser.add_argument("--n-entities", type=int, default=200)
    parser.add_argument("--days", type=int, default=45)
    parser.add_argument("--n-observations", type=int, default=10500)
    parser.add_argument("--no-drift", action="store_true")
    args = parser.parse_args()

    manifest = generate_temporal_dataset(
        args.output_dir,
        seed=args.seed,
        n_entities=args.n_entities,
        days=args.days,
        n_observations=args.n_observations,
        include_drift=not args.no_drift,
    )
    print(json.dumps(manifest.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
