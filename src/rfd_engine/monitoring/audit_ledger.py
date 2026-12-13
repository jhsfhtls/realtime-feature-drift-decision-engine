"""SQLite WAL DecisionAuditLedger with SHA-256 tamper-evident hash-chaining."""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from rfd_engine.shield.path_shield import ClientPathShield

GENESIS_HASH = "0" * 64


class LedgerIntegrityError(RuntimeError):
    """Raised when DecisionAuditLedger hash-chain verification detects tampering."""


@dataclass(frozen=True)
class LedgerEntry:
    """Immutable audit record representing a single scored or fallback decision."""

    decision_id: str
    entity_id: str
    as_of_ts: str
    decision_source: str
    action: str
    champion_score: str
    shadow_score: str
    reason_codes_json: str
    prev_hash: str = ""
    record_hash: str = ""


def compute_entry_hash(prev_hash: str, entry: LedgerEntry) -> str:
    """Compute canonical SHA-256 digest linking prev_hash and decision fields."""
    payload = "|".join(
        [
            prev_hash,
            entry.decision_id,
            entry.entity_id,
            entry.as_of_ts,
            entry.decision_source,
            entry.action,
            entry.champion_score,
            entry.shadow_score,
            entry.reason_codes_json,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class DecisionAuditLedger:
    """Append-only SQLite WAL decision ledger protected by SHA-256 hash chaining."""

    def __init__(self, db_path: Path, *, repo_root: Path) -> None:
        self._db_path = ClientPathShield.validate_output_path(db_path, repo_root=repo_root)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @property
    def db_path(self) -> Path:
        """Return resolved isolated SQLite database path."""
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path.as_posix())
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS decision_audit_ledger (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id TEXT NOT NULL UNIQUE,
                    entity_id TEXT NOT NULL,
                    as_of_ts TEXT NOT NULL,
                    decision_source TEXT NOT NULL,
                    action TEXT NOT NULL,
                    champion_score TEXT NOT NULL,
                    shadow_score TEXT NOT NULL,
                    reason_codes_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL UNIQUE
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def append(self, entry: LedgerEntry) -> str:
        """Append an entry chained to the latest hash and return its SHA-256 record_hash."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT record_hash FROM decision_audit_ledger ORDER BY seq_id DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(row[0]) if row is not None else GENESIS_HASH
            record_hash = compute_entry_hash(prev_hash, entry)
            conn.execute(
                """
                INSERT INTO decision_audit_ledger (
                    decision_id, entity_id, as_of_ts, decision_source, action,
                    champion_score, shadow_score, reason_codes_json, prev_hash, record_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.decision_id,
                    entry.entity_id,
                    entry.as_of_ts,
                    entry.decision_source,
                    entry.action,
                    entry.champion_score,
                    entry.shadow_score,
                    entry.reason_codes_json,
                    prev_hash,
                    record_hash,
                ),
            )
            conn.commit()
            return record_hash
        finally:
            conn.close()

    def verify_chain(self) -> tuple[bool, int]:
        """Verify entire SHA-256 hash chain; raise LedgerIntegrityError on tampering."""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT
                    seq_id, decision_id, entity_id, as_of_ts, decision_source, action,
                    champion_score, shadow_score, reason_codes_json, prev_hash, record_hash
                FROM decision_audit_ledger
                ORDER BY seq_id ASC
                """
            ).fetchall()
        finally:
            conn.close()

        expected_prev = GENESIS_HASH
        for row in rows:
            seq_id = int(row[0])
            entry = LedgerEntry(
                decision_id=str(row[1]),
                entity_id=str(row[2]),
                as_of_ts=str(row[3]),
                decision_source=str(row[4]),
                action=str(row[5]),
                champion_score=str(row[6]),
                shadow_score=str(row[7]),
                reason_codes_json=str(row[8]),
                prev_hash=str(row[9]),
                record_hash=str(row[10]),
            )
            if entry.prev_hash != expected_prev:
                raise LedgerIntegrityError(
                    f"Broken prev_hash link at seq_id={seq_id}: "
                    f"expected {expected_prev}, found {entry.prev_hash}."
                )
            recomputed = compute_entry_hash(expected_prev, entry)
            if entry.record_hash != recomputed:
                raise LedgerIntegrityError(
                    f"Tampered record_hash at seq_id={seq_id}: "
                    f"expected {recomputed}, found {entry.record_hash}."
                )
            expected_prev = entry.record_hash

        return True, len(rows)

    def fetch_recent(self, limit: int = 20) -> list[dict[str, object]]:
        """Fetch recent ledger rows ordered newest first."""
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT
                    seq_id, decision_id, entity_id, as_of_ts, decision_source, action,
                    champion_score, shadow_score, reason_codes_json, prev_hash, record_hash
                FROM decision_audit_ledger
                ORDER BY seq_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        finally:
            conn.close()

        return [
            {
                "seq_id": int(r[0]),
                "decision_id": str(r[1]),
                "entity_id": str(r[2]),
                "as_of_ts": str(r[3]),
                "decision_source": str(r[4]),
                "action": str(r[5]),
                "champion_score": str(r[6]),
                "shadow_score": str(r[7]),
                "reason_codes_json": str(r[8]),
                "prev_hash": str(r[9]),
                "record_hash": str(r[10]),
            }
            for r in rows
        ]
