"""Explicit, ordered PostgreSQL migration runner for 24K AI CORE.

Migrations are never applied at application startup. Operators invoke this
module separately with --apply and a deployment-owned CORE_DATABASE_URL.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
from pathlib import Path
from typing import Any, Iterable

MIGRATION_TABLE = "core_schema_migrations"
POSE_SEQUENCE_MIGRATION = "0040_pose_sequence_assets.sql"
_LOCK_KEY = 0x24324B434F5245


def _migration_files(directory: Path, *, include_pose_sequences: bool) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"PostgreSQL migration directory not found: {directory}")
    files = sorted(directory.glob("[0-9][0-9][0-9][0-9]_*.sql"))
    if not files:
        raise RuntimeError("no numbered PostgreSQL migration files were found")
    ids = [path.name[:4] for path in files]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate PostgreSQL migration numbers detected")
    expected = list(range(1, int(ids[-1]) + 1))
    actual = [int(value) for value in ids]
    if actual != expected:
        raise RuntimeError("PostgreSQL migration sequence has a missing or unordered number")
    return [
        path for path in files
        if include_pose_sequences or path.name != POSE_SEQUENCE_MIGRATION
    ]


def _script(path: Path) -> str:
    source = path.read_text(encoding="utf-8")
    # The migration files are independently runnable and include their own
    # transaction markers. Remove only the outer markers so the ledger write
    # and schema change can commit atomically in the runner.
    source = re.sub(r"^\s*BEGIN\s*;\s*", "", source, count=1, flags=re.IGNORECASE)
    source = re.sub(r"\s*COMMIT\s*;\s*$", "", source, count=1, flags=re.IGNORECASE)
    if not source.strip():
        raise ValueError(f"migration {path.name} is empty")
    return source


def apply_postgres_migrations(
    connection_factory: Any,
    *,
    migration_dir: str | Path | None = None,
    include_pose_sequences: bool = False,
) -> list[str]:
    """Apply pending migrations once, in order, with checksum drift detection.

    The caller must provide a privileged migration-role connection factory.
    Runtime application credentials must never be used for schema changes.
    """
    if not callable(connection_factory):
        raise TypeError("connection_factory must be callable")
    root = Path(migration_dir) if migration_dir is not None else (
        Path(__file__).resolve().parents[2] / "migrations" / "postgres"
    )
    files = _migration_files(root, include_pose_sequences=include_pose_sequences)
    applied_now: list[str] = []
    with connection_factory() as connection:
        # Keep the advisory lock for the entire migration sequence. Each file
        # and its ledger row commit together within a nested transaction.
        with connection.transaction():
            with connection.cursor() as cursor:
                cursor.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK_KEY,))
                cursor.execute(
                    f"""CREATE TABLE IF NOT EXISTS {MIGRATION_TABLE} (
                        migration_id TEXT PRIMARY KEY,
                        sha256 CHAR(64) NOT NULL,
                        applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )"""
                )
                cursor.execute(
                    f"SELECT migration_id, sha256 FROM {MIGRATION_TABLE}"
                )
                recorded = {str(name): str(digest).strip() for name, digest in cursor.fetchall()}
            for migration in files:
                digest = hashlib.sha256(migration.read_bytes()).hexdigest()
                previous = recorded.get(migration.name)
                if previous is not None:
                    if previous != digest:
                        raise RuntimeError(
                            f"applied migration checksum changed: {migration.name}; "
                            "restore the original migration or prepare a reviewed forward migration"
                        )
                    continue
                script = _script(migration)
                with connection.transaction():
                    with connection.cursor() as cursor:
                        # prepare=False selects psycopg's simple-query protocol,
                        # which permits the migration's multiple SQL statements.
                        cursor.execute(script, prepare=False)
                        cursor.execute(
                            f"INSERT INTO {MIGRATION_TABLE} (migration_id, sha256) VALUES (%s, %s)",
                            (migration.name, digest),
                        )
                applied_now.append(migration.name)
    return applied_now


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Apply ordered 24K AI CORE PostgreSQL migrations using a privileged migration role."
    )
    parser.add_argument(
        "--apply", action="store_true",
        help="required explicit confirmation; without it the command only prints the plan",
    )
    parser.add_argument(
        "--include-pose-sequences", action="store_true",
        help="also apply optional migration 0040 for temporal pose-sequence assets",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    migration_dir = Path(__file__).resolve().parents[2] / "migrations" / "postgres"
    files = _migration_files(migration_dir, include_pose_sequences=args.include_pose_sequences)
    if not args.apply:
        print("PLAN ONLY — no database connection opened.")
        for path in files:
            print(path.name)
        print("Re-run with --apply using a privileged migration-role CORE_DATABASE_URL.")
        return 0
    dsn = os.environ.get("CORE_DATABASE_URL", "").strip()
    if not dsn:
        parser.error("CORE_DATABASE_URL is required with --apply")
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError("install the postgres extra: pip install .[postgres]") from exc
    applied = apply_postgres_migrations(
        lambda: psycopg.connect(dsn, connect_timeout=10),
        migration_dir=migration_dir,
        include_pose_sequences=args.include_pose_sequences,
    )
    if applied:
        print("Applied:")
        for name in applied:
            print(name)
    else:
        print("Database schema is already current for the selected migration set.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
