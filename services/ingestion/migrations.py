from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from typing import Sequence


@dataclass
class MigrationReceipt:
    migration_id: str
    passed: bool
    checks_run: int
    rollback_verified: bool
    error: str | None = None


class MigrationRehearsal:
    """Runs DDL/DML migrations on a disposable SQLite snapshot and verifies rollback."""

    def rehearse(
        self,
        *,
        seed_sql: str,
        up_sql: str,
        down_sql: str,
        assertions: Sequence[str],
    ) -> MigrationReceipt:
        digest = hashlib.sha256(f"{up_sql}\n{down_sql}".encode("utf-8")).hexdigest()[:12]
        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(seed_sql)
            before_tables = {
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            conn.executescript(up_sql)
            for check_sql in assertions:
                row = conn.execute(check_sql).fetchone()
                if not row or not bool(row[0]):
                    return MigrationReceipt(
                        migration_id=f"mig_{digest}",
                        passed=False,
                        checks_run=len(assertions),
                        rollback_verified=False,
                        error=f"Assertion failed: {check_sql}",
                    )
            conn.executescript(down_sql)
            after_tables = {
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            rollback_ok = before_tables == after_tables
            return MigrationReceipt(
                migration_id=f"mig_{digest}",
                passed=rollback_ok,
                checks_run=len(assertions),
                rollback_verified=rollback_ok,
                error=None if rollback_ok else f"Rollback table mismatch: {before_tables} != {after_tables}",
            )
        except Exception as exc:
            return MigrationReceipt(
                migration_id=f"mig_{digest}",
                passed=False,
                checks_run=0,
                rollback_verified=False,
                error=str(exc),
            )
        finally:
            conn.close()
