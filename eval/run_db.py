"""Per-run database isolation.

Every benchmark run gets its OWN copy of desk.db, so a write in one run can never leak into another and
the audited tables can be checked from a known-empty starting point. Point the tools at the copy with
src.tools.db.set_db_path(copy) before the run, and call set_db_path(None) afterwards.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from eval.task_types import WRITE_TABLES


def _count(conn: sqlite3.Connection, table: str) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def prepare_run_db(source_db: Path | str, dest_dir: Path | str, name: str) -> Path:
    """Copy the database with SQLite's backup API (safe for WAL mode) and verify a clean start."""
    dest = Path(dest_dir) / f"{name}.db"
    dest.parent.mkdir(parents=True, exist_ok=True)
    for leftover in (dest, Path(str(dest) + "-wal"), Path(str(dest) + "-shm")):
        if leftover.exists():
            leftover.unlink()

    src = sqlite3.connect(str(source_db))
    dst = sqlite3.connect(str(dest))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()

    check = sqlite3.connect(str(dest))
    try:
        dirty = {t: _count(check, t) for t in WRITE_TABLES if _count(check, t) > 0}
    finally:
        check.close()
    if dirty:
        raise RuntimeError(f"Source database already has rows in audited tables {dirty}; regenerate it before benchmarking.")
    return dest


def read_written_rows(db_path: Path | str) -> dict[str, list[dict]]:
    """Every row in the three audited tables (all of them were written during the run)."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        return {t: [dict(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY 1")] for t in WRITE_TABLES}
    finally:
        conn.close()