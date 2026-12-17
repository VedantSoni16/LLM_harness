"""Read-only SQLite and Parquet access helpers with module-level path resolution."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pandas as pd

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH: Path = PROJECT_ROOT / "data" / "desk.db"
DEFAULT_PARQUET_DIR: Path = PROJECT_ROOT / "data" / "parquet"

_DB_PATH_OVERRIDE: Path | None = None
_PARQUET_DIR_OVERRIDE: Path | None = None


def set_db_path(path: str | Path | None) -> None:
    """Override the SQLite database path (pass None to reset to env/default)."""
    global _DB_PATH_OVERRIDE
    _DB_PATH_OVERRIDE = Path(path) if path is not None else None


def get_db_path() -> Path:
    """Resolve active SQLite database path: override > QUANT_JIT_DB_PATH > default."""
    if _DB_PATH_OVERRIDE is not None:
        return _DB_PATH_OVERRIDE
    env_val = os.environ.get("QUANT_JIT_DB_PATH")
    if env_val:
        return Path(env_val)
    return DEFAULT_DB_PATH


def set_parquet_dir(path: str | Path | None) -> None:
    """Override the Parquet directory path (pass None to reset to env/default)."""
    global _PARQUET_DIR_OVERRIDE
    _PARQUET_DIR_OVERRIDE = Path(path) if path is not None else None


def get_parquet_dir() -> Path:
    """Resolve active Parquet directory: override > QUANT_JIT_PARQUET_DIR > default."""
    if _PARQUET_DIR_OVERRIDE is not None:
        return _PARQUET_DIR_OVERRIDE
    env_val = os.environ.get("QUANT_JIT_PARQUET_DIR")
    if env_val:
        return Path(env_val)
    return DEFAULT_PARQUET_DIR


def connect_ro() -> sqlite3.Connection:
    """Open a read-only SQLite connection using PRAGMA query_only = ON."""
    conn = sqlite3.connect(str(get_db_path()))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def connect_rw() -> sqlite3.Connection:
    """Open a read-write SQLite connection with foreign keys enabled (write tools only)."""
    conn = sqlite3.connect(str(get_db_path()))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def load_parquet(filename: str) -> pd.DataFrame:
    """Load a Parquet dataset from the active Parquet directory."""
    path = get_parquet_dir() / filename
    return pd.read_parquet(path)


def normalize_symbol(symbol: str) -> str:
    """Normalize NSE ticker symbols so both 'BALAMINES' and 'BALAMINES.NS' map to 'BALAMINES.NS'."""
    cleaned = symbol.strip().upper()
    if not cleaned:
        raise ValueError("symbol must be non-empty")
    return cleaned if cleaned.endswith(".NS") else f"{cleaned}.NS"
