"""SQLite cache of the feature matrix (``data/tennis.db``).

Building features for ~196k matches takes about ten minutes, so the rows are stored once and
later runs only add matches newer than the last stored one.

Tables:
    features  one row per match: match_id (primary key), match_date, player1_id, player2_id,
              target and one REAL column per entry in FEATURE_COLUMNS.
    meta      key/value pairs; ``schema_version`` is a hash of FEATURE_COLUMNS, so a cache
              built with a different feature list is detected.
"""

import hashlib
import json
import logging
import sqlite3
from pathlib import Path

import pandas as pd

from tennis_predictor.config import FEATURE_DB_PATH
from tennis_predictor.features import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

SCHEMA_VERSION = hashlib.md5(json.dumps(sorted(FEATURE_COLUMNS)).encode()).hexdigest()[:8]
ID_COLUMNS = ["match_id", "match_date", "player1_id", "player2_id", "target"]

_CREATE_FEATURES = (
    "CREATE TABLE IF NOT EXISTS features (match_id TEXT PRIMARY KEY, match_date TEXT NOT NULL, "
    "player1_id TEXT, player2_id TEXT, target INTEGER, "
    + ", ".join(f"{c} REAL" for c in FEATURE_COLUMNS) + ")"
)
_CREATE_META = "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"


def connect(path: Path = FEATURE_DB_PATH) -> sqlite3.Connection:
    """Open the cache (creating the file and tables if needed) in WAL mode."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(_CREATE_FEATURES)
    conn.execute(_CREATE_META)
    conn.commit()
    return conn


def row_count(conn: sqlite3.Connection) -> int:
    """Number of cached feature rows."""
    return conn.execute("SELECT COUNT(*) FROM features").fetchone()[0]


def is_schema_current(conn: sqlite3.Connection) -> bool:
    """True if the cache was built with the current FEATURE_COLUMNS."""
    row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    return row is not None and row[0] == SCHEMA_VERSION


def set_schema_version(conn: sqlite3.Connection) -> None:
    """Record that the cache matches the current FEATURE_COLUMNS."""
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)", (SCHEMA_VERSION,))
    conn.commit()


def last_match_date(conn: sqlite3.Connection) -> pd.Timestamp | None:
    """Date of the newest cached match, or None if the cache is empty."""
    value = conn.execute("SELECT MAX(match_date) FROM features").fetchone()[0]
    return None if value is None else pd.Timestamp(value)


def save_features(conn: sqlite3.Connection, features: pd.DataFrame) -> int:
    """Insert feature rows, skipping match_ids that are already cached.

    Args:
        conn: Open cache connection.
        features: Output of ``features.build_features`` (extra columns are ignored).

    Returns:
        Number of rows inserted.
    """
    if features.empty:
        return 0
    columns = [c for c in ID_COLUMNS + FEATURE_COLUMNS if c in features]
    table = features[columns].astype({"match_date": str}).astype(object)
    table = table.where(table.notna(), None)              # NaN -> SQL NULL
    before = row_count(conn)
    conn.executemany(f"INSERT OR IGNORE INTO features ({', '.join(columns)}) "
                     f"VALUES ({', '.join('?' * len(columns))})", table.itertuples(index=False))
    conn.commit()
    inserted = row_count(conn) - before
    logger.info("Cached %d new feature rows (%d already present)", inserted, len(table) - inserted)
    return inserted


def load_features(conn: sqlite3.Connection) -> pd.DataFrame:
    """All cached rows, oldest first, with ``match_date`` as datetime."""
    features = pd.read_sql("SELECT * FROM features ORDER BY match_date", conn)
    features["match_date"] = pd.to_datetime(features["match_date"])
    features[FEATURE_COLUMNS] = features[FEATURE_COLUMNS].astype(float)   # an all-NULL column would be object
    logger.info("Loaded %d cached feature rows", len(features))
    return features


def clear(conn: sqlite3.Connection) -> None:
    """Drop and recreate both tables (a full rebuild must follow)."""
    conn.execute("DROP TABLE IF EXISTS features")
    conn.execute("DROP TABLE IF EXISTS meta")
    conn.execute(_CREATE_FEATURES)
    conn.execute(_CREATE_META)
    conn.commit()
    logger.info("Feature cache cleared")
