"""SQLite storage for recorded Polymarket data (``data/polymarket.db``).

Tables:
    markets         one row per match market (MatchMarket fields + mapped TML player IDs)
    tokens          token_id (a 77-digit string) -> small integer ``mkey`` used by the tables below
    book_snapshots  order book of token0 at a time: best bid/ask and the top BOOK_LEVELS per side
    price_history   1-minute mid-price path of token0 (t = unix seconds, p = price)
    trades          public taker fills: side +1 = taker bought the token, -1 = taker sold it
    trades_done     markets whose trades have been fetched, so a backfill can resume

Only token0 is stored because token1's book is its mirror image (a bid for token1 at p is an
ask for token0 at 1 - p). Unchanged books are skipped to keep the file small.
"""

import json
import logging
import sqlite3
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from tennis_predictor.config import POLYMARKET_DB_PATH
from tennis_predictor.polymarket.client import MatchMarket

logger = logging.getLogger(__name__)

BOOK_LEVELS = 10  # price levels kept per side in each snapshot

_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS markets (
        condition_id TEXT PRIMARY KEY, event_id TEXT, slug TEXT, title TEXT, tournament TEXT,
        game_start TEXT, outcome0 TEXT, outcome1 TEXT, token0 TEXT, token1 TEXT,
        outcome_prices TEXT, closed INTEGER, tick_size REAL, min_order_size REAL,
        rewards_max_spread REAL, rewards_min_size REAL, seconds_delay REAL, fees_enabled INTEGER,
        volume REAL, rules TEXT, player0_id TEXT, player1_id TEXT,
        first_seen TEXT, last_seen TEXT)""",
    "CREATE TABLE IF NOT EXISTS tokens (mkey INTEGER PRIMARY KEY, token_id TEXT NOT NULL UNIQUE)",
    """CREATE TABLE IF NOT EXISTS book_snapshots (
        mkey INTEGER NOT NULL, ts INTEGER NOT NULL,
        best_bid REAL, best_ask REAL, bid_size REAL, ask_size REAL,
        bids TEXT, asks TEXT, PRIMARY KEY (mkey, ts)) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS price_history (
        mkey INTEGER NOT NULL, t INTEGER NOT NULL, p REAL, PRIMARY KEY (mkey, t)) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS trades (
        mkey INTEGER NOT NULL, ts INTEGER NOT NULL, side INTEGER NOT NULL,
        price REAL NOT NULL, size REAL NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS ix_trades ON trades (mkey, ts)",
    "CREATE TABLE IF NOT EXISTS trades_done (condition_id TEXT PRIMARY KEY, n INTEGER, fetched_at TEXT)",
]

# mkey -> (bids JSON, asks JSON) of the last stored snapshot, for skipping unchanged books.
_last_book: dict[int, tuple[str, str]] = {}


def connect(path: Path = POLYMARKET_DB_PATH) -> sqlite3.Connection:
    """Open the database (WAL mode; 60 s busy timeout so the recorder and a backfill can share it)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    for statement in _SCHEMA:
        conn.execute(statement)
    conn.commit()
    return conn


def upsert_markets(conn: sqlite3.Connection, markets: Iterable[MatchMarket],
                   player_ids: dict[str, tuple[str | None, str | None]] | None = None) -> int:
    """Insert new markets and refresh existing ones.

    Args:
        conn: Open connection.
        markets: Markets to store.
        player_ids: condition_id -> (TML id of outcome0, TML id of outcome1), if mapped.

    Returns:
        Number of markets written.
    """
    now = pd.Timestamp.now(tz="UTC").isoformat()
    player_ids = player_ids or {}
    count = 0
    for market in markets:
        row = asdict(market)
        row["game_start"] = market.game_start.isoformat() if market.game_start is not None else None
        row["closed"] = int(market.closed)
        row["fees_enabled"] = None if market.fees_enabled is None else int(bool(market.fees_enabled))
        row["player0_id"], row["player1_id"] = player_ids.get(market.condition_id, (None, None))
        columns = list(row) + ["first_seen", "last_seen"]
        updates = ", ".join(f"{c}=excluded.{c}" for c in row if c != "condition_id")
        conn.execute(
            f"INSERT INTO markets ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))}) "
            f"ON CONFLICT(condition_id) DO UPDATE SET {updates}, last_seen=excluded.last_seen",
            [*row.values(), now, now])
        count += 1
    conn.commit()
    return count


def token_key(conn: sqlite3.Connection, token_id: str) -> int:
    """Integer key (``mkey``) for a token ID, created on first use."""
    conn.execute("INSERT OR IGNORE INTO tokens (token_id) VALUES (?)", (token_id,))
    return conn.execute("SELECT mkey FROM tokens WHERE token_id = ?", (token_id,)).fetchone()[0]


def _top_levels(orders: list[dict[str, Any]], highest_first: bool) -> list[list[float]]:
    """The best BOOK_LEVELS [price, size] pairs of one side of a book."""
    levels = sorted(((float(o["price"]), float(o["size"])) for o in orders), reverse=highest_first)
    return [list(level) for level in levels[:BOOK_LEVELS]]


def save_books(conn: sqlite3.Connection, books: list[dict[str, Any]], ts: int) -> int:
    """Store book snapshots taken at ``ts``, skipping books unchanged since the last snapshot.

    Args:
        conn: Open connection.
        books: CLOB book objects for token0 of each market.
        ts: Snapshot time in unix seconds.

    Returns:
        Number of snapshots written.
    """
    rows = []
    for book in books:
        key = token_key(conn, str(book.get("asset_id")))
        bids = _top_levels(book.get("bids", []), highest_first=True)
        asks = _top_levels(book.get("asks", []), highest_first=False)
        bids_json = json.dumps(bids, separators=(",", ":"))
        asks_json = json.dumps(asks, separators=(",", ":"))
        if _last_book.get(key) == (bids_json, asks_json):
            continue
        _last_book[key] = (bids_json, asks_json)
        best_bid = bids[0] if bids else (None, None)
        best_ask = asks[0] if asks else (None, None)
        rows.append((key, ts, best_bid[0], best_ask[0], best_bid[1], best_ask[1], bids_json, asks_json))
    conn.executemany("INSERT OR IGNORE INTO book_snapshots VALUES (?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    return len(rows)


def save_price_history(conn: sqlite3.Connection, token_id: str, history: list[dict[str, float]]) -> int:
    """Store a price path from ``client.get_price_history``; returns the number of points."""
    key = token_key(conn, token_id)
    conn.executemany("INSERT OR IGNORE INTO price_history VALUES (?,?,?)",
                     [(key, int(point["t"]), float(point["p"])) for point in history])
    conn.commit()
    return len(history)


def save_trades(conn: sqlite3.Connection, trades: list[dict[str, Any]], condition_ids: list[str]) -> int:
    """Replace the stored trades of these markets and mark them as fetched.

    Args:
        conn: Open connection.
        trades: Output of ``client.get_trades`` for ``condition_ids``.
        condition_ids: The markets the trades belong to.

    Returns:
        Number of trades stored.
    """
    keys = [r[0] for cid in condition_ids for r in conn.execute(
        "SELECT k.mkey FROM markets m JOIN tokens k ON k.token_id IN (m.token0, m.token1) "
        "WHERE m.condition_id = ?", (cid,))]
    if keys:
        conn.execute(f"DELETE FROM trades WHERE mkey IN ({','.join('?' * len(keys))})", keys)
    rows = [(token_key(conn, str(t["token_id"])), int(t["timestamp"]), 1 if t["side"] == "BUY" else -1,
             float(t["price"]), float(t["size"])) for t in trades if t.get("token_id")]
    conn.executemany("INSERT INTO trades VALUES (?,?,?,?,?)", rows)
    per_market = pd.Series([t.get("condition_id") for t in trades]).value_counts().to_dict() if trades else {}
    now = pd.Timestamp.now(tz="UTC").isoformat()
    conn.executemany("INSERT OR REPLACE INTO trades_done VALUES (?,?,?)",
                     [(cid, int(per_market.get(cid, 0)), now) for cid in condition_ids])
    conn.commit()
    return len(rows)
