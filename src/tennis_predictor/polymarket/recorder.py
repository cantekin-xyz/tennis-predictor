"""Collect Polymarket ATP match data (read-only: no orders, keys or wallets).

- ``record``    snapshots the order books of markets starting soon, every few seconds.
- ``backfill``  stores closed markets with their price history and, optionally, public trades.
"""

import logging
import sqlite3
import time
from pathlib import Path

import pandas as pd

from tennis_predictor.config import POLYMARKET_DB_PATH
from tennis_predictor.polymarket import client, store
from tennis_predictor.polymarket.client import MatchMarket
from tennis_predictor.polymarket.mapping import PlayerIndex

logger = logging.getLogger(__name__)

DISCOVERY_INTERVAL_S = 600     # refresh the list of open markets every 10 minutes
HOURS_AHEAD = 48               # record markets starting within this many hours
MINUTES_AFTER_START = 30       # keep recording this long after the scheduled start
HISTORY_DAYS_BEFORE = 3        # price-history window for closed markets: start - 3 days ...
HISTORY_HOURS_AFTER = 6        # ... to start + 6 hours
TRADES_BATCH = 20              # the Data API accepts at most 20 markets per request


def _map_players(markets: list[MatchMarket], index: PlayerIndex | None) -> dict[str, tuple]:
    """condition_id -> (player0_id, player1_id) for each market, if an index is given."""
    if index is None:
        return {}
    return {m.condition_id: index.map_pair(m.outcome0, m.outcome1, m.game_start, m.title) for m in markets}


def upcoming_markets(markets: list[MatchMarket], now: pd.Timestamp, hours_ahead: float) -> list[MatchMarket]:
    """Unresolved markets scheduled between MINUTES_AFTER_START ago and ``hours_ahead`` from now."""
    earliest = now - pd.Timedelta(minutes=MINUTES_AFTER_START)
    latest = now + pd.Timedelta(hours=hours_ahead)
    return [m for m in markets
            if m.game_start is not None and m.resolved_winner is None and m.outcome_prices != '["0.5", "0.5"]'
            and earliest <= m.game_start <= latest]


def record(interval_s: int = 30, hours_ahead: float = HOURS_AHEAD, duration_min: float | None = None,
           index: PlayerIndex | None = None, db_path: Path = POLYMARKET_DB_PATH) -> None:
    """Snapshot order books of upcoming markets until stopped with Ctrl+C.

    Args:
        interval_s: Seconds between snapshots.
        hours_ahead: Only record markets starting within this horizon.
        duration_min: Stop after this many minutes (None: run until interrupted).
        index: Optional PlayerIndex for tagging markets with TML player IDs.
        db_path: Database to write to.
    """
    conn = store.connect(db_path)
    started = time.monotonic()
    last_discovery = float("-inf")
    markets: list[MatchMarket] = []
    active: list[MatchMarket] = []
    snapshots = 0
    logger.info("Recording every %ds, horizon %.0fh -> %s", interval_s, hours_ahead, db_path)
    try:
        while duration_min is None or time.monotonic() - started < duration_min * 60:
            loop_start = time.monotonic()
            now = pd.Timestamp.now(tz="UTC")
            if loop_start - last_discovery >= DISCOVERY_INTERVAL_S:
                try:
                    markets = client.list_match_markets(closed=False)
                    store.upsert_markets(conn, markets, _map_players(markets, index))
                    last_discovery = loop_start
                except Exception as exc:  # noqa: BLE001 - keep recording with the old list
                    logger.warning("Market discovery failed: %s", exc)
                    markets = active
            active = upcoming_markets(markets, now, hours_ahead)
            if active:
                try:
                    books = client.get_books([m.token0 for m in active])
                    snapshots += store.save_books(conn, books, int(now.timestamp()))
                except Exception as exc:  # noqa: BLE001 - skip this snapshot, try again next loop
                    logger.warning("Book fetch failed: %s", exc)
            logger.info("%s: %d active markets, %d snapshots", now.strftime("%H:%M:%S"), len(active), snapshots)
            time.sleep(max(0.0, interval_s - (time.monotonic() - loop_start)))
    except KeyboardInterrupt:
        logger.info("Recorder stopped.")
    finally:
        conn.close()


def backfill(index: PlayerIndex | None = None, with_trades: bool = False,
             db_path: Path = POLYMARKET_DB_PATH) -> None:
    """Store every closed ATP match market with its price history around the start time.

    Markets that already have price history are skipped, so the backfill can be rerun.

    Args:
        index: Optional PlayerIndex for tagging markets with TML player IDs.
        with_trades: Also fetch public trades (slow: about 12k markets).
        db_path: Database to write to.
    """
    conn = store.connect(db_path)
    markets = client.list_match_markets(closed=True)
    store.upsert_markets(conn, markets, _map_players(markets, index))
    done = {r[0] for r in conn.execute("SELECT DISTINCT k.token_id FROM price_history p JOIN tokens k USING (mkey)")}
    todo = [m for m in markets if m.token0 not in done and m.game_start is not None]
    logger.info("%d closed markets, %d need price history", len(markets), len(todo))
    for i, market in enumerate(todo, 1):
        try:
            history = client.get_price_history(
                market.token0, start=market.game_start - pd.Timedelta(days=HISTORY_DAYS_BEFORE),
                end=market.game_start + pd.Timedelta(hours=HISTORY_HOURS_AFTER))
            store.save_price_history(conn, market.token0, history)
        except Exception as exc:  # noqa: BLE001 - one bad market should not stop the backfill
            logger.warning("Price history failed for %s: %s", market.slug, exc)
        if i % 200 == 0:
            logger.info("  price history %d / %d", i, len(todo))
    if with_trades:
        backfill_trades(conn, markets)
    conn.close()


def backfill_trades(conn: sqlite3.Connection, markets: list[MatchMarket]) -> None:
    """Fetch public trades for markets not fetched yet, TRADES_BATCH markets per request."""
    done = {r[0] for r in conn.execute("SELECT condition_id FROM trades_done")}
    todo = [m.condition_id for m in markets if m.condition_id not in done]
    logger.info("Trades: %d markets to fetch", len(todo))
    for start in range(0, len(todo), TRADES_BATCH):
        batch = todo[start:start + TRADES_BATCH]
        try:
            store.save_trades(conn, client.get_trades(batch), batch)
        except Exception as exc:  # noqa: BLE001 - retried on the next run
            logger.warning("Trades batch at %d failed: %s", start, exc)
        if (start // TRADES_BATCH) % 25 == 0:
            logger.info("  trades %d / %d markets", start + len(batch), len(todo))
