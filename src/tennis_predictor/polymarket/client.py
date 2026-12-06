"""Read-only HTTP client for Polymarket's public APIs (no keys, no signing).

Endpoints used (all public, verified 2026-11-15):
- Gamma  GET  /events/keyset?series_id=  market discovery (100 per page, cursor paging; gzip)
- CLOB   POST /books                     order books for many tokens at once
- CLOB   GET  /prices-history            historical price path for one token
- Data   GET  /v2/trades?condition=...   public trades (we keep price/size/side/time only)
"""

import json
import logging
import time
from dataclasses import dataclass
from collections.abc import Iterator
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)

GAMMA_URL = "https://gamma-api.polymarket.com"
CLOB_URL = "https://clob.polymarket.com"
DATA_URL = "https://data-api.polymarket.com"

ATP_SERIES_ID = 10365          # Polymarket "atp" series (tour + Challenger match events)
PAGE_SIZE = 100                # Gamma caps /events pages at 100
BOOKS_BATCH = 50               # tokens per POST /books call
MIN_REQUEST_GAP_S = 0.15       # polite spacing between calls (well under published limits)
MAX_RETRIES = 4

_session = requests.Session()
_session.headers.update({"User-Agent": "tennis-research-recorder/1.0", "Accept-Encoding": "gzip"})
_last_call = 0.0  # monotonic time of the previous request, for MIN_REQUEST_GAP_S spacing


def _request(method: str, url: str, **kwargs: Any) -> Any:
    """Send one request and return the decoded JSON.

    Requests are spaced at least MIN_REQUEST_GAP_S apart. Rate limiting (429), server errors
    and network failures are retried with exponential backoff (1, 2, 4 s).
    """
    global _last_call
    for attempt in range(MAX_RETRIES):
        wait = MIN_REQUEST_GAP_S - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()
        try:
            r = _session.request(method, url, timeout=30, **kwargs)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as exc:
            if attempt == MAX_RETRIES - 1:
                raise
            backoff = 2 ** attempt
            logger.warning("%s %s failed (%s); retry in %ds", method, url.split("?")[0], exc, backoff)
            time.sleep(backoff)
    return None


@dataclass
class MatchMarket:
    """A Polymarket tennis match-winner (moneyline) market.

    A market has two outcome tokens. ``token0`` pays $1 if ``outcome0`` (a player name)
    wins, ``token1`` if ``outcome1`` wins, so their prices sum to about 1.
    ``outcome_prices`` is the raw JSON list from Gamma, e.g. '["0.62", "0.38"]'; a
    resolved market shows '["1", "0"]' or '["0", "1"]', and a walkover '["0.5", "0.5"]'.
    """

    condition_id: str
    event_id: str
    slug: str
    title: str
    tournament: str
    game_start: pd.Timestamp | None
    outcome0: str
    outcome1: str
    token0: str
    token1: str
    outcome_prices: str
    closed: bool
    tick_size: float | None
    min_order_size: float | None
    rewards_max_spread: float | None
    rewards_min_size: float | None
    seconds_delay: float | None
    fees_enabled: bool | None
    volume: float | None
    rules: str

    @property
    def resolved_winner(self) -> int | None:
        """0 or 1 if the market resolved to a player, None if open or 50-50."""
        try:
            p = [float(x) for x in json.loads(self.outcome_prices)]
        except (TypeError, ValueError):
            return None
        if p == [1.0, 0.0]:
            return 0
        if p == [0.0, 1.0]:
            return 1
        return None


def _to_float(x: Any) -> float | None:
    """float(x), or None for missing or non-numeric values."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_match_market(event: dict[str, Any]) -> MatchMarket | None:
    """Extract the moneyline market from a Gamma event, or None if absent/malformed."""
    m = next((x for x in event.get("markets", []) if x.get("sportsMarketType") == "moneyline"), None)
    if m is None:
        return None
    try:
        outcomes = json.loads(m.get("outcomes") or "[]")
        tokens = json.loads(m.get("clobTokenIds") or "[]")
    except ValueError:
        return None
    if len(outcomes) != 2 or len(tokens) != 2:
        return None
    start = m.get("gameStartTime") or event.get("startTime")
    title = event.get("title", "")
    return MatchMarket(
        condition_id=m.get("conditionId", ""),
        event_id=str(event.get("id", "")),
        slug=event.get("slug", ""),
        title=title,
        tournament=title.split(":")[0].strip() if ":" in title else "",
        game_start=pd.to_datetime(start, utc=True) if start else None,
        outcome0=outcomes[0], outcome1=outcomes[1],
        token0=str(tokens[0]), token1=str(tokens[1]),
        outcome_prices=m.get("outcomePrices") or "",
        closed=bool(m.get("closed")),
        tick_size=_to_float(m.get("orderPriceMinTickSize")),
        min_order_size=_to_float(m.get("orderMinSize")),
        rewards_max_spread=_to_float(m.get("rewardsMaxSpread")),
        rewards_min_size=_to_float(m.get("rewardsMinSize")),
        seconds_delay=_to_float(m.get("secondsDelay")),
        fees_enabled=m.get("feesEnabled"),
        volume=_to_float(m.get("volumeNum")),
        rules=m.get("description") or event.get("description") or "",
    )


def iter_events(series_id: int = ATP_SERIES_ID, closed: bool = False, **params: Any) -> Iterator[dict]:
    """Yield every Gamma event in a series, following ``next_cursor`` (offset paging stops at ~2000)."""
    cursor: str | None = None
    while True:
        q = {"series_id": series_id, "closed": str(closed).lower(), "limit": PAGE_SIZE, **params}
        if cursor:
            q["after_cursor"] = cursor
        page = _request("GET", f"{GAMMA_URL}/events/keyset", params=q)
        events = page.get("events", []) if isinstance(page, dict) else []
        yield from events
        cursor = page.get("next_cursor") if isinstance(page, dict) else None
        if not events or not cursor:
            return


def list_match_markets(closed: bool = False, series_id: int = ATP_SERIES_ID, **params: Any) -> list[MatchMarket]:
    """All match-winner markets in a series, open (``closed=False``) or closed."""
    out = []
    for ev in iter_events(series_id=series_id, closed=closed, **params):
        mm = parse_match_market(ev)
        if mm is not None:
            out.append(mm)
    logger.info("Gamma: %d %s match markets in series %d", len(out), "closed" if closed else "open", series_id)
    return out


def get_books(token_ids: list[str]) -> list[dict[str, Any]]:
    """Current order books for many tokens, BOOKS_BATCH per POST /books call."""
    books: list[dict[str, Any]] = []
    for i in range(0, len(token_ids), BOOKS_BATCH):
        chunk = token_ids[i:i + BOOKS_BATCH]
        res = _request("POST", f"{CLOB_URL}/books", json=[{"token_id": t} for t in chunk])
        if isinstance(res, list):
            books.extend(res)
    return books


def get_price_history(token_id: str, start: pd.Timestamp | None = None,
                      end: pd.Timestamp | None = None, fidelity_min: int = 1) -> list[dict[str, float]]:
    """Price path of one token as [{'t': unix seconds, 'p': mid price}, ...].

    Closed markets return an empty history for ``interval=max``; they need an explicit
    ``startTs``/``endTs`` window. Pass ``start``/``end`` for those.
    """
    params: dict[str, Any] = {"market": token_id, "fidelity": fidelity_min}
    if start is not None and end is not None:
        params.update(startTs=int(start.timestamp()), endTs=int(end.timestamp()))
    else:
        params["interval"] = "max"
    res = _request("GET", f"{CLOB_URL}/prices-history", params=params)
    return res.get("history", []) if isinstance(res, dict) else []


def get_trades(condition_ids: list[str], page_size: int = 1000, max_pages: int = 500) -> list[dict[str, Any]]:
    """Public taker fills for up to 20 markets, newest first (Data API v2, cursor paging).

    Each fill is returned once, on its taker side: ``side`` is what the taker did with
    ``token_id``. Only non-identifying fields are kept (no wallet, name or profile).

    Args:
        condition_ids: Up to 20 market condition ids.
        page_size: Rows per page (API max 1000).
        max_pages: Safety cap on pages per call.

    Returns:
        List of dicts with condition_id, token_id, side, price, size, timestamp.
    """
    if len(condition_ids) > 20:
        raise ValueError("Data API accepts at most 20 condition ids per request")
    keep = ("condition_id", "token_id", "side", "price", "size", "timestamp")
    out: list[dict[str, Any]] = []
    cursor: str | None = None
    for _ in range(max_pages):
        params: dict[str, Any] = {"condition": ",".join(condition_ids), "limit": page_size}
        if cursor:
            params["cursor"] = cursor
        res = _request("GET", f"{DATA_URL}/v2/trades", params=params)
        rows = res.get("data", []) if isinstance(res, dict) else []
        out.extend({k: r.get(k) for k in keep} for r in rows)
        cursor = (res.get("pagination") or {}).get("next_cursor") if isinstance(res, dict) else None
        if not rows or not cursor:
            break
    return out
