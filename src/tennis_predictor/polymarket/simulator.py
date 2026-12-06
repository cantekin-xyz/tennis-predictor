"""Replay a passive market-making strategy against real Polymarket trades.

The question: if we had quoted a bid and an ask around a fair value before each match,
which real trades would have filled us, and would those fills have made money?

Everything is in token0 terms: a probability-like price in (0, 1) that outcome0 wins.
Token1 fills are converted: taker BUY token1 at p == taker SELL token0 at 1 - p.

Model (deliberately conservative):
- Fair value fv(t) is the last Polymarket price at least ``fv_lag_s`` before t
  (no look-ahead; it also stands in for our own reaction latency).
- We quote bid = fv - h - skew*q and ask = fv + h - skew*q, rounded away from fv to the tick.
  We only quote while ``window_h`` hours to ``pull_min`` minutes before the scheduled start,
  and only when ``fv_band[0] <= fv <= fv_band[1]``.
- A public taker fill fills us only if it printed strictly *through* our price ("through"),
  which means we would have been ahead of it at a better price. "touch" (>=) is an
  optimistic bound. Fill size = min(quote size, trade size, remaining inventory room).
- After a fill the quote is assumed refreshed for the next trade.

Per-fill accounting (side = +1 we bought token0, -1 we sold):
- edge_at_fill  = side * (fv_at_fill - price) * qty          (spread captured vs fair value)
- markout_<h>   = side * (fv(t + h) - price) * qty           (after adverse selection)
- settle        = side * (y - price) * qty                   (held to resolution; y in {0, 0.5, 1})
- rebate        = REBATE_SHARE * TAKER_FEE * price * (1 - price) * qty
Liquidity rewards are NOT modelled (they are upside on top of these numbers).
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TAKER_FEE = 0.05      # sports fee rate: fee = rate * p * (1 - p) * shares
REBATE_SHARE = 0.15   # makers receive this share of taker fees on their fills
MARKOUT_S = (60, 600)


@dataclass(frozen=True)
class SimConfig:
    """One quoting strategy. ``fv`` is the fair value: the lagged Polymarket mid price."""

    half_spread: float = 0.01        # quote distance from fair value (probability units)
    size: float = 50.0               # shares per quote (rewards minimum on ATP markets)
    max_inventory: float = 250.0     # |net token0 shares| cap
    skew_per_share: float = 0.00002  # reservation shift per share of inventory
    window_h: float = 24.0           # start quoting this long before scheduled start
    pull_min: float = 10.0           # stop quoting this long before scheduled start
    fv_lag_s: int = 60               # fair value uses prices at least this old
    fv_band: tuple[float, float] = (0.10, 0.90)
    tick: float = 0.001
    fill_mode: str = "through"       # "through" (strict) or "touch" (optimistic)


def to_token0_trades(trades: pd.DataFrame, token0_key: int) -> pd.DataFrame:
    """Express taker fills of both tokens as taker trades on token0.

    Args:
        trades: Columns mkey, ts, side (+1 taker BUY, -1 taker SELL), price, size.
        token0_key: mkey of token0; any other mkey is treated as token1.

    Returns:
        DataFrame sorted by ts with columns ts, side, price, size in token0 terms.
    """
    t = trades.copy()
    is1 = t["mkey"] != token0_key
    t.loc[is1, "price"] = 1.0 - t.loc[is1, "price"]
    t.loc[is1, "side"] = -t.loc[is1, "side"]
    return t[["ts", "side", "price", "size"]].sort_values("ts", kind="mergesort").reset_index(drop=True)


def _fv_lookup(hist_t: np.ndarray, hist_p: np.ndarray, when: np.ndarray) -> np.ndarray:
    """Last price at or before each time in ``when`` (NaN if none)."""
    idx = np.searchsorted(hist_t, when, side="right") - 1
    out = np.full(len(when), np.nan)
    ok = idx >= 0
    out[ok] = hist_p[idx[ok]]
    return out


def simulate_market(trades0: pd.DataFrame, hist_t: np.ndarray, hist_p: np.ndarray,
                    start_ts: int, y: float, cfg: SimConfig) -> pd.DataFrame:
    """Replay one market. Returns one row per simulated fill (possibly empty).

    Args:
        trades0: Output of to_token0_trades (ts, side, price, size), sorted by ts.
        hist_t: Sorted unix seconds of the token0 price history.
        hist_p: Prices aligned with hist_t.
        start_ts: Scheduled start, unix seconds.
        y: Settlement value of token0 (1, 0 or 0.5).
        cfg: Strategy configuration.
    """
    lo_t = start_ts - cfg.window_h * 3600
    hi_t = start_ts - cfg.pull_min * 60
    tr = trades0[(trades0["ts"] >= lo_t) & (trades0["ts"] < hi_t)]
    if tr.empty or len(hist_t) == 0:
        return pd.DataFrame()
    ts = tr["ts"].to_numpy()
    fv = _fv_lookup(hist_t, hist_p, ts - cfg.fv_lag_s)
    q = 0.0
    rows = []
    through = cfg.fill_mode == "through"
    for t, side, p, sz, f in zip(ts, tr["side"].to_numpy(), tr["price"].to_numpy(),
                                 tr["size"].to_numpy(), fv):
        if np.isnan(f) or not (cfg.fv_band[0] <= f <= cfg.fv_band[1]):
            continue
        r = f - cfg.skew_per_share * q
        bid = np.floor((r - cfg.half_spread) / cfg.tick + 1e-9) * cfg.tick
        ask = np.ceil((r + cfg.half_spread) / cfg.tick - 1e-9) * cfg.tick
        if side < 0:   # taker sells token0 -> may hit our bid
            hit = bid > p if through else bid >= p
            room = cfg.max_inventory - q
            if hit and room > 0 and bid > 0:
                qty = min(cfg.size, sz, room)
                q += qty
                rows.append((t, 1, bid, qty, f))
        else:          # taker buys token0 -> may lift our ask
            hit = ask < p if through else ask <= p
            room = cfg.max_inventory + q
            if hit and room > 0 and ask < 1:
                qty = min(cfg.size, sz, room)
                q -= qty
                rows.append((t, -1, ask, qty, f))
    if not rows:
        return pd.DataFrame()
    f = pd.DataFrame(rows, columns=["ts", "side", "price", "qty", "fv"])
    s, px, qty = f["side"].to_numpy(), f["price"].to_numpy(), f["qty"].to_numpy()
    f["edge_at_fill"] = s * (f["fv"].to_numpy() - px) * qty
    for h in MARKOUT_S:
        fv_h = _fv_lookup(hist_t, hist_p, f["ts"].to_numpy() + h)
        f[f"markout_{h}s"] = s * (fv_h - px) * qty
    fv_pull = _fv_lookup(hist_t, hist_p, np.array([hi_t]))[0]
    f["markout_pull"] = s * (fv_pull - px) * qty
    f["settle"] = s * (y - px) * qty
    f["rebate"] = REBATE_SHARE * TAKER_FEE * px * (1 - px) * qty
    f["inventory_after"] = np.cumsum(s * qty)
    return f


def summarize(fills: pd.DataFrame) -> dict[str, float]:
    """Aggregate per-fill P&L columns (dollars; 1 share pays $1)."""
    if fills.empty:
        return {"fills": 0, "shares": 0.0, "notional": 0.0}
    out = {"fills": int(len(fills)), "shares": float(fills["qty"].sum()),
           "notional": float((fills["price"] * fills["qty"]).sum())}
    for c in ["edge_at_fill", *(f"markout_{h}s" for h in MARKOUT_S), "markout_pull", "settle", "rebate"]:
        out[c] = float(fills[c].sum(skipna=True))
    out["net_settle"] = out["settle"] + out["rebate"]
    return out


def config_label(cfg: SimConfig) -> str:
    """Short human-readable description of a configuration."""
    d = asdict(cfg)
    return (f"h={d['half_spread']:.3f} pull={d['pull_min']:.0f}m win={d['window_h']:.0f}h "
            f"lag={d['fv_lag_s']}s {d['fill_mode']}")
