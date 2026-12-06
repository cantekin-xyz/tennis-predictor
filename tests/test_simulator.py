"""Synthetic checks for the Phase-2 quoting simulator."""

import numpy as np
import pandas as pd
import pytest

from tennis_predictor.polymarket.simulator import SimConfig, simulate_market, summarize, to_token0_trades

START = 100_000
CFG = SimConfig(half_spread=0.01, size=50, max_inventory=100, skew_per_share=0.0,
                window_h=1, pull_min=10, fv_lag_s=60, tick=0.001)


def _hist(p: float = 0.60) -> tuple:
    t = np.arange(START - 7200, START + 3600, 60)
    return t, np.full(len(t), p)


def _trades(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["ts", "side", "price", "size"])


def test_token1_trades_are_mirrored() -> None:
    raw = pd.DataFrame({"mkey": [7, 8], "ts": [2, 1], "side": [1, 1], "price": [0.3, 0.6], "size": [5, 5]})
    t0 = to_token0_trades(raw, token0_key=7)
    assert list(t0["ts"]) == [1, 2]
    row = t0.iloc[0]                       # token1 BUY at 0.6 == token0 SELL at 0.4
    assert row["side"] == -1 and row["price"] == pytest.approx(0.4)


def test_through_fill_only_when_price_strictly_beyond_quote() -> None:
    t, p = _hist(0.60)                     # bid = 0.590, ask = 0.610
    tr = _trades([
        [START - 3000, -1, 0.590, 20],     # at our bid: no fill in "through" mode
        [START - 2900, -1, 0.580, 20],     # through our bid: buy 20 @ 0.590
        [START - 2800, +1, 0.615, 30],     # through our ask: sell 30 @ 0.610
        [START - 300, -1, 0.500, 50],      # after pull time: ignored
    ])
    f = simulate_market(tr, t, p, START, y=1.0, cfg=CFG)
    assert list(f["side"]) == [1, -1]
    assert list(f["qty"]) == [20, 30]
    assert f["price"].tolist() == pytest.approx([0.590, 0.610])
    s = summarize(f)
    assert s["edge_at_fill"] == pytest.approx(0.01 * 20 + 0.01 * 30)
    # held to settlement with y=1: +20*(1-0.59) - 30*(1-0.61)
    assert s["settle"] == pytest.approx(20 * 0.41 - 30 * 0.39)


def test_touch_mode_fills_at_quote() -> None:
    t, p = _hist(0.60)
    tr = _trades([[START - 3000, -1, 0.590, 20]])
    assert simulate_market(tr, t, p, START, 1.0, CFG).empty
    touch = SimConfig(**{**CFG.__dict__, "fill_mode": "touch"})
    assert len(simulate_market(tr, t, p, START, 1.0, touch)) == 1


def test_inventory_cap_and_band() -> None:
    t, p = _hist(0.60)
    tr = _trades([[START - 3000 + i, -1, 0.5, 50] for i in range(5)])
    f = simulate_market(tr, t, p, START, 0.0, CFG)
    assert f["qty"].sum() == 100           # capped at max_inventory
    t2, p2 = _hist(0.95)                   # outside the 0.10-0.90 band: no quotes
    assert simulate_market(tr, t2, p2, START, 0.0, CFG).empty


def test_fair_value_has_no_lookahead() -> None:
    t = np.array([START - 4000, START - 2950])
    p = np.array([0.60, 0.30])             # price drops 50 s before the trade
    tr = _trades([[START - 2900, -1, 0.58, 10]])
    f = simulate_market(tr, t, p, START, 0.0, CFG)
    assert f["fv"].iloc[0] == pytest.approx(0.60)   # lagged 60 s: still the old price
    assert f["markout_60s"].iloc[0] == pytest.approx((0.30 - 0.59) * 10)
