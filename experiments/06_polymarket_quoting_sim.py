"""Experiment 6: would passive market making before matches have made money?

Replays every closed market's public trades against hypothetical quotes (see
``tennis_predictor.polymarket.simulator`` for the fill and P&L rules) over a grid of
quote widths, pull times and fill assumptions. Totals are in dollars (one share pays $1).

Needs data/polymarket.db with price history and trades (``--pm-backfill --pm-trades``) and
experiments/pm_linked.csv from experiment 5 (for the tour / Challenger split).
Usage: python experiments/06_polymarket_quoting_sim.py
"""

import itertools
import sqlite3

import numpy as np
import pandas as pd

from common import bootstrap_sum_ci
from tennis_predictor.config import POLYMARKET_DB_PATH
from tennis_predictor.polymarket.simulator import SimConfig, config_label, simulate_market, summarize, to_token0_trades

SETTLEMENT = {'["1", "0"]': 1.0, '["0", "1"]': 0.0, '["0.5", "0.5"]': 0.5}  # value of token0
GRID = {"half_spread": [0.005, 0.01, 0.015, 0.02, 0.03], "pull_min": [10.0, 60.0], "fill_mode": ["through", "touch"]}


def load_markets() -> list[dict]:
    """Closed markets with trades and price history, ready for ``simulate_market``."""
    conn = sqlite3.connect(POLYMARKET_DB_PATH, timeout=60)
    markets = pd.read_sql(
        """SELECT m.condition_id, m.game_start, m.outcome_prices, k0.mkey AS key0, k1.mkey AS key1
           FROM markets m JOIN trades_done USING (condition_id)
           JOIN tokens k0 ON k0.token_id = m.token0 JOIN tokens k1 ON k1.token_id = m.token1
           WHERE m.closed = 1""", conn)
    markets["settlement"] = markets["outcome_prices"].map(SETTLEMENT)
    markets = markets.dropna(subset=["settlement", "game_start"])
    start = pd.to_datetime(markets["game_start"], utc=True, format="ISO8601")
    markets["start_ts"] = (start - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)
    try:
        levels = pd.read_csv("experiments/pm_linked.csv", usecols=["condition_id", "is_challenger"])
        markets = markets.merge(levels, on="condition_id", how="left")
    except FileNotFoundError:
        markets["is_challenger"] = np.nan

    trades = pd.read_sql("SELECT mkey, ts, side, price, size FROM trades", conn)
    trades_by_key = dict(tuple(trades.groupby("mkey")))
    history = pd.read_sql("SELECT mkey, t, p FROM price_history", conn).sort_values(["mkey", "t"])
    history_by_key = {k: (g["t"].to_numpy(), g["p"].to_numpy()) for k, g in history.groupby("mkey")}

    out = []
    for m in markets.itertuples():
        parts = [trades_by_key[k] for k in (m.key0, m.key1) if k in trades_by_key]
        if not parts or m.key0 not in history_by_key:
            continue
        times, prices = history_by_key[m.key0]
        out.append({"condition_id": m.condition_id, "trades": to_token0_trades(pd.concat(parts), m.key0),
                    "times": times, "prices": prices, "start_ts": int(m.start_ts),
                    "settlement": float(m.settlement), "is_challenger": m.is_challenger})
    return out


def main() -> None:
    markets = load_markets()
    pre_start = [(m["trades"]["ts"] < m["start_ts"]) for m in markets]
    notional = [float((m["trades"].loc[pre, "price"] * m["trades"].loc[pre, "size"]).sum())
                for m, pre in zip(markets, pre_start)]
    print(f"markets with trades and price history: {len(markets)}")
    print(f"share of trades before the start: median {np.median([p.mean() for p in pre_start]):.2f}; "
          f"pre-start notional per market: median ${np.median(notional):,.0f}, p90 ${np.percentile(notional, 90):,.0f}")

    rows, by_level = [], None
    for half_spread, pull_min, fill_mode in itertools.product(*GRID.values()):
        cfg = SimConfig(half_spread=half_spread, pull_min=pull_min, fill_mode=fill_mode)
        per_market = pd.DataFrame([
            {"condition_id": m["condition_id"], "is_challenger": m["is_challenger"], **s}
            for m in markets
            if (s := summarize(simulate_market(m["trades"], m["times"], m["prices"], m["start_ts"],
                                               m["settlement"], cfg)))["fills"]])
        if per_market.empty:
            continue
        totals = per_market.drop(columns=["condition_id", "is_challenger"]).sum()
        tour = per_market[per_market["is_challenger"] == False]  # noqa: E712 - NaN (unlinked) is excluded
        net_low, net_high = bootstrap_sum_ci(per_market["net_settle"])
        tour_low, tour_high = bootstrap_sum_ci(tour["net_settle"])
        rows.append({"config": config_label(cfg), "half_spread": half_spread, "pull_min": pull_min,
                     "fill_mode": fill_mode, "markets_filled": len(per_market), **totals.to_dict(),
                     "net_ci_lo": net_low, "net_ci_hi": net_high,
                     "net_bps_notional": 1e4 * totals["net_settle"] / max(totals["notional"], 1e-9),
                     "tour_markets": len(tour), "tour_notional": tour["notional"].sum(),
                     "tour_markout_600s": tour["markout_600s"].sum(), "tour_net": tour["net_settle"].sum(),
                     "tour_ci_lo": tour_low, "tour_ci_hi": tour_high})
        if (half_spread, pull_min, fill_mode) == (0.01, 10.0, "through"):
            by_level = per_market

    results = pd.DataFrame(rows)
    if results.empty:
        print("No simulated fills in any configuration.")
        return
    results.to_csv("experiments/pm_sim_results.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n=== Totals per configuration ===")
    print(results[["config", "markets_filled", "fills", "notional", "edge_at_fill", "markout_60s", "markout_600s",
                   "markout_pull", "settle", "rebate", "net_settle", "net_ci_lo", "net_ci_hi", "net_bps_notional"]]
          .round(1).to_string(index=False))
    print("\n=== Tour-level markets only ===")
    print(results[["config", "tour_markets", "tour_notional", "tour_markout_600s", "tour_net", "tour_ci_lo",
                   "tour_ci_hi"]].round(1).to_string(index=False))
    if by_level is not None:
        print("\n=== h = 1 cent, pull 10 min, through fills: by level ===")
        level = by_level["is_challenger"].map({True: "Challenger", False: "tour"}).fillna("unlinked")
        print(by_level.groupby(level)[["fills", "notional", "edge_at_fill", "markout_600s", "settle", "rebate",
                                       "net_settle"]].sum().round(1).to_string())


if __name__ == "__main__":
    main()
