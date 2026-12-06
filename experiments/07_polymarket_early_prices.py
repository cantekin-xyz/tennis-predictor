"""Experiment 7 (pre-registered): can a taker profit from Polymarket prices 6-24 h before the start?

The pass criteria were written in FINDINGS.md ("Early-price test") before this script ran.
Markets are split at the median start date: the first half chooses the lead time and the
entry threshold, the second half is scored once.

    Test A  is the early price less accurate than the price 5 minutes before the start?
    Test B  does adding the model to the early price help (logistic stack, fitted on half 1)?
    Test C  buy when the stack's probability beats the entry cost by at least k; measure
            closing-line value (the price 5 minutes before the start minus our entry price)
            and profit at settlement, both per $1 share after half the spread and the taker fee.

Needs experiments/pm_linked.csv (experiment 5) and data/polymarket.db.
Usage: python experiments/07_polymarket_early_prices.py
"""

import sqlite3

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import PRICE_EPS, bootstrap_ci, logit, row_log_loss, scores
from tennis_predictor.config import POLYMARKET_DB_PATH

TAKER_FEE = 0.05                                        # fee per share = TAKER_FEE * p * (1 - p)
LEADS_H = [24, 12, 6]
HALF_SPREAD = {24: 0.025, 12: 0.025, 6: 0.010}          # half the median recorded spread at each lead
HALF_SPREAD_P75 = {24: 0.045, 12: 0.045, 6: 0.015}      # sensitivity check only
THRESHOLDS = [0.01, 0.02, 0.03, 0.05]
MIN_BETS_TO_SELECT = 100
PASS_MIN_BETS = 200


def load_markets() -> pd.DataFrame:
    """Linked markets with the Polymarket price at each lead time, oldest first."""
    markets = pd.read_csv("experiments/pm_linked.csv", dtype={"token0": str})
    markets = markets[markets["y"].isin([0, 1])].dropna(subset=["model", "pm_5"])
    conn = sqlite3.connect(POLYMARKET_DB_PATH, timeout=60)
    keys = pd.read_sql("SELECT mkey, token_id FROM tokens", conn).astype({"token_id": str})
    markets = markets.merge(keys, left_on="token0", right_on="token_id")
    markets["start"] = pd.to_datetime(markets["game_start"], utc=True, format="ISO8601")
    start_ts = ((markets["start"] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
    history = pd.read_sql("SELECT mkey, t, p FROM price_history", conn)
    history = history[history["mkey"].isin(markets["mkey"])].sort_values(["mkey", "t"])
    by_key = {k: (g["t"].to_numpy(), g["p"].to_numpy()) for k, g in history.groupby("mkey")}
    for lead in LEADS_H:
        prices = []
        for key, start in zip(markets["mkey"], start_ts):
            times, values = by_key.get(key, (np.array([]), np.array([])))
            i = np.searchsorted(times, start - lead * 3600, side="right") - 1
            prices.append(values[i] if i >= 0 else np.nan)
        markets[f"pm_{lead}h"] = prices
    return markets.sort_values("start").reset_index(drop=True)


def stack_features(rows: pd.DataFrame, lead: int) -> np.ndarray:
    """[logit(early price), logit(model)] for the stacking regression."""
    return np.c_[logit(rows[f"pm_{lead}h"].to_numpy(), PRICE_EPS), logit(rows["model"].to_numpy(), PRICE_EPS)]


def taker_bets(rows: pd.DataFrame, fair: np.ndarray, lead: int, threshold: float, half_spread: dict) -> pd.DataFrame:
    """Bets at lead ``lead`` where ``fair`` beats the cost of entry by at least ``threshold``.

    Buying token0 costs early price + half spread + fee; buying token1 is the mirror image.
    Returns per-bet closing-line value and settlement profit (per share), the side, and the level.
    """
    price = rows[f"pm_{lead}h"].to_numpy()
    close, outcome = rows["pm_5"].to_numpy(), rows["y"].to_numpy()
    fee = TAKER_FEE * price * (1 - price)
    ask, bid = price + half_spread[lead], price - half_spread[lead]
    buy0 = fair - (ask + fee) >= threshold
    buy1 = ((bid - fee) - fair >= threshold) & ~buy0
    clv = np.where(buy0, close - ask - fee, bid - close - fee)
    profit = np.where(buy0, outcome - ask - fee, bid - outcome - fee)
    taken = buy0 | buy1
    return pd.DataFrame({"clv": clv[taken], "profit": profit[taken], "buy0": buy0[taken],
                         "is_challenger": rows["is_challenger"].to_numpy()[taken]})


def main() -> None:
    markets = load_markets()
    split = markets["start"].iloc[len(markets) // 2]
    first, second = markets[markets["start"] < split], markets[markets["start"] >= split]
    print(f"linked markets: {len(markets)}; split at {split.date()}: {len(first)} / {len(second)}")

    print("\n=== Test A: early price vs the price 5 minutes before the start ===")
    for lead in LEADS_H:
        rows = markets.dropna(subset=[f"pm_{lead}h"])
        y = rows["y"].to_numpy()
        diff = row_log_loss(y, rows[f"pm_{lead}h"].to_numpy(), PRICE_EPS) - row_log_loss(y, rows["pm_5"].to_numpy(), PRICE_EPS)
        low, high = bootstrap_ci(diff)
        print(f"T-{lead:>2}h n={len(rows):>5}  log loss early {scores(y, rows[f'pm_{lead}h'], PRICE_EPS)['log_loss']:.4f}"
              f"  close {scores(y, rows['pm_5'], PRICE_EPS)['log_loss']:.4f}  diff {diff.mean():+.4f} "
              f"[{low:+.4f}, {high:+.4f}]  median move {(rows['pm_5'] - rows[f'pm_{lead}h']).abs().median():.3f}")

    print("\n=== Test B: stack fitted on the first half, scored on the second ===")
    stacks = {}
    for lead in LEADS_H:
        fit_rows, test_rows = first.dropna(subset=[f"pm_{lead}h"]), second.dropna(subset=[f"pm_{lead}h"])
        stacks[lead] = LogisticRegression(C=1e6).fit(stack_features(fit_rows, lead), fit_rows["y"])
        y = test_rows["y"].to_numpy()
        stacked = stacks[lead].predict_proba(stack_features(test_rows, lead))[:, 1]
        print(f"T-{lead:>2}h weights: price {stacks[lead].coef_[0][0]:.3f}, model {stacks[lead].coef_[0][1]:.3f} | "
              f"log loss early {scores(y, test_rows[f'pm_{lead}h'], PRICE_EPS)['log_loss']:.4f}  "
              f"stack {scores(y, stacked, PRICE_EPS)['log_loss']:.4f}  close {scores(y, test_rows['pm_5'], PRICE_EPS)['log_loss']:.4f}")

    def bets(part: pd.DataFrame, lead: int, threshold: float, half_spread: dict) -> pd.DataFrame:
        rows = part.dropna(subset=[f"pm_{lead}h"])
        return taker_bets(rows, stacks[lead].predict_proba(stack_features(rows, lead))[:, 1], lead, threshold, half_spread)

    print("\n=== Test C: choosing lead and threshold on the first half ===")
    grid = []
    for lead in LEADS_H:
        for k in THRESHOLDS:
            b = bets(first, lead, k, HALF_SPREAD)
            grid.append({"lead_h": lead, "threshold": k, "n": len(b), "clv": b["clv"].mean(), "profit": b["profit"].mean()})
    grid = pd.DataFrame(grid)
    print(grid.round(4).to_string(index=False))
    eligible = grid[grid["n"] >= MIN_BETS_TO_SELECT]
    if eligible.empty:
        print("\nPRE-REGISTERED RESULT: FAIL (no setting with enough bets)")
        return
    chosen = eligible.loc[eligible["clv"].idxmax()]
    lead, threshold = int(chosen["lead_h"]), float(chosen["threshold"])
    print(f"chosen: {lead} h before the start, threshold {threshold}")

    print("\n=== Test C: one score on the second half ===")
    passed = False
    for label, half_spread in [("pre-registered spread", HALF_SPREAD), ("p75 spread (sensitivity)", HALF_SPREAD_P75)]:
        result = bets(second, lead, threshold, half_spread)
        clv_low, clv_high = bootstrap_ci(result["clv"])
        profit_low, profit_high = bootstrap_ci(result["profit"])
        print(f"{label}: n={len(result)}  CLV {result['clv'].mean():+.4f} [{clv_low:+.4f}, {clv_high:+.4f}]  "
              f"profit {result['profit'].mean():+.4f} [{profit_low:+.4f}, {profit_high:+.4f}]")
        if half_spread is HALF_SPREAD:
            passed = len(result) >= PASS_MIN_BETS and clv_low > 0 and result["profit"].mean() > 0
            level = result["is_challenger"].map({True: "Challenger", False: "tour"})
            for name, group in result.groupby(level):
                print(f"   {name}: n={len(group)} CLV {group['clv'].mean():+.4f} profit {group['profit'].mean():+.4f}")
    print(f"\nPRE-REGISTERED RESULT: {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
