"""Experiment 5: how accurate is Polymarket's pre-match price compared with bookmakers and the model?

Every probability is from outcome0's side (the first player Polymarket lists). The model is
trained only on matches before the first Polymarket market, so all its predictions are out
of sample. Bookmaker references: Pinnacle (missing from 2026), market average and Bet365.

Writes experiments/pm_linked.csv, which experiments 6 and 7 read.
Needs data/polymarket.db (``--pm-backfill``) and data/odds/2025.xlsx, 2026.xlsx.
Usage: python experiments/05_polymarket_accuracy.py
"""

import sqlite3

import numpy as np
import pandas as pd

from common import PRICE_EPS, bootstrap_ci, load_feature_matrix, row_log_loss, scores
from tennis_predictor.config import POLYMARKET_DB_PATH
from tennis_predictor.data import load_matches
from tennis_predictor.features import match_ids
from tennis_predictor.model import fit, predict_proba
from tennis_predictor.odds import link_odds, load_odds

LEADS_MIN = [60, 5]                        # Polymarket price this many minutes before the start
BOOKS = {"pinnacle": ("PSW", "PSL"), "mkt_avg": ("AvgW", "AvgL"), "b365": ("B365W", "B365L")}
RESOLVED = {'["1", "0"]': 0, '["0", "1"]': 1}   # outcome_prices -> index of the winning outcome


def price_before(history: pd.DataFrame, when: pd.Timestamp) -> float:
    """Last recorded price at or before ``when`` (NaN if none)."""
    earlier = history[history["t"] <= when.timestamp()]
    return float(earlier["p"].iloc[-1]) if len(earlier) else np.nan


def load_markets() -> pd.DataFrame:
    """Resolved, player-mapped markets with the Polymarket price at each lead time."""
    conn = sqlite3.connect(POLYMARKET_DB_PATH)
    markets = pd.read_sql("SELECT * FROM markets WHERE closed = 1 AND player0_id IS NOT NULL", conn)
    markets["game_start"] = pd.to_datetime(markets["game_start"], utc=True, format="ISO8601")
    markets["winner"] = markets["outcome_prices"].map(RESOLVED)
    markets = markets.dropna(subset=["winner"])
    prices = pd.read_sql("SELECT k.token_id, p.t, p.p FROM price_history p JOIN tokens k USING (mkey)", conn)
    by_token = {token: rows.sort_values("t") for token, rows in prices.groupby("token_id")}
    for lead in LEADS_MIN:
        markets[f"pm_{lead}"] = [price_before(by_token[token], start - pd.Timedelta(minutes=lead))
                                 if token in by_token else np.nan
                                 for token, start in zip(markets["token0"], markets["game_start"])]
    return markets


def link_to_matches(markets: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Join markets to TML matches on the player pair within -3..+2 days; y = 1 if outcome0 won."""
    matches = matches.assign(match_id=match_ids(matches),
                             a=matches[["winner_id", "loser_id"]].min(axis=1),
                             b=matches[["winner_id", "loser_id"]].max(axis=1))
    markets = markets.assign(a=markets[["player0_id", "player1_id"]].min(axis=1),
                             b=markets[["player0_id", "player1_id"]].max(axis=1))
    linked = markets.merge(matches[["a", "b", "match_date", "match_id", "winner_id", "is_challenger"]], on=["a", "b"])
    days_apart = (linked["match_date"] - linked["game_start"].dt.tz_localize(None)).dt.days
    linked = linked[days_apart.between(-3, 2)].sort_values("match_date").drop_duplicates("condition_id")
    linked["y"] = (linked["winner_id"] == linked["player0_id"]).astype(int)
    return linked


def add_model(linked: pd.DataFrame) -> pd.DataFrame:
    """Out-of-sample model probability for outcome0, trained before the first market."""
    features = load_feature_matrix()
    cutoff = linked["match_date"].min() - pd.Timedelta(days=1)
    model = fit(features[features["match_date"] <= cutoff])
    rows = features[features["match_id"].isin(linked["match_id"])].set_index("match_id")
    p1 = pd.Series(predict_proba(model, rows), index=rows.index)
    player1 = rows["player1_id"]
    linked["model"] = [(p1[mid] if player1[mid] == p0 else 1 - p1[mid]) if mid in p1.index else np.nan
                       for mid, p0 in zip(linked["match_id"], linked["player0_id"])]
    print(f"model trained on matches up to {cutoff.date()}")
    return linked


def add_books(linked: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Bookmaker closing probabilities for outcome0 (margin removed), where linked."""
    columns = [c for pair in BOOKS.values() for c in pair]
    odds = link_odds(matches, load_odds([2025, 2026]), columns).set_index("match_id")[columns]
    linked = linked.join(odds, on="match_id")
    winner_is_0 = (linked["winner_id"] == linked["player0_id"]).to_numpy()
    for name, (winner_col, loser_col) in BOOKS.items():
        w, lo = pd.to_numeric(linked[winner_col], errors="coerce"), pd.to_numeric(linked[loser_col], errors="coerce")
        odds0, odds1 = np.where(winner_is_0, w, lo), np.where(winner_is_0, lo, w)
        valid = (odds0 > 1) & (odds1 > 1)
        linked[name] = np.where(valid, (1 / odds0) / (1 / odds0 + 1 / odds1), np.nan)
    return linked


def compare(rows: pd.DataFrame, columns: list[str], title: str) -> pd.DataFrame | None:
    """Print scores of each column on rows where all are present; return those rows."""
    rows = rows.dropna(subset=columns)
    print(f"\n=== {title} (n={len(rows)}) ===")
    if len(rows) < 30:
        print("  too few rows")
        return None
    for column in columns:
        s = scores(rows["y"].to_numpy(), rows[column].to_numpy(), PRICE_EPS)
        print(f"  {column:10s} log loss {s['log_loss']:.4f}  Brier {s['brier']:.4f}  accuracy {s['accuracy']:.4f}")
    return rows


def main() -> None:
    markets = load_markets()
    print(f"resolved, mapped markets: {len(markets)}")
    matches = load_matches()
    linked = link_to_matches(markets, matches)
    agree = (linked["y"] == (linked["winner"] == 0).astype(int)).mean()
    print(f"linked to TML: {len(linked)} | Polymarket resolution agrees with TML: {agree:.3f}")
    linked = add_books(add_model(linked), matches)

    pm_columns = [f"pm_{lead}" for lead in LEADS_MIN]
    compare(linked[~linked.is_challenger], pm_columns + ["model"], "Tour: Polymarket vs model")
    compare(linked[linked.is_challenger], pm_columns + ["model"], "Challenger: Polymarket vs model")
    for book in BOOKS:
        rows = compare(linked, pm_columns + ["model", book], f"Rows with a {book} close")
        if rows is None:
            continue
        y = rows["y"].to_numpy()
        for column in pm_columns + ["model"]:
            diff = row_log_loss(y, rows[column].to_numpy(), PRICE_EPS) - row_log_loss(y, rows[book].to_numpy(), PRICE_EPS)
            low, high = bootstrap_ci(diff)
            print(f"  {column:10s} minus {book}: {diff.mean():+.4f}  95% CI [{low:+.4f}, {high:+.4f}]")
        gap = (rows["pm_5"] - rows[book]).abs()
        print(f"  |Polymarket(T-5) - {book}|: median {gap.median():.3f}, share > 3 points {(gap > 0.03).mean():.2f}")
    linked.to_csv("experiments/pm_linked.csv", index=False)


if __name__ == "__main__":
    main()
