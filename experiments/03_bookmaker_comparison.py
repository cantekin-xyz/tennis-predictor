"""Experiment 3: does the model add anything to Pinnacle's closing price, and can it bet profitably?

Walk-forward, one fold per test year 2015-2026, every prediction out of sample:

    book        Pinnacle closing probability with the margin removed
    model       the standard model, trained on all earlier matches
    odds_model  standard features + the book probability, trained on earlier matches with odds
    stack       logistic regression on [logit(book), logit(model)], fitted on earlier years only

Then two betting checks at Pinnacle closing odds: backing the model's favourite, and the
"profitable zones" idea (zones chosen on 2019-2022, scored on 2023-2026).

Needs data/odds/{2007..2026}.xlsx. Usage: python experiments/03_bookmaker_comparison.py [preds.csv]
"""

import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import bootstrap_ci, load_feature_matrix, logit, row_log_loss, scores
from tennis_predictor.data import load_matches
from tennis_predictor.features import FEATURE_COLUMNS
from tennis_predictor.model import fit
from tennis_predictor.odds import link_odds, load_odds

FOLD_YEARS = range(2015, 2027)
MODEL_BUCKETS = [(0.50, 0.55), (0.55, 0.60), (0.60, 0.65), (0.65, 0.70), (0.70, 0.75), (0.75, 0.80), (0.80, 1.01)]
BOOK_BUCKETS = [(0.50, 0.57), (0.57, 0.63), (0.63, 0.70), (0.70, 0.77), (0.77, 1.01)]


def add_pinnacle(features: pd.DataFrame) -> pd.DataFrame:
    """Attach Pinnacle odds from player 1's side: p1_odds, p2_odds and the fair probability ``book``."""
    linked = link_odds(load_matches(), load_odds(list(range(2007, 2027))), ["PSW", "PSL"])
    for column in ("PSW", "PSL"):
        linked[column] = pd.to_numeric(linked[column], errors="coerce")
    linked = linked[(linked["PSW"] > 1) & (linked["PSL"] > 1)].set_index("match_id")[["PSW", "PSL"]]
    out = features.join(linked, on="match_id")
    p1_won = out["target"] == 1                  # PSW is the winner's price
    out["p1_odds"] = np.where(p1_won, out["PSW"], out["PSL"])
    out["p2_odds"] = np.where(p1_won, out["PSL"], out["PSW"])
    out["book"] = (1 / out["p1_odds"]) / (1 / out["p1_odds"] + 1 / out["p2_odds"])
    return out


def favourite_bets(rows: pd.DataFrame, prob_column: str) -> pd.DataFrame:
    """One flat bet per match on the side ``prob_column`` favours; profit per unit staked."""
    p1 = rows[prob_column].to_numpy()
    back_p1 = p1 >= 0.5
    won = np.where(back_p1, rows["target"] == 1, rows["target"] == 0)
    odds = np.where(back_p1, rows["p1_odds"], rows["p2_odds"])
    model_p = np.where(back_p1, p1, 1 - p1)
    book_p = np.where(back_p1, rows["book"], 1 - rows["book"])
    return pd.DataFrame({"year": rows["year"].to_numpy(), "model_p": model_p, "book_p": book_p,
                         "edge": model_p - book_p, "profit": np.where(won, odds - 1, -1.0)})


def zone_roi(bets: pd.DataFrame) -> dict[tuple[float, float], tuple[int, float]]:
    """(model bucket start, book bucket start) -> (number of bets, ROI %)."""
    grid = {}
    for m_lo, m_hi in MODEL_BUCKETS:
        for b_lo, b_hi in BOOK_BUCKETS:
            cell = bets[bets.model_p.between(m_lo, m_hi, "left") & bets.book_p.between(b_lo, b_hi, "left")]
            grid[(m_lo, b_lo)] = (len(cell), cell.profit.mean() * 100 if len(cell) else np.nan)
    return grid


def main() -> None:
    df = add_pinnacle(load_feature_matrix())
    has_odds = df["PSW"].notna()
    print(f"rows with Pinnacle odds: {has_odds.sum()} / {len(df)}")

    odds_columns = FEATURE_COLUMNS + ["book"]
    df["model"] = df["odds_model"] = np.nan
    for year in FOLD_YEARS:
        earlier, test = df[df["year"] < year], df[(df["year"] == year) & has_odds]
        df.loc[test.index, "model"] = fit(earlier).predict_proba(test[FEATURE_COLUMNS])[:, 1]
        with_odds = earlier[earlier["PSW"].notna() & (earlier["year"] >= 2007)]
        df.loc[test.index, "odds_model"] = fit(with_odds, odds_columns).predict_proba(test[odds_columns])[:, 1]
        print(f"  fold {year}: {len(test)} rows", flush=True)

    df["stack"] = np.nan
    for year in range(2017, 2027):              # the stacker needs two earlier years of predictions
        history = df[has_odds & df["model"].notna() & (df["year"] < year)]
        test = df[has_odds & (df["year"] == year)]
        stacker = LogisticRegression(C=1e6).fit(np.column_stack([logit(history["book"]), logit(history["model"])]),
                                                history["target"])
        df.loc[test.index, "stack"] = stacker.predict_proba(
            np.column_stack([logit(test["book"]), logit(test["model"])]))[:, 1]
        if year in (2019, 2023):
            print(f"  stacker fitted before {year}: weight on book {stacker.coef_[0][0]:.3f}, "
                  f"on model {stacker.coef_[0][1]:.3f}")

    rows = df[has_odds & df["stack"].notna()].copy()
    lopsided = np.maximum(rows["book"], 1 - rows["book"]) >= 0.60
    periods = {"2019-2022": rows["year"].between(2019, 2022), "2023-2026": rows["year"] >= 2023}
    predictors = ["book", "model", "odds_model", "stack"]
    print("\n=== Probability quality on Pinnacle-linked rows ===")
    for period, in_period in periods.items():
        for subset, mask in [("all", in_period), ("lopsided", in_period & lopsided), ("close", in_period & ~lopsided)]:
            part = rows[mask]
            print(f"\n[{period} | {subset}] n={len(part)}")
            for column in predictors:
                s = scores(part["target"].to_numpy(), part[column].to_numpy())
                print(f"  {column:10s} log loss {s['log_loss']:.4f}  accuracy {s['accuracy']:.4f}  AUC {s['auc']:.4f}")

    recent = rows[periods["2023-2026"]]
    y = recent["target"].to_numpy()
    print("\n=== Paired log-loss difference vs the book, 2023-2026 (negative = beats the book) ===")
    for column in ["model", "odds_model", "stack"]:
        diff = row_log_loss(y, recent[column].to_numpy()) - row_log_loss(y, recent["book"].to_numpy())
        low, high = bootstrap_ci(diff)
        print(f"  {column:10s} {diff.mean():+.5f}  95% CI [{low:+.5f}, {high:+.5f}]")

    print("\n=== Flat bets on the model's favourite at Pinnacle closing odds ===")
    for column in ["odds_model", "stack", "model"]:
        bets = favourite_bets(rows, column)
        for period, first, last in [("2019-2022", 2019, 2022), ("2023-2026", 2023, 2026)]:
            for min_edge in [0.0, 0.02, 0.05]:
                profit = bets[bets.year.between(first, last) & (bets.edge >= min_edge)].profit.to_numpy()
                if len(profit) >= 20:
                    low, high = bootstrap_ci(profit)
                    print(f"  {column:10s} {period} edge >= {min_edge:.2f}: n={len(profit):5d} "
                          f"ROI {profit.mean() * 100:+6.2f}%  95% CI [{low * 100:+.1f}%, {high * 100:+.1f}%]")

    print("\n=== 'Profitable zones' chosen on 2019-2022, scored on 2023-2026 (odds_model) ===")
    bets = favourite_bets(rows, "odds_model")
    chosen_on, scored_on = zone_roi(bets[bets.year.between(2019, 2022)]), zone_roi(bets[bets.year >= 2023])
    chosen = [zone for zone, (n, roi) in chosen_on.items() if n >= 20 and roi >= 2.0]
    for zone in chosen:
        print(f"  model {zone[0]:.2f}+ / book {zone[1]:.2f}+: chosen n={chosen_on[zone][0]:4d} "
              f"ROI {chosen_on[zone][1]:+6.2f}%  ->  later n={scored_on[zone][0]:4d} ROI {scored_on[zone][1]:+6.2f}%")
    later = bets[bets.year >= 2023]
    in_zone = np.zeros(len(later), bool)
    for m_lo, b_lo in chosen:
        m_hi, b_hi = dict(MODEL_BUCKETS)[m_lo], dict(BOOK_BUCKETS)[b_lo]
        in_zone |= (later.model_p.between(m_lo, m_hi, "left") & later.book_p.between(b_lo, b_hi, "left")).to_numpy()
    if in_zone.any():
        profit = later.profit.to_numpy()[in_zone]
        low, high = bootstrap_ci(profit)
        print(f"  pooled: n={len(profit)} ROI {profit.mean() * 100:+.2f}%  95% CI [{low * 100:+.1f}%, {high * 100:+.1f}%]")

    rows[["match_id", "match_date", "year", "target", "book", "p1_odds", "p2_odds", "model", "odds_model", "stack"]
         ].to_csv(sys.argv[1] if len(sys.argv) > 1 else "experiments/oos_preds_tml.csv", index=False)


if __name__ == "__main__":
    main()
