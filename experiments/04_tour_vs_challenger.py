"""Experiment 4: tour vs Challenger accuracy, which training set to use, and the one-shot holdout.

Periods:
    test     2023-01-01 .. 2026-05-17, models trained on matches before 2023
    holdout  after 2026-05-17, models trained on matches up to 2026-05-17 (scored once)
Training sets: tour-level matches only, or tour + Challenger.

Usage: python experiments/04_tour_vs_challenger.py
"""

import pandas as pd

from common import load_feature_matrix, scores
from tennis_predictor.data import load_matches
from tennis_predictor.features import match_ids
from tennis_predictor.model import fit, predict_proba, rank_baseline_accuracy

HOLDOUT_START = pd.Timestamp("2026-05-17")   # last day the holdout models may train on


def report(label: str, rows: pd.DataFrame, model) -> None:
    """Print scores of ``model`` on ``rows`` next to the ranking baseline."""
    s = scores(rows["target"].to_numpy(), predict_proba(model, rows))
    print(f"  {label:36s} n={s['n']:6d} log loss {s['log_loss']:.4f} accuracy {s['accuracy']:.4f} "
          f"AUC {s['auc']:.4f} | ranking baseline {rank_baseline_accuracy(rows):.4f}")


def main() -> None:
    df = load_feature_matrix()
    matches = load_matches()
    df["is_challenger"] = df["match_id"].map(dict(zip(match_ids(matches), matches["is_challenger"])))
    df["is_challenger"] = df["is_challenger"].fillna(False).astype(bool)
    print(f"rows {len(df)} | Challenger {df.is_challenger.sum()} | latest {df.match_date.max().date()}")

    in_test = (df.match_date >= "2023-01-01") & (df.match_date <= HOLDOUT_START)
    in_holdout = df.match_date > HOLDOUT_START
    for train_label, train_rows in [("tour only", ~df.is_challenger), ("tour + Challenger", df.match_date.notna())]:
        test_model = fit(df[train_rows & (df.match_date < "2023-01-01")])
        holdout_model = fit(df[train_rows & (df.match_date <= HOLDOUT_START)])
        print(f"\n=== trained on {train_label} ===")
        for level, is_level in [("tour", ~df.is_challenger), ("Challenger", df.is_challenger)]:
            report(f"test 2023..2026-05-17, {level}", df[in_test & is_level], test_model)
            if (in_holdout & is_level).sum() > 100:
                report(f"HOLDOUT after 2026-05-17, {level}", df[in_holdout & is_level], holdout_model)


if __name__ == "__main__":
    main()
