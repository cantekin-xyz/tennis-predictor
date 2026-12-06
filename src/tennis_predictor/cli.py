"""Command-line interface: ``python -m tennis_predictor --<command> [options]``."""

import argparse
import logging
import sys

import numpy as np
import pandas as pd

from tennis_predictor import feature_cache
from tennis_predictor.config import SAMPLE_WEIGHT_HALF_LIFE_YEARS, TRAIN_END_YEAR
from tennis_predictor.data import download_matches, load_matches
from tennis_predictor.features import build_features
from tennis_predictor.model import (evaluate, fit, load_model, predict_proba, save_feature_importance, save_model,
                                    temporal_split, tune, walk_forward_cv)
from tennis_predictor.utils import setup_logging

logger = logging.getLogger(__name__)

CALIBRATION_BUCKETS = [(0.50, 0.55), (0.55, 0.60), (0.60, 0.65), (0.65, 0.70),
                       (0.70, 0.75), (0.75, 0.80), (0.80, 1.01)]


def load_features(rebuild: bool = False) -> pd.DataFrame:
    """The feature matrix from the cache, after adding any matches newer than the cache.

    Args:
        rebuild: Clear the cache first and recompute every row (about 10 minutes).
    """
    conn = feature_cache.connect()
    if rebuild:
        feature_cache.clear(conn)
    elif feature_cache.row_count(conn) and not feature_cache.is_schema_current(conn):
        logger.warning("FEATURE_COLUMNS changed since the cache was built: run with --rebuild-db")

    matches = load_matches()
    last = feature_cache.last_match_date(conn)
    if last is None:
        logger.info("Building features for all matches (about 10 minutes)...")
        new_rows = build_features(matches)
    elif (matches["match_date"] > last).any():
        new_rows = build_features(matches, new_after=last)
    else:
        new_rows = pd.DataFrame()
    if feature_cache.save_features(conn, new_rows) or last is None:
        feature_cache.set_schema_version(conn)
    features = feature_cache.load_features(conn)
    conn.close()
    return features


def cmd_download(args: argparse.Namespace) -> None:
    """Download match files and update the feature cache."""
    download_matches()
    load_features()


def cmd_rebuild_db(args: argparse.Namespace) -> None:
    """Recompute every cached feature row."""
    load_features(rebuild=True)


def cmd_train(args: argparse.Namespace) -> None:
    """Train on <= TRAIN_END_YEAR and report the later years, or train on everything (--train-all)."""
    features = load_features()
    train, test = (features, None) if args.train_all else temporal_split(features)
    model = fit(train, weighted=not args.no_sample_weight, half_life_years=args.half_life)
    save_model(model)
    save_feature_importance(model)
    if test is None:
        print(f"\nTrained on all {len(train):,} matches; no test set (use --cv for an estimate).")
        return
    m = evaluate(model, test)
    print(f"\n=== Test set: {TRAIN_END_YEAR + 1}+ ({len(test):,} matches) ===")
    print(f"  Accuracy  {m['accuracy']:.4f}   (better-ranked player wins: {m['rank_baseline_accuracy']:.4f})")
    print(f"  Log loss  {m['log_loss']:.4f}")
    print(f"  AUC       {m['auc_roc']:.4f}")


def cmd_cv(args: argparse.Namespace) -> None:
    """Walk-forward cross-validation, one fold per test year."""
    results = pd.DataFrame(walk_forward_cv(load_features(), args.cv_start, args.cv_end, args.half_life))
    if results.empty:
        sys.exit("No folds: check --cv-start / --cv-end against the data range.")
    columns = ["year", "n_train", "n_test", "accuracy", "log_loss", "auc_roc", "rank_baseline_accuracy"]
    print("\n=== Walk-forward cross-validation ===")
    print(results[columns].round(4).to_string(index=False))
    print(f"\nMean accuracy {results['accuracy'].mean():.4f} ± {results['accuracy'].std(ddof=0):.4f}, "
          f"log loss {results['log_loss'].mean():.4f} ± {results['log_loss'].std(ddof=0):.4f}")


def cmd_tune(args: argparse.Namespace) -> None:
    """Optuna search; the best parameters are used by later training runs."""
    best = tune(load_features(), n_trials=args.n_trials)
    print("\n=== Best parameters (saved to models/best_params.json) ===")
    for name, value in sorted(best.items()):
        print(f"  {name}: {value}")


def cmd_calibrate(args: argparse.Namespace) -> None:
    """Compare predicted confidence with how often the favourite actually won."""
    _, test = temporal_split(load_features())
    proba = predict_proba(load_model(), test)
    confidence = np.maximum(proba, 1 - proba)              # probability given to the predicted winner
    favourite_won = (proba >= 0.5).astype(int) == test["target"].to_numpy()
    print(f"\n=== Calibration on {TRAIN_END_YEAR + 1}+ ({len(test):,} matches) ===")
    print(f"{'Confidence':<11} {'Matches':>8} {'Predicted':>10} {'Actual':>8} {'Gap':>7}")
    for low, high in CALIBRATION_BUCKETS:
        in_bucket = (confidence >= low) & (confidence < high)
        if in_bucket.any():
            predicted, actual = confidence[in_bucket].mean(), favourite_won[in_bucket].mean()
            label = f"{low:.0%}-{min(high, 1):.0%}"
            print(f"{label:<11} {in_bucket.sum():>8,} {predicted:>10.1%} {actual:>8.1%} {actual - predicted:>+7.1%}")
    print(f"\nAccuracy {favourite_won.mean():.1%}")


def cmd_predict(args: argparse.Namespace) -> None:
    """Predict one match between two named players."""
    from tennis_predictor.predict import PredictionContext, predict_match

    context = PredictionContext.from_matches(load_matches())
    result = predict_match(load_model(), context, args.player1, args.player2, args.surface,
                           tourney_level=args.level, round_code=args.round, best_of=args.best_of)
    print(f"\n  {args.player1}: {result['player1_win_prob']:.1%}")
    print(f"  {args.player2}: {result['player2_win_prob']:.1%}")


def _player_index():
    """PlayerIndex for Polymarket name mapping, or None if there is no match data."""
    from tennis_predictor.polymarket.mapping import PlayerIndex
    try:
        return PlayerIndex(load_matches())
    except FileNotFoundError:
        logger.warning("No match data: Polymarket markets will be stored without player IDs")
        return None


def cmd_pm_record(args: argparse.Namespace) -> None:
    """Record Polymarket order books (read-only) until Ctrl+C."""
    from tennis_predictor.polymarket.recorder import record
    record(interval_s=args.pm_interval, hours_ahead=args.pm_hours_ahead, duration_min=args.pm_duration,
           index=_player_index())


def cmd_pm_backfill(args: argparse.Namespace) -> None:
    """Store closed Polymarket markets with price history (and trades with --pm-trades)."""
    from tennis_predictor.polymarket.recorder import backfill
    backfill(index=_player_index(), with_trades=args.pm_trades)


COMMANDS = {
    "download": (cmd_download, "Download TennisMyLife match files and update the feature cache"),
    "rebuild_db": (cmd_rebuild_db, "Recompute every cached feature row (after changing features)"),
    "train": (cmd_train, f"Train on <= {TRAIN_END_YEAR} and evaluate on later years"),
    "train_all": (cmd_train, "Train on all data with no test set (for the app)"),
    "cv": (cmd_cv, "Walk-forward cross-validation, one fold per year"),
    "tune": (cmd_tune, "Optuna hyperparameter search (needs optuna)"),
    "calibrate": (cmd_calibrate, "Predicted confidence vs actual win rate on the test set"),
    "predict": (cmd_predict, "Predict a match (needs --player1 and --player2)"),
    "pm_record": (cmd_pm_record, "Record Polymarket order books (read-only)"),
    "pm_backfill": (cmd_pm_backfill, "Store closed Polymarket markets and price history"),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments; exactly one command flag is required."""
    parser = argparse.ArgumentParser(prog="python -m tennis_predictor", description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    for name, (_, help_text) in COMMANDS.items():
        commands.add_argument("--" + name.replace("_", "-"), action="store_true", help=help_text)

    match = parser.add_argument_group("--predict options")
    match.add_argument("--player1", help="Full name of player 1")
    match.add_argument("--player2", help="Full name of player 2")
    match.add_argument("--surface", default="Hard", choices=["Hard", "Clay", "Grass", "Carpet"])
    match.add_argument("--level", default="A", help="G, M, A (500), S (250) or C (Challenger); default A")
    match.add_argument("--round", default="QF", help="Round code such as R32, QF, F; default QF")
    match.add_argument("--best-of", type=int, default=3, choices=[3, 5])

    training = parser.add_argument_group("training options")
    training.add_argument("--no-sample-weight", action="store_true", help="Weight all matches equally")
    training.add_argument("--half-life", type=float, default=SAMPLE_WEIGHT_HALF_LIFE_YEARS, metavar="YEARS",
                          help=f"Recency-weight half-life (default {SAMPLE_WEIGHT_HALF_LIFE_YEARS})")
    training.add_argument("--n-trials", type=int, default=100, help="Optuna trials for --tune (default 100)")
    training.add_argument("--cv-start", type=int, default=2019, metavar="YEAR", help="First CV test year")
    training.add_argument("--cv-end", type=int, default=2023, metavar="YEAR", help="Last CV test year")

    polymarket = parser.add_argument_group("Polymarket options")
    polymarket.add_argument("--pm-interval", type=int, default=30, metavar="S", help="Seconds between snapshots")
    polymarket.add_argument("--pm-hours-ahead", type=float, default=48.0, metavar="H",
                            help="Record markets starting within H hours")
    polymarket.add_argument("--pm-duration", type=float, metavar="MIN", help="Stop recording after MIN minutes")
    polymarket.add_argument("--pm-trades", action="store_true", help="Also backfill public trades (slow)")

    args = parser.parse_args(argv)
    if args.predict and not (args.player1 and args.player2):
        parser.error("--predict needs --player1 and --player2")
    return args


def main(argv: list[str] | None = None) -> None:
    """Run the one command selected on the command line."""
    setup_logging()
    args = parse_args(argv)
    command = next(func for name, (func, _) in COMMANDS.items() if getattr(args, name))
    command(args)


if __name__ == "__main__":
    main()
