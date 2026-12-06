"""Pre-match features for every match, and the shared code that prediction reuses.

Each training row describes one match from player 1's side. Which player is "player 1" is
decided by a seeded coin flip, so the label (``target`` = 1 if player 1 won) is balanced.
Almost every feature is a difference, player 1 minus player 2, so the model learns
relative strength. The exceptions are the head-to-head win rates (player 1's rate against
player 2) and the match context (level, round, best of).

Leakage rule: every statistic for a match uses only matches played strictly before that
match's date. ``player_stats`` and ``head_to_head`` enforce this with a ``cutoff`` argument,
and Elo ratings are taken before each match's update (see elo.py).

The same three functions build training rows and prediction rows:

- ``player_stats(history, cutoff, surface)``  per-player numbers from earlier matches
- ``head_to_head(history, opponent, ...)``     player 1's record against player 2
- ``feature_row(p1, p2, h2h, ...)``           turns those into one row of FEATURE_COLUMNS
"""

import logging

import numpy as np
import pandas as pd

from tennis_predictor.config import (FATIGUE_WINDOWS_DAYS, FORM_WINDOWS_WEEKS, H2H_HALF_LIFE_YEARS,
                                     MIN_MATCHES_FOR_STATS, RANDOM_SEED)
from tennis_predictor.elo import compute_elo_ratings
from tennis_predictor.utils import SECONDS_PER_YEAR, parse_sets, round_value, tournament_level_value

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    # Ranking (from the match file: the ATP ranking going into the match)
    "diff_ranking", "diff_ranking_points",
    # Serving, career totals before the match
    "diff_ace_rate", "diff_df_rate", "diff_first_serve_pct",
    "diff_first_serve_won_pct", "diff_second_serve_won_pct",
    # Returning, career totals before the match
    "diff_return_pts_won_pct", "diff_bp_conversion_pct",
    # Recent form: share of sets won in the last 10 / 20 / 52 weeks
    "diff_form_10w", "diff_form_20w", "diff_form_52w",
    # Win rates
    "diff_career_win_rate", "diff_surface_win_rate",
    # Head to head: player 1's recency-weighted win rate against player 2 (not a difference)
    "h2h_win_rate", "h2h_surface_win_rate", "h2h_level_win_rate",
    # Match context (not differences)
    "tourney_level_value", "best_of", "round_value",
    # Elo before the match (see elo.py)
    "diff_elo_overall", "diff_elo_surface",
    # Age and schedule
    "diff_age", "diff_days_since_last_match", "diff_matches_7d", "diff_matches_14d",
]

SERVE_STATS = ("ace_rate", "df_rate", "first_serve_pct", "first_serve_won_pct",
               "second_serve_won_pct", "return_pts_won_pct", "bp_conversion_pct")

# Per-player view of each match: (column in the TML file for the winner, for the loser, our name).
# The opponent's serve columns give our return statistics.
_PLAYER_COLUMNS = [
    ("winner_rank", "loser_rank", "rank"),
    ("winner_rank_points", "loser_rank_points", "rank_points"),
    ("winner_age", "loser_age", "age"),
    ("w_ace", "l_ace", "aces"),
    ("w_df", "l_df", "double_faults"),
    ("w_svpt", "l_svpt", "serve_points"),
    ("w_1stIn", "l_1stIn", "first_serves_in"),
    ("w_1stWon", "l_1stWon", "first_serves_won"),
    ("w_2ndWon", "l_2ndWon", "second_serves_won"),
    ("l_svpt", "w_svpt", "opp_serve_points"),
    ("l_1stWon", "w_1stWon", "opp_first_serves_won"),
    ("l_2ndWon", "w_2ndWon", "opp_second_serves_won"),
    ("l_bpFaced", "w_bpFaced", "opp_break_points_faced"),
    ("l_bpSaved", "w_bpSaved", "opp_break_points_saved"),
]


# ── Per-player history ───────────────────────────────────────────────────────

def player_histories(matches: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split matches into one table per player, each row being one match from their side.

    Args:
        matches: Completed matches (output of ``data.load_matches``).

    Returns:
        player_id -> DataFrame sorted by date, with columns match_date, opponent_id,
        surface, tourney_level, won (1/0), sets_won, sets_lost and the per-player
        statistics in ``_PLAYER_COLUMNS`` (NaN where the source file lacks them).
    """
    sets = [parse_sets(s) for s in matches["score"]] if "score" in matches else [(0, 0)] * len(matches)
    winner_sets = np.array([s[0] for s in sets], dtype=float)
    loser_sets = np.array([s[1] for s in sets], dtype=float)

    def side(player_col: str, opponent_col: str, own: int) -> pd.DataFrame:
        view = pd.DataFrame({
            "match_date": matches["match_date"].to_numpy(),
            "player_id": matches[player_col].astype(str).to_numpy(),
            "opponent_id": matches[opponent_col].astype(str).to_numpy(),
            "surface": matches["surface"].to_numpy(),
            "tourney_level": matches["tourney_level"].to_numpy(),
            "won": 1 if own == 0 else 0,
            "sets_won": winner_sets if own == 0 else loser_sets,
            "sets_lost": loser_sets if own == 0 else winner_sets,
        })
        for columns in _PLAYER_COLUMNS:
            source = columns[own]
            view[columns[2]] = pd.to_numeric(matches[source], errors="coerce").to_numpy() if source in matches else np.nan
        return view

    long = pd.concat([side("winner_id", "loser_id", 0), side("loser_id", "winner_id", 1)], ignore_index=True)
    long = long.sort_values("match_date", kind="mergesort")
    return {player: rows.reset_index(drop=True) for player, rows in long.groupby("player_id", sort=False)}


def _rate(numerator: float, denominator: float) -> float:
    """numerator / denominator, or NaN when the denominator is not positive."""
    return numerator / denominator if denominator > 0 else np.nan


def career_serve_stats(past: pd.DataFrame) -> dict[str, float]:
    """Serve and return percentages over all of a player's earlier matches.

    Args:
        past: The player's history before the cutoff.

    Returns:
        A value for every name in SERVE_STATS; all NaN if there are fewer than
        MIN_MATCHES_FOR_STATS matches or no recorded serve points.
    """
    if len(past) < MIN_MATCHES_FOR_STATS or past["serve_points"].sum() == 0:
        return dict.fromkeys(SERVE_STATS, np.nan)
    total = past.sum(numeric_only=True)
    second_serves = total["serve_points"] - total["first_serves_in"]
    opp_points_won = total["opp_first_serves_won"] + total["opp_second_serves_won"]
    breaks = total["opp_break_points_faced"] - total["opp_break_points_saved"]
    return {
        "ace_rate": _rate(total["aces"], total["serve_points"]),
        "df_rate": _rate(total["double_faults"], total["serve_points"]),
        "first_serve_pct": _rate(total["first_serves_in"], total["serve_points"]),
        "first_serve_won_pct": _rate(total["first_serves_won"], total["first_serves_in"]),
        "second_serve_won_pct": _rate(total["second_serves_won"], second_serves),
        "return_pts_won_pct": _rate(total["opp_serve_points"] - opp_points_won, total["opp_serve_points"]),
        "bp_conversion_pct": _rate(breaks, total["opp_break_points_faced"]),
    }


def recent_form(past: pd.DataFrame, cutoff: pd.Timestamp, weeks: int) -> float:
    """Share of sets won in the ``weeks`` before ``cutoff`` (win rate if no set data).

    Returns NaN with fewer than MIN_MATCHES_FOR_STATS matches in the window.
    """
    window = past[past["match_date"] >= cutoff - pd.Timedelta(weeks=weeks)]
    if len(window) < MIN_MATCHES_FOR_STATS:
        return np.nan
    sets_played = window["sets_won"].sum() + window["sets_lost"].sum()
    if sets_played > 0:
        return float(window["sets_won"].sum() / sets_played)
    return float(window["won"].mean())


def _win_rate(rows: pd.DataFrame) -> float:
    """Share of matches won, or NaN with fewer than MIN_MATCHES_FOR_STATS matches."""
    return float(rows["won"].mean()) if len(rows) >= MIN_MATCHES_FOR_STATS else np.nan


def player_stats(history: pd.DataFrame | None, cutoff: pd.Timestamp, surface: str) -> dict[str, float]:
    """Everything about one player that is computed from their earlier matches.

    Args:
        history: The player's table from ``player_histories`` (None for an unknown player).
        cutoff: Only matches strictly before this date are used.
        surface: Surface of the match being described.

    Returns:
        The SERVE_STATS values, ``form_<w>w`` for each FORM_WINDOWS_WEEKS window,
        ``career_win_rate``, ``surface_win_rate``, ``days_since_last_match`` and
        ``matches_<d>d`` for each FATIGUE_WINDOWS_DAYS window.
    """
    if history is None:
        stats = dict.fromkeys(SERVE_STATS, np.nan)
        stats.update({f"form_{w}w": np.nan for w in FORM_WINDOWS_WEEKS})
        stats.update(career_win_rate=np.nan, surface_win_rate=np.nan, days_since_last_match=np.nan)
        stats.update({f"matches_{d}d": 0 for d in FATIGUE_WINDOWS_DAYS})
        return stats

    past = history[history["match_date"] < cutoff]
    stats = career_serve_stats(past)
    stats.update({f"form_{w}w": recent_form(past, cutoff, w) for w in FORM_WINDOWS_WEEKS})
    stats["career_win_rate"] = _win_rate(past)
    stats["surface_win_rate"] = _win_rate(past[past["surface"] == surface])
    stats["days_since_last_match"] = float((cutoff - past["match_date"].max()).days) if len(past) else np.nan
    for days in FATIGUE_WINDOWS_DAYS:
        stats[f"matches_{days}d"] = int((past["match_date"] >= cutoff - pd.Timedelta(days=days)).sum())
    return stats


def _weighted_win_rate(meetings: pd.DataFrame, cutoff: pd.Timestamp) -> float:
    """Recency-weighted win rate (half-life H2H_HALF_LIFE_YEARS), NaN with no meetings."""
    if meetings.empty:
        return np.nan
    years_ago = (cutoff - meetings["match_date"]).dt.total_seconds().to_numpy() / SECONDS_PER_YEAR
    weights = np.exp(-np.log(2) / H2H_HALF_LIFE_YEARS * years_ago)
    if weights.sum() == 0:
        return float(meetings["won"].mean())
    return float(np.average(meetings["won"].to_numpy(), weights=weights))


def head_to_head(history: pd.DataFrame | None, opponent_id: str, cutoff: pd.Timestamp,
                 surface: str, tourney_level: str) -> dict[str, float]:
    """Player 1's recency-weighted win rate against ``opponent_id`` before ``cutoff``.

    Args:
        history: Player 1's table from ``player_histories`` (None for an unknown player).
        opponent_id: Player 2's ID.
        cutoff: Only meetings strictly before this date count.
        surface: Surface of the match, for the surface-only rate.
        tourney_level: Level code of the match, for the same-level rate.

    Returns:
        {"overall", "surface", "level"} win rates; NaN where they have not met.
    """
    if history is None:
        return {"overall": np.nan, "surface": np.nan, "level": np.nan}
    meetings = history[(history["match_date"] < cutoff) & (history["opponent_id"] == opponent_id)]
    return {
        "overall": _weighted_win_rate(meetings, cutoff),
        "surface": _weighted_win_rate(meetings[meetings["surface"] == surface], cutoff),
        "level": _weighted_win_rate(meetings[meetings["tourney_level"] == tourney_level], cutoff),
    }


# ── One feature row ──────────────────────────────────────────────────────────

def feature_row(p1: dict[str, float], p2: dict[str, float], h2h: dict[str, float],
                tourney_level: str, best_of: int, round_code: str) -> dict[str, float]:
    """Combine both players' numbers and the match context into FEATURE_COLUMNS.

    Args:
        p1: Player 1's ``player_stats`` plus rank, rank_points, age, elo and elo_surface.
        p2: The same for player 2.
        h2h: Output of ``head_to_head`` for player 1 against player 2.
        tourney_level: Level code of the match.
        best_of: 3 or 5.
        round_code: Round code such as 'QF'.

    Returns:
        Feature name -> value. A difference is NaN when either side is unknown.
    """
    def diff(key: str) -> float:
        a, b = p1[key], p2[key]
        return np.nan if np.isnan(a) or np.isnan(b) else float(a - b)

    return {
        "diff_ranking": diff("rank"),
        "diff_ranking_points": diff("rank_points"),
        **{f"diff_{name}": diff(name) for name in SERVE_STATS},
        **{f"diff_form_{w}w": diff(f"form_{w}w") for w in FORM_WINDOWS_WEEKS},
        "diff_career_win_rate": diff("career_win_rate"),
        "diff_surface_win_rate": diff("surface_win_rate"),
        "h2h_win_rate": h2h["overall"],
        "h2h_surface_win_rate": h2h["surface"],
        "h2h_level_win_rate": h2h["level"],
        "tourney_level_value": float(tournament_level_value(tourney_level)),
        "best_of": float(best_of),
        "round_value": float(round_value(round_code)),
        "diff_elo_overall": diff("elo"),
        "diff_elo_surface": diff("elo_surface"),
        "diff_age": diff("age"),
        "diff_days_since_last_match": diff("days_since_last_match"),
        **{f"diff_matches_{d}d": diff(f"matches_{d}d") for d in FATIGUE_WINDOWS_DAYS},
    }


# ── Training matrix ──────────────────────────────────────────────────────────

def match_ids(matches: pd.DataFrame) -> pd.Series:
    """Stable ID per match: ``<tourney_id>_<match_num>_<winner_id>``.

    Falls back to ``<tourney_date>_<winner_id>_<loser_id>`` when match numbers are missing.
    """
    if "tourney_id" in matches and "match_num" in matches:
        parts = [matches["tourney_id"], matches["match_num"], matches["winner_id"]]
    else:
        parts = [matches["tourney_date"], matches["winner_id"], matches["loser_id"]]
    ids = parts[0].fillna("").astype(str)
    for part in parts[1:]:
        ids = ids + "_" + part.fillna("").astype(str)
    return ids


def _numeric(matches: pd.DataFrame, column: str, default: float = np.nan) -> np.ndarray:
    """A column as floats, or ``default`` everywhere if the column is absent."""
    if column not in matches:
        return np.full(len(matches), default)
    return pd.to_numeric(matches[column], errors="coerce").to_numpy(dtype=float)


def build_features(matches: pd.DataFrame, new_after: pd.Timestamp | None = None) -> pd.DataFrame:
    """Build the training matrix: one row of FEATURE_COLUMNS per match.

    Args:
        matches: All completed matches in playing order (output of ``data.load_matches``).
            Every match is used for history, even when ``new_after`` limits the output.
        new_after: If set, only return rows for matches after this date (incremental update).

    Returns:
        FEATURE_COLUMNS plus target (1 if player 1 won), match_date, match_id,
        player1_id and player2_id.

    Raises:
        ValueError: If required columns are missing.
    """
    missing = {"match_date", "winner_id", "loser_id", "surface", "tourney_level"} - set(matches.columns)
    if missing:
        raise ValueError(f"matches is missing columns: {sorted(missing)}")

    logger.info("Building player histories and Elo ratings...")
    histories = player_histories(matches)
    ratings, _ = compute_elo_ratings(matches)

    n = len(matches)
    player1_is_loser = np.random.default_rng(RANDOM_SEED).integers(0, 2, size=n).astype(bool)
    side_values = {  # per match: (winner value, loser value) for the numbers taken from the match row
        "rank": (_numeric(matches, "winner_rank"), _numeric(matches, "loser_rank")),
        "rank_points": (_numeric(matches, "winner_rank_points"), _numeric(matches, "loser_rank_points")),
        "age": (_numeric(matches, "winner_age"), _numeric(matches, "loser_age")),
        "elo": (ratings["winner_elo"].to_numpy(), ratings["loser_elo"].to_numpy()),
        "elo_surface": (ratings["winner_elo_surface"].to_numpy(), ratings["loser_elo_surface"].to_numpy()),
    }
    winner_ids = matches["winner_id"].astype(str).to_numpy()
    loser_ids = matches["loser_id"].astype(str).to_numpy()
    surfaces = matches["surface"].fillna("").astype(str).to_numpy()
    levels = matches["tourney_level"].fillna("U").astype(str).to_numpy()
    best_ofs = _numeric(matches, "best_of", 3.0)
    best_ofs = np.where(np.isnan(best_ofs), 3, best_ofs).astype(int)
    rounds = matches["round"].fillna("F").astype(str).to_numpy() if "round" in matches else np.full(n, "F")
    dates = matches["match_date"].to_numpy()
    ids = match_ids(matches).to_numpy()
    wanted = (matches["match_date"] > new_after).to_numpy() if new_after is not None else np.ones(n, bool)
    logger.info("Computing features for %d of %d matches...", int(wanted.sum()), n)

    rows = []
    for i in np.flatnonzero(wanted):
        cutoff = pd.Timestamp(dates[i])
        p1_side, p2_side = (1, 0) if player1_is_loser[i] else (0, 1)
        p1_id = (winner_ids, loser_ids)[p1_side][i]
        p2_id = (winner_ids, loser_ids)[p2_side][i]
        p1 = {key: values[p1_side][i] for key, values in side_values.items()}
        p2 = {key: values[p2_side][i] for key, values in side_values.items()}
        p1.update(player_stats(histories.get(p1_id), cutoff, surfaces[i]))
        p2.update(player_stats(histories.get(p2_id), cutoff, surfaces[i]))
        h2h = head_to_head(histories.get(p1_id), p2_id, cutoff, surfaces[i], levels[i])

        row = feature_row(p1, p2, h2h, levels[i], best_ofs[i], rounds[i])
        row.update(target=int(not player1_is_loser[i]), match_date=cutoff, match_id=ids[i],
                   player1_id=p1_id, player2_id=p2_id)
        rows.append(row)
        if len(rows) % 20_000 == 0:
            logger.info("  %d / %d", len(rows), int(wanted.sum()))

    features = pd.DataFrame(rows, columns=FEATURE_COLUMNS + ["target", "match_date", "match_id",
                                                             "player1_id", "player2_id"])
    logger.info("Feature matrix: %d rows x %d features", len(features), len(FEATURE_COLUMNS))
    return features
