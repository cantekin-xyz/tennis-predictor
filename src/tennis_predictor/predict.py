"""Predict a future match between two named players.

Prediction builds the same feature row as training (``features.feature_row``) with the same
per-player functions. The only inputs that differ are the ones a training row reads from the
match file:

- ranking and points: each player's values at their most recent match,
- age: age at the most recent match plus the time since, and
- Elo: final rating with the same inactivity decay training applies (``elo.decay_elo``).
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from tennis_predictor.config import ELO_DEFAULT
from tennis_predictor.elo import compute_elo_ratings, decay_elo
from tennis_predictor.features import FEATURE_COLUMNS, feature_row, head_to_head, player_histories, player_stats
from tennis_predictor.utils import normalize_name

logger = logging.getLogger(__name__)


@dataclass
class PredictionContext:
    """Everything prediction needs from the match history, built once and reused.

    Attributes:
        histories: player_id -> per-player match table (``features.player_histories``).
        final_elo: player_id -> ratings after the last match (``elo.compute_elo_ratings``).
        name_to_id: normalised player name -> player_id.
    """

    histories: dict[str, pd.DataFrame]
    final_elo: dict[str, dict[str, float]]
    name_to_id: dict[str, str]

    @classmethod
    def from_matches(cls, matches: pd.DataFrame) -> "PredictionContext":
        """Build the context from all completed matches (takes about a minute)."""
        logger.info("Building prediction context...")
        _, final_elo = compute_elo_ratings(matches)
        name_to_id = {}
        for name_col, id_col in (("winner_name", "winner_id"), ("loser_name", "loser_id")):
            for name, player_id in zip(matches[name_col], matches[id_col]):
                if pd.notna(name) and pd.notna(player_id):
                    name_to_id[normalize_name(str(name))] = str(player_id)
        return cls(player_histories(matches), final_elo, name_to_id)

    def player_id(self, name: str) -> str | None:
        """ID for a player name (accents and case ignored), or None if unknown."""
        return self.name_to_id.get(normalize_name(name))


def _latest(history: pd.DataFrame | None, column: str, today: pd.Timestamp) -> tuple[float, pd.Timestamp | None]:
    """Most recent non-missing value of ``column`` before ``today``, and the date it was recorded."""
    if history is None:
        return np.nan, None
    known = history.loc[history[column].notna() & (history["match_date"] < today), ["match_date", column]]
    if known.empty:
        return np.nan, None
    last = known.iloc[-1]
    return float(last[column]), last["match_date"]


def _current_values(context: PredictionContext, player_id: str | None, surface: str,
                    today: pd.Timestamp) -> dict[str, float]:
    """Ranking, points, age and Elo for one player as of ``today``."""
    history = context.histories.get(player_id) if player_id else None
    rank, _ = _latest(history, "rank", today)
    rank_points, _ = _latest(history, "rank_points", today)
    age, age_date = _latest(history, "age", today)
    if age_date is not None:
        age += (today - age_date).days / 365.25

    ratings = context.final_elo.get(player_id) if player_id else None
    if ratings is None:
        elo = elo_surface = ELO_DEFAULT
    else:
        days_inactive = today.toordinal() - ratings["last_ordinal"]
        elo = decay_elo(ratings["overall"], days_inactive)
        elo_surface = decay_elo(ratings.get(surface, ratings["overall"]), days_inactive)
    return {"rank": rank, "rank_points": rank_points, "age": age, "elo": elo, "elo_surface": elo_surface}


def predict_match(model: XGBClassifier, context: PredictionContext, player1: str, player2: str,
                  surface: str, tourney_level: str = "A", round_code: str = "QF", best_of: int = 3,
                  today: pd.Timestamp | None = None) -> dict[str, float]:
    """Win probabilities for a match played ``today`` (default: the current date).

    Unknown players get missing statistics, which the model handles natively; two unknown
    players come out close to 50/50.

    Args:
        model: Trained classifier.
        context: History built with ``PredictionContext.from_matches``.
        player1: Full name of player 1.
        player2: Full name of player 2.
        surface: 'Hard', 'Clay', 'Grass' or 'Carpet'.
        tourney_level: Level code: 'G', 'M', 'A' (500), 'S' (250) or 'C' (Challenger).
        round_code: Round code such as 'R32', 'QF' or 'F'.
        best_of: 3 or 5.
        today: Date of the match; every statistic uses only matches before it.

    Returns:
        {"player1_win_prob", "player2_win_prob"}.
    """
    today = (today or pd.Timestamp.now()).normalize()
    ids = context.player_id(player1), context.player_id(player2)
    for name, player_id in zip((player1, player2), ids):
        if player_id is None:
            logger.warning("'%s' is not in the match history; using missing statistics", name)

    p1, p2 = ({**_current_values(context, pid, surface, today),
               **player_stats(context.histories.get(pid) if pid else None, today, surface)} for pid in ids)
    h2h = head_to_head(context.histories.get(ids[0]) if ids[0] else None, ids[1] or "", today,
                       surface, tourney_level)
    row = pd.DataFrame([feature_row(p1, p2, h2h, tourney_level, best_of, round_code)])[FEATURE_COLUMNS]
    p1_win = float(model.predict_proba(row)[0, 1])
    return {"player1_win_prob": p1_win, "player2_win_prob": 1.0 - p1_win}
