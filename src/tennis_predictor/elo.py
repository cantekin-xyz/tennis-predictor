"""Dynamic Elo ratings, overall and per surface.

Each match moves the winner up and the loser down by ``K * (result - expected)``, where the
expected result comes from the rating gap. K is larger when:

- a player has few career matches (their rating is still uncertain),
- the tournament is more prestigious (Grand Slams count more), and
- the win was more one-sided (margin-of-victory multiplier, average 1).

Ratings drift back toward the default after long absences. Surface ratings start from the
player's overall rating the first time they play on a surface and then move independently.
"""

import logging

import numpy as np
import pandas as pd

from tennis_predictor.config import (ELO_DECAY_AFTER_DAYS, ELO_DECAY_HALF_LIFE_DAYS, ELO_DEFAULT,
                                     ELO_K_BY_EXPERIENCE, ELO_K_FLOOR, ELO_K_PRESTIGE, ELO_MOV_NORM,
                                     ELO_SCALE)
from tennis_predictor.utils import parse_sets

logger = logging.getLogger(__name__)

SURFACES = ("Hard", "Clay", "Grass", "Carpet")


def expected_score(rating_a: float, rating_b: float) -> float:
    """Elo win probability of a player rated ``rating_a`` against one rated ``rating_b``."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / ELO_SCALE))


def k_factor(career_matches: int, tourney_level: str) -> float:
    """Update size for a player with ``career_matches`` earlier matches at this level."""
    k = next((k for limit, k in ELO_K_BY_EXPERIENCE if career_matches < limit), ELO_K_FLOOR)
    return k * ELO_K_PRESTIGE.get(str(tourney_level).upper(), 1.0)


def decay_elo(rating: float, days_inactive: float) -> float:
    """Pull a rating toward ELO_DEFAULT after an absence longer than ELO_DECAY_AFTER_DAYS.

    Used both while computing ratings and at prediction time, so the two agree.

    Args:
        rating: Rating at the player's last match.
        days_inactive: Days since that match.

    Returns:
        The decayed rating (unchanged for short gaps).
    """
    if days_inactive <= ELO_DECAY_AFTER_DAYS:
        return rating
    return ELO_DEFAULT + (rating - ELO_DEFAULT) * 0.5 ** (days_inactive / ELO_DECAY_HALF_LIFE_DAYS)


def compute_elo_ratings(matches: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Replay all matches in order and record each player's rating before every match.

    Args:
        matches: Completed matches in playing order, with winner_id, loser_id, surface,
            tourney_level, score and match_date columns.

    Returns:
        (ratings, final):

        - ``ratings``: a copy of ``matches`` with pre-match ratings in ``winner_elo``,
          ``loser_elo``, ``winner_elo_surface`` and ``loser_elo_surface``. These are taken
          before the match's own result is applied, so they are safe to use as features.
        - ``final``: player_id -> {"overall", "Hard", "Clay", "Grass", "Carpet",
          "last_ordinal"} after the last match. ``last_ordinal`` is the date of that match
          as a proleptic ordinal, for applying ``decay_elo`` up to a later date.
    """
    overall: dict[str, float] = {}
    by_surface: dict[str, dict[str, float]] = {}
    career_count: dict[str, int] = {}
    surface_count: dict[str, dict[str, int]] = {}
    last_played: dict[str, int] = {}

    n = len(matches)
    winner_elo = np.full(n, ELO_DEFAULT)
    loser_elo = np.full(n, ELO_DEFAULT)
    winner_elo_surface = np.full(n, ELO_DEFAULT)
    loser_elo_surface = np.full(n, ELO_DEFAULT)

    winner_ids = matches["winner_id"].astype(str).to_numpy()
    loser_ids = matches["loser_id"].astype(str).to_numpy()
    surfaces = matches["surface"].fillna("Hard").astype(str).to_numpy()
    levels = matches["tourney_level"].fillna("S").astype(str).to_numpy()
    scores = matches["score"].fillna("").astype(str).to_numpy()
    day_numbers = pd.to_datetime(matches["match_date"]).map(lambda d: d.toordinal()).to_numpy()

    for i in range(n):
        winner, loser, surface, level, day = winner_ids[i], loser_ids[i], surfaces[i], levels[i], day_numbers[i]

        for player in (winner, loser):
            if player in last_played and day - last_played[player] > ELO_DECAY_AFTER_DAYS:
                gap = day - last_played[player]
                overall[player] = decay_elo(overall[player], gap)
                for s in by_surface.get(player, {}):
                    by_surface[player][s] = decay_elo(by_surface[player][s], gap)

        w_elo = overall.get(winner, ELO_DEFAULT)
        l_elo = overall.get(loser, ELO_DEFAULT)
        w_elo_s = by_surface.get(winner, {}).get(surface, w_elo)
        l_elo_s = by_surface.get(loser, {}).get(surface, l_elo)
        winner_elo[i], loser_elo[i] = w_elo, l_elo
        winner_elo_surface[i], loser_elo_surface[i] = w_elo_s, l_elo_s

        w_count, l_count = career_count.get(winner, 0), career_count.get(loser, 0)
        w_count_s = surface_count.get(winner, {}).get(surface, 0)
        l_count_s = surface_count.get(loser, {}).get(surface, 0)

        winner_sets, loser_sets = parse_sets(scores[i])
        total_sets = winner_sets + loser_sets
        margin = ELO_MOV_NORM * (winner_sets / total_sets) ** 0.5 if total_sets else 1.0

        surprise = 1.0 - expected_score(w_elo, l_elo)            # how unexpected the win was
        surprise_s = 1.0 - expected_score(w_elo_s, l_elo_s)
        overall[winner] = w_elo + k_factor(w_count, level) * margin * surprise
        overall[loser] = l_elo - k_factor(l_count, level) * margin * surprise
        by_surface.setdefault(winner, {})[surface] = w_elo_s + k_factor(w_count_s, level) * margin * surprise_s
        by_surface.setdefault(loser, {})[surface] = l_elo_s - k_factor(l_count_s, level) * margin * surprise_s

        career_count[winner], career_count[loser] = w_count + 1, l_count + 1
        surface_count.setdefault(winner, {})[surface] = w_count_s + 1
        surface_count.setdefault(loser, {})[surface] = l_count_s + 1
        last_played[winner] = last_played[loser] = day

        if (i + 1) % 50_000 == 0:
            logger.info("  Elo: %d / %d matches", i + 1, n)

    final = {
        player: {"overall": rating,
                 **{s: by_surface.get(player, {}).get(s, rating) for s in SURFACES},
                 "last_ordinal": float(last_played.get(player, 0))}
        for player, rating in overall.items()
    }
    ratings = matches.copy()
    ratings["winner_elo"], ratings["loser_elo"] = winner_elo, loser_elo
    ratings["winner_elo_surface"], ratings["loser_elo_surface"] = winner_elo_surface, loser_elo_surface
    logger.info("Elo ratings computed for %d players", len(final))
    return ratings, final
