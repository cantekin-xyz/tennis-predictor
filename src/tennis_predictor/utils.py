"""Small helpers shared by several modules."""

import logging
import re
import unicodedata

import numpy as np
import pandas as pd

from tennis_predictor.config import (DEFAULT_LEVEL_VALUE, DEFAULT_ROUND_VALUE, INCOMPLETE_SCORE_MARKERS,
                                     ROUND_VALUES, SAMPLE_WEIGHT_HALF_LIFE_YEARS, TOURNAMENT_LEVEL_VALUES)

SECONDS_PER_YEAR = 365.25 * 86400


def normalize_name(name: str) -> str:
    """Strip accents and lowercase a player name, e.g. 'Gaël Monfils' -> 'gael monfils'.

    Args:
        name: Raw player name.

    Returns:
        ASCII, lowercase, trimmed name.
    """
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return ascii_name.strip().lower()


def is_completed_match(score: str | None) -> bool:
    """Return True if a score describes a match played to the end.

    Args:
        score: Score string such as '6-4 6-3'; retirements contain 'RET', walkovers 'W/O'.

    Returns:
        False for missing scores and for any score containing an INCOMPLETE_SCORE_MARKERS code.
    """
    if score is None or pd.isna(score):
        return False
    upper = str(score).upper()
    return not any(marker in upper for marker in INCOMPLETE_SCORE_MARKERS)


def parse_sets(score: str | None) -> tuple[int, int]:
    """Count sets won by the winner and by the loser in a score string.

    Args:
        score: Score such as '6-3 3-6 7-6(4)'; tiebreak points in brackets are ignored.

    Returns:
        (winner_sets, loser_sets); (0, 0) for missing or unparseable scores.
    """
    if not isinstance(score, str):
        return 0, 0
    winner_sets = loser_sets = 0
    for set_score in score.split():
        set_score = re.sub(r"\(\d+\)", "", set_score)
        if "-" not in set_score:
            continue
        try:
            games_a, games_b = (int(x) for x in set_score.split("-", 1))
        except ValueError:
            continue
        if games_a > games_b:
            winner_sets += 1
        elif games_b > games_a:
            loser_sets += 1
    return winner_sets, loser_sets


def tournament_level_value(level: str | None) -> int:
    """Map a level code ('G', 'M', 'A', 'S', 'C', ...) to its prestige value (see config)."""
    if level is None or pd.isna(level):
        return DEFAULT_LEVEL_VALUE
    return TOURNAMENT_LEVEL_VALUES.get(str(level).upper(), DEFAULT_LEVEL_VALUE)


def round_value(round_code: str | None) -> int:
    """Map a round code ('R128' ... 'F') to its depth in the draw (see config)."""
    return ROUND_VALUES.get(str(round_code).strip().upper(), DEFAULT_ROUND_VALUE)


def recency_weights(dates: pd.Series, half_life_years: float = SAMPLE_WEIGHT_HALF_LIFE_YEARS) -> np.ndarray:
    """Exponential-decay sample weights: a match half_life_years older counts half as much.

    Args:
        dates: Match dates.
        half_life_years: Age (relative to the newest date) at which the weight halves.

    Returns:
        Float array aligned with ``dates``, scaled to mean 1.
    """
    years_ago = (dates.max() - dates).dt.total_seconds().to_numpy() / SECONDS_PER_YEAR
    weights = np.exp(-np.log(2) / half_life_years * years_ago)
    return weights / weights.mean()


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the root logger with timestamps and module names."""
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
