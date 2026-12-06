"""Bookmaker closing odds from tennis-data.co.uk, linked to TML matches.

The yearly files (``data/odds/{year}.xlsx``) contain ATP tour results with closing odds from
Pinnacle (PSW/PSL; missing from January 2026), Bet365 (B365W/B365L) and the market average
(AvgW/AvgL). The site blocks scripted downloads, so the files are placed by hand.

The files name players as "Last F." (e.g. "O Connell C.") while TML uses "First Last", so
both are reduced to a key of surname plus first initial ("oconnell_c") and joined on the
winner and loser keys within a date window. Used only by the market experiments.
"""

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from tennis_predictor.config import ODDS_DIR
from tennis_predictor.features import match_ids

logger = logging.getLogger(__name__)

# Allowed (odds date - match_date) in days. Older TML files date every match at the
# tournament start, so odds can be up to two weeks later at a Slam. The closest date wins.
DATE_WINDOW_DAYS = (-2, 14)


def load_odds(years: list[int], odds_dir: Path = ODDS_DIR) -> pd.DataFrame:
    """Read the odds files for ``years``, keeping completed matches only.

    Returns:
        The tennis-data rows (Date as datetime, Winner, Loser, PSW, PSL, B365W, ...);
        empty if no file could be read.
    """
    frames = []
    for year in years:
        path = Path(odds_dir) / f"{year}.xlsx"
        if not path.exists():
            continue
        try:
            frames.append(pd.read_excel(path))
        except (OSError, ValueError) as exc:
            logger.warning("Could not read %s: %s", path, exc)
    if not frames:
        logger.warning("No odds files found in %s for %s", odds_dir, years)
        return pd.DataFrame()
    odds = pd.concat(frames, ignore_index=True)
    odds["Date"] = pd.to_datetime(odds["Date"], errors="coerce")
    if "Comment" in odds:
        odds = odds[odds["Comment"].str.strip().str.lower() == "completed"]
    return odds.reset_index(drop=True)


def name_key(name: str, surname_first: bool) -> str:
    """Surname plus first initial, without spaces or punctuation.

    Args:
        name: "Last F." when ``surname_first`` (tennis-data), otherwise "First Last" (TML).
        surname_first: Which of the two formats ``name`` is in.

    Returns:
        A key such as 'oconnell_c' (both "O Connell C." and "Christopher Oconnell" give it).
    """
    if not isinstance(name, str) or not name.strip():
        return ""
    tokens = name.split()
    if len(tokens) == 1:
        return re.sub(r"[^a-z0-9]", "", tokens[0].lower()) + "_"
    if surname_first:
        surname, initial = tokens[:-1], tokens[-1].strip(".")[:1]
    else:
        surname, initial = tokens[1:], tokens[0][:1]
    return f"{re.sub(r'[^a-z0-9]', '', ''.join(surname).lower())}_{initial.lower()}"


def link_odds(matches: pd.DataFrame, odds: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Attach odds columns to the matches they belong to.

    Args:
        matches: Rows with winner_name, loser_name and match_date (match_id is added if absent).
        odds: Output of ``load_odds``.
        columns: Odds columns to carry over, e.g. ["PSW", "PSL"].

    Returns:
        One row per linked match: the ``matches`` columns plus ``columns``. Each match and
        each odds row is used at most once; when several fit, the closest date wins.
    """
    left = matches.copy()
    if "match_id" not in left:
        left["match_id"] = match_ids(left)
    left["winner_key"] = left["winner_name"].map(lambda n: name_key(n, surname_first=False))
    left["loser_key"] = left["loser_name"].map(lambda n: name_key(n, surname_first=False))
    left["_date"] = pd.to_datetime(left["match_date"]).dt.normalize()

    right = pd.DataFrame({
        "winner_key": odds["Winner"].map(lambda n: name_key(n, surname_first=True)),
        "loser_key": odds["Loser"].map(lambda n: name_key(n, surname_first=True)),
        "_odds_date": odds["Date"].dt.normalize(),
        "_odds_row": np.arange(len(odds)),
        **{c: odds[c] for c in columns if c in odds},
    })

    joined = left.merge(right, on=["winner_key", "loser_key"], how="inner")
    gap = (joined["_odds_date"] - joined["_date"]).dt.days
    joined = joined[gap.between(*DATE_WINDOW_DAYS)].assign(_gap=gap.abs())
    joined = (joined.sort_values("_gap").drop_duplicates("match_id").drop_duplicates("_odds_row")
              .drop(columns=["_gap", "_odds_row", "_odds_date", "_date", "winner_key", "loser_key"]))
    return joined.reset_index(drop=True)


def fair_probability(odds_a: float, odds_b: float) -> float:
    """Probability that side A wins implied by decimal odds, with the bookmaker margin removed.

    Example: odds 1.60 / 2.40 imply 0.625 / 0.417 (sum 1.042); dividing by the sum gives 0.60.
    """
    implied_a = 1.0 / odds_a if odds_a > 0 else 0.0
    implied_b = 1.0 / odds_b if odds_b > 0 else 0.0
    total = implied_a + implied_b
    return implied_a / total if total > 0 else np.nan
