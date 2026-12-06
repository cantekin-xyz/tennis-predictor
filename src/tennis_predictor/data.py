"""Download and load ATP match results from TennisMyLife (TML).

Source: https://stats.tennismylife.org/tennis-match-database. TML uses Jeff Sackmann's
``tennis_atp`` column layout (one row per match, ``winner_*`` / ``loser_*`` columns,
``w_*`` / ``l_*`` serve statistics) with three differences handled here:

- ``tourney_date`` is the day the match was played (Sackmann: the tournament's start date).
- Player IDs are ATP codes such as ``"A0E2"``, so they are read as strings.
- Level codes ``250`` / ``500`` / ``A`` (team events) become ``S`` / ``A`` / ``T``.

Tour files are named ``<year>.csv`` and Challenger files ``<year>_challenger.csv``.
"""

import datetime
import logging
import re
from pathlib import Path

import pandas as pd
import requests

from tennis_predictor.config import START_YEAR, TML_DIR
from tennis_predictor.utils import is_completed_match

logger = logging.getLogger(__name__)

TML_FILES_URL = "https://stats.tennismylife.org/data/"
TML_INDEX_URL = "https://stats.tennismylife.org/api/data-files"
FILE_NAME_RE = re.compile(r"^(?P<year>\d{4})(?P<challenger>_challenger)?\.csv$")

TML_LEVEL_CODES = {"250": "S", "500": "A", "A": "T"}

# Same-day matches are ordered by round so Elo updates follow the draw.
ROUND_ORDER = {"R128": 1, "R64": 2, "R32": 3, "RR": 3, "R16": 4, "QF": 5, "SF": 6, "BR": 6, "F": 7}


def _is_wanted(file_name: str, start_year: int, include_challengers: bool) -> bool:
    """True for match files from start_year on, optionally excluding Challenger files."""
    match = FILE_NAME_RE.match(file_name)
    if not match or int(match["year"]) < start_year:
        return False
    return include_challengers or not match["challenger"]


def download_matches(tml_dir: Path = TML_DIR, start_year: int = START_YEAR,
                     include_challengers: bool = True) -> list[Path]:
    """Download the TML match files into ``tml_dir``.

    Past years are skipped when already on disk. The current year is always fetched again
    (TML updates it daily); if that fails, the existing copy is kept.

    Args:
        tml_dir: Destination folder.
        start_year: First year to download.
        include_challengers: Also download the Challenger files.

    Returns:
        Paths of all wanted files present after the run.
    """
    tml_dir.mkdir(parents=True, exist_ok=True)
    this_year = datetime.date.today().year
    try:
        response = requests.get(TML_INDEX_URL, timeout=30)
        response.raise_for_status()
        names = [f["name"] for f in response.json().get("files", [])]
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Could not read the TML file index (%s); guessing file names.", exc)
        names = [f"{year}{suffix}.csv" for year in range(start_year, this_year + 1)
                 for suffix in ("", "_challenger")]

    present = []
    for name in sorted(n for n in names if _is_wanted(n, start_year, include_challengers)):
        path = tml_dir / name
        if path.exists() and int(FILE_NAME_RE.match(name)["year"]) < this_year:
            present.append(path)
            continue
        try:
            logger.info("Downloading %s%s", TML_FILES_URL, name)
            response = requests.get(TML_FILES_URL + name, timeout=60)
            response.raise_for_status()
            path.write_bytes(response.content)
            present.append(path)
        except requests.RequestException as exc:
            logger.warning("Failed to download %s: %s", name, exc)
            if path.exists():
                present.append(path)
    logger.info("%d TML files in %s", len(present), tml_dir)
    return present


def load_matches(tml_dir: Path = TML_DIR, start_year: int = START_YEAR,
                 include_challengers: bool = True) -> pd.DataFrame:
    """Load all completed matches, sorted in the order they were played.

    Args:
        tml_dir: Folder with the TML CSV files.
        start_year: First year to include.
        include_challengers: Include Challenger matches.

    Returns:
        One row per completed match with the TML columns plus ``match_date`` (datetime)
        and ``is_challenger`` (bool). Retirements, walkovers and defaults are removed.
        Rows are sorted by date, then round, then tournament and match number.

    Raises:
        FileNotFoundError: If no usable CSV files are found.
    """
    files = sorted(p for p in Path(tml_dir).glob("*.csv") if _is_wanted(p.name, start_year, include_challengers))
    if not files:
        raise FileNotFoundError(f"No TML match CSVs in '{tml_dir}'. Run `python -m tennis_predictor --download`.")

    frames = []
    for path in files:
        try:
            frame = pd.read_csv(path, low_memory=False,
                                dtype={"winner_id": str, "loser_id": str, "tourney_level": str})
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            logger.warning("Could not read %s: %s", path, exc)
            continue
        frame["is_challenger"] = bool(FILE_NAME_RE.match(path.name)["challenger"])
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No readable TML CSVs in '{tml_dir}'.")

    matches = pd.concat(frames, ignore_index=True)
    matches["tourney_level"] = matches["tourney_level"].astype(str).str.strip().replace(TML_LEVEL_CODES)
    matches["match_date"] = pd.to_datetime(matches["tourney_date"].astype(str), format="%Y%m%d", errors="coerce")
    matches = matches.loc[matches["match_date"].notna() & matches["score"].map(is_completed_match)]
    logger.info("Loaded %d completed matches from %d files", len(matches), len(frames))

    round_order = matches["round"].map(ROUND_ORDER).fillna(0)
    order = (matches.assign(_round_order=round_order)
             .sort_values(["match_date", "_round_order", "tourney_id", "match_num"], kind="mergesort").index)
    return matches.loc[order].reset_index(drop=True)
