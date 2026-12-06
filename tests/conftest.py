"""Shared test fixtures providing synthetic ATP match data."""

import pandas as pd
import pytest


def _make_match_row(
    date: str,
    winner_id: str,
    loser_id: str,
    winner_name: str,
    loser_name: str,
    surface: str = "Hard",
    tourney_level: str = "A",
    score: str = "6-3 6-4",
    best_of: int = 3,
    winner_rank: int = 10,
    loser_rank: int = 20,
    winner_rank_points: int = 2000,
    loser_rank_points: int = 1000,
) -> dict:
    """Build a single synthetic ATP match row with all required columns."""
    return {
        "tourney_date": date.replace("-", ""),
        "match_date": pd.Timestamp(date),
        "winner_id": winner_id,
        "loser_id": loser_id,
        "winner_name": winner_name,
        "loser_name": loser_name,
        "winner_ioc": "ESP",
        "loser_ioc": "SRB",
        "surface": surface,
        "tourney_level": tourney_level,
        "score": score,
        "best_of": best_of,
        "winner_rank": winner_rank,
        "loser_rank": loser_rank,
        "winner_rank_points": winner_rank_points,
        "loser_rank_points": loser_rank_points,
        "tourney_id": "2020-0101",
        # Serve stats for winner
        "w_ace": 8,
        "w_df": 2,
        "w_svpt": 60,
        "w_1stIn": 40,
        "w_1stWon": 30,
        "w_2ndWon": 12,
        "w_bpFaced": 4,
        "w_bpSaved": 3,
        # Serve stats for loser
        "l_ace": 4,
        "l_df": 4,
        "l_svpt": 55,
        "l_1stIn": 35,
        "l_1stWon": 20,
        "l_2ndWon": 9,
        "l_bpFaced": 6,
        "l_bpSaved": 2,
    }


@pytest.fixture
def small_matches() -> pd.DataFrame:
    """Synthetic ATP matches for two players across multiple years.

    Contains enough matches per player to exceed MIN_MATCHES_FOR_STATS (5).
    Spans 2019-2024 to allow temporal split tests.
    """
    rows = []
    # Player A vs Player B: A wins most
    pairs = [
        ("p_a", "p_b", "Player A", "Player B"),
        ("p_a", "p_c", "Player A", "Player C"),
        ("p_b", "p_c", "Player B", "Player C"),
    ]
    dates_early = [
        "2019-01-15", "2019-03-10", "2019-06-01", "2019-09-05", "2019-11-20",
        "2020-02-14", "2020-05-10", "2020-07-22", "2020-10-15", "2020-12-01",
        "2021-01-20", "2021-04-05", "2021-06-18", "2021-09-10", "2021-11-25",
        "2022-02-08", "2022-05-20", "2022-07-14", "2022-10-30", "2022-12-10",
    ]
    dates_late = [
        "2023-02-01", "2023-05-10", "2023-08-15", "2023-11-01",
        "2024-01-15", "2024-04-20", "2024-07-05",
    ]

    for date in dates_early:
        for winner_id, loser_id, winner_name, loser_name in pairs:
            rows.append(_make_match_row(
                date, winner_id, loser_id, winner_name, loser_name,
                surface="Hard", tourney_level="A",
            ))

    for date in dates_late:
        for winner_id, loser_id, winner_name, loser_name in pairs:
            rows.append(_make_match_row(
                date, winner_id, loser_id, winner_name, loser_name,
                surface="Hard", tourney_level="A",
            ))

    df = pd.DataFrame(rows)
    df = df.sort_values("match_date").reset_index(drop=True)
    return df


@pytest.fixture
def matches_with_retirements(small_matches: pd.DataFrame) -> pd.DataFrame:
    """Adds retirement and walkover rows to small_matches fixture."""
    extra_rows = [
        _make_match_row("2021-07-01", "p_a", "p_b", "Player A", "Player B", score="3-6 RET"),
        _make_match_row("2021-08-01", "p_b", "p_c", "Player B", "Player C", score="W/O"),
        _make_match_row("2021-09-01", "p_a", "p_c", "Player A", "Player C", score="6-4 DEF"),
    ]
    combined = pd.concat([small_matches, pd.DataFrame(extra_rows)], ignore_index=True)
    return combined.sort_values("match_date").reset_index(drop=True)
