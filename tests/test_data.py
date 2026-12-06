"""Tests for the TennisMyLife (TML) match loader."""

from pathlib import Path

import pandas as pd
import pytest

from tennis_predictor.data import load_matches

_COLS = ["tourney_id", "tourney_name", "surface", "tourney_level", "tourney_date",
         "match_num", "round", "winner_id", "winner_name", "loser_id", "loser_name", "score"]


def _write(path: Path, rows: list) -> None:
    pd.DataFrame(rows, columns=_COLS).to_csv(path, index=False)


@pytest.fixture
def tml_dir(tmp_path: Path) -> Path:
    d = tmp_path / "tml"
    d.mkdir()
    _write(d / "2025.csv", [
        ["2025-1", "Doha", "Hard", "500", 20250105, 2, "SF", "A0E2", "Carlos Alcaraz", "S0AG", "Jannik Sinner", "6-4 6-4"],
        ["2025-1", "Doha", "Hard", "500", 20250105, 1, "R16", "S0AG", "Jannik Sinner", "Z355", "Alexander Zverev", "6-3 6-3"],
        ["2025-2", "Pune", "Hard", "250", 20250103, 1, "R32", "Z355", "Alexander Zverev", "D0AG", "Novak Djokovic", "W/O"],
        ["2025-3", "United Cup", "Hard", "A", 20250102, 1, "RR", "D0AG", "Novak Djokovic", "A0E2", "Carlos Alcaraz", "7-6(3) 6-4"],
        ["2025-4", "Australian Open", "Hard", "G", 20250120, 1, "R128", "S0AG", "Jannik Sinner", "A0E2", "Carlos Alcaraz", "6-3 2-1 RET"],
    ])
    _write(d / "2025_challenger.csv", [
        ["2025-9", "Canberra", "Hard", "C", 20250104, 1, "R32", "X001", "Some Player", "X002", "Other Player", "6-2 6-2"],
    ])
    _write(d / "1999.csv", [
        ["1999-1", "Old", "Clay", "250", 19990101, 1, "F", "OLD1", "Old One", "OLD2", "Old Two", "6-0 6-0"],
    ])
    return d


def test_filters_incomplete_and_old_years(tml_dir: Path) -> None:
    m = load_matches(tml_dir, start_year=2000)
    assert len(m) == 4  # W/O, RET and the 1999 file are excluded
    assert not m["score"].str.contains("RET|W/O").any()


def test_level_codes_mapped(tml_dir: Path) -> None:
    m = load_matches(tml_dir)
    by_name = dict(zip(m["tourney_name"], m["tourney_level"]))
    assert by_name["Doha"] == "A"          # TML 500 -> internal ATP 500
    assert by_name["United Cup"] == "T"    # TML A (team event) -> T
    assert by_name["Canberra"] == "C"


def test_challenger_flag_and_exclusion(tml_dir: Path) -> None:
    m = load_matches(tml_dir)
    assert m.loc[m["tourney_name"] == "Canberra", "is_challenger"].all()
    assert not m.loc[m["tourney_name"] != "Canberra", "is_challenger"].any()
    tour_only = load_matches(tml_dir, include_challengers=False)
    assert "Canberra" not in set(tour_only["tourney_name"])


def test_sorted_by_date_then_round_with_string_ids(tml_dir: Path) -> None:
    m = load_matches(tml_dir)
    assert m["match_date"].is_monotonic_increasing
    doha = m[m["tourney_name"] == "Doha"]
    assert list(doha["round"]) == ["R16", "SF"]  # same day: earlier round first
    assert m["winner_id"].map(type).eq(str).all()


def test_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_matches(tmp_path)
