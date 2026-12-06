"""Tests for the feature pipeline."""

import numpy as np
import pandas as pd

from tennis_predictor.features import FEATURE_COLUMNS, build_features, head_to_head, player_histories, player_stats
from tennis_predictor.utils import is_completed_match, parse_sets


def test_completed_match_filter() -> None:
    assert is_completed_match("6-3 6-4")
    for score in ["3-6 RET", "W/O", "6-4 DEF", None, float("nan")]:
        assert not is_completed_match(score)


def test_parse_sets_handles_tiebreaks_and_junk() -> None:
    assert parse_sets("6-3 3-6 7-6(4)") == (2, 1)
    assert parse_sets("") == (0, 0)
    assert parse_sets(None) == (0, 0)


def test_one_row_per_match_with_all_columns(small_matches: pd.DataFrame) -> None:
    features = build_features(small_matches)
    assert len(features) == len(small_matches)
    assert list(features.columns[:len(FEATURE_COLUMNS)]) == FEATURE_COLUMNS
    assert set(features["target"]) <= {0, 1}
    assert pd.api.types.is_datetime64_any_dtype(features["match_date"])


def test_context_features_never_missing(small_matches: pd.DataFrame) -> None:
    features = build_features(small_matches)
    for column in ["tourney_level_value", "best_of", "round_value", "diff_elo_overall"]:
        assert features[column].notna().all(), column


def test_history_features_fill_in_after_warmup(small_matches: pd.DataFrame) -> None:
    late = build_features(small_matches).iloc[len(small_matches) // 2:]
    for column in ["diff_career_win_rate", "diff_form_52w", "diff_ace_rate", "h2h_win_rate"]:
        assert late[column].notna().any(), column


def test_no_leakage_from_later_matches(small_matches: pd.DataFrame) -> None:
    """Rows for earlier matches must not change when later matches are added."""
    early = small_matches[small_matches["match_date"] < pd.Timestamp("2022-01-01")].reset_index(drop=True)
    full_rows = build_features(small_matches).set_index("match_id")
    early_rows = build_features(early).set_index("match_id")
    # The player 1 / player 2 coin flip is seeded by row position, so the early rows keep their orientation.
    assert (full_rows.loc[early_rows.index, "player1_id"] == early_rows["player1_id"]).all()
    pd.testing.assert_frame_equal(full_rows.loc[early_rows.index, FEATURE_COLUMNS], early_rows[FEATURE_COLUMNS])


def test_stats_ignore_the_match_day_itself(small_matches: pd.DataFrame) -> None:
    histories = player_histories(small_matches)
    first_day = small_matches["match_date"].min()
    stats = player_stats(histories["p_a"], first_day, "Hard")
    assert np.isnan(stats["career_win_rate"]) and stats["matches_7d"] == 0
    assert np.isnan(head_to_head(histories["p_a"], "p_b", first_day, "Hard", "A")["overall"])


def test_unknown_player_gives_missing_stats() -> None:
    stats = player_stats(None, pd.Timestamp("2024-01-01"), "Hard")
    assert np.isnan(stats["ace_rate"]) and np.isnan(stats["days_since_last_match"]) and stats["matches_14d"] == 0
