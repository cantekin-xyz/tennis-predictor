"""Tests for training, evaluation, the feature cache and prediction."""

import numpy as np
import pandas as pd
import pytest

from tennis_predictor import feature_cache
from tennis_predictor.config import TRAIN_END_YEAR
from tennis_predictor.features import FEATURE_COLUMNS, build_features
from tennis_predictor.model import evaluate, fit, predict_proba, rank_baseline_accuracy, temporal_split
from tennis_predictor.predict import PredictionContext, predict_match

SMALL_PARAMS = {"n_estimators": 20, "max_depth": 3, "eval_metric": "logloss", "early_stopping_rounds": 5}


@pytest.fixture
def features(small_matches: pd.DataFrame) -> pd.DataFrame:
    return build_features(small_matches)


def test_temporal_split_has_no_overlap(features: pd.DataFrame) -> None:
    train, test = temporal_split(features)
    boundary = pd.Timestamp(f"{TRAIN_END_YEAR}-12-31")
    assert (train["match_date"] <= boundary).all() and (test["match_date"] > boundary).all()
    assert len(train) + len(test) == len(features)


def test_fit_and_evaluate(features: pd.DataFrame) -> None:
    train, test = temporal_split(features)
    model = fit(train, params=SMALL_PARAMS)
    proba = predict_proba(model, test)
    assert ((proba >= 0) & (proba <= 1)).all()
    metrics = evaluate(model, test)
    assert set(metrics) == {"accuracy", "log_loss", "auc_roc", "rank_baseline_accuracy"}
    assert 0 <= metrics["accuracy"] <= 1 and metrics["log_loss"] > 0


def test_rank_baseline_skips_unknown_rankings() -> None:
    rows = pd.DataFrame({"diff_ranking": [-5.0, 3.0, np.nan], "target": [1, 0, 0]})
    assert rank_baseline_accuracy(rows) == 1.0


def test_feature_cache_round_trip(features: pd.DataFrame, tmp_path) -> None:
    conn = feature_cache.connect(tmp_path / "cache.db")
    assert feature_cache.save_features(conn, features) == len(features)
    assert feature_cache.save_features(conn, features) == 0          # duplicates are skipped
    feature_cache.set_schema_version(conn)
    assert feature_cache.is_schema_current(conn)
    assert feature_cache.last_match_date(conn) == features["match_date"].max()
    loaded = feature_cache.load_features(conn).set_index("match_id")
    pd.testing.assert_frame_equal(loaded.loc[features["match_id"], FEATURE_COLUMNS].reset_index(drop=True),
                                  features[FEATURE_COLUMNS].reset_index(drop=True), check_dtype=False)


def test_predict_known_and_unknown_players(small_matches: pd.DataFrame, features: pd.DataFrame) -> None:
    model = fit(features, params=SMALL_PARAMS)
    context = PredictionContext.from_matches(small_matches)
    for p1, p2 in [("Player A", "Player B"), ("Nobody One", "Nobody Two")]:
        result = predict_match(model, context, p1, p2, "Hard", today=pd.Timestamp("2025-01-01"))
        assert 0 <= result["player1_win_prob"] <= 1
        assert result["player1_win_prob"] + result["player2_win_prob"] == pytest.approx(1.0)
    assert context.player_id("PLAYER a") == "p_a"                     # case-insensitive lookup


def test_feature_columns_are_unique() -> None:
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS)) == 26
