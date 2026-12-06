"""Offline tests for the read-only Polymarket tooling."""

import json

import pandas as pd

from tennis_predictor.polymarket.client import parse_match_market
from tennis_predictor.polymarket import store
from tennis_predictor.polymarket.mapping import PlayerIndex, full_name_from_title, name_key
from tennis_predictor.polymarket.recorder import upcoming_markets


def _event(prices: str = '["0.6", "0.4"]', start: str = "2026-11-16 15:00:00+00") -> dict:
    return {
        "id": 1, "slug": "atp-mejia-wessels-2026-11-16", "title": "Drummondville: Nicolás Mejía vs Louis Wessels",
        "startTime": "2026-11-16T15:00:00Z",
        "markets": [
            {"sportsMarketType": "tennis_first_set_winner", "outcomes": '["A", "B"]', "clobTokenIds": '["x", "y"]'},
            {"sportsMarketType": "moneyline", "conditionId": "0xabc", "outcomes": '["Nicolás Mejía", "Louis Wessels"]',
             "clobTokenIds": json.dumps(["111", "222"]), "outcomePrices": prices, "gameStartTime": start,
             "orderPriceMinTickSize": 0.001, "orderMinSize": 5, "rewardsMaxSpread": 4.5, "rewardsMinSize": 50,
             "secondsDelay": 1, "feesEnabled": True, "volumeNum": "1234.5", "description": "rules"},
        ],
    }


def test_parse_picks_moneyline_and_tournament() -> None:
    m = parse_match_market(_event())
    assert m.condition_id == "0xabc" and m.token0 == "111" and m.token1 == "222"
    assert m.tournament == "Drummondville"
    assert m.game_start == pd.Timestamp("2026-11-16 15:00", tz="UTC")
    assert m.rewards_max_spread == 4.5 and m.resolved_winner is None


def test_resolved_winner() -> None:
    assert parse_match_market(_event('["0", "1"]')).resolved_winner == 1
    assert parse_match_market(_event('["1", "0"]')).resolved_winner == 0
    assert parse_match_market(_event('["0.5", "0.5"]')).resolved_winner is None


def test_upcoming_filters_by_time_and_resolution() -> None:
    now = pd.Timestamp("2026-11-16 10:00", tz="UTC")
    soon = parse_match_market(_event(start="2026-11-16 15:00:00+00"))
    later = parse_match_market(_event(start="2026-11-20 15:00:00+00"))
    done = parse_match_market(_event(prices='["1", "0"]'))
    walkover = parse_match_market(_event(prices='["0.5", "0.5"]'))
    assert upcoming_markets([soon, later, done, walkover], now, hours_ahead=48) == [soon]


def _matches() -> pd.DataFrame:
    return pd.DataFrame({
        "match_date": pd.to_datetime(["2026-10-01", "2026-10-02", "2010-01-01"]),
        "winner_id": ["M001", "W001", "OLD1"], "winner_name": ["Nicolas Mejia", "Louis Wessels", "Louis Wessels"],
        "loser_id": ["X001", "X002", "X003"], "loser_name": ["Some One", "Other Guy", "Third Guy"],
    })


def test_name_key_strips_accents_and_punctuation() -> None:
    assert name_key("Félix Auger-Aliassime") == "felix auger aliassime"


def test_mapping_uses_active_players_only() -> None:
    idx = PlayerIndex(_matches())
    on = pd.Timestamp("2026-11-16", tz="UTC")
    assert idx.lookup("Nicolás Mejía", on) == "M001"
    assert idx.lookup("Louis Wessels", on) == "W001"   # the 2010 namesake is inactive
    assert idx.lookup("Louis Wessels", None) is None   # without a date it is ambiguous
    assert idx.lookup("Some One", on) == "X001"
    assert idx.map_pair("Nicolás Mejía", "Louis Wessels", on) == ("M001", "W001")
    assert idx.map_pair("Nicolás Mejía", "Nobody Known", on) == (None, None)


def test_mapping_fallback_tiers() -> None:
    m = pd.DataFrame({
        "match_date": pd.to_datetime(["2026-10-01", "2026-10-02", "2023-01-01"]),
        "winner_id": ["K001", "B001", "H001"], "winner_name": ["Soonwoo Kwon", "Tomas Barrios Vera", "Casey Hoole"],
        "loser_id": ["Z1", "Z2", "Z3"], "loser_name": ["A A", "B B", "C C"],
    })
    idx = PlayerIndex(m)
    on = pd.Timestamp("2026-11-16", tz="UTC")
    assert idx.lookup("Soon-Woo Kwon", on) == "K001"      # hyphen / spacing
    assert idx.lookup("Tomas Barrios", on) == "B001"      # extra surname in TML
    assert idx.lookup("Casey Hoole", on) == "H001"        # inactive but unique all-time


def test_surname_only_outcomes_use_title() -> None:
    title = "Shanghai Rolex Masters: Felix Auger-Aliassime vs Lorenzo Musetti"
    assert full_name_from_title(title, "Auger-Aliassime") == "Felix Auger-Aliassime"
    assert full_name_from_title(title, "Musetti") == "Lorenzo Musetti"
    assert full_name_from_title(title, "Lorenzo Musetti") == "Lorenzo Musetti"
    assert full_name_from_title("no colon here", "Musetti") == "Musetti"


def test_store_dedupes_unchanged_books(tmp_path) -> None:
    store._last_book.clear()
    conn = store.connect(str(tmp_path / "pm.db"))
    book = {"asset_id": "tok0", "bids": [{"price": "0.6", "size": "10"}], "asks": [{"price": "0.62", "size": "5"}]}
    assert store.save_books(conn, [book], 100) == 1
    assert store.save_books(conn, [book], 130) == 0            # unchanged -> skipped
    changed = dict(book, bids=[{"price": "0.61", "size": "10"}])
    assert store.save_books(conn, [changed], 160) == 1
    rows = conn.execute("SELECT ts, best_bid, best_ask FROM book_snapshots ORDER BY ts").fetchall()
    assert rows == [(100, 0.6, 0.62), (160, 0.61, 0.62)]
    store.save_price_history(conn, "tok0", [{"t": 1, "p": 0.5}, {"t": 2, "p": 0.55}])
    assert conn.execute("SELECT COUNT(*) FROM price_history p JOIN tokens k USING (mkey) "
                        "WHERE k.token_id = 'tok0'").fetchone()[0] == 2
