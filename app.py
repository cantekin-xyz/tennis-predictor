"""Streamlit app: predict a match and compare the model with market prices.

Run with ``streamlit run app.py --server.port 8502`` after downloading data and training.
"""

import json

import pandas as pd
import streamlit as st

from tennis_predictor.data import load_matches
from tennis_predictor.model import load_model
from tennis_predictor.odds import fair_probability
from tennis_predictor.polymarket.client import list_match_markets
from tennis_predictor.polymarket.mapping import full_name_from_title, name_key
from tennis_predictor.predict import PredictionContext, predict_match
from tennis_predictor.utils import setup_logging

setup_logging()

LEVELS = {"G": "Grand Slam", "M": "Masters 1000", "A": "ATP 500", "S": "ATP 250", "C": "Challenger"}
ROUNDS = ["R128", "R64", "R32", "R16", "QF", "SF", "F"]
WIN_COLOUR, LOSE_COLOUR = "#2ecc71", "#e74c3c"
MARKET_NOTE = (
    "**This is a prediction, not betting advice.** Out-of-sample tests (2023–2026) show that "
    "closing bookmaker odds and Polymarket's pre-match price are *more* accurate than this model "
    "(log loss about 0.575–0.587 against 0.60–0.62). When the model disagrees with the market, the "
    "market is usually right: betting on those disagreements lost money (ROI −0.5% to −8.5%). "
    "See `experiments/FINDINGS.md`."
)


# ── Cached data ──────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading match history and building player statistics (first run only)…")
def load_history() -> tuple[pd.DataFrame, PredictionContext]:
    """All completed matches and the prediction context built from them."""
    matches = load_matches()
    return matches, PredictionContext.from_matches(matches)


@st.cache_resource(show_spinner="Loading model…")
def cached_model():
    """The trained model from models/."""
    return load_model()


@st.cache_data(show_spinner=False)
def recent_players(_matches: pd.DataFrame, since_year: int = 2015) -> list[str]:
    """Names of players with a match since ``since_year``, most recently active first."""
    recent = _matches[_matches["match_date"].dt.year >= since_year]
    last_seen = pd.concat([recent.set_index("winner_name")["match_date"],
                           recent.set_index("loser_name")["match_date"]]).groupby(level=0).max()
    return last_seen.sort_values(ascending=False).index.tolist()


@st.cache_data(ttl=300, show_spinner=False)
def open_polymarket_markets() -> list[dict]:
    """Open Polymarket match markets with their current prices (refreshed every 5 minutes)."""
    try:
        markets = list_match_markets(closed=False)
    except Exception:  # noqa: BLE001 - the app works without Polymarket
        return []
    rows = []
    for market in markets:
        try:
            prices = [float(x) for x in json.loads(market.outcome_prices)]
        except (TypeError, ValueError):
            continue
        if len(prices) != 2 or min(prices) <= 0.001:   # resolved but not yet closed
            continue
        keys = [name_key(full_name_from_title(market.title, o)) for o in (market.outcome0, market.outcome1)]
        rows.append({"title": market.title, "url": f"https://polymarket.com/event/{market.slug}",
                     "keys": keys, "prices": prices})
    return rows


def polymarket_prices(player1: str, player2: str) -> dict | None:
    """Current Polymarket prices for an open market between the two players, from player 1's side."""
    wanted = [name_key(player1), name_key(player2)]
    for market in open_polymarket_markets():
        if market["keys"] in (wanted, wanted[::-1]):
            p1 = market["prices"][market["keys"].index(wanted[0])]
            return {"title": market["title"], "url": market["url"], "player1": p1, "player2": 1 - p1}
    return None


# ── Page ─────────────────────────────────────────────────────────────────────

def probability_card(name: str, probability: float, favourite: bool) -> None:
    """A coloured box with a player's name and win probability."""
    colour = WIN_COLOUR if favourite else LOSE_COLOUR
    st.markdown(
        f"<div style='text-align:center; padding:1.5rem; border-radius:12px; background:{colour}22; "
        f"border:2px solid {colour};'><div style='font-size:1.1rem; font-weight:600'>{name}</div>"
        f"<div style='font-size:3rem; font-weight:800; color:{colour}'>{probability:.1%}</div></div>",
        unsafe_allow_html=True)


def comparison(label: str, player1: str, player2: str, p1_market: float, p1_model: float) -> None:
    """Show a market's probabilities next to the model's."""
    st.markdown(f"### {label}")
    left, right = st.columns(2)
    left.metric(player1, f"{p1_market:.1%}", f"model {p1_model - p1_market:+.1%}", delta_color="off")
    right.metric(player2, f"{1 - p1_market:.1%}", f"model {p1_market - p1_model:+.1%}", delta_color="off")


st.title("🎾 Tennis Match Predictor")
st.caption("XGBoost on ATP tour + Challenger matches since 2000 (TennisMyLife): Elo, ranking, age, "
           "schedule, serve and return statistics, form and head to head")

try:
    matches, context = load_history()
    model = cached_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info("Run `python -m tennis_predictor --download`, then `--train`, before starting the app.")
    st.stop()

players = recent_players(matches)
left, middle, right = st.columns([5, 1, 5])
player1 = left.selectbox("Player 1", players, index=players.index("Carlos Alcaraz") if "Carlos Alcaraz" in players else 0)
middle.markdown("<div style='text-align:center; padding-top:2rem; color:#888'>vs</div>", unsafe_allow_html=True)
player2 = right.selectbox("Player 2", players, index=players.index("Jannik Sinner") if "Jannik Sinner" in players else 1)

surface_col, round_col, level_col = st.columns([3, 3, 2])
surface = surface_col.radio("Surface", ["Hard", "Clay", "Grass"], horizontal=True)
round_code = round_col.selectbox("Round", ROUNDS, index=ROUNDS.index("QF"))
level = level_col.selectbox("Level", list(LEVELS), format_func=LEVELS.get)
best_of = 5 if level == "G" else 3

with st.expander("Compare with bookmaker odds (optional; the model never sees them)"):
    odds_left, odds_right = st.columns(2)
    odds1 = odds_left.number_input("Decimal odds, player 1", 1.01, 50.0, 2.0, 0.01, format="%.2f", key="odds1")
    odds2 = odds_right.number_input("Decimal odds, player 2", 1.01, 50.0, 2.0, 0.01, format="%.2f", key="odds2")
    show_odds = st.checkbox("Show the comparison", key="show_odds")

if player1 == player2:
    st.warning("Choose two different players.")
    st.stop()
if not st.button("Predict", type="primary", use_container_width=True):
    st.stop()

result = predict_match(model, context, player1, player2, surface, tourney_level=level,
                       round_code=round_code, best_of=best_of)
p1_prob = result["player1_win_prob"]

st.markdown("### Predicted win probability")
card_left, card_right = st.columns(2)
with card_left:
    probability_card(player1, p1_prob, p1_prob >= 0.5)
with card_right:
    probability_card(player2, 1 - p1_prob, p1_prob < 0.5)

with st.spinner("Checking Polymarket…"):
    market = polymarket_prices(player1, player2)
if market:
    comparison("Polymarket", player1, player2, market["player1"], p1_prob)
    st.caption(f"[{market['title']}]({market['url']})")
else:
    st.caption("No open Polymarket market for this match.")
if show_odds:
    comparison("Bookmaker (margin removed)", player1, player2, fair_probability(odds1, odds2), p1_prob)
st.info(MARKET_NOTE)
