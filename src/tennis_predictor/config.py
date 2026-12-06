"""Paths and constants shared across the package.

Every tunable number lives here, so a reader can see all modelling choices in one place.
Paths are relative to the working directory: run commands from the project root.
"""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR = Path("data")
TML_DIR = DATA_DIR / "tml"                      # TennisMyLife match CSVs
ODDS_DIR = DATA_DIR / "odds"                    # tennis-data.co.uk {year}.xlsx files (placed by hand)
FEATURE_DB_PATH = DATA_DIR / "tennis.db"        # SQLite feature cache
POLYMARKET_DB_PATH = DATA_DIR / "polymarket.db"

MODELS_DIR = Path("models")
MODEL_PATH = MODELS_DIR / "tennis_predictor.json"
BEST_PARAMS_PATH = MODELS_DIR / "best_params.json"
FEATURE_IMPORTANCE_PATH = MODELS_DIR / "feature_importance.png"

# ── Data ─────────────────────────────────────────────────────────────────────
START_YEAR = 2000

# Score strings containing any of these mark a match that was not played to the end.
INCOMPLETE_SCORE_MARKERS = ("RET", "W/O", "DEF", "ABD", "UNF")

# Level code -> prestige value used as a feature. TML codes are mapped to these in data.py.
TOURNAMENT_LEVEL_VALUES = {
    "G": 4,   # Grand Slam
    "M": 3,   # Masters 1000
    "F": 3,   # Tour Finals
    "A": 2,   # ATP 500
    "S": 1,   # ATP 250
    "D": 1,   # Davis Cup
    "T": 1,   # team events (United Cup, Laver Cup)
    "O": 1,   # Olympics
    "C": 0,   # Challenger
}
DEFAULT_LEVEL_VALUE = 1

# Round code -> depth in the draw, used as a feature (unknown rounds count as R32).
ROUND_VALUES = {"R128": 1, "R64": 2, "R32": 3, "R16": 4, "QF": 5, "SF": 6, "F": 7,
                "RR": 3, "BR": 2, "ER": 1}
DEFAULT_ROUND_VALUE = 3

# ── Features ─────────────────────────────────────────────────────────────────
MIN_MATCHES_FOR_STATS = 5          # fewer earlier matches than this -> the stat is NaN
FORM_WINDOWS_WEEKS = (10, 20, 52)  # recent-form look-back windows
FATIGUE_WINDOWS_DAYS = (7, 14)     # "matches played in the last N days"
H2H_HALF_LIFE_YEARS = 3.0          # older head-to-head meetings count less

# ── Elo ──────────────────────────────────────────────────────────────────────
ELO_DEFAULT = 1500.0
ELO_SCALE = 400.0                  # rating gap that means 10:1 odds
ELO_K_BY_EXPERIENCE = ((30, 40.0), (100, 30.0))  # (career matches below, K); otherwise ELO_K_FLOOR
ELO_K_FLOOR = 20.0
ELO_K_PRESTIGE = {"G": 1.5, "M": 1.3, "F": 1.3, "A": 1.1, "S": 1.0, "O": 1.0,
                  "D": 0.8, "T": 0.8, "C": 0.8}
ELO_DECAY_AFTER_DAYS = 90          # inactivity shorter than this has no effect
ELO_DECAY_HALF_LIFE_DAYS = 365.25 * 3
ELO_MOV_NORM = 1.0 / 0.9313        # keeps the average margin-of-victory multiplier at 1

# ── Model ────────────────────────────────────────────────────────────────────
TRAIN_END_YEAR = 2022              # train on <= this year, test on later years
VALIDATION_FRACTION = 0.1          # most recent share of training rows used for early stopping
SAMPLE_WEIGHT_HALF_LIFE_YEARS = 3.0
RANDOM_SEED = 42

DEFAULT_XGB_PARAMS = {             # used when models/best_params.json is absent
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "early_stopping_rounds": 50,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}
