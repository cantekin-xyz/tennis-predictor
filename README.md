# Tennis Match Predictor

An XGBoost model that predicts ATP tour and Challenger match outcomes from pre-match information
only, plus a set of pre-registered experiments asking the obvious follow-up question: **can it make
money against the betting markets?**

Short answer: the model beats the "higher-ranked player wins" baseline by about 2.4 points of
accuracy, but closing bookmaker odds and Polymarket's pre-match price are both more accurate than
it, and every betting or market-making strategy tested here loses money out of sample. The
experiments that show this are the most useful part of the repository.

## Results

All numbers are out of sample. Training uses matches up to 2022; the test period is 2023 to
May 2026; the holdout (June to November 2026) was scored once, after every modelling decision was
frozen. (`python experiments/04_tour_vs_challenger.py` reproduces this table.)

| Evaluation set | Matches | Log loss | Accuracy | AUC | Rank baseline |
|---|---|---|---|---|---|
| Tour, 2023 – May 2026 | 9,854 | 0.6028 | 66.7% | 0.731 | 64.2% |
| Challenger, 2023 – May 2026 | 20,138 | 0.6341 | 63.8% | 0.692 | 62.0% |
| **Holdout** tour, Jun – Nov 2026 | 1,505 | 0.6126 | 65.5% | 0.722 | 64.2% |
| **Holdout** Challenger, Jun – Nov 2026 | 3,760 | 0.6389 | 62.8% | 0.682 | 60.1% |

The raw model is well calibrated: on the 2023+ test set every confidence bucket from 50% to 80%+
is within 1.4 points of its actual win rate (`python -m tennis_predictor --calibrate`).

Against the markets (lower log loss is better):

| Comparison | Matches | Market | This model |
|---|---|---|---|
| Pinnacle closing odds, tour 2023–2026 | 7,225 | 0.5869 | 0.6063 |
| Polymarket 5 min before start, tour | 1,155 | 0.5758 | 0.5992 |
| Polymarket 5 min before start, Challenger | 3,511 | 0.5755 | 0.6155 |

What the experiments found ([`experiments/FINDINGS.md`](experiments/FINDINGS.md) has the details):

- **More features did not mean overfitting, but half of them are redundant.** A 15-feature subset
  scores the same as the full 26 in walk-forward CV. Elo, ranking, age and fatigue carry most of
  the signal. Three Elo-momentum features made CV log loss worse in 6 of 6 folds and were removed.
- **Adding bookmaker odds as a feature does not beat the odds alone.** A stacker puts a weight of
  about 1.04 on the market and 0.04 on the model.
- **Earlier "profitable betting zones" were in-sample artefacts.** Zones chosen on 2019–2022 went
  from +2% to +8% ROI to a pooled −4.9% (95% CI −12.0% to +1.9%) on 2023–2026.
- **Passive market making on Polymarket loses money.** A replay of 9.58 M public trades across
  11,922 markets lost money in all 20 quoting configurations (net −$23k to −$50k, 95% CI below
  zero). Informed flow moves the price against our fills by about as much as the spread we earn.
- **Early Polymarket prices (24 h before the start) are less accurate**, but the one rule that
  looked profitable failed its pre-registered test (too few bets, settlement P&L within noise). The
  order books that far out hold about $10 at the best ask.

## Quick start

```bash
pip install -e ".[app]"                      # the package, plus Streamlit for the app
python -m tennis_predictor --download        # TennisMyLife CSVs into data/tml/, then the feature cache (~10 min the first time)
python -m tennis_predictor --train           # train on <= 2022, report the 2023+ test set
python -m tennis_predictor --predict --player1 "Jannik Sinner" --player2 "Carlos Alcaraz" --surface Hard --level G --best-of 5
streamlit run app.py --server.port 8502
```

Other commands (all `python -m tennis_predictor ...`; `--help` lists every option):

| Command | What it does |
|---|---|
| `--rebuild-db` | Recompute every feature row (needed after changing `FEATURE_COLUMNS`) |
| `--train-all` | Train on all data with no test set, for use in the app |
| `--cv [--cv-start 2019 --cv-end 2023]` | Walk-forward cross-validation, one fold per year |
| `--tune [--n-trials 100]` | Optuna search; writes `models/best_params.json` (`pip install -e ".[tune]"`) |
| `--calibrate` | Confidence buckets against actual win rates on the test set |
| `--pm-backfill [--pm-trades]` | Store closed Polymarket match markets, price history and public trades |
| `--pm-record` | Snapshot open Polymarket order books every 30 s (read-only) |

Tests: `pip install -e ".[dev]" && pytest`. Experiments: `pip install -e ".[experiments]"`, then
`python experiments/01_feature_ablation.py` and so on.

## How it works

**Data.** [TennisMyLife](https://stats.tennismylife.org/tennis-match-database) publishes ATP tour
and Challenger results in the same schema as Jeff Sackmann's `tennis_atp` (about 196k completed
matches since 2000). Retirements, walkovers and defaults are dropped. Each row is randomly oriented
as player 1 vs player 2, and most features are differences (player 1 minus player 2).

**Features (26).** All are computed from matches strictly before the match being predicted:

- **Strength:** dynamic Elo (overall and per surface, with a K-factor that shrinks with experience,
  scales with tournament prestige and margin of victory, and decays after long layoffs), ATP
  ranking and points.
- **Serve and return:** ace rate, double-fault rate, first-serve percentage, first and second serve
  points won, return points won, break-point conversion (career totals before the match).
- **Form:** share of sets won over the last 10, 20 and 52 weeks; career win rate; surface win rate.
- **Head to head:** player 1's recency-weighted win rate against player 2 overall, on the surface
  and at the tournament level.
- **Context:** tournament level, round, best of 3 or 5, age, days since the last match, matches in
  the last 7 and 14 days.

**Model.** `xgboost.XGBClassifier` with tuned hyperparameters (`models/best_params.json`), early
stopping on the most recent 10% of the training period, and exponential recency weights
(half-life 3 years). Features are cached in SQLite (`data/tennis.db`), keyed by a hash of the
feature list, so a feature change invalidates the cache automatically.

**Leakage prevention.** Temporal splits only, never random. Match statistics are used only through
totals over earlier matches. Pre-match Elo is recorded before each update. A test checks that adding
later matches never changes the features of earlier ones. Training and prediction build feature
rows with the same functions, so a live prediction sees exactly what the model was trained on. The
holdout and the market experiments were pre-registered: the pass criteria were written down
before any result was computed.

## Repository layout

```
app.py                       Streamlit app: prediction, plus comparison with bookmaker and Polymarket prices
src/tennis_predictor/        the package, in the order data flows through it
  config.py                  every path and tunable constant
  data.py                    download and load TennisMyLife results
  elo.py                     dynamic Elo ratings
  features.py                pre-match features, shared by training and prediction
  feature_cache.py           SQLite cache of the feature matrix
  model.py                   training, evaluation, walk-forward CV, tuning
  predict.py                 predictions for future matches
  odds.py                    tennis-data.co.uk odds, linked to matches (experiments only)
  utils.py                   small shared helpers
  cli.py, __main__.py        `python -m tennis_predictor`
  polymarket/                read-only client, storage, name mapping, recorder, quoting simulator
experiments/                 numbered scripts (01 ... 07), common.py, FINDINGS.md and small result files
docs/                        data-source notes and the (closed) market-making plan
tests/
```

## Data sources and licensing

No data is included in this repository; the scripts download it or expect it in `data/`.

- **TennisMyLife** — match results. Used with the owner's permission; check their terms before
  redistributing anything derived from it.
- **tennis-data.co.uk** — closing odds for the market comparison. The site blocks scripted
  downloads, so place `{year}.xlsx` files in `data/odds/` by hand.
- **Polymarket** — public, unauthenticated read-only endpoints (Gamma, CLOB, Data API). Nothing in
  this project places orders or handles wallets.
- The data schema follows Jeff Sackmann's [`tennis_atp`](https://github.com/JeffSackmann/tennis_atp)
  (CC BY-NC-SA 4.0), which the project used before moving to TennisMyLife.

This is a research project, not betting advice.

## License

MIT — see [LICENSE](LICENSE).
