# Experiment findings (2026-11-15 to 2026-11-16)

> **Note (2026-11-16 cleanup):** the odds-aware, lopsided and surface models, the betting guide and the
> Kelly backtest mentioned below were removed from the code because none beat the market out of sample.
> The experiment scripts here still reproduce every number.

Scripts in this folder, run from the project root:
`python experiments/01_feature_ablation.py` and so on (scripts are numbered in the order of the sections
below). The `diff_h2h_*` columns mentioned in early sections are now named `h2h_win_rate`,
`h2h_surface_win_rate` and `h2h_level_win_rate`; they always held player 1's win rate, not a difference.
Re-runs reproduce point estimates exactly; bootstrap intervals can move in the third decimal because the
experiments now share one random generator.
All numbers are out-of-sample (walk-forward: each test year trained only on prior years).
Hyperparameters = `models/best_params.json`, decay weights half-life 3y — same as `--train`.

## 1. Feature count is NOT causing overfitting — but half the features are dead weight

Walk-forward CV, test years 2017-2022 (selection), then one confirmation look at 2023+.
`d_ll` = log-loss change vs full model (positive = worse), ± standard error over 6 folds.

| Config | # feat | CV log loss | d_ll | 2023+ log loss | 2023+ acc |
|---|---|---|---|---|---|
| full | 30 | 0.6035 | — | 0.6104 | 65.5% |
| full − momentum − home | 26 | 0.6034 | −0.0002 ± 0.0002 | 0.6103 | 65.6% |
| core (elo, ranking, context, age, fatigue) | 11 | 0.6030 | −0.0005 ± 0.0007 | 0.6120 | 65.5% |
| core + form_52w + 1st/2nd serve won + return pts won | 15 | 0.6035 | −0.0000 ± 0.0006 | 0.6108 | 65.7% |
| elo + ranking | 4 | 0.6099 | +0.0064 ± 0.0011 | 0.6158 | 65.0% |
| elo only | 2 | 0.6159 | +0.0124 ± 0.0017 | 0.6220 | 64.8% |

Drop-one-group (CV, d_ll): elo +0.0064, ranking +0.0033, **age +0.0033**, fatigue +0.0015, context +0.0008;
serve / return / form / winrates / h2h / home ≈ 0; **momentum −0.0005 (better without it in 6/6 folds)**.

Takeaways:
- A 15-feature model matches the 30-feature model. Extra features neither help nor hurt much → redundancy, not overfitting.
- The June-4 Elo-momentum features (velocity 90d/180d, quality EMA) are slightly harmful — remove them.
- `diff_home_advantage` is always 0 (bug: `tourney_id[:3]` is the year, not a country) — remove or fix.
- `diff_age` matters a lot despite ~0 linear correlation with the outcome (it interacts with Elo/ranking).

## 2. The model does not beat Pinnacle's closing price

16,068 matches matched to Pinnacle odds. Evaluated on 2023-2026 (n=3,730), all out-of-sample:

| Predictor | Log loss | Accuracy | AUC |
|---|---|---|---|
| **Pinnacle (vig-removed) alone** | **0.5848** | **68.0%** | **0.752** |
| base model (30 feat) | 0.6153 | 64.0% | 0.715 |
| odds-aware model (30 feat + book prob) | 0.5897 | 67.5% | 0.748 |
| stack: logistic(logit book, logit base) | 0.5841 | 68.0% | 0.752 |

- Odds-aware model is **worse than the market alone** (paired Δ log loss +0.0049, 95% CI [+0.0024, +0.0073]). It adds noise to the market price.
- Stacker weights: book ≈ 1.04, our model ≈ 0.04. The model carries almost no information the closing line lacks; the stack's gain (−0.0007, CI [−0.0017, +0.0003]) is not significant.
- Same picture on lopsided (≥60%) matches: Pinnacle 74.2% acc / 0.5346 ll vs lopsided-style model 74.4% / 0.5396.
  The "74% lopsided specialist" accuracy is just the market's accuracy on easy matches.

## 3. Betting edge does not replicate

- Backing the model's favourite at Pinnacle closing, 2023-2026: ROI −2.3% (odds model), −1.1% (stack), −8.5% (base). All CIs include or sit below the ~−2.7% overround.
- Zones chosen on 2019-2022 (ROI ≥ +2%, n ≥ 20) → scored on 2023-2026: +4.2% → −7.1%, +6.9% → −6.2%, +7.9% → +13.4% (n=30).
  Pooled: **−4.9% ROI, 95% CI [−12.0%, +1.9%]**. The BET zones the app used to show were in-sample artefacts.

## Applied 2026-11-15 (Phase 0)
- Removed momentum (3) + home (1) features → 26 features; DB columns dropped in place (values unchanged), schema `5e59a514`.
- Retrained on ≤2022: base acc 65.6% / ll 0.6103 / AUC 0.7228; odds model ll 0.5886 (Pinnacle alone 0.5848); lopsided ll 0.5391.
- Odds/lopsided loaders default to raw (calibrated: 0.6314 / 0.6047 log loss). 28-vs-31 feature mismatch gone; `--backtest` runs (flat ROI −2.4%, Kelly bankrupt).
- **Holdout blocked:** Sackmann `tennis_atp` repo is 404; tennis-data.co.uk files moved behind an obfuscated path.
  The one-shot holdout was run later on TML data (`04_tour_vs_challenger.py`, section below).

## TML migration (2026-11-15) — `04_tour_vs_challenger.py`
Features rebuilt from TennisMyLife: 195,886 matches (118,048 Challenger), 2000 → 2026-11-08.

| Trained on | Eval set | n | log loss | acc | AUC | rank baseline |
|---|---|---|---|---|---|---|
| tour | tour 2023..2026-05-17 | 9,854 | 0.6020 | 66.6% | 0.733 | 64.2% |
| tour + Chall | tour 2023..2026-05-17 | 9,854 | 0.6029 | 66.6% | 0.731 | 64.2% |
| tour + Chall | Challenger 2023..2026-05-17 | 20,138 | 0.6339 | 64.0% | 0.693 | 62.0% |
| tour + Chall (≤2026-05-17) | **HOLDOUT** tour Jun–Nov 2026 | 1,505 | 0.6120 | 65.7% | 0.722 | 64.2% |
| tour + Chall (≤2026-05-17) | **HOLDOUT** Challenger Jun–Nov 2026 | 3,760 | 0.6390 | 62.6% | 0.682 | 60.1% |

- TML improved tour-level log loss: Sackmann-based 0.6103 → 0.6020–0.6029.
- The one-shot holdout confirms the test-period numbers, so there's no overfitting.
- Training on tour + Challenger is better for Challengers (holdout 0.6390 vs 0.6461 when trained
  on tour only) and neutral for tour matches, so it's the default.
- The holdout has no odds yet: tennis-data's 2026 file needs a manual download.

## Polymarket is as sharp as the bookmakers (2026-11-15) — `05_polymarket_accuracy.py`
- **Data:** 11,985 closed Polymarket ATP and Challenger match markets, October 2025 to November 2026,
  backfilled with 1-minute price history.
- **Linking:** 5,991 markets were linked to TML results. Polymarket's resolution agrees with the TML
  winner 99.7% of the time.
- **Our model** was trained only on matches before the first market (≤ 2025-10-12).

| Set | n | PM 60 min before | PM 5 min before | Bookmaker close | Our model |
|---|---|---|---|---|---|
| Tour (all months) | 2,465 | 0.6003 | 0.5984 | — | 0.6150 |
| Challenger (all months) | 3,511 | 0.5772 | 0.5755 | — | 0.6155 |
| Tour with market-average close | 1,155 | 0.5773 | **0.5758** | 0.5785 | 0.5992 |
| Tour with Bet365 close | 1,148 | 0.5801 | 0.5786 | 0.5807 | 0.6017 |
| Tour with Pinnacle close | 183 | 0.5799 | **0.5750** | 0.5843 | 0.6200 |

(log loss; lower is better)

- **Polymarket at 5 min before start vs bookmaker closes:**
  - Market average: −0.0028, 95% CI [−0.0070, +0.0014].
  - Bet365: −0.0021, CI includes 0.
  - Pinnacle: −0.0093, CI [−0.0181, −0.0014].
  - So Polymarket is **at least as sharp** as closing bookmaker lines.
- **Polymarket tracks the books closely:** the median |PM − bookmaker| is 1.1–1.5 points, and only
  11–14% of matches differ by more than 3 points.
- **Our model is 0.02–0.04 log loss worse than Polymarket everywhere,** so it can't be the fair
  value for quoting. It's useful only as a sanity check and fallback.
- **Data note:** tennis-data.co.uk lost Pinnacle odds in January 2026 (0% coverage from February).
  Market average and Bet365 are still complete. The odds-aware models get no Pinnacle input for
  2026 onwards.
- **Odds matching fix:** odds are linked by name within a −2 to +14 day window
  (`odds_loader.match_odds_to_matches`). The link rate rose from about 50% to 91.5%.
- **Re-run on TML** (`03_bookmaker_comparison.py`, 2023–2026, n=7,225): Pinnacle 0.5869, odds model 0.5876
  (ties), base model 0.6063. There is still no betting edge (ROI −0.5% to −2.5%).

## Phase 2: passive quoting simulator — FINAL (11,922 markets) — `06_polymarket_quoting_sim.py`
Full log: `experiments/pm_sim_full_log.txt`; per-config table: `experiments/pm_sim_results.csv`.
- **Data:** 11,922 closed ATP + Challenger markets (Oct 2025 – Nov 2026) with 1-minute price
  history and 9.58 M public taker trades.
- **Method:** replay real public taker fills against hypothetical quotes at fair value ± h.
  - Fair value is Polymarket's mid, lagged 60 s. The price history was validated as the mid: it
    equals the recorded book mid 90% of the time and is within bid/ask 99.6%.
  - Fills count only when a trade prints strictly through our price ("through"). "touch" is an
    optimistic bound.
  - Quoting runs from 24 h before the start until the pull time (10 or 60 min). Liquidity rewards
    are not modelled; 0 of the 25 top open ATP markets have an active rewards program.
- **Flow:** the median market has 13% of its trades before the start, with median pre-start
  notional $3.0k (p90 $38k).

| Config (through fills) | Markets filled | Notional | Spread captured | 10-min markout | Net at settlement + rebates | 95% CI |
|---|---|---|---|---|---|---|
| h=0.5¢, pull 10 min | 11,203 | $3.88M | +$39.3k | −$52.2k | **−$50.2k** | [−59.7k, −40.8k] |
| h=1¢, pull 10 min | 10,715 | $2.13M | +$43.1k | −$40.0k | **−$42.0k** | [−52.7k, −31.3k] |
| h=1¢, pull 60 min | 10,432 | $1.72M | +$34.8k | −$34.2k | **−$32.6k** | [−42.8k, −22.1k] |
| h=2¢, pull 60 min | 6,994 | $0.64M | +$25.4k | −$25.6k | **−$27.5k** | [−34.9k, −20.1k] |
| h=3¢, pull 60 min | 4,790 | $0.36M | +$21.6k | −$20.3k | **−$23.1k** | [−28.6k, −17.4k] |

- **All 20 configurations lose money.** That includes the optimistic "touch" fills. The 95% CI
  is entirely below zero in every one, at −78 to −646 bps of notional.
  - The spread we capture is real.
  - But the price moves against our fills by about as much within 10 minutes, and settlement makes
    it worse.
  - Rebates (15% of taker fees) recover only about a quarter of the loss.
- **Wider quotes lose less in dollars, but more per dollar traded.** We get fewer fills, and the
  ones we get are more toxic.
- **Tour-only** (2,472 linked tour markets): no configuration passes.
  - Best "through" result: h=1¢, pull 60 min, **+$1.2k on $530k notional**, CI [−$4.1k, +$6.5k].
    That's about $21/week over 57 weeks.
  - The 10-minute markout is **negative in all 20 tour configurations**.
  - At h ≥ 1.5¢ the tour CI sits at or below zero.
  - The interim "tour is slightly positive" result didn't hold up on the full data.
- **By level** (h=1¢, pull 10 min):

  | Level | Net |
  |---|---|
  | Tour | −$1.8k |
  | Challenger | −$17.1k |
  | Unlinked (mostly qualifiers and Challengers) | −$23.0k |

- **Pre-registered criteria** (net CI > 0 over ≥ 300 markets with through fills; positive 10-minute
  markouts; meaningful weekly profit): **FAIL** on all three, overall and for tour only.
  **G3 fails.**
- **What the simulator can't see:**
  - Our own quotes changing the flow.
  - A faster fair value from the live book. The lag test (5/15/60 s) showed no effect at the
    1-minute price resolution.
  - Rewards, if a program is ever switched on.
  - None of these is likely to close a gap of roughly 20–200 bps.
- **Bug fixed:** pandas 3 stores datetimes in µs; `astype("int64") // 10**9` gave wrong seconds.
  The script now uses `(ts - epoch) // Timedelta(seconds=1)`.

## Early-price test — PRE-REGISTRATION (written 2026-11-16, before any outcome-based numbers) — `07_polymarket_early_prices.py`
Question: are Polymarket prices far from the start (6–24 h) less accurate, and can a taker
profit by trading at them with information available at that time (our model)?
- **Data:** linked markets in `pm_linked.csv` (5,991 markets). `model` there is trained on data
  ≤ 2025-10-12, so it's out-of-sample for every market.
- **Prices:** `pm_L` is the last mid at or before start − L, for L ∈ {24 h, 12 h, 6 h}.
  `pm_close` is `pm_5` (5 minutes before start). Coverage: 62% / 97% / 99% at 24 / 12 / 6 h.
- **Costs:** we pay half the spread plus the taker fee, 0.05·p·(1−p) per share, charged on every
  market (conservative).
  - Half-spread from recorder books at that lead: 2.5¢ at 24 h and 12 h, 1.0¢ at 6 h.
  - A p75-spread version is reported for sensitivity only.
- **Split:** by `game_start` at the median date. The first half is for selection; the second half
  is scored once.
- **Test A** (information only): paired log loss of `pm_L` vs `pm_close`, with bootstrap CI.
- **Test B:** fit logistic(logit `pm_L`, logit `model`) → y on the first half. Score it on the
  second half against `pm_L` alone.
- **Test C** (the money test):
  - At lead L, buy token0 when stack_prob − entry ≥ k, where entry = `pm_L` + half-spread + fee.
  - Buy token1 in the mirrored case.
  - One share per bet. L and k ∈ {0.01, 0.02, 0.03, 0.05} are chosen on the first half by mean CLV.
- **Measures per bet:**
  - CLV = side·(`pm_close` − entry price).
  - Settlement P&L = side·(y − entry price).
- **PASS** (second half, chosen L and k, all must hold):
  - n ≥ 200 bets.
  - Mean CLV > 0, with the 95% bootstrap CI lower bound > 0.
  - Mean settlement P&L > 0.
- **Otherwise FAIL:** the money-making question is closed under free-data constraints.

### Early-price test — RESULT (2026-11-16): **FAIL** (pre-registered), economically negligible
Full log: `experiments/pm_early_log.txt`. 5,983 markets, split at 2026-06-15 (2,991 / 2,992).
- **Test A:** early prices are less accurate than the close. Log loss is worse by +0.0170 at
  T−24 h, +0.0078 at T−12 h and +0.0034 at T−6 h; all CIs exclude 0. The median move to the close
  is 2.5¢ / 2.0¢ / 1.0¢.
- **Test B:** adding our model to the early price **doesn't** improve second-half log loss. At
  T−24 h the stack scores 0.6161 against 0.6134 for the early price alone, and it's slightly worse
  at every lead. The model weight falls from 0.47 at 24 h to 0.07 at 6 h.
- **Test C:**
  - The first half chose L = 24 h, k = 0.05.
  - Second half: **n = 150** (< 200 required). Mean CLV is **+3.4¢/share**, CI [+1.4¢, +5.5¢].
    Mean settlement P&L is +3.1¢, CI [−4.4¢, +10.4¢].
  - Most of the CLV comes from Challengers (n = 106, +5.1¢); tour bets have CLV −0.6¢ (n = 44).
  - Every looser threshold (k ≤ 0.02) has negative second-half CLV at all leads.
  - It fails on sample size, and settlement P&L isn't distinguishable from zero.
- **Why the positive CLV probably isn't tradeable:**
  - We only have historical **mids**. 18–30 h before the start the recorded spread is 5¢ median,
    9¢ at p75 and 13¢ at p90. A mid far from fair value very likely comes with a wide book, so the
    real ask is often worse than mid + 2.5¢. This selection bias alone could explain the CLV.
  - **Capacity:** top-of-book ask depth 18–30 h out is **$10 median** (p25 $4), from 44 recorded
    markets. At about 7 qualifying bets a week, the realistic upside is a few dollars a week, even
    if the edge is real.
- **Conclusion:** there's no tradeable edge at early prices under free data. The only clean way to
  settle the residual signal would be a forward paper test of the frozen rule (24 h, k = 0.05)
  against **recorded** asks. That needs the recorder running for several weeks, and given the
  depth, even a pass would be worth little.

## Recommended model changes
1. Drop momentum (3) and home (1) features; consider the 15-feature set. Rebuild DB, retrain.
2. Retrain odds/lopsided models (they currently expect 28 features, code sends 31) — or retire them:
   their only job (betting advice) is not supported by out-of-sample evidence.
3. Remove or relabel the BET/WATCH guide in the app until zones survive an out-of-sample test.
4. Use June-Nov 2026 data (not yet downloaded) as a one-shot untouched holdout after the above decisions are frozen.
