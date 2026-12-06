# Polymarket Tennis Market-Making — Plan

Status: **planning only**. Nothing here places orders. Every live step requires the owner
to run it themselves after the go/no-go gates below are passed.

Read first: `experiments/FINDINGS.md`.

---

## 0. Go / no-go gates (must all pass before any live order)

| Gate | Why | How to check |
|---|---|---|
| **G1 Legal access** | Polymarket's geoblock docs list the Netherlands as "close-only (frontend)"; other reports say NL was fully geoblocked in Feb 2026 after a Kansspelautoriteit order. Status conflicts. Same issue for any other restricted country. | `GET https://polymarket.com/api/geoblock` from the actual trading location; read current ToS; get legal advice if in NL or any listed country. Do not route around a geoblock (VPN etc.). |
| **G2 Measured edge** | Our model does **not** beat Pinnacle closing (see findings). Market making must earn money from spread + rebates + rewards, *not* from out-predicting a sharp book. | Phase 1 data must show Polymarket mid deviates from the sharp reference by more than fees/adverse selection, or that reward income covers adverse selection. |
| **G3 Paper P&L** | Prove the quoting logic on recorded books before risking money. | Phase 2 simulator: positive P&L after conservative fill assumptions over ≥ 300 markets. |

If G1 fails, the project stops at Phase 2 (research/simulation only).

**G1 status (2026-11-15):** owner confirmed legal access is not a problem for their case. 
**G2/G3 status (2026-11-15): FAIL.**
- G2: our model is about 0.02 log loss worse than Polymarket's own price.
- G3: the Phase 2 replay over 11,922 markets loses money in all 20 passive-quoting configurations
  (net −$23k to −$50k, 95% CI below zero). The 10-minute markouts are negative even for tour-only
  markets. Details: `experiments/FINDINGS.md`.
- **A taker strategy at early prices (T−24 h) was also tested, and it fails its pre-registered
  test** (`07_polymarket_early_prices.py`). Ask depth is about $10 at that lead.
- **Phase 3 (live pilot) does not go ahead.** Revisit only if a material change appears: an active
  liquidity-rewards program on ATP markets, a real information edge, or much larger pre-match flow.

**Constraints (owner, 2026-11-15):**
- Free data sources only. No paid odds feeds and no Betfair live key; see the free-only odds plan
  in `DATA_SOURCES.md`.
- TML data permission has been obtained.

---

## 1a. Phase-1 finding (2026-11-15): Polymarket's own price is the best fair value
On 1,155 tour matches, Polymarket's price 5 minutes before the start beat or tied the bookmaker
closes:

| Reference | Polymarket vs that reference (log loss) | Our model vs the reference |
|---|---|---|
| Market average | −0.003 | +0.02 worse |
| Bet365 | −0.002 | +0.02 worse |
| Pinnacle (n=183) | −0.009 | +0.04 worse |

Details are in `experiments/FINDINGS.md`.

**Consequences for the strategy:**
- **Fair value:** use Polymarket's own microprice (size-weighted mid), smoothed. Don't use our model.
  The model is used only as a sanity check: if the model and the market disagree by more than
  15 points, assume a mapping error or stale data and don't quote.
- **Profit sources:**
  - The spread.
  - Maker rebates (15% of taker fees).
  - Liquidity rewards. Max spread is 4.5¢ and min size 50 shares on current ATP markets.
- **Risk:** the main risk is adverse selection from informed flow. Phase 2 must measure the
  markouts of passive fills from recorded books and trades.
- **G2 is reframed:** it's no longer "does our model have an edge" (it doesn't). It's now: do
  spread plus rebates plus rewards exceed adverse selection for a passive quoter?

## 1. Core design decision: where "fair value" comes from (original reasoning)

The experiments settle this. On 3,730 out-of-sample matches:

- Pinnacle closing alone: log loss 0.5848.
- Our best model: 0.5897 (worse). Stacking weights: market ≈ 1.04, model ≈ 0.04.

So **fair value = sharp market reference**, with our model as a small, bounded adjustment at most:

```
fv = sigmoid( logit(p_ref) + w * (logit(p_model) - logit(p_ref)) ),   w ≈ 0.0–0.05, clipped
```

`w` is re-estimated walk-forward. If it stays ≈ 0, drop the model term entirely. The model's real
roles in a market-making system are then:
1. **Fallback / sanity check** when no sharp reference exists (small events, odd hours) → quote much wider.
2. **Stale-price detector**: if `|p_ref − p_model|` is extreme, something is wrong (wrong player mapping,
   injury news, stale feed) → widen or pull quotes.

**Reference price feed (open question — verify):** we only have Pinnacle *closing* odds historically
(tennis-data.co.uk). A live market maker needs *live* sharp prices before the match. Options to evaluate:
a live odds aggregator that carries Pinnacle, the Betfair Exchange API, or Polymarket's own book
(microprice) as the only reference. Check availability, ToS, cost and legality for the owner's jurisdiction.
Without a live sharp feed, the strategy reduces to "quote around Polymarket's own mid" — collecting spread
and rewards with no information edge — and adverse selection risk goes up.

---

## 2. What makes money and what loses it

Per filled share, expected P&L ≈ `half_spread − adverse_selection + rebate + rewards_share`.

| Source | Detail (Polymarket docs, accessed 2026-11-15) |
|---|---|
| Spread capture | Earned when both sides fill around fair value. |
| Maker fee | 0 on sports. Takers pay `0.05 · p · (1−p)` per share (~1.25% of notional at p=0.5). |
| Maker rebate | 15% of sports taker fees on fills where we were the resting maker; paid daily in pUSD. |
| Liquidity rewards | Order score `((v − s)/v)² · b`; `v` = market max spread, `s` = distance from the size-adjusted mid. Per-market `rewards_min_size`, `rewards_max_spread`. Sampled each minute, paid daily. One-sided quotes count (÷3) only while mid is in 0.10–0.90. |
| **Adverse selection** (main risk) | Fills from better-informed traders: line moves (injury, withdrawals, sharp money) and especially **in-play** sniping. Resting orders are **not** auto-cancelled at match start. |
| Retirement / walkover | Rules vary per market (walkover can resolve 50-50; retirement may go to the advancing player). Our model is trained only on completed matches. |
| Settlement | UMA oracle: ~2 h if undisputed, days if disputed → capital locked. |

---

## 3. Strategy v1 (deliberately simple)

**Scope:** ATP main-draw singles, **pre-match only**, Polymarket binary match-winner markets.

**Quotes:** for each market, keep one bid on the player-1 token and one bid on the player-2 token.
Buying the other side's token is the same as offering this one, so all trading stays as buys and
no short inventory is needed.
```
reservation = fv − k_inv · q                (q = net shares of player 1, signed; skew away from inventory)
bid_p1      = round_down(reservation − h)   on token P1
bid_p2      = round_down((1 − reservation) − h)   on token P2  (≡ ask on P1 at reservation + h)
h           = max(h_min, c_sigma · ref_volatility, rewards-optimal spread ≤ rewards_max_spread)
size        = max(rewards_min_size, base_size · liquidity_factor), capped by risk limits
```
- Post-only GTD orders with short expiry (≈ start time − buffer) as a second safety net.
- Requote when `|fv − last_fv| > tick` or the book moves through our level; batch up to 15 orders per call.
- When holding both P1 and P2 shares, merge pairs back to pUSD to free capital.

**Hard rules:**
- **Pull all quotes at `scheduled_start − T_pull`** (start with 10 min) and whenever the reference feed is stale
  (> N s) or match status is uncertain. No in-play quoting in v1.
- Heartbeat dead-man switch on (5 s pings, auto cancel-all after 10 s of silence).
- Don't quote if: no verified player mapping, rules text not parsed/approved, mid < 0.10 or > 0.90,
  reference and model disagree by > X pts, or the book is too thin to exit.

**Risk limits (initial, tiny):** max $ exposure per market, per player, per day; max total open
risk; daily loss limit → kill switch (cancel-all, stop process); max fills per minute (sign of a
stale quote being hit).

---

## 4. System architecture

```
                ┌──────────────── reference feed (live sharp odds) ───────────────┐
Gamma API ─► market discovery ─► player mapper ─► fair-value engine ─► quoting engine ─► order manager ─► CLOB REST
 (events,     (tennis tag,        (Polymarket outcome   (ref + model,     (spread, skew,   (batch place/cancel,
  start time,  start times,        name ↔ Sackmann id;   staleness)        sizing, pull     heartbeat, post-only)
  rules)       rules parse)        reject ambiguous)                        schedule)               │
                                                                                                    ▼
CLOB WS market channel ─► local order book ───────────────────────────────►  risk manager ◄── CLOB WS user channel
                                                                            (limits, kill)       (fills, order state;
                                                                                                  REST resync on reconnect)
                                     all events ─► SQLite journal ─► analytics (markouts, P&L, rewards)
```

New modules (proposed): `mm/discovery.py`, `mapping.py`, `reference.py`, `fair_value.py`,
`quoter.py`, `orders.py`, `risk.py`, `journal.py`, `sim.py`. Reuse `tennis_predictor.predict.predict_match`
(after the feature-set fix) and `utils.normalize_name`.

**Player mapping must be exact.** The current app helper (`app.py:_parse_tennis_market`) assigns
"Yes" to player 1 whenever both surnames appear in a Yes/No question. Fine for a display, unacceptable
for live quoting. Use the market's token→outcome-name mapping, match to Sackmann IDs with full-name +
country checks, and refuse to quote on any ambiguity.

---

## 5. Phased roadmap

**Phase 0: DONE (2026-11-15).**
- Feature trim to 26 features.
- Migrated to TML, including Challengers.
- Retrained all three models.
- Holdout passed: tour 65.7%, Challenger 62.6% accuracy.

**Phase 1: RUNNING.**
- `python -m tennis_predictor --pm-record` (read-only) records order books every 30 s.
- `--pm-backfill` stores about 12k closed ATP and Challenger markets with price history, from October 2025.
- Analysis script: `experiments/05_polymarket_accuracy.py`.

**Data-source decision (2026-11-15):** see `DATA_SOURCES.md`:
- TennisMyLife for results, which includes Challengers. Most open Polymarket ATP markets are Challengers.
- Polymarket Gamma for the schedule.
- OddsPapi or Betfair for live sharp prices.

**Phase 0 — prerequisites (model side, ~1-2 days)**
- Apply findings: drop momentum/home features, rebuild DB, retrain, fix the 28→31 odds-model mismatch or retire it.
- Freeze model; download June–Nov 2026 data; score once as the untouched holdout.
- Re-estimate the blend weight `w` walk-forward.

**Phase 1 — read-only recorder (2-6 weeks of data)**
- Poll Gamma for ATP match markets; subscribe to market WS; store book snapshots, trades, rewards
  params, tick size, `seconds_delay`, rules text, start times.
- Record the live reference price for the same matches, if a feed is available.
- No credentials or orders needed for this phase.
- Questions to answer:
  - Typical spread and depth by tournament tier.
  - How far the Polymarket mid sits from the reference, and when that gap closes. Who leads whom?
  - How much the books move in the last hour before the start.
  - Rewards pool size compared with competing makers.

**Phase 2 — simulator / paper trading**
- Replay the recorded books with the quoting engine. Assume fills only when the market trades through
  our price (queue-pessimistic).
- Report:
  - Markouts at 1 min, 10 min and start time.
  - P&L split into spread, adverse selection, rebates and estimated rewards.
  - Inventory paths and worst day.
- Tune `h_min`, `k_inv`, `T_pull` and sizing on the first half of the period; validate on the second half.

**Phase 3 — tiny live pilot (owner runs it; only if G1–G3 pass)**
- Minimal capital, a handful of markets per day, every limit at its lowest setting.
- Compare live fills with the simulator's predictions. Halt if they diverge.

**Phase 4 — scale/extend** (only with evidence)
- More markets, then WTA and Challengers.
- Consider in-play quoting only with a fast, reliable score feed and an explicit model of latency risk.

---

## 6. Metrics and kill criteria
- Primary: net P&L per $ of capital-day, after fees, with rebates and rewards counted separately.
- Diagnostics: fill rate, 1-min and 10-min markouts (should average ≥ −h/2), inventory half-life,
  share of fills in the last 15 min before the start.
- Kill the strategy if any of these happen:
  - Markouts stay negative after 200+ fills.
  - Reward income doesn't cover adverse selection for 4 consecutive weeks.
  - Any mapping or resolution error.

## 7. Open questions
1. Legal status for the owner's jurisdiction (G1).
2. Which live sharp reference feed is legally and technically available?
3. Tennis-specific values to read per market: `min_order_size`, tick size, `seconds_delay`,
   rewards parameters, and whether markets use CTF token IDs or "Protocol V2" position IDs.
4. Exact retirement and walkover rules on current ATP listings.
5. How funds are held and secured (separate trading wallet, session keys, withdrawal policy).
