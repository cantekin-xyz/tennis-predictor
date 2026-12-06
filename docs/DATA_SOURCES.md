# Data Sources — decision doc (2026-11-15)

Why this exists: `JeffSackmann/tennis_atp` is gone (GitHub 404; also reported by others from
2026-09-20, no announcement found). tennis-data.co.uk moved its xlsx links behind an obfuscated
path and returns 403/404 to scripts. Local data ends 2026-05-17.

Polymarket market making (`MARKET_MAKING_PLAN.md`) needs four feeds:
1. Results with stats, to update Elo and features.
2. The schedule and market discovery.
3. A way to map player names to IDs.
4. A live sharp reference price.

---

## Recommendation (summary)

| Need | Primary | Fallback | Cost |
|---|---|---|---|
| Results + serve stats + rankings | **TennisMyLife (TML)** `stats.tennismylife.org` | Kadantte/tennis_atp fork (frozen ~June 2026) for history; api-tennis.com for ongoing | free / ~$40 per month |
| Schedule + market discovery | **Polymarket Gamma API** (`series_id=10365`) | TML `ongoing_tourneys.csv` for draws | free |
| Player mapping | **ATP player IDs from TML** + name match restricted to the current draw | manual alias table | free |
| Live sharp price | **OddsPapi** (trial first; has Challengers, Pinnacle, Betfair) | **Betfair Exchange Stream API** (£299 live key) | TBD / £299 one-off |
| Historical intra-day odds (Phase 2 sim) | Our own Phase-1 recorder | Betfair Historic Data (Basic free, 1-min) / OddsPapi historical | free → paid |

---

## 1. Results and stats: TennisMyLife (TML)

Verified 2026-11-15 by downloading `2026.csv` and comparing it with our Sackmann 2026 file.

- **Same schema as Sackmann** (all 49 columns), plus an `indoor` column.
- **Coverage:**
  - ATP 1967–2026, Challengers from 1978, ATP qualifying from 2017, WTA from 1990.
  - Live `*_ongoing_tourneys.csv` files.
  - Updated daily; the ongoing files were stamped today.
  - 2026 data runs to the Paris Masters final on 2026-11-08: 2,774 rows, against our 1,322.
- **Access:** direct CSV URLs (`https://stats.tennismylife.org/data/{year}.csv`,
  `{year}_challenger.csv`, `atp_quali/{year}_atp_quali.csv`), a JSON index at `/api/data-files`,
  and a ZIP at `/api/download-all`. These are offered for scripts on purpose.
- **Quality compared with Sackmann on 1,070 matched 2026 matches:**
  - Scores agree 98.3%, rank 98.3%, aces 95%, serve points 93.6%.
  - TML's missing serve-stat rate is 1.9%, against 9.9% for Sackmann.
  - Where they disagree, TML sometimes looks more correct. Sackmann had 61 serve points for
    Tsitsipas in a 4-set match; TML has 105.
- **Differences our code must handle:**
  1. **Player IDs are ATP codes** (`A0E2` = Alcaraz), not Sackmann numbers, so the database needs a
     full rebuild from TML. These codes are the same ones the official ATP site and Wikidata P536
     use, which helps with mapping.
  2. **`tourney_date` is the actual match date**, not the tournament start. That's better for
     fatigue features and odds matching, but the sort order and the odds date tolerance need review.
  3. **`tourney_level` uses `250` / `500` / `M` / `G` / `D` / `A`**; Sackmann used `A` for both
     250 and 500. Map these in `utils.TOURNAMENT_LEVEL_MAP` and `elo._K_PRESTIGE`. ATP 500 and 250
     can now be told apart.
  4. **Challenger files exist.** This matters: **most open Polymarket "ATP" match markets today are
     Challengers** (Montevideo, Drummondville, Helsinki, Sydney, Kobe, Champaign). Our model has
     never seen Challenger matches.
- **Licence:** "personal, educational and non-commercial research use only". Commercial use,
  including "training or validating prediction models for commercial services", needs written
  permission, and redistributing the CSVs is not allowed. Sackmann's data was also non-commercial
  (CC BY-NC-SA). Personal trading isn't clearly a "commercial service", but it's a grey area.
  **Action for the owner: email the TML author before going live.**

## 2. Schedule and market discovery: Polymarket Gamma

Verified with live GET requests on 2026-11-15.

- **Finding ATP match events:** `GET /events?series_id=10365&closed=false`. Send
  `Accept-Encoding: gzip`, which is required when `limit` > 50. WTA is series 10366 and ITF 11634.
- **Event fields:** `title` is "<Tournament>: A vs B", plus `startTime`, `gameId`, Optic Odds fixture
  IDs, and `teams[].providerIds`.
- **Moneyline market fields:**
  - `outcomes` holds the players' **full names**, alongside `clobTokenIds` and `gameStartTime`.
  - `orderPriceMinTickSize` = 0.001, `orderMinSize` = 5, `secondsDelay` = 1.
  - Rewards: `rewardsMaxSpread` = 4.5¢, `rewardsMinSize` = 50, the same on all 100 open markets.
- **Liquidity snapshot:** median quoted spread is 3¢. Median volume on upcoming Challenger markets
  is small (about $100), though some reach $100k+. There are no ATP player IDs, so mapping is by name.
- **Rules (ATP match markets):**
  - Retirement or default after play begins: the player who advances wins.
  - **Walkover: resolves 50-50.**
  - Cancelled or no result within 14 days: 50-50.
  - Postponement keeps the original `gameStartTime`, so watch the `live` and `ended` fields.
- **Timing:** `gameStartTime` is a scheduled time, and later matches on a court are only
  "not before" estimates. Plan to pull quotes using the scheduled time minus a buffer **and** the
  live and status flags.
- Polymarket is the official ATP prediction-market partner, and Sportradar supplies ATP data for
  settlement (from news reports).

## 3. Player mapping

- Polymarket full name → normalised key (NFKD, strip accents and punctuation, lowercase), then look
  it up **among only the players in that tournament's current draw** (from TML's ongoing file or the
  latest results). That cuts candidates from about 3,000 to about 32, which makes ambiguity rare.
- Keep a hand-checked alias table for hyphenated and compound names (Auger-Aliassime, De Minaur,
  Mpetshi Perricard).
- Refuse to quote when there is no match or more than one match.
- Replace `app.py:_parse_tennis_market` (it mislabels Yes/No markets) with outcome-name → token-ID
  mapping.

## 4. Live sharp reference price

- **Pinnacle closed its public API on about 2025-07-23.** It is now for partners only, so the only
  route is third-party re-servers (pinnapi and similar), whose ToS and data provenance are unclear.
- **OddsPapi:**
  - Covers tennis including many Challengers, and carries Pinnacle and Betfair Exchange.
  - The free tier is 250 requests a month and includes historical snapshots.
  - Paid pricing and latency are unknown, so trial it first.
- **Betfair Exchange API:**
  - The live key costs £299 one-off; the free delayed key lags 1–180 s.
  - The stream is sub-second, and the exchange price is sharp in liquid ATP matches.
  - The live-key terms say "personal betting, no commercial use". Using it as a quoting reference
    elsewhere is a grey area that the owner should check.
  - Challenger liquidity is thin.
- **The Odds API:**
  - Pinnacle is in the EU region and Betfair in UK/EU/AU, polled every 60 s (20 s for exchanges).
  - Historical data is 5-minute snapshots from 2020, at $30–59 a month.
  - Tennis coverage is mainly Slams and Masters, so it is **weak for Challengers**, which are most
    of Polymarket's markets.
- **OpticOdds:** enterprise pricing. Polymarket's own event objects carry Optic Odds IDs.

## 5. tennis-data.co.uk

The site now actively discourages automated downloads (obfuscated link path, 403 to bots).
Don't script around that. Download the 2026 files from `alldata.php` by hand when needed: it's a
one-off for the holdout's closing odds. Long term it is replaced by the live-odds source plus our
own recorder.

---

## Migration status: DONE (2026-11-15)
- **Loader:** `src/tennis_predictor/data.py` reads from TML: the file index, tour and Challenger files, and the
  level-code mapping.
- **Features:** the DB was rebuilt (195,886 rows), and all models were retrained.
- **Results:** see `experiments/FINDINGS.md`.
- **Legacy Sackmann files** stay in `data/` but are unused.

## Migration plan (code) — original
1. `data_loader.py`: switch to TML URLs and the file index. Load tour, Challenger and, optionally,
   qualifying files, plus a `level`/`is_challenger` flag. Treat `player_id` as a string.
2. Map TML `tourney_level` codes; add Challenger (`C`) handling in Elo prestige (×0.8 already defined).
3. Review date semantics: TML's per-match dates, the Elo ordering within a day (by round), and the
   ±2-day odds-matching tolerance.
4. Rebuild the DB from TML (full history). Rerun the ablation and market experiments, and compare
   them with the Sackmann-based numbers.
5. Train a tour+Challenger model, and check Challenger accuracy separately.
6. Run the one-shot holdout (`experiments/04_tour_vs_challenger.py`, trains only on data up to 2026-05-17) on TML's June–November
   2026 data. It needs closing odds for those months: a manual tennis-data download or an odds API.

## Owner decisions (2026-11-15)
- [x] TML permission for this use: **obtained** (owner confirmed).
- [x] Budget: **free sources only.** No paid feeds and no Betfair live key.

### Free-only odds plan
| Use | Free option | Limits |
|---|---|---|
| Live-ish sharp reference | Betfair Exchange **delayed** app key (free, needs a Betfair account) | 1–180 s delay; terms say personal/non-commercial |
| Spot checks | OddsPapi free tier (250 requests/month); The Odds API free tier (500 credits/month) | Too small to poll live, but fine for sampling |
| Measuring Polymarket against the sharp close | tennis-data.co.uk xlsx, **downloaded by hand** each month (closing Pinnacle) | After the fact only |
| Reference with no feed | Our model + Polymarket's own microprice | No sharp anchor, so quotes must be wider |

So Phase 1 records Polymarket books on their own. The key measurement is then made after the fact:
how far did the Polymarket mid sit from the Pinnacle close, and how early did it converge? If
Polymarket closely tracks the sharp price, a free delayed feed can be enough for slow pre-match
quoting. If not, our model (anchored on rankings and Elo) plus wide spreads is the fallback.
