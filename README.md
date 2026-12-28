# IPL 2027 Auction Simulator - Don't blame me for what the think tank actually did!

A **Monte Carlo auction simulator** for the IPL 2027 mini-auction. It simulates **10,000** full auction runs with **100% endogenous valuations**, that is, no historical auction prices or retention fees are used anywhere in scoring or bidding. All player prices emerge dynamically from recency-weighted T20 statistics, league-strength translation, squad-template gaps, live scarcity (Value Over Replacement Remaining), remaining spendable purses, and strategic rival bidding.

---

## Data Used

| Dataset | Source | Coverage / Counts | File |
| :--- | :--- | :--- | :--- |
| **Official Auction Shortlist** | `iplt20.com/auction/2027` (Dec 15 PDF + Dec 16, 2026 BFF API) | `296` shortlisted players across `40` sets (`291` eligible, `5` partial-availability/withdrawn overseas kept in place with `eligible=False` to preserve the `#87` main-phase cutoff) | `data/raw/auction_pool_patched.json` |
| **Retained Squads & Purses** | `iplt20.com/auction/2027` (Dec 16, 2026 BFF API, no retention prices) | `181` retained players across 10 franchises (`69` open slots, `28` overseas open slots, `₹311.30 Cr` combined purse) | `data/raw/teams_state.json` |
| **Live News-Delta Patches** | Pre-auction official releases & news lookups | `5` PSL-clashing overseas players flagged `eligible=False`, Liam Livingstone Dec 16 CSK pullout (`+₹6.00 Cr` → `₹34.05 Cr`, `7` open slots), verified Mitchell Marsh (LSG) & Marco Jansen (PBKS) pullouts | `data/raw/news_delta_patches.json` |
| **International & Major Franchise T20 Stats** | Cricsheet ball-by-ball JSON (`2021-01-01` to `2026-12-14`) | `128,587` player-match rows across `5,771` matches: `T20I` (`61,644`), `BLAST` (`16,629`), `IPL` (`10,046`), `BBL` (`6,445`), `PSL` (`4,691`), `BPL` (`4,515`), `CPL` (`4,440`), `HUNDRED` (`4,435`), `ILT20` (`3,884`), `SSM` (`3,841`), `SA20` (`2,884`), `LPL` (`2,714`), `MLC` (`2,419`) — with Powerplay/Middle/Death splits and Pace/Spin & LHB/RHB matchups | `data/raw/stats_intl.parquet` |
| **Indian Domestic T20 Stats** | BCCI.tv / CricHeroes / Cricbuzz scorecards (`2021-01-10` to `2026-12-13`) | `27,549` player-match rows across `1,257` matches: `state_t20_league` (`11,374`), `smat_elite` (`7,766`), `state_u23` (`7,068`), `smat_plate` (`1,341`) | `data/raw/stats_domestic.parquet` |
| **Derived Clean Datasets** | Pipeline Stages 3–5 | `477` entity-resolved canonical players (`181` retained + `296` auction), empirical league strength table, continuous role-fit matrix, and initial 25-slot team need states | `data/clean/players_master.parquet`, `data/clean/league_strengths.json`, `data/clean/archetype_fits.parquet`, `data/clean/team_needs_init.json` |

---

## Stats & Factors Considered During Auction

### How Players Are Rated Before the Auction

**Role fit, match phases, and matchups.** Every player is scored on how well they fit 11 T20 roles: opener, top-order batter, middle-order batter, finisher, wicketkeeper-batter (covering each batting position), defensive spinner, attacking spinner, all-rounder, powerplay fast bowler, death fast bowler, and all-phase fast bowler. Batters are judged on strike rate and average in the phases they actually bat plus how they handle pace versus spin. Bowlers are judged on economy, wicket-taking rate, typical overs bowled per match, and how well they hold up against both left-handers and right-handers. All-rounders have to genuinely contribute with both bat and ball instead of sneaking in off one skill. Small sample sizes are pulled back toward realistic role averages so a player with two good games does not outrank a proven starter. *(Governed by `data/raw/stats_intl.parquet`, `data/raw/stats_domestic.parquet`, and `data/clean/players_master.parquet`.)*

**Recent form over old reputations.** Matches are weighted by how recently they were played relative to December 16, 2026, so old peaks fade out. Overseas players decay faster (a half-life of about 8.5 months) than Indian players (about 12.5 months) because overseas players play year-round T20 cricket across multiple leagues, making stale 2022–2023 reputations less trustworthy. *(Governed by match dates in `stats_intl.parquet` and `stats_domestic.parquet`, and player origin in `players_master.parquet`.)*

**Competition quality and league strength.** Runs and wickets are not treated equally across leagues. Overseas leagues are ranked directly from the data using two signals from 2024–2026: what share of players in that league are active IPL or top-9 international players, and how players' numbers shift when they move between that league and the IPL. That produces a natural ladder: IPL at the top, followed by top-9 internationals, SA20, The Hundred, then mid-tier leagues (CPL, LPL, MLC, ILT20, PSL, BBL), and finally Super Smash, BPL, and T20 Blast at the bottom. Extra games in weaker overseas circuits hit diminishing returns so a journeyman cannot inflate his rating just by playing everywhere. On the Indian side, uncapped players without Syed Mushtaq Ali Trophy data fall back on state U23 and state T20 league scorecards (such as TNPL and DPL) using a strict ladder: SMAT Elite, then SMAT Plate, then State U23, then State T20 leagues. *(Governed by `data/clean/league_strengths.json`, `stats_intl.parquet`, and `stats_domestic.parquet`.)*

**IPL trajectory and age.** Comparing a player's 2025–2026 IPL output against their 2021–2024 IPL baseline rewards steady improvement slightly and penalizes sustained decline more sharply, while capping any upside bonus if a player only featured in four or fewer 2026 games. On top of form, an age curve gently tapers ratings past 32 for fast bowlers and all-rounders (a bit softer for regular control-oriented seamers who still hold a starting spot) and past 34 for batters and spinners. *(Governed by IPL match logs in `stats_intl.parquet` and player ages and bowling styles in `players_master.parquet`.)*

**Known-ceiling IPL veterans versus fresh talent, and overseas filters.** Teams generally prefer an emerging commodity over a veteran who has been around the IPL for five or more years with fading chances and ordinary returns. For players aged 28 and older with long IPL tenure, the model checks whether they stayed fit playing domestic or other T20 cricket in 2024–2026 yet kept seeing their IPL game share shrink. If so, they take a discount, and older Indian batters barely getting IPL games are marked down even further. Injury absences and multi-format Test stars (who naturally play fewer T20s) are exempt from this penalty. For overseas players specifically, the model filters out older T20 circuit freelancers with no recent IPL or top-9 international cricket, and applies an adaptation discount to overseas players who have never played in the IPL so secondary-league numbers do not push them ahead of IPL-proven options. *(Governed by match histories in `stats_intl.parquet` and `stats_domestic.parquet`, plus career caps and ages in `players_master.parquet`.)*

### How Franchises Bid During the Live Auction

**Squad template and flexible combinations.** Each team's retained players are first mapped onto a 25-player blueprint made of a Starting XI and 14 reserve spots. Overseas starters are not pinned to specific template positions: teams can place overseas players in any four XI spots, reshuffle an existing starter into another open slot to fit an upgrade, or even upgrade an open spot with an overseas player by moving their weakest current overseas starter to the bench. Teams also leave room for a 12th-man Impact Player specialist, add sensible backups in thin departments, and stop chasing players when a department is already crowded. *(Governed by `data/raw/teams_state.json`, `data/clean/team_needs_init.json`, and the template in `src/config.py`.)*

**Squad balance rules.** Franchises pay closer attention to filling missing balance pieces as the auction progresses and those player types become scarce. The five balance targets are a left- and right-hand batting mix, spin variety (left-arm spin, leg spin, and a lighter tie-breaker for off-spin), both an Indian and an overseas left-arm seamer, coverage across powerplay, death, and all-phase pace, and staying within the overseas caps. When a team still needs a rare profile like an Indian left-arm seamer, that urgency gets halved for aging fringe IPL veterans so teams lean toward fresher options. *(Governed by live team counts from `team_needs_init.json` and the remaining eligible pool.)*

**Scarcity, waiting for later sets, and supply cliffs.** A player's price is anchored to how much better he is than the best replacement still left in the pool for that role. In early sets (Sets 1–5), teams also look ahead to see if comparable or better options are coming later; if so, they hold back. Untested overseas players with zero IPL experience are discounted in that look-ahead check so teams do not pass on proven IPL death bowlers expecting an unknown later-set bowler to outplay them. Where quality drops off sharply (like bowling), bidding stays aggressive; where plenty of similar replacements sit behind the current lot (like Indian batting), bids soften. *(Governed by the live remaining pool from `data/clean/archetype_fits.parquet` and `data/raw/auction_pool_patched.json`.)*

**Starters versus backups, home grounds, and released players.** When bidding for starting bowlers, teams put more weight on proven IPL floor; when buying Indian batting backups, they prefer younger players with upside over declining capped veterans. Home pitches add a subtle tilt toward spin in Chennai, Kolkata, Lucknow, and Jaipur, toward pace and batting firepower in Mumbai, Bengaluru, Hyderabad, Delhi, and Mullanpur, and a balanced profile in Ahmedabad. Players released after barely playing in IPL 2026 (0–3 games) take a modest discount, especially from the team that just let them go, unless they were top-tier performers or missed 2026 due to injury. *(Governed by release and 2026 appearance data in `auction_pool_patched.json`, recent match logs, and venue priors in `src/stage6_mc_engine.py`.)*

**Purse budgeting and rival bluffing.** Every team locks aside ₹30 lakh per unfilled slot still needed to reach the 18-player minimum and cannot bid beyond what remains. The remaining spendable purse is allocated across open needs, pushing a larger share toward standout players while pacing early sets so teams do not run dry too soon. When a team with clearly deeper pockets shares future role needs with an obvious target buyer, it can step in and bid the price up to drain that rival's budget, stopping at a safe price it would still be willing to absorb. Because that rival has to estimate the target buyer's true ceiling imperfectly, bluffs occasionally backfire and leave the bluffer stuck with the player. *(Governed by live team purses, squad sizes, and open slots initialized from `teams_state.json`.)*

---

## Monte Carlo Experiment Settings

### Auction Rules & Simulation Mechanics
- **Main Phase (Sets 1–12, serials `#1–87`):** Executed in official set order; player order within each set is **uniformly shuffled** on every Monte Carlo iteration to measure first-vs-last-in-set price effects.
- **Ineligible Overseas Auto-Pass:** The `5` partial-availability/withdrawn overseas players remain in their original shortlist slots with `eligible=False` and auto-pass in `100%` of runs, preserving the `#87` cutoff.
- **Accelerated Round Pool (after `#87`):** Dynamically assembled per iteration from: (1) all eligible unsold players from `#1–87`, (2) top stat-fit + structural-need players from `#88+` for each team's open slots, and (3) a safety buffer (`accel_buffer_m = 3`) of extra top players per contested role to absorb adversary bluff backfires.
- **Mandatory Safety Sweep (Phase 3):** If any franchise finishes below `18` players, remaining eligible players are swept by ascending base price until every team hits `18`.
- **Official Mini-Auction Rules:** Squad size `18–25`; max `8` overseas in squad; max `4` overseas in Playing XI; no RTM cards; official bid increments `+₹5L` (`< ₹1 Cr`), `+₹10L` (`₹1–2 Cr`), `+₹20L` (`₹2–5 Cr`), `+₹25L` (`> ₹5 Cr`); full winning bid deducts from team purse even above the `₹18 Cr` overseas fee cap.

### Key Hyperparameters

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `n_runs` | `10,000` | Number of independent Monte Carlo auction simulations |
| `base_seed` | `2027001` | Base RNG seed (run `m` uses `base_seed + m * 104729`) |
| `AUCTION_DATE` | `2026-12-16` | Anchor date for exponential recency decay |
| `HALF_LIFE_INDIAN_DAYS` | `380.0` | Recency half-life for Indian players (days) |
| `HALF_LIFE_OVERSEAS_DAYS` | `255.0` | Recency half-life for overseas players (days) |
| `gamma_convex` | `2.40` | Convexity exponent mapping player utility to purse share |
| `alpha_aggr` | `1.78` | Bidding aggressiveness multiplier (`1.55x` boost in Accelerated Round) |
| `sigma_mkt` | `0.065` (capped) / `0.085` (uncapped) | Shared league-wide market consensus noise (`log` scale) |
| `sig_team` | `0.075` (overseas) / `0.110` (Indian) | Team-specific scouting noise (`log` scale); combined std `≈ 0.099–0.139` |
| `sigma_adv_est` | `0.16` | Rival-ceiling estimation error inside adversary bluffing (`log` scale) |
| `adv_obv_thresh` | `0.45` | Minimum target-buyer `Obviousness Score` required to trigger an adversary bluff |
| `accel_buffer_m` | `3` | Extra top players added per contested role in the Accelerated Round buffer |

### Latest 10,000-Run Benchmarks (`outputs/diagnostics_report.md`)
- **Runtime:** `153.96s` (Numba JIT parallel)
- **League-Wide Purse Utilization:** `88.12%` (`P10–P90`: `86.0%–90.2%`, target `85%–95%`)
- **Hard-Rule Compliance:** `100.00%` squad size (`18–25`), `100.00%` overseas cap (`<= 8`), `100.00%` non-negative purse
- **Adversary Bluff-Backfire Rate:** `9.41%` of bluffs (`0.37%` of all signings; `2.43` bluffs/auction)
- **Within-Set Order Effect:** `+₹1.01 Cr` mean delta (first vs. last in set across Sets 1–12)
- **Ineligible Overseas Auto-Pass:** `5 / 5` (`0.0%` sold across `10,000` runs)

---

## Running & Outputs

```bash
# Run full end-to-end pipeline (Stages 1–6, 10,000 runs)
.venv/bin/python -m src.run_pipeline 10000

# Re-run Stage 6 simulation only
.venv/bin/python -m src.stage6_mc_engine 10000

# Generate single representative auction & minimalist HTML report
.venv/bin/python -m src.generate_html_report

# Run automated stage-gate & domain-constraint checks
.venv/bin/python -m tests.test_gates
```

### Generated Artifacts
- `outputs/mc_player_summary.parquet` — Per-player distributions (median, P10–P90, unsold probability, winning-team probability vector, first-vs-last-in-set delta)
- `outputs/mc_team_rosters.parquet` — Per-team expected spend/remaining purse, slot fill rates, template compliance rates, and top likely acquisitions
- `outputs/diagnostics_report.md` — Automated gate checks, Top-30 valuations, adversary diagnostics, domestic tier counts, and empirical league rankings
- `outputs/simulated_auction_single.json` — Backing JSON for the representative single simulated auction
- `outputs/ipl_2027_auction_report.html` — Self-contained minimalist HTML report for the representative simulated auction
