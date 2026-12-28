# IPL 2027 Monte Carlo Auction Simulator — Diagnostics & Results Report

- **Monte Carlo Runs:** `10,000` (Runtime: `153.96s` via Numba JIT parallel engine)
- **Valuation Engine:** 100% endogenous (Zero historical auction prices; recency-weighted stats, cross-role parity normalization, live VORR scarcity, 25-player template fit, forward-looking purse-anchored allocation)
- **Model Hyperparameters:** `gamma_convex=2.4`, `alpha_aggr=1.78`, `sigma_scout_ind=0.15`, `sigma_scout_os=0.1`, `sigma_adv_est=0.16`, `accel_buffer_m=3`

## 1. Automated Stage 6 Gate Verification

| Gate Check | Observed Value | Target / Rule | Status |
| :--- | :--- | :--- | :---: |
| **League-Wide Purse Utilization** | **88.12%** (P10–P90: 86.0%–90.2%) | ~85%–95% | PASS |
| **Squad Size Rule (18–25 in 100% of runs)** | **100.00%** | 100.00% | PASS |
| **Overseas Cap (<=8 in 100% of runs)** | **100.00%** | 100.00% | PASS |
| **Non-Negative Purse (100% of runs)** | **100.00%** | 100.00% | PASS |
| **Adversary Bluff-Backfire Rate** | **9.41%** of bluffs (0.37% of all buys) | Bounded & realistic | PASS |
| **Ineligible / Partial-Availability Overseas Auto-Pass** | **5 / 5** (0.0% sold across 10,000 runs) | 0.0% sold | PASS |

## 2. Top-15 Expected Highest-Paid Players (Valuation Sanity Check)

| Rank | Player | Country | Set | Primary Role | Base | Median (Cr) | P10–P90 (Cr) | Unsold % | Most Likely Team (Prob) | 1st vs Last Set Delta |
| :---: | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| 1 | **Shimron Hetmyer** | West Indies | BA1 | Middle Order bat | ₹2.00Cr | **₹21.75Cr** | ₹19.75–21.75Cr | 0.0% | LSG (85.7%) | +0.14 Cr |
| 2 | **Ben Stokes** | England | AL1 | All rounder | ₹2.00Cr | **₹19.50Cr** | ₹18.00–21.75Cr | 0.0% | SRH (72.2%) | +1.89 Cr |
| 3 | **Shai Hope** | West Indies | WK1 | Keeper + Top order bat | ₹2.00Cr | **₹15.75Cr** | ₹13.25–18.25Cr | 0.0% | DC (36.4%) | +0.99 Cr |
| 4 | **Jaydev Unadkat** | India | FA1 | All phase Fast Bowler | ₹1.00Cr | **₹13.75Cr** | ₹11.75–16.00Cr | 0.0% | KKR (28.5%) | +3.30 Cr |
| 5 | **Avesh Khan** | India | FA1 | All phase Fast Bowler | ₹2.00Cr | **₹14.00Cr** | ₹11.50–16.00Cr | 0.0% | LSG (40.0%) | +3.49 Cr |
| 6 | **Deepak Chahar** | India | FA1 | Powerplay Fast Bowler | ₹2.00Cr | **₹13.25Cr** | ₹10.75–15.50Cr | 0.0% | KKR (44.2%) | +3.08 Cr |
| 7 | **Shahrukh Khan** | India | UBA1 | Finisher | ₹0.30Cr | **₹9.25Cr** | ₹7.75–11.00Cr | 0.0% | SRH (21.8%) | +2.07 Cr |
| 8 | **Himmat Singh** | India | UBA1 | Middle Order bat | ₹0.30Cr | **₹9.25Cr** | ₹7.75–11.00Cr | 0.0% | MI (16.9%) | +1.88 Cr |
| 9 | **Nitish Rana** | India | UBA1 | Top order bat | ₹0.50Cr | **₹9.25Cr** | ₹7.50–11.25Cr | 0.0% | KKR (33.1%) | +2.41 Cr |
| 10 | **Mahipal Lomror** | India | UBA1 | Middle Order bat | ₹0.40Cr | **₹8.50Cr** | ₹7.25–10.25Cr | 0.0% | MI (20.3%) | +1.59 Cr |
| 11 | **Rachin Ravindra** | New Zealand | AL1 | All rounder | ₹2.00Cr | **₹8.50Cr** | ₹5.25–11.50Cr | 0.1% | KKR (41.0%) | +3.04 Cr |
| 12 | **Tushar Deshpande** | India | FA1 | All phase Fast Bowler | ₹1.00Cr | **₹7.75Cr** | ₹6.00–10.50Cr | 0.0% | MI (53.9%) | +2.15 Cr |
| 13 | **Duan Jansen** | South Africa | AL1 | All rounder | ₹1.00Cr | **₹8.00Cr** | ₹1.90–10.75Cr | 0.3% | DC (54.4%) | +2.44 Cr |
| 14 | **Nathan Smith** | New Zealand | AL1 | All rounder | ₹1.00Cr | **₹6.75Cr** | ₹5.00–8.50Cr | 0.0% | RR (73.8%) | +1.51 Cr |
| 15 | **Trent Boult** | New Zealand | FA1 | All phase Fast Bowler | ₹2.00Cr | **₹6.50Cr** | ₹2.00–8.75Cr | 1.9% | RCB (37.9%) | +3.49 Cr |

## 3. Ranks 16–30 Expected Highest-Paid Players

| Rank | Player | Country | Set | Primary Role | Base | Median (Cr) | P10–P90 (Cr) | Unsold % | Most Likely Team (Prob) |
| :---: | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 16 | Abishek Porel | India | UWK1 | Keeper + Top order bat | ₹0.40Cr | ₹6.00Cr | ₹4.20–7.50Cr | 0.0% | LSG (34.5%) |
| 17 | Sam Harper | Australia | WK1 | Keeper + Opening Batter | ₹0.75Cr | ₹5.75Cr | ₹4.20–7.75Cr | 0.0% | PBKS (40.4%) |
| 18 | Nehal Wadhera | India | UAL1 | All rounder | ₹0.30Cr | ₹5.75Cr | ₹3.80–7.25Cr | 0.0% | RR (25.1%) |
| 19 | Mujeeb Ur Rahman | Afghanistan | SP1 | Defensive Spinner | ₹2.00Cr | ₹5.75Cr | ₹3.00–7.75Cr | 2.3% | LSG (26.3%) |
| 20 | Matheesha Pathirana | Sri Lanka | FA1 | Death Fast Bowler | ₹2.00Cr | ₹6.25Cr | ₹2.00–9.00Cr | 3.4% | LSG (47.2%) |
| 21 | Maheesh Theekshana | Sri Lanka | SP1 | Defensive Spinner | ₹1.00Cr | ₹5.00Cr | ₹3.60–6.50Cr | 0.0% | RR (26.7%) |
| 22 | Sahil Parakh | India | UBA1 | Opening Batter | ₹0.30Cr | ₹4.60Cr | ₹2.80–7.00Cr | 0.0% | SRH (43.6%) |
| 23 | Akash Deep | India | FA1 | All phase Fast Bowler | ₹1.00Cr | ₹4.60Cr | ₹3.40–6.25Cr | 0.0% | MI (44.0%) |
| 24 | Roston Chase | West Indies | AL3 | All rounder | ₹0.75Cr | ₹4.60Cr | ₹3.20–6.28Cr | 0.0% | RR (53.5%) |
| 25 | Shamar Joseph | West Indies | FA2 | All phase Fast Bowler | ₹0.75Cr | ₹4.60Cr | ₹2.60–6.75Cr | 0.1% | PBKS (30.0%) |
| 26 | Sonny Baker | England | FA2 | All phase Fast Bowler | ₹2.00Cr | ₹4.00Cr | ₹2.00–6.00Cr | 1.1% | PBKS (39.5%) |
| 27 | Allah Mohammad Ghazanfar | Afghanistan | SP1 | Defensive Spinner | ₹1.50Cr | ₹4.20Cr | ₹1.90–5.75Cr | 3.6% | LSG (36.2%) |
| 28 | Bailapudi Yeswanth | India | USP1 | Attacking Spinner | ₹0.30Cr | ₹3.20Cr | ₹1.70–5.25Cr | 0.0% | MI (75.3%) |
| 29 | Yash Dhull | India | UBA1 | Top order bat | ₹0.30Cr | ₹3.20Cr | ₹1.80–5.00Cr | 0.0% | RCB (37.6%) |
| 30 | Dilshan Madushanka | Sri Lanka | FA3 | All phase Fast Bowler | ₹0.75Cr | ₹1.80Cr | ₹0.75–3.40Cr | 3.9% | GT (47.2%) |

## 4. Per-Team Summary: Purse Utilization, Slot Fill Rates & Template Compliance

| Team | Init Purse | Exp Spent | Exp Rem | Util % | Exp Buys / Open | Fill % | Exp Final Squad (OS) | Reqs Met / 5 | Top Likely Acquisitions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **CSK** | ₹34.05Cr | ₹29.25Cr | ₹4.80Cr | 85.9% | 6.1 / 7 | 86.8% | 24.1 (8.0) | 2.42 | Sineth Jayawardena (95%, ₹1.47Cr), Trent Boult (37%, ₹7.41Cr), Ravi Singh (34%, ₹0.88Cr), Shai Hope (28%, ₹15.83Cr) |
| **DC** | ₹39.50Cr | ₹35.59Cr | ₹3.90Cr | 90.1% | 8.6 / 9 | 95.4% | 24.6 (7.3) | 3.71 | Duan Jansen (54%, ₹7.18Cr), Ashwin Hebbar (37%, ₹1.04Cr), Sukhdeep Singh Bajwa (37%, ₹0.59Cr), Atharva Taide (37%, ₹1.51Cr) |
| **GT** | ₹9.05Cr | ₹6.62Cr | ₹2.43Cr | 73.2% | 2.7 / 3 | 90.8% | 24.7 (7.1) | 3.96 | Dilshan Madushanka (47%, ₹2.13Cr), Ashwin Hebbar (35%, ₹1.45Cr), Vikalp Tiwari (25%, ₹1.41Cr), M Hemanth Reddy (22%, ₹1.02Cr) |
| **KKR** | ₹41.65Cr | ₹37.32Cr | ₹4.33Cr | 89.6% | 7.3 / 8 | 91.5% | 24.3 (7.8) | 3.65 | Deepak Chahar (44%, ₹13.39Cr), Rachin Ravindra (41%, ₹9.09Cr), Satyanarayana Raju (38%, ₹0.89Cr), Sonny Baker (35%, ₹4.00Cr) |
| **LSG** | ₹50.85Cr | ₹46.50Cr | ₹4.35Cr | 91.5% | 6.8 / 8 | 84.4% | 23.8 (7.0) | 3.83 | Shimron Hetmyer (86%, ₹21.34Cr), Karun Nair (84%, ₹1.65Cr), Matheesha Pathirana (47%, ₹4.94Cr), Avesh Khan (40%, ₹14.14Cr) |
| **MI** | ₹30.25Cr | ₹27.51Cr | ₹2.74Cr | 90.9% | 8.3 / 9 | 92.6% | 24.3 (7.8) | 4.24 | Bailapudi Yeswanth (75%, ₹3.23Cr), Tushar Deshpande (54%, ₹7.91Cr), Badal Rawat (46%, ₹0.92Cr), Akash Deep (44%, ₹4.78Cr) |
| **PBKS** | ₹24.60Cr | ₹21.11Cr | ₹3.49Cr | 85.8% | 5.6 / 7 | 79.5% | 23.6 (7.9) | 2.69 | Connor Esterhuizen (49%, ₹0.82Cr), Sam Harper (40%, ₹5.85Cr), Sonny Baker (40%, ₹3.86Cr), Abishek Porel (33%, ₹5.76Cr) |
| **RCB** | ₹14.15Cr | ₹10.21Cr | ₹3.94Cr | 72.1% | 4.1 / 5 | 81.6% | 24.1 (8.0) | 3.39 | Pukhraj Mann (51%, ₹0.95Cr), Trent Boult (38%, ₹5.24Cr), Yash Dhull (38%, ₹3.06Cr), Uday Saharan (35%, ₹1.47Cr) |
| **RR** | ₹27.05Cr | ₹23.51Cr | ₹3.54Cr | 86.9% | 4.9 / 6 | 81.7% | 23.9 (7.8) | 4.81 | Nathan Smith (74%, ₹7.07Cr), Roston Chase (53%, ₹4.67Cr), Dunith Wellalage (28%, ₹1.76Cr), Maheesh Theekshana (27%, ₹5.05Cr) |
| **SRH** | ₹40.15Cr | ₹36.69Cr | ₹3.46Cr | 91.4% | 6.8 / 7 | 97.3% | 24.8 (7.7) | 3.41 | Ben Stokes (72%, ₹19.72Cr), Sahil Parakh (44%, ₹5.21Cr), Shamar Springer (34%, ₹2.11Cr), Dian Forrester (30%, ₹2.10Cr) |

## 5. Purse-Dominant Adversary Bidding Diagnostics

- **Average Bluffs Initiated per Auction:** `2.43`
- **Bluff Success Rate (Rival Paid Higher Price):** `69.57%` (avg extra drain: `₹0.79 Cr` per successful inflation)
- **Bluff Backfire Rate (Adversary Forced to Keep Player):** `9.41%` (`0.23` backfires/auction; `0.37%` of all signings)

## 6. Within-Set Order Effect (First-vs-Last-in-Set Price Delta)

- Across all main-phase players (Sets 1–12), coming **first in a set vs. last in a set** yields an average price delta of **`+1.01 Cr`** (positive = early-lot liquidity premium before rival budgets deplete).

| Player | Set | First-in-Set Mean | Last-in-Set Mean | Delta (First - Last) |
| :--- | :---: | :---: | :---: | :---: |
| Shimron Hetmyer | BA1 | ₹21.21Cr | ₹21.07Cr | +0.14Cr |
| Ben Stokes | AL1 | ₹20.69Cr | ₹18.80Cr | +1.89Cr |
| Shai Hope | WK1 | ₹16.17Cr | ₹15.18Cr | +0.99Cr |
| Jaydev Unadkat | FA1 | ₹15.63Cr | ₹12.32Cr | +3.30Cr |
| Avesh Khan | FA1 | ₹15.57Cr | ₹12.09Cr | +3.49Cr |
| Deepak Chahar | FA1 | ₹14.86Cr | ₹11.77Cr | +3.08Cr |
| Shahrukh Khan | UBA1 | ₹10.46Cr | ₹8.39Cr | +2.07Cr |
| Himmat Singh | UBA1 | ₹10.32Cr | ₹8.44Cr | +1.88Cr |
| Nitish Rana | UBA1 | ₹10.51Cr | ₹8.11Cr | +2.41Cr |
| Mahipal Lomror | UBA1 | ₹9.35Cr | ₹7.76Cr | +1.59Cr |
| Rachin Ravindra | AL1 | ₹9.99Cr | ₹6.95Cr | +3.04Cr |
| Tushar Deshpande | FA1 | ₹9.14Cr | ₹6.99Cr | +2.15Cr |
| Duan Jansen | AL1 | ₹8.80Cr | ₹6.37Cr | +2.44Cr |
| Nathan Smith | AL1 | ₹7.37Cr | ₹5.86Cr | +1.51Cr |
| Trent Boult | FA1 | ₹7.93Cr | ₹4.44Cr | +3.49Cr |

## 7. Indian Domestic Tier Hierarchy & Sub-Tier Fallback Summary

Uncapped Indian players without SMAT data use recent **BCCI Men's U23** and **Indian State T20 League** (TNPL, DPL, UPT20, T20 Mumbai, Maharaja Trophy, MPL, KCL, APL, PPL, MPPL, Sher-e-Punjab, CCPL) match scorecards discounted strictly in order: `smat_elite > smat_plate > state_u23 > state_t20_league`.

| Tier | `bat_sr_mult` | `bat_avg_mult` | `bowl_econ_add` | `bowl_wpb_mult` | `w_qual` | Auction Players (Top Tier) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SMAT Elite** | `0.94` | `0.88` | `+0.70` | `0.82` | `0.50` | 93 |
| **SMAT Plate** | `0.87` | `0.78` | `+1.20` | `0.72` | `0.36` | 2 |
| **State U23 (BCCI)** | `0.84` | `0.74` | `+1.40` | `0.68` | `0.30` | 12 |
| **State T20 Leagues** | `0.81` | `0.70` | `+1.60` | `0.64` | `0.25` | 37 |

## 8. Accelerated Round (#88+) Top Movers

| Serial | Player | Country | Set | Primary Role | Base | Sold % | Median (Cr) | P10–P90 (Cr) | Most Likely Team (Prob) |
| :---: | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| #133 | Roston Chase | West Indies | AL3 | All rounder | ₹0.75Cr | 100.0% | ₹4.60Cr | ₹3.20–6.28Cr | RR (53.5%) |
| #90 | Ashwin Hebbar | India | UBA2 | Top order bat | ₹0.30Cr | 98.0% | ₹1.10Cr | ₹0.35–2.00Cr | DC (37.2%) |
| #91 | Atharva Taide | India | UBA2 | Opening Batter | ₹0.30Cr | 96.8% | ₹1.50Cr | ₹0.50–3.00Cr | DC (36.5%) |
| #136 | Dilshan Madushanka | Sri Lanka | FA3 | All phase Fast Bowler | ₹0.75Cr | 96.2% | ₹1.80Cr | ₹0.75–3.40Cr | GT (47.2%) |
| #202 | Aryaman Singh | India | UAL4 | All rounder | ₹0.30Cr | 92.8% | ₹0.60Cr | ₹0.30–1.00Cr | MI (18.9%) |
| #135 | Blessing Muzarabani | Zimbabwe | FA3 | All phase Fast Bowler | ₹0.75Cr | 92.2% | ₹1.60Cr | ₹0.75–3.60Cr | DC (32.5%) |
| #183 | Dunith Wellalage | Sri Lanka | AL4 | All rounder | ₹1.00Cr | 88.4% | ₹1.40Cr | ₹1.00–2.60Cr | RR (27.9%) |
| #247 | Chiragvir Dhindsa | India | UAL6 | All rounder | ₹0.30Cr | 88.1% | ₹0.50Cr | ₹0.30–0.85Cr | MI (20.0%) |
| #122 | Karthik B Nair | India | USP2 | Attacking Spinner | ₹0.30Cr | 83.2% | ₹0.65Cr | ₹0.40–1.10Cr | MI (20.9%) |
| #285 | George Linde | South Africa | AL4 | All rounder | ₹1.25Cr | 78.3% | ₹1.35Cr | ₹1.25–2.25Cr | MI (19.2%) |
| #207 | Yash Kadam | India | UAL4 | All rounder | ₹0.30Cr | 73.1% | ₹0.45Cr | ₹0.30–0.80Cr | CSK (21.8%) |
| #189 | Kwena Maphaka | South Africa | FA4 | All phase Fast Bowler | ₹0.75Cr | 62.1% | ₹0.75Cr | ₹0.75–1.60Cr | SRH (18.1%) |
| #130 | Matthew Forde | West Indies | AL3 | All rounder | ₹1.25Cr | 50.8% | ₹1.25Cr | ₹1.25–2.25Cr | PBKS (17.0%) |
| #115 | M Nidheesh | India | UFA2 | All phase Fast Bowler | ₹0.30Cr | 42.9% | ₹0.30Cr | ₹0.30–0.55Cr | CSK (22.7%) |
| #119 | Vivek Shelar | India | UFA2 | Death Fast Bowler | ₹0.30Cr | 42.4% | ₹0.30Cr | ₹0.30–0.55Cr | CSK (22.9%) |

## 9. Empirical League Strength Ranking (2024–2026 Talent Density & Dual-League Transfer)

| League | 24–26 Matches | Active IPL % | Top-9 T20I % | Density L_c | `bat_sr_mult` | `bowl_econ_add` | `w_qual` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IPL** | 219 | 100.0% | 58.9% | `0.836` | `1.000` | `+0.00` | **`1.150`** |
| **T20I_TOP9** | 188 | 64.3% | 100.0% | `0.786` | `0.990` | `+0.12` | **`0.920`** |
| **SA20** | 97 | 52.1% | 63.4% | `0.566` | `0.973` | `+0.56` | **`0.548`** |
| **HUNDRED** | 102 | 43.8% | 53.9% | `0.478` | `0.960` | `+0.52` | **`0.484`** |
| **CPL** | 104 | 34.7% | 58.7% | `0.443` | `0.952` | `+0.65` | **`0.459`** |
| **LPL** | 48 | 29.4% | 64.1% | `0.433` | `0.945` | `+0.62` | **`0.452`** |
| **MLC** | 90 | 40.8% | 44.6% | `0.423` | `0.950` | `+0.64` | **`0.445`** |
| **ILT20** | 132 | 42.2% | 38.3% | `0.406` | `0.947` | `+0.69` | **`0.433`** |
| **PSL** | 109 | 18.7% | 63.1% | `0.365` | `0.925` | `+0.59` | **`0.403`** |
| **BBL** | 109 | 26.5% | 43.2% | `0.332` | `0.933` | `+0.83` | **`0.379`** |
| **SSM** | 81 | 6.3% | 31.6% | `0.164` | `0.890` | `+1.02` | **`0.258`** |
| **BPL** | 125 | 7.8% | 15.9% | `0.110` | `0.887` | `+1.05` | **`0.219`** |
| **BLAST** | 373 | 9.6% | 16.1% | `0.122` | `0.870` | `+1.05` | **`0.150`** |
