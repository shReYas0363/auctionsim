"""Stage 4: Recency-Weighted Stats, IPL Form Trajectory, Age Decay & 11-Role Archetype Fits."""

import json
from typing import Any

import numpy as np
import pandas as pd

from src.config import AUCTION_DATE, CLEAN_DIR, LOCKED_ROLES, RAW_DIR

# Asymmetric recency half-lives: tighter for overseas players (year-round T20 leagues)
HALF_LIFE_INDIAN_DAYS = 380.0
HALF_LIFE_OVERSEAS_DAYS = 255.0
RECENT_18M_CUTOFF = "2025-06-16"

TOP9_TEAMS = {
    "India",
    "Australia",
    "England",
    "South Africa",
    "New Zealand",
    "West Indies",
    "Pakistan",
    "Sri Lanka",
    "Afghanistan",
}

FULL_MEMBERS = TOP9_TEAMS | {
    "Bangladesh",
    "Ireland",
    "Zimbabwe",
}

OS_FRANCHISE_LEAGUES = [
    "SA20",
    "HUNDRED",
    "CPL",
    "ILT20",
    "MLC",
    "PSL",
    "LPL",
    "BBL",
    "SSM",
    "BPL",
    "BLAST",
]

SECONDARY_OS_LEAGUES = {
    "CPL",
    "ILT20",
    "MLC",
    "PSL",
    "LPL",
    "BBL",
    "SSM",
    "BPL",
    "BLAST",
    "T20I_FM_OTHER",
    "T20I_ASSOC",
}

# Competition sample trust weights and IPL-equivalent translation factors
# (bat_sr_mult, bat_avg_mult, bowl_econ_add, bowl_wpb_mult, sample_qual_weight)
# IPL weighted strictly above Tier-1/Tier-2 OS leagues so overseas league form cannot mask IPL decline.
# Strict domestic hierarchy: smat_elite > smat_plate > state_u23 > state_t20_league
LEAGUE_PARAMS = {
    "ipl": (1.00, 1.00, 0.00, 1.00, 1.15),
    "t20i_fm": (0.99, 0.98, 0.15, 0.98, 0.88),
    "tier1_os": (0.97, 0.94, 0.25, 0.94, 0.70),
    "tier2_os": (0.93, 0.87, 0.50, 0.87, 0.45),
    "smat_elite": (0.94, 0.88, 0.70, 0.82, 0.50),
    "smat_plate": (0.87, 0.78, 1.20, 0.72, 0.36),
    "state_u23": (0.84, 0.74, 1.40, 0.68, 0.30),
    "state_t20_league": (0.81, 0.70, 1.60, 0.64, 0.25),
    "t20i_assoc": (0.78, 0.65, 1.50, 0.65, 0.20),
    "domestic_india": (0.94, 0.88, 0.70, 0.82, 0.50),
}


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -12.0, 12.0))))


def _norm_score(val: float, center: float, scale: float, higher_is_better: bool = True) -> float:
    z = (val - center) / scale if higher_is_better else (center - val) / scale
    return _sigmoid(z)


def compute_empirical_league_params(
    df_intl: pd.DataFrame, save_json: bool = True
) -> dict[str, tuple[float, float, float, float, float]]:
    """Derive overseas franchise league quality & translation factors from empirical player talent density & dual-league shifts."""
    df = df_intl.copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    s23 = df[df["match_date"] >= "2023-01-01"]
    s24 = df[df["match_date"] >= "2024-01-01"]

    active_ipl = set(s23[s23["competition"] == "IPL"]["cricsheet_id"].dropna().unique())
    t20i_top9 = s23[
        (s23["competition"] == "T20I")
        & s23["team"].isin(TOP9_TEAMS)
        & s23["opponent"].isin(TOP9_TEAMS)
    ]
    active_top9 = set(t20i_top9["cricsheet_id"].dropna().unique())

    # Aggregate 2021-2026 IPL stats per player for dual-league transfer shift
    ipl_all = (
        df[df["competition"] == "IPL"]
        .groupby("cricsheet_id", as_index=False)[["bat_balls", "bat_runs", "bowl_balls", "bowl_runs"]]
        .sum()
    )

    params: dict[str, tuple[float, float, float, float, float]] = {
        "IPL": (1.00, 1.00, 0.00, 1.00, 1.15),
        "T20I_TOP9": (0.99, 0.98, 0.12, 0.98, 0.92),
        "T20I_FM_OTHER": (0.94, 0.91, 0.40, 0.92, 0.62),
        "T20I_ASSOC": (0.78, 0.65, 1.50, 0.65, 0.20),
    }

    report_rows: list[dict[str, Any]] = []
    # Record fixed top tiers in JSON summary too
    t24_top9 = s24[
        (s24["competition"] == "T20I")
        & s24["team"].isin(TOP9_TEAMS)
        & s24["opponent"].isin(TOP9_TEAMS)
    ]
    ipl_24 = s24[s24["competition"] == "IPL"]
    for fixed_name, sub_df in [("IPL", ipl_24), ("T20I_TOP9", t24_top9)]:
        sh_ipl = float(sub_df["cricsheet_id"].isin(active_ipl).mean()) if len(sub_df) else 0.0
        sh_t9 = float(sub_df["cricsheet_id"].isin(active_top9).mean()) if len(sub_df) else 0.0
        dens = 0.60 * sh_ipl + 0.40 * sh_t9
        p = params[fixed_name]
        report_rows.append(
            {
                "league": fixed_name,
                "matches_24_26": int(sub_df["match_id"].nunique()),
                "ipl_share_pct": round(sh_ipl * 100.0, 2),
                "top9_share_pct": round(sh_t9 * 100.0, 2),
                "density_score": round(dens, 4),
                "dual_players": 0,
                "bat_sr_mult": p[0],
                "bat_avg_mult": p[1],
                "bowl_econ_add": p[2],
                "bowl_wpb_mult": p[3],
                "w_qual": p[4],
            }
        )

    for comp in OS_FRANCHISE_LEAGUES:
        g24 = s24[s24["competition"] == comp]
        sh_ipl = float(g24["cricsheet_id"].isin(active_ipl).mean()) if len(g24) else 0.0
        sh_t9 = float(g24["cricsheet_id"].isin(active_top9).mean()) if len(g24) else 0.0
        dens = 0.60 * sh_ipl + 0.40 * sh_t9

        w_qual = float(np.clip(0.14 + 0.72 * dens, 0.14, 0.74))
        sr_m = float(np.clip(0.84 + 0.21 * dens, 0.84, 0.98))
        avg_m = float(np.clip(0.76 + 0.28 * dens, 0.76, 0.96))
        ec_add = float(np.clip(1.15 - 1.35 * dens, 0.20, 1.15))
        wpb_m = float(np.clip(0.74 + 0.30 * dens, 0.74, 0.96))

        # Empirical cross-league transfer shift on dual-league players (>= 60 balls in both)
        c_all = (
            df[df["competition"] == comp]
            .groupby("cricsheet_id", as_index=False)[["bat_balls", "bat_runs", "bowl_balls", "bowl_runs"]]
            .sum()
        )
        dual = ipl_all.merge(c_all, on="cricsheet_id", suffixes=("_ipl", "_c"))
        bat_dual = dual[(dual["bat_balls_ipl"] >= 60) & (dual["bat_balls_c"] >= 60)]
        bowl_dual = dual[(dual["bowl_balls_ipl"] >= 60) & (dual["bowl_balls_c"] >= 60)]
        n_dual = int(len(set(bat_dual["cricsheet_id"]).union(set(bowl_dual["cricsheet_id"]))))

        if len(bat_dual) >= 3:
            sr_ipl_d = 100.0 * bat_dual["bat_runs_ipl"] / bat_dual["bat_balls_ipl"]
            sr_c_d = np.maximum(80.0, 100.0 * bat_dual["bat_runs_c"] / bat_dual["bat_balls_c"])
            w_b = np.minimum(bat_dual["bat_balls_ipl"], bat_dual["bat_balls_c"]).to_numpy(dtype=np.float64)
            emp_sr_ratio = float(np.clip(np.average((sr_ipl_d / sr_c_d).to_numpy(), weights=w_b), 0.82, 1.02))
            blend_b = 0.30 * (len(bat_dual) / (len(bat_dual) + 12.0))
            sr_m = float(np.clip((1.0 - blend_b) * sr_m + blend_b * emp_sr_ratio, 0.82, 0.99))

        if len(bowl_dual) >= 3:
            ec_ipl_d = 6.0 * bowl_dual["bowl_runs_ipl"] / bowl_dual["bowl_balls_ipl"]
            ec_c_d = 6.0 * bowl_dual["bowl_runs_c"] / bowl_dual["bowl_balls_c"]
            w_k = np.minimum(bowl_dual["bowl_balls_ipl"], bowl_dual["bowl_balls_c"]).to_numpy(dtype=np.float64)
            emp_ec_shift = float(np.clip(np.average((ec_ipl_d - ec_c_d).to_numpy(), weights=w_k), 0.0, 1.6))
            blend_k = 0.30 * (len(bowl_dual) / (len(bowl_dual) + 12.0))
            ec_add = float(np.clip((1.0 - blend_k) * ec_add + blend_k * emp_ec_shift, 0.20, 1.35))

        # England preference: cap BLAST strictly below The Hundred & top franchise tiers
        if comp == "BLAST":
            w_qual = min(w_qual, 0.15)
            sr_m = min(sr_m, 0.87)
            avg_m = min(avg_m, 0.80)
            ec_add = max(ec_add, 1.05)
            wpb_m = min(wpb_m, 0.77)

        params[comp] = (
            round(sr_m, 4),
            round(avg_m, 4),
            round(ec_add, 4),
            round(wpb_m, 4),
            round(w_qual, 4),
        )
        report_rows.append(
            {
                "league": comp,
                "matches_24_26": int(g24["match_id"].nunique()),
                "ipl_share_pct": round(sh_ipl * 100.0, 2),
                "top9_share_pct": round(sh_t9 * 100.0, 2),
                "density_score": round(dens, 4),
                "dual_players": n_dual,
                "bat_sr_mult": round(sr_m, 4),
                "bat_avg_mult": round(avg_m, 4),
                "bowl_econ_add": round(ec_add, 4),
                "bowl_wpb_mult": round(wpb_m, 4),
                "w_qual": round(w_qual, 4),
            }
        )

    report_rows.sort(key=lambda r: r["w_qual"], reverse=True)
    if save_json:
        CLEAN_DIR.mkdir(parents=True, exist_ok=True)
        with open(CLEAN_DIR / "league_strengths.json", "w", encoding="utf-8") as f:
            json.dump({"leagues": report_rows}, f, indent=2)

    return params


def compute_weighted_player_stats(df_master: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate match stats with asymmetric recency decay, empirical league strength, anti-volume-cap & IPL trajectory."""
    df_dom = pd.read_parquet(RAW_DIR / "stats_domestic.parquet")
    df_intl = pd.read_parquet(RAW_DIR / "stats_intl.parquet")
    emp_params = compute_empirical_league_params(df_intl, save_json=True)
    eff_param_map = {**LEAGUE_PARAMS, **emp_params}

    df_all = pd.concat([df_dom, df_intl], ignore_index=True)

    # Map every stats source ID (cricsheet_id, BCCI_*, CB_*) -> canonical player_id
    src_to_pid: list[tuple[str, str, bool]] = []
    for _, row in df_master.iterrows():
        sids = json.loads(row["stats_source_ids"]) if isinstance(row.get("stats_source_ids"), str) else []
        if not sids and pd.notna(row.get("cricsheet_id")):
            sids = [str(row["cricsheet_id"])]
        is_os = bool(row["is_overseas"])
        for sid in sids:
            src_to_pid.append((str(sid), str(row["player_id"]), is_os))
    map_df = pd.DataFrame(src_to_pid, columns=["cricsheet_id", "player_id", "p_is_overseas"]).drop_duplicates(
        subset=["cricsheet_id", "player_id"]
    )

    df_all = df_all.merge(map_df, on="cricsheet_id", how="inner")
    df_all["match_date"] = pd.to_datetime(df_all["match_date"])

    anchor = pd.Timestamp(AUCTION_DATE)
    age_days = (anchor - df_all["match_date"]).dt.days.clip(lower=0).to_numpy(dtype=np.float64)
    hl_days = np.where(df_all["p_is_overseas"].to_numpy(), HALF_LIFE_OVERSEAS_DAYS, HALF_LIFE_INDIAN_DAYS)
    df_all["w_rec"] = np.exp(-np.log(2.0) * age_days / hl_days)

    # Track T20 activity within last 18 months & 2024-2026 elite league counts
    cutoff_18m = pd.Timestamp(RECENT_18M_CUTOFF)
    df_all["is_last_18m"] = (df_all["match_date"] >= cutoff_18m).astype(np.int32)

    # Differentiate IPL, Top-9 vs Top-9 T20Is, Other Full-Member T20Is, Associates, and individual OS leagues
    eff_tier = df_all["league_tier"].copy()
    is_t20i = eff_tier == "t20i"
    is_top9_match = df_all["team"].isin(TOP9_TEAMS) & df_all["opponent"].isin(TOP9_TEAMS)
    is_fm_match = df_all["team"].isin(FULL_MEMBERS) & df_all["opponent"].isin(FULL_MEMBERS)
    is_os_comp = eff_tier.isin(["ipl", "tier1_os", "tier2_os"])
    eff_league = np.where(
        is_t20i & is_top9_match,
        "T20I_TOP9",
        np.where(
            is_t20i & is_fm_match,
            "T20I_FM_OTHER",
            np.where(
                is_t20i,
                "T20I_ASSOC",
                np.where(is_os_comp, df_all["competition"], eff_tier),
            ),
        ),
    )
    df_all["eff_league"] = eff_league

    bat_sr_m = df_all["eff_league"].map(lambda t: eff_param_map[t][0]).to_numpy()
    bat_avg_m = df_all["eff_league"].map(lambda t: eff_param_map[t][1]).to_numpy()
    bowl_ec_add = df_all["eff_league"].map(lambda t: eff_param_map[t][2]).to_numpy()
    bowl_wpb_m = df_all["eff_league"].map(lambda t: eff_param_map[t][3]).to_numpy()
    w_qual = df_all["eff_league"].map(lambda t: eff_param_map[t][4]).to_numpy()

    w_rec = df_all["w_rec"].to_numpy()
    w = w_rec * w_qual

    # Sub-linear diminishing-returns cap on secondary overseas circuit volume (anti-volume-farming)
    df_all["_is_sec_os"] = df_all["eff_league"].isin(SECONDARY_OS_LEAGUES)
    df_all["_w_raw"] = w
    sec_sums = (
        df_all[df_all["_is_sec_os"]]
        .groupby("player_id")["_w_raw"]
        .sum()
    )
    sec_scale_map: dict[str, float] = {}
    for pid, w_sec in sec_sums.items():
        if w_sec > 7.0:
            w_eff = 7.0 + 4.0 * float(np.log1p((w_sec - 7.0) / 4.0))
            sec_scale_map[str(pid)] = w_eff / float(w_sec)
    if sec_scale_map:
        row_scale = np.where(
            df_all["_is_sec_os"].to_numpy(),
            df_all["player_id"].map(sec_scale_map).fillna(1.0).to_numpy(dtype=np.float64),
            1.0,
        )
        w = w * row_scale

    df_all["w"] = w
    # Elite weight restricted strictly to IPL (1.0x), Top-9 T20I (0.75x), SA20/HUNDRED (0.35x)
    elite_mult = np.where(
        df_all["eff_league"] == "IPL",
        1.00,
        np.where(
            df_all["eff_league"] == "T20I_TOP9",
            0.75,
            np.where(df_all["eff_league"].isin(["SA20", "HUNDRED"]), 0.35, 0.0),
        ),
    )
    df_all["w_ipl_tier1"] = w_rec * elite_mult

    is_24m = df_all["match_date"] >= pd.Timestamp("2024-01-01")
    df_all["ipl_t20i_24m"] = (is_24m & df_all["eff_league"].isin(["IPL", "T20I_TOP9"])).astype(np.int32)
    df_all["sa20_hnd_24m"] = (is_24m & df_all["eff_league"].isin(["SA20", "HUNDRED"])).astype(np.int32)

    df_all["wb_balls"] = w * df_all["bat_balls"]
    df_all["wb_runs_sr"] = w * df_all["bat_runs"] * bat_sr_m
    df_all["wb_runs_avg"] = w * df_all["bat_runs"] * bat_avg_m
    df_all["wb_outs"] = w * df_all["bat_dismissed"]
    df_all["wb_bndry_runs"] = w * (df_all["bat_4s"] * 4 + df_all["bat_6s"] * 6) * bat_sr_m
    df_all["wb_6s"] = w * df_all["bat_6s"] * bat_sr_m
    df_all["wb_dots"] = w * df_all["bat_dots"]
    df_all["wb_pos_num"] = np.where(df_all["bat_entry_pos"] > 0, w * df_all["bat_entry_pos"], 0.0)
    df_all["wb_pos_den"] = np.where(df_all["bat_entry_pos"] > 0, w, 0.0)

    for ph in ("pp", "mid", "death"):
        df_all[f"wb_{ph}_balls"] = w * df_all[f"bat_{ph}_balls"]
        df_all[f"wb_{ph}_runs"] = w * df_all[f"bat_{ph}_runs"] * bat_sr_m

    df_all["wk_balls"] = w * df_all["bowl_balls"]
    df_all["wk_runs"] = w * (df_all["bowl_runs"] + (df_all["bowl_balls"] / 6.0) * bowl_ec_add)
    df_all["wk_wkts"] = w * df_all["bowl_wkts"] * bowl_wpb_m
    df_all["wk_dots"] = w * df_all["bowl_dots"] * (1.0 - 0.04 * bowl_ec_add).clip(0.7, 1.0)

    for ph in ("pp", "mid", "death"):
        df_all[f"wk_{ph}_balls"] = w * df_all[f"bowl_{ph}_balls"]
        df_all[f"wk_{ph}_runs"] = w * (
            df_all[f"bowl_{ph}_runs"] + (df_all[f"bowl_{ph}_balls"] / 6.0) * bowl_ec_add
        )
        df_all[f"wk_{ph}_wkts"] = w * df_all[f"bowl_{ph}_wkts"] * bowl_wpb_m
        df_all[f"wk_{ph}_dots"] = w * df_all[f"bowl_{ph}_dots"] * (1.0 - 0.04 * bowl_ec_add).clip(0.7, 1.0)

    # Weighted matchup splits (Batter vs Pace/Spin; Bowler vs LHB/RHB)
    df_all["wb_pace_b"] = w * df_all["bat_vs_pace_balls"]
    df_all["wb_pace_r"] = w * df_all["bat_vs_pace_runs"] * bat_sr_m
    df_all["wb_pace_o"] = w * df_all["bat_vs_pace_outs"]
    df_all["wb_spin_b"] = w * df_all["bat_vs_spin_balls"]
    df_all["wb_spin_r"] = w * df_all["bat_vs_spin_runs"] * bat_sr_m
    df_all["wb_spin_o"] = w * df_all["bat_vs_spin_outs"]

    df_all["wk_lhb_b"] = w * df_all["bowl_vs_lhb_balls"]
    df_all["wk_lhb_r"] = w * (df_all["bowl_vs_lhb_runs"] + (df_all["bowl_vs_lhb_balls"] / 6.0) * bowl_ec_add)
    df_all["wk_lhb_w"] = w * df_all["bowl_vs_lhb_wkts"] * bowl_wpb_m
    df_all["wk_rhb_b"] = w * df_all["bowl_vs_rhb_balls"]
    df_all["wk_rhb_r"] = w * (df_all["bowl_vs_rhb_runs"] + (df_all["bowl_vs_rhb_balls"] / 6.0) * bowl_ec_add)
    df_all["wk_rhb_w"] = w * df_all["bowl_vs_rhb_wkts"] * bowl_wpb_m

    df_all["w_matches"] = w
    df_all["w_stumpings"] = w * df_all["wk_stumpings"]

    sum_cols = [
        "is_last_18m",
        "ipl_t20i_24m",
        "sa20_hnd_24m",
        "w_matches",
        "w_ipl_tier1",
        "wb_balls",
        "wb_runs_sr",
        "wb_runs_avg",
        "wb_outs",
        "wb_bndry_runs",
        "wb_6s",
        "wb_dots",
        "wb_pos_num",
        "wb_pos_den",
        "wb_pp_balls",
        "wb_pp_runs",
        "wb_mid_balls",
        "wb_mid_runs",
        "wb_death_balls",
        "wb_death_runs",
        "wk_balls",
        "wk_runs",
        "wk_wkts",
        "wk_dots",
        "wk_pp_balls",
        "wk_pp_runs",
        "wk_pp_wkts",
        "wk_pp_dots",
        "wk_mid_balls",
        "wk_mid_runs",
        "wk_mid_wkts",
        "wk_mid_dots",
        "wk_death_balls",
        "wk_death_runs",
        "wk_death_wkts",
        "wk_death_dots",
        "wb_pace_b",
        "wb_pace_r",
        "wb_pace_o",
        "wb_spin_b",
        "wb_spin_r",
        "wb_spin_o",
        "wk_lhb_b",
        "wk_lhb_r",
        "wk_lhb_w",
        "wk_rhb_b",
        "wk_rhb_r",
        "wk_rhb_w",
        "w_stumpings",
    ]
    agg = df_all.groupby("player_id", as_index=False)[sum_cols].sum()

    # --- YoY IPL Form Trajectory: IPL 2025-2026 vs IPL 2021-2024 baseline + Tenure & Non-Injury Counts ---
    df_all["yr"] = df_all["match_date"].dt.year
    all_t20_24 = (
        df_all[df_all["yr"] >= 2024]
        .groupby("player_id", as_index=False)
        .agg(all_t20_24_26=("match_id", "count"))
    )
    all_t20_26 = (
        df_all[df_all["yr"] == 2026]
        .groupby("player_id", as_index=False)
        .agg(all_t20_26=("match_id", "count"))
    )

    ipl = df_all[df_all["competition"] == "IPL"].copy()
    ipl_rec = ipl[ipl["yr"] >= 2025].groupby("player_id", as_index=False).agg(
        ipl_rec_matches=("match_id", "count"),
        ipl_rec_bat_b=("bat_balls", "sum"),
        ipl_rec_bat_r=("bat_runs", "sum"),
        ipl_rec_bat_o=("bat_dismissed", "sum"),
        ipl_rec_bowl_b=("bowl_balls", "sum"),
        ipl_rec_bowl_r=("bowl_runs", "sum"),
        ipl_rec_bowl_w=("bowl_wkts", "sum"),
    )
    ipl_base = ipl[ipl["yr"] <= 2024].groupby("player_id", as_index=False).agg(
        ipl_base_matches=("match_id", "count"),
        ipl_base_bat_b=("bat_balls", "sum"),
        ipl_base_bat_r=("bat_runs", "sum"),
        ipl_base_bat_o=("bat_dismissed", "sum"),
        ipl_base_bowl_b=("bowl_balls", "sum"),
        ipl_base_bowl_r=("bowl_runs", "sum"),
        ipl_base_bowl_w=("bowl_wkts", "sum"),
    )
    ipl_tenure = ipl.groupby("player_id", as_index=False).agg(
        ipl_first_yr=("yr", "min"),
        ipl_m_21_24=("yr", lambda s: int((s <= 2024).sum())),
        ipl_m_24_26=("yr", lambda s: int((s >= 2024).sum())),
        ipl_m_25_26=("yr", lambda s: int((s >= 2025).sum())),
        ipl_m_25=("yr", lambda s: int((s == 2025).sum())),
        ipl_m_26=("yr", lambda s: int((s == 2026).sum())),
    )

    ipl_traj = (
        ipl_rec.merge(ipl_base, on="player_id", how="outer")
        .merge(ipl_tenure, on="player_id", how="outer")
        .merge(all_t20_24, on="player_id", how="outer")
        .merge(all_t20_26, on="player_id", how="outer")
    )
    for col in ipl_traj.columns:
        if col == "player_id":
            continue
        ipl_traj[col] = ipl_traj[col].fillna(9999.0 if col == "ipl_first_yr" else 0.0)
    return agg, ipl_traj


def compute_ipl_form_multiplier(r: pd.Series, spec: str) -> tuple[float, float]:
    """Compute Bayesian-shrunk YoY IPL form delta (2025-26 vs 2021-24) & asymmetric multiplier."""
    rec_bb = float(r["ipl_rec_bat_b"])
    base_bb = float(r["ipl_base_bat_b"])
    rec_kb = float(r["ipl_rec_bowl_b"])
    base_kb = float(r["ipl_base_bowl_b"])

    # Batting delta (shrunk toward 0 by min sample size)
    z_bat = 0.0
    w_bat = 0.0
    if rec_bb >= 12 and base_bb >= 24:
        sr_rec = 100.0 * (r["ipl_rec_bat_r"] + 30.0 * 1.35) / (rec_bb + 30.0)
        sr_base = 100.0 * (r["ipl_base_bat_r"] + 30.0 * 1.35) / (base_bb + 30.0)
        avg_rec = (r["ipl_rec_bat_r"] + 3.0 * 24.0) / (r["ipl_rec_bat_o"] + 3.0)
        avg_base = (r["ipl_base_bat_r"] + 3.0 * 24.0) / (r["ipl_base_bat_o"] + 3.0)
        d_sr = (sr_rec - sr_base) / 22.0
        d_avg = (avg_rec - avg_base) / 10.0
        w_bat = min(rec_bb, base_bb) / (min(rec_bb, base_bb) + 85.0)
        z_bat = w_bat * (0.55 * d_sr + 0.45 * d_avg)

    # Bowling delta (shrunk toward 0 by min sample size)
    z_bowl = 0.0
    w_bowl = 0.0
    if rec_kb >= 18 and base_kb >= 30:
        ec_rec = 6.0 * (r["ipl_rec_bowl_r"] + 36.0 * (8.6 / 6.0)) / (rec_kb + 36.0)
        ec_base = 6.0 * (r["ipl_base_bowl_r"] + 36.0 * (8.6 / 6.0)) / (base_kb + 36.0)
        wpb_rec = (r["ipl_rec_bowl_w"] + 48.0 * 0.048) / (rec_kb + 48.0)
        wpb_base = (r["ipl_base_bowl_w"] + 48.0 * 0.048) / (base_kb + 48.0)
        d_ec = (ec_base - ec_rec) / 1.25  # negative if economy got worse
        d_wpb = (wpb_rec - wpb_base) / 0.016
        w_bowl = min(rec_kb, base_kb) / (min(rec_kb, base_kb) + 90.0)
        z_bowl = w_bowl * (0.55 * d_ec + 0.45 * d_wpb)

    if spec == "BOWLER":
        z = z_bowl
    elif spec in ("BATTER", "WICKETKEEPER"):
        z = z_bat
    else:
        if w_bat > 0 and w_bowl > 0:
            z = 0.5 * z_bat + 0.5 * z_bowl
        else:
            z = z_bat + z_bowl

    # Asymmetric multiplier: penalize sustained decline (0.88..0.96), cap upside (<= 1.05)
    if z < 0.0:
        mult = max(0.88, 1.0 + 0.095 * z)
    else:
        mult = min(1.05, 1.0 + 0.045 * z)
    return float(mult), float(z)


def compute_age_decay_multiplier(
    age: int, is_pacer: bool, is_ar_tag: bool, is_craft_pacer: bool = False
) -> float:
    """Smooth demographic age taper: craft pacers -1.3%/yr > 32, high-load pacers/ARs -2.2%/yr > 32, batters/spinners -1.8%/yr > 34."""
    if age <= 0:
        return 1.0
    if is_pacer and not is_ar_tag and is_craft_pacer:
        excess = max(0, age - 32)
        return float(max(0.84, 1.0 - 0.013 * excess))
    if is_pacer or is_ar_tag:
        excess = max(0, age - 32)
        return float(max(0.76, 1.0 - 0.022 * excess))
    excess = max(0, age - 34)
    return float(max(0.80, 1.0 - 0.018 * excess))


def score_all_players(df_master: pd.DataFrame, agg: pd.DataFrame, ipl_traj: pd.DataFrame) -> pd.DataFrame:
    """Apply Bayesian shrinkage, IPL trajectory, age curve & compute continuous F[p, a] in [0, 1]."""
    df = df_master.merge(agg, on="player_id", how="left").merge(ipl_traj, on="player_id", how="left")
    num_cols = [c for c in agg.columns if c != "player_id"] + [c for c in ipl_traj.columns if c != "player_id"]
    for c in num_cols:
        df[c] = df[c].fillna(9999.0 if c == "ipl_first_yr" else 0.0)

    fit_rows: list[dict[str, Any]] = []

    for _, r in df.iterrows():
        is_capped = r["capped_status"] == "Capped"
        is_os = bool(r["is_overseas"])
        age = int(r["age"]) if pd.notna(r["age"]) else 0
        spec = str(r["specialism_raw"]).upper()
        bprof = str(r["bowling_profile"])
        is_wk = "KEEPER" in spec or r["w_stumpings"] >= 0.8
        is_spinner = bprof in ("RA_OFF", "RA_LEG", "LA_ORTH", "LA_WRIST")
        is_pacer = bprof in ("RA_PACE", "LA_PACE")
        is_ar_tag = "ALL" in spec
        matches_18m = int(r["is_last_18m"])
        test_caps = int(r.get("test_caps", 0) or 0)
        odi_caps = int(r.get("odi_caps", 0) or 0)
        t20i_caps = int(r.get("t20i_caps", 0) or 0)
        ipl_caps = int(r.get("ipl_caps", 0) or 0)
        is_multiformat_star = bool(
            (test_caps >= 10 and (is_pacer or is_ar_tag))
            or (test_caps >= 50 and ipl_caps >= 30)
        )

        ipl_rec_m = float(r.get("ipl_rec_matches", 0.0))
        ipl26_m = int(r.get("ipl_2026_matches", 0) or 0)
        eff_ipl_rec = min(ipl_rec_m, 2.0 * float(ipl26_m))
        if not is_capped:
            cap_prior_w = 0.0
        elif (not is_os) and age >= 31 and eff_ipl_rec < 5.0:
            if spec in ("BATTER", "WICKETKEEPER"):
                cap_prior_w = max(0.0, (eff_ipl_rec / 5.0) * max(0.0, 1.0 - 0.18 * (age - 30)))
            else:
                cap_prior_w = max(0.35, 0.35 + 0.65 * (eff_ipl_rec / 5.0))
        else:
            cap_prior_w = 1.0

        prior_sr = 120.0 + 8.0 * cap_prior_w
        prior_avg = 18.0 + 4.5 * cap_prior_w
        prior_pp_sr = 118.0 + 8.0 * cap_prior_w
        prior_mid_sr = 116.0 + 8.0 * cap_prior_w
        prior_death_sr = 136.0 + 12.0 * cap_prior_w
        prior_bndry_pct = 0.46 + 0.06 * cap_prior_w
        prior_dot_pct = 0.40 - 0.04 * cap_prior_w

        prior_econ = 9.00 - 0.60 * cap_prior_w
        prior_wpb = 0.040 + 0.009 * cap_prior_w
        prior_bowl_dot = 0.33 + 0.03 * cap_prior_w
        prior_pp_econ = 8.70 - 0.60 * cap_prior_w
        prior_pp_wpb = 0.036 + 0.009 * cap_prior_w
        prior_death_econ = 10.85 - 0.75 * cap_prior_w
        prior_death_wpb = 0.048 + 0.012 * cap_prior_w

        ipl_first_yr = int(r.get("ipl_first_yr", 9999) or 9999)
        ipl_m_21_24 = int(r.get("ipl_m_21_24", 0) or 0)
        ipl_m_24_26 = int(r.get("ipl_m_24_26", 0) or 0)
        ipl_m_25_26 = int(r.get("ipl_m_25_26", 0) or 0)
        ipl_m_25 = int(r.get("ipl_m_25", 0) or 0)
        ipl_m_26 = int(r.get("ipl_m_26", 0) or 0)
        all_t20_24_26 = int(r.get("all_t20_24_26", 0) or 0)
        all_t20_26 = int(r.get("all_t20_26", 0) or 0)
        is_unproven_dom = (not is_capped) and (ipl_m_24_26 < 8)
        is_os_zero_ipl = is_os and r["pool_status"] == "AUCTION" and ipl_caps == 0 and (not is_multiformat_star)

        if is_unproven_dom:
            N0_BAT = 210.0
            N0_OUTS = 12.0
            N0_PH_BAT = 110.0
            N0_BOWL = 210.0
            N0_WPB = 230.0
            N0_PH_BOWL = 110.0
        elif is_os_zero_ipl:
            N0_BAT = 185.0
            N0_OUTS = 10.5
            N0_PH_BAT = 95.0
            N0_BOWL = 195.0
            N0_WPB = 215.0
            N0_PH_BOWL = 100.0
        else:
            N0_BAT = 140.0
            N0_OUTS = 8.0
            N0_PH_BAT = 75.0
            N0_BOWL = 145.0
            N0_WPB = 160.0
            N0_PH_BOWL = 80.0

        wb = float(r["wb_balls"])
        wouts = float(r["wb_outs"])
        bat_sr = 100.0 * (r["wb_runs_sr"] + N0_BAT * (prior_sr / 100.0)) / (wb + N0_BAT)
        bat_avg = (r["wb_runs_avg"] + N0_OUTS * prior_avg) / (wouts + N0_OUTS)
        bat_bndry = (r["wb_bndry_runs"] + N0_BAT * prior_bndry_pct * 1.25) / (
            (r["wb_runs_sr"] + N0_BAT * 1.25)
        )
        bat_six_rate = (r["wb_6s"] + N0_BAT * 0.048) / (wb + N0_BAT)
        bat_dot_pct = (r["wb_dots"] + N0_BAT * prior_dot_pct) / (wb + N0_BAT)

        pp_sr = 100.0 * (r["wb_pp_runs"] + N0_PH_BAT * (prior_pp_sr / 100.0)) / (r["wb_pp_balls"] + N0_PH_BAT)
        mid_sr = 100.0 * (r["wb_mid_runs"] + N0_PH_BAT * (prior_mid_sr / 100.0)) / (r["wb_mid_balls"] + N0_PH_BAT)
        death_sr = 100.0 * (r["wb_death_runs"] + N0_PH_BAT * (prior_death_sr / 100.0)) / (r["wb_death_balls"] + N0_PH_BAT)

        avg_pos = float(r["wb_pos_num"] / r["wb_pos_den"]) if r["wb_pos_den"] > 0.1 else 4.5
        bat_death_share = float(r["wb_death_balls"] / wb) if wb > 5.0 else 0.15

        if is_unproven_dom:
            ipl_cap_boost = min(1.0, float(ipl_m_24_26) / 10.0)
            bat_conf = 0.56 + 0.44 * (wb / (wb + 165.0)) * (0.78 + 0.22 * ipl_cap_boost)
        else:
            bat_conf = 0.68 + 0.32 * (wb / (wb + 110.0))
        ipl_proven_conf = float(r["w_ipl_tier1"] / (r["w_ipl_tier1"] + 10.0))
        bat_top_tier_bonus = 0.04 * (r["w_ipl_tier1"] / (r["w_ipl_tier1"] + 12.0))
        bowl_top_tier_bonus = 0.08 * ipl_proven_conf

        # Batter vs Pace / vs Spin matchups (shrunk toward player's own overall shrunk bat_sr/bat_avg)
        N0_MU = 70.0
        N0_MU_O = 4.5
        sr_vs_spin = 100.0 * (r["wb_spin_r"] + N0_MU * (bat_sr / 100.0)) / (r["wb_spin_b"] + N0_MU)
        avg_vs_spin = (r["wb_spin_r"] + N0_MU_O * bat_avg) / (r["wb_spin_o"] + N0_MU_O)
        s_vs_spin = 0.60 * _norm_score(sr_vs_spin, center=130.0, scale=15.0, higher_is_better=True) + 0.40 * _norm_score(
            avg_vs_spin, center=27.0, scale=8.0, higher_is_better=True
        )

        sr_vs_pace = 100.0 * (r["wb_pace_r"] + N0_MU * (bat_sr / 100.0)) / (r["wb_pace_b"] + N0_MU)
        avg_vs_pace = (r["wb_pace_r"] + N0_MU_O * bat_avg) / (r["wb_pace_o"] + N0_MU_O)
        s_vs_pace = 0.65 * _norm_score(sr_vs_pace, center=138.0, scale=15.0, higher_is_better=True) + 0.35 * _norm_score(
            avg_vs_pace, center=25.5, scale=7.5, higher_is_better=True
        )

        # --- Batting Archetypes ---
        s_avg = _norm_score(bat_avg, center=26.5, scale=7.5, higher_is_better=True)
        s_sr = _norm_score(bat_sr, center=136.0, scale=14.0, higher_is_better=True)
        s_pp_sr = _norm_score(pp_sr, center=134.0, scale=14.5, higher_is_better=True)
        s_mid_sr = _norm_score(mid_sr, center=131.0, scale=13.5, higher_is_better=True)
        s_death_sr = _norm_score(death_sr, center=160.0, scale=20.0, higher_is_better=True)
        s_bndry = _norm_score(bat_bndry, center=0.58, scale=0.08, higher_is_better=True)
        s_six = _norm_score(bat_six_rate, center=0.068, scale=0.025, higher_is_better=True)
        s_nodot = _norm_score(bat_dot_pct, center=0.35, scale=0.055, higher_is_better=False)

        pos_open = float(np.exp(-0.5 * ((max(1.0, avg_pos) - 1.6) / 1.15) ** 2))
        pos_top = float(np.exp(-0.5 * ((avg_pos - 2.9) / 1.25) ** 2))
        pos_mid = float(np.exp(-0.5 * ((avg_pos - 4.4) / 1.35) ** 2))
        pos_fin = _sigmoid((avg_pos - 4.7) / 0.95) * 0.65 + _sigmoid((bat_death_share - 0.25) / 0.12) * 0.35

        bat_elig_gate = 0.20 if spec == "BOWLER" and wb < 45 else (0.55 if spec == "BOWLER" else 1.0)

        f_open = bat_elig_gate * bat_conf * (
            0.30 * s_pp_sr + 0.22 * s_avg + 0.15 * s_sr + 0.12 * s_vs_pace + 0.07 * s_bndry + 0.14 * pos_open
        ) + (bat_top_tier_bonus * bat_elig_gate * pos_open)
        f_top = bat_elig_gate * bat_conf * (
            0.33 * s_avg + 0.24 * s_mid_sr + 0.18 * s_pp_sr + 0.13 * s_sr + 0.12 * pos_top
        ) + (bat_top_tier_bonus * bat_elig_gate * pos_top)
        f_mid = bat_elig_gate * bat_conf * (
            0.24 * s_mid_sr + 0.22 * s_avg + 0.18 * s_vs_spin + 0.13 * s_death_sr + 0.09 * s_nodot + 0.14 * pos_mid
        ) + (bat_top_tier_bonus * bat_elig_gate * pos_mid)
        f_fin = bat_elig_gate * bat_conf * (
            0.33 * s_death_sr + 0.16 * s_six + 0.12 * s_vs_pace + 0.12 * s_avg + 0.10 * s_mid_sr + 0.17 * pos_fin
        ) + (bat_top_tier_bonus * bat_elig_gate * pos_fin)

        f_open = float(np.clip(f_open, 0.0, 0.99))
        f_top = float(np.clip(f_top, 0.0, 0.99))
        f_mid = float(np.clip(f_mid, 0.0, 0.99))
        f_fin = float(np.clip(f_fin, 0.0, 0.99))

        wk_exp = _sigmoid((r["w_matches"] - 10.0) / 10.0)
        if is_wk:
            f_wk_open = float(np.clip(0.92 * f_open + 0.08 * wk_exp, 0.0, 0.99))
            f_wk_top = float(np.clip(0.92 * f_top + 0.08 * wk_exp, 0.0, 0.99))
            f_wk_mid = float(np.clip(0.92 * f_mid + 0.08 * wk_exp, 0.0, 0.99))
            f_wk_fin = float(np.clip(0.92 * f_fin + 0.08 * wk_exp, 0.0, 0.99))
        else:
            f_wk_open = f_wk_top = f_wk_mid = f_wk_fin = 0.0

        # --- Bowling metrics (Bayesian shrunk) ---
        wk_b = float(r["wk_balls"])
        bowl_econ = 6.0 * (r["wk_runs"] + N0_BOWL * (prior_econ / 6.0)) / (wk_b + N0_BOWL)
        bowl_wpb = (r["wk_wkts"] + N0_WPB * prior_wpb) / (wk_b + N0_WPB)
        bowl_avg = (bowl_econ / 6.0) / max(0.012, bowl_wpb)
        bowl_dot = (r["wk_dots"] + N0_BOWL * prior_bowl_dot) / (wk_b + N0_BOWL)

        pp_b = float(r["wk_pp_balls"])
        pp_econ = 6.0 * (r["wk_pp_runs"] + N0_PH_BOWL * (prior_pp_econ / 6.0)) / (pp_b + N0_PH_BOWL)
        pp_wpb = (r["wk_pp_wkts"] + N0_PH_BOWL * prior_pp_wpb) / (pp_b + N0_PH_BOWL)
        pp_dot = (r["wk_pp_dots"] + N0_PH_BOWL * 0.42) / (pp_b + N0_PH_BOWL)

        d_b = float(r["wk_death_balls"])
        d_econ = 6.0 * (r["wk_death_runs"] + N0_PH_BOWL * (prior_death_econ / 6.0)) / (d_b + N0_PH_BOWL)
        d_wpb = (r["wk_death_wkts"] + N0_PH_BOWL * prior_death_wpb) / (d_b + N0_PH_BOWL)

        bowl_pp_share = pp_b / wk_b if wk_b > 12.0 else 0.30
        bowl_mid_share = float(r["wk_mid_balls"]) / wk_b if wk_b > 12.0 else 0.40
        bowl_death_share = d_b / wk_b if wk_b > 12.0 else 0.30

        if is_unproven_dom:
            ipl_cap_boost_b = min(1.0, float(ipl_m_24_26) / 10.0)
            bowl_conf = 0.56 + 0.44 * (wk_b / (wk_b + 175.0)) * (0.78 + 0.22 * ipl_cap_boost_b)
        else:
            bowl_conf = 0.68 + 0.32 * (wk_b / (wk_b + 120.0))
        bowl_bpm = wk_b / max(1.0, float(r["w_matches"])) if wk_b > 0 else 0.0
        bowl_workload = 0.42 + 0.58 * _sigmoid((bowl_bpm - 13.0) / 3.2)

        # Bowler vs LHB / vs RHB matchup versatility (shrunk toward player's overall shrunk bowl_econ / bowl_wpb)
        N0_BMU = 75.0
        ec_lhb = 6.0 * (r["wk_lhb_r"] + N0_BMU * (bowl_econ / 6.0)) / (r["wk_lhb_b"] + N0_BMU)
        wpb_lhb = (r["wk_lhb_w"] + N0_BMU * bowl_wpb) / (r["wk_lhb_b"] + N0_BMU)
        s_vs_lhb = 0.55 * _norm_score(ec_lhb, center=8.35, scale=0.80, higher_is_better=False) + 0.45 * _norm_score(
            wpb_lhb, center=0.048, scale=0.012, higher_is_better=True
        )
        ec_rhb = 6.0 * (r["wk_rhb_r"] + N0_BMU * (bowl_econ / 6.0)) / (r["wk_rhb_b"] + N0_BMU)
        wpb_rhb = (r["wk_rhb_w"] + N0_BMU * bowl_wpb) / (r["wk_rhb_b"] + N0_BMU)
        s_vs_rhb = 0.55 * _norm_score(ec_rhb, center=8.35, scale=0.80, higher_is_better=False) + 0.45 * _norm_score(
            wpb_rhb, center=0.048, scale=0.012, higher_is_better=True
        )
        s_hand_vers = 0.50 * min(s_vs_lhb, s_vs_rhb) + 0.50 * (0.5 * s_vs_lhb + 0.5 * s_vs_rhb)

        if is_spinner:
            s_sp_econ_def = _norm_score(bowl_econ, center=7.70, scale=0.68, higher_is_better=False)
            s_sp_dot = _norm_score(bowl_dot, center=0.38, scale=0.055, higher_is_better=True)
            s_sp_avg_def = _norm_score(bowl_avg, center=28.0, scale=6.0, higher_is_better=False)
            finger_bonus = 0.85 if bprof in ("RA_OFF", "LA_ORTH") else 0.55

            f_def_spin = float(
                np.clip(
                    bowl_workload
                    * (
                        bowl_conf
                        * (
                            0.44 * s_sp_econ_def
                            + 0.19 * s_sp_dot
                            + 0.16 * s_sp_avg_def
                            + 0.12 * s_hand_vers
                            + 0.09 * finger_bonus
                        )
                        + bowl_top_tier_bonus
                    ),
                    0.0,
                    0.99,
                )
            )

            s_sp_avg_atk = _norm_score(bowl_avg, center=23.5, scale=4.8, higher_is_better=False)
            s_sp_wpb_atk = _norm_score(bowl_wpb, center=0.054, scale=0.011, higher_is_better=True)
            s_sp_econ_ceil = _norm_score(bowl_econ, center=9.00, scale=0.65, higher_is_better=False)
            wrist_bonus = 0.88 if bprof in ("RA_LEG", "LA_WRIST") else 0.62

            f_atk_spin = float(
                np.clip(
                    bowl_workload
                    * (
                        bowl_conf
                        * (
                            0.30 * s_sp_avg_atk
                            + 0.25 * s_sp_wpb_atk
                            + 0.21 * s_sp_econ_ceil
                            + 0.12 * s_hand_vers
                            + 0.12 * wrist_bonus
                        )
                        + bowl_top_tier_bonus
                    ),
                    0.0,
                    0.99,
                )
            )
            if spec in ("BATTER", "WICKETKEEPER") and wk_b < 40:
                f_def_spin *= 0.25
                f_atk_spin *= 0.25
        else:
            f_def_spin = 0.0
            f_atk_spin = 0.0

        if is_pacer:
            s_pp_ec = _norm_score(pp_econ, center=8.10, scale=0.80, higher_is_better=False)
            s_pp_w = _norm_score(pp_wpb, center=0.046, scale=0.012, higher_is_better=True)
            s_pp_d = _norm_score(pp_dot, center=0.45, scale=0.065, higher_is_better=True)
            s_pp_use = _sigmoid((bowl_pp_share - 0.34) / 0.12)

            f_pp_pace = float(
                np.clip(
                    bowl_workload
                    * (
                        bowl_conf
                        * (
                            0.32 * s_pp_ec
                            + 0.26 * s_pp_w
                            + 0.14 * s_pp_d
                            + 0.16 * s_pp_use
                            + 0.12 * s_hand_vers
                        )
                        + bowl_top_tier_bonus * (0.5 + 0.5 * s_pp_use)
                    ),
                    0.0,
                    0.99,
                )
            )

            s_d_ec = _norm_score(d_econ, center=10.05, scale=0.95, higher_is_better=False)
            s_d_w = _norm_score(d_wpb, center=0.065, scale=0.016, higher_is_better=True)
            s_d_use = _sigmoid((bowl_death_share - 0.26) / 0.10)
            s_ov_w = _norm_score(bowl_wpb, center=0.050, scale=0.011, higher_is_better=True)

            f_death_pace = float(
                np.clip(
                    bowl_workload
                    * (
                        bowl_conf * (0.38 * s_d_ec + 0.32 * s_d_w + 0.20 * s_d_use + 0.10 * s_ov_w)
                        + bowl_top_tier_bonus * (0.5 + 0.5 * s_d_use)
                    ),
                    0.0,
                    0.99,
                )
            )

            s_ov_ec = _norm_score(bowl_econ, center=8.55, scale=0.75, higher_is_better=False)
            s_ov_avg = _norm_score(bowl_avg, center=25.5, scale=5.2, higher_is_better=False)
            phase_bal = min(1.0, 2.2 * min(bowl_pp_share, bowl_death_share) + 0.45 * bowl_mid_share)

            f_all_pace = float(
                np.clip(
                    bowl_workload
                    * (
                        bowl_conf
                        * (
                            0.28 * s_ov_ec
                            + 0.28 * s_ov_avg
                            + 0.16 * s_ov_w
                            + 0.16 * (0.5 * f_pp_pace + 0.5 * f_death_pace)
                            + 0.12 * phase_bal
                        )
                        + bowl_top_tier_bonus
                    ),
                    0.0,
                    0.99,
                )
            )

            if spec in ("BATTER", "WICKETKEEPER") and wk_b < 40:
                f_pp_pace *= 0.25
                f_death_pace *= 0.25
                f_all_pace *= 0.25
        else:
            f_pp_pace = f_death_pace = f_all_pace = 0.0

        # Multi-format / injury-rehab pedigree protection (Test/IPL stars e.g. Stokes, Akash Deep, Nortje)
        mf_pedigree = 0.0
        if is_multiformat_star and float(r["w_matches"]) < 12.0:
            mf_pedigree = min(
                0.14,
                0.05 + 0.09 * min(1.0, (float(test_caps) + 0.5 * float(ipl_caps)) / 60.0),
            ) * (1.0 - min(1.0, float(r["w_matches"]) / 12.0))

        if is_pacer and mf_pedigree > 0.0:
            f_pp_pace = float(np.clip(f_pp_pace + 0.85 * mf_pedigree, 0.0, 0.99))
            f_death_pace = float(np.clip(f_death_pace + 0.85 * mf_pedigree, 0.0, 0.99))
            f_all_pace = float(np.clip(f_all_pace + 0.85 * mf_pedigree, 0.0, 0.99))

        # --- All-rounder Archetype (dual-skill gated + higher shrinkage to curb small-sample inflation) ---
        best_bat = max(f_open, f_top, f_mid, f_fin)
        best_bowl = max(f_def_spin, f_atk_spin, f_pp_pace, f_death_pace, f_all_pace)
        v_bat = wb / (wb + 115.0)
        v_bowl = wk_b / (wk_b + 115.0)
        bat_bpm = wb / max(1.0, float(r["w_matches"])) if wb > 0 else 0.0
        dual_bpm = _sigmoid((bat_bpm - 6.5) / 3.5) * _sigmoid((bowl_bpm - 7.5) / 3.5)
        dual_vol = float(np.sqrt(v_bat * v_bowl)) * (0.35 + 0.65 * dual_bpm)
        ar_vol_conf = 0.70 + 0.30 * (float(r["w_matches"]) / (float(r["w_matches"]) + 14.0))

        intl_pedigree = 0.0
        if is_ar_tag and (t20i_caps >= 25 or ipl_caps >= 30):
            if not is_os or matches_18m > 0:
                intl_pedigree = min(0.04, 0.04 * (1.0 - min(1.0, float(r["w_matches"]) / 15.0)))

        if is_ar_tag or (wb >= 75 and wk_b >= 75 and bowl_bpm >= 7.0):
            eff_dual = max(
                dual_vol,
                0.42 if (is_ar_tag and is_multiformat_star) else (0.35 if (is_ar_tag and matches_18m > 0) else (0.18 if is_ar_tag else 0.0)),
            )
            core_ar = 0.55 * float(np.sqrt(max(0.0, best_bat * best_bowl))) + 0.45 * (
                0.52 * best_bat + 0.48 * best_bowl
            )
            f_ar = float(
                np.clip(
                    ar_vol_conf * (core_ar * (0.35 + 0.65 * eff_dual) + 0.5 * (bat_top_tier_bonus + bowl_top_tier_bonus) * eff_dual + intl_pedigree)
                    + (mf_pedigree if is_ar_tag else 0.0),
                    0.0,
                    0.99,
                )
            )
            if is_ar_tag and is_multiformat_star and float(r["w_matches"]) < 12.0:
                mf_ar_floor = (
                    0.31 + 0.14 * min(1.0, (float(test_caps) + 0.5 * float(ipl_caps)) / 80.0)
                ) * (1.0 - 0.65 * min(1.0, float(r["w_matches"]) / 12.0))
                f_ar = float(np.clip(max(f_ar, mf_ar_floor), 0.0, 0.99))
        else:
            f_ar = 0.0

        raw_fits = {
            "Opening Batter": f_open,
            "Top order bat": f_top,
            "Middle Order bat": f_mid,
            "Finisher": f_fin,
            "Keeper + Opening Batter": f_wk_open,
            "Keeper + Top order bat": f_wk_top,
            "Keeper + Middle Order bat": f_wk_mid,
            "Keeper + Finisher": f_wk_fin,
            "Defensive Spinner": f_def_spin,
            "Attacking Spinner": f_atk_spin,
            "All rounder": f_ar,
            "Powerplay Fast Bowler": f_pp_pace,
            "Death Fast Bowler": f_death_pace,
            "All phase Fast Bowler": f_all_pace,
        }
        raw_best_fit = max(raw_fits.values())

        # --- Apply IPL YoY Form Trajectory, Age Decay & 5+ Year Stagnation / Marginalization Discount ---
        share_2yr = ipl_m_25_26 / 28.0
        share_3yr = ipl_m_24_26 / 42.0
        eff_share = min(share_2yr, 0.55 * share_3yr + 0.45 * (ipl_m_26 / 14.0))
        rate_prev = ipl_m_21_24 / 4.0
        rate_rec = ipl_m_25_26 / 2.0
        is_declining_usage = (rate_rec < rate_prev * 0.85) or (ipl_m_26 <= 4)

        m_ipl_form, z_ipl_delta = compute_ipl_form_multiplier(r, spec)
        if ipl_m_26 <= 4 and share_2yr < 0.45 and m_ipl_form > 1.0:
            m_ipl_form = 1.00

        is_craft_pacer = bool(
            is_pacer
            and not is_ar_tag
            and float(r["w_ipl_tier1"]) >= 8.0
            and (bowl_econ <= 8.65 or d_econ <= 10.10)
            and share_2yr >= 0.45
        )
        m_age = compute_age_decay_multiplier(
            age, is_pacer=is_pacer, is_ar_tag=is_ar_tag, is_craft_pacer=is_craft_pacer
        )
        # Inactivity penalty for overseas players with 0 T20 matches in last 18m (softened for Test/injury stars)
        if is_os and matches_18m == 0 and r["pool_status"] == "AUCTION":
            m_inactive_os = 0.94 if is_multiformat_star else 0.86
        else:
            m_inactive_os = 1.00
        # Overseas T20-freelancer filter & unproven small-sample damper
        ipl_t20i_24m = int(r["ipl_t20i_24m"])
        sa20_hnd_24m = int(r["sa20_hnd_24m"])
        w_elite_val = float(r["w_ipl_tier1"])
        if is_os and r["pool_status"] == "AUCTION":
            if is_multiformat_star:
                m_os_freelancer = 1.00
            elif ipl_t20i_24m == 0:
                if age >= 29:
                    m_os_freelancer = max(0.74, 0.88 - 0.025 * (age - 28)) + (
                        0.03 if sa20_hnd_24m >= 10 else 0.0
                    )
                elif age >= 26 and sa20_hnd_24m < 8:
                    m_os_freelancer = 0.90
                else:
                    m_os_freelancer = 0.96
            else:
                m_os_freelancer = 1.00
            m_os_unproven = 0.86 + 0.14 * (w_elite_val / 6.0) if w_elite_val < 6.0 else 1.00
            if ipl_caps == 0 and not is_multiformat_star:
                os_no_ipl_mult = 0.90 if age <= 26 else (0.87 if age <= 29 else 0.84)
                m_os_unproven *= os_no_ipl_mult
            if is_multiformat_star:
                m_os_unproven = max(m_os_unproven, 0.96)
        else:
            m_os_freelancer = 1.00
            m_os_unproven = 1.00

        # Capped domestic batter inactivity / obsolescence signal
        if (
            r["pool_status"] == "AUCTION"
            and is_capped
            and (not is_os)
            and spec in ("BATTER", "WICKETKEEPER")
            and age >= 32
        ):
            if eff_ipl_rec == 0:
                m_cap_stale = max(0.84, 1.0 - 0.032 * (age - 31))
            elif eff_ipl_rec <= 3:
                m_cap_stale = max(0.89, 1.0 - 0.020 * (age - 31))
            else:
                m_cap_stale = 1.00
        else:
            m_cap_stale = 1.00

        # Endogenous 5+ Year IPL Stagnation / Progressive Non-Injury Marginalization discount
        m_ipl_stagnation = 1.00
        if (
            r["pool_status"] == "AUCTION"
            and age >= 28
            and (ipl_first_yr <= 2022 or ipl_caps >= 15)
            and (not is_multiformat_star)
            and (all_t20_24_26 >= 7 or all_t20_26 >= 5)
            and eff_share < 0.48
            and is_declining_usage
            and raw_best_fit < 0.62
        ):
            sev = float(np.clip((0.48 - eff_share) / 0.48, 0.0, 1.0))
            qual_factor = float(np.clip((0.64 - raw_best_fit) / 0.18, 0.45, 1.0))
            zero_26_pen = 0.04 if (ipl_m_26 == 0 and all_t20_26 >= 5) else 0.0
            bat_fringe_pen = 0.05 if (spec in ("BATTER", "WICKETKEEPER") and age >= 34 and ipl_m_26 <= 4) else 0.0
            m_ipl_stagnation = float(
                np.clip(1.0 - (0.22 * sev * qual_factor + zero_26_pen + bat_fringe_pen), 0.76, 0.96)
            )

        log_adj = (
            np.log(max(0.5, m_ipl_form))
            + np.log(max(0.5, m_age))
            + np.log(max(0.5, m_inactive_os))
            + np.log(max(0.5, m_cap_stale))
            + np.log(max(0.5, m_os_freelancer))
            + np.log(max(0.5, m_os_unproven))
            + np.log(max(0.5, m_ipl_stagnation))
        )
        combined_traj_mult = float(np.exp(np.clip(log_adj, np.log(0.68), np.log(1.08))))

        fit_map = {k: round(float(np.clip(v * combined_traj_mult, 0.0, 0.99)), 4) for k, v in raw_fits.items()}

        best_role = max(fit_map, key=fit_map.get)
        best_score = fit_map[best_role]

        # Endogenous top-tier IPL 2026 buy-back eligibility flag (for releasing franchise exception in Stage 6)
        top_thresh = 0.37 if is_spinner else 0.41
        ipl_2026_top_tier = bool(ipl26_m >= 5 and best_score >= top_thresh and m_ipl_form >= 0.90)
        is_injury_m26 = bool(ipl_m_25 >= 10 and ipl_m_26 <= 2 and all_t20_26 <= 12)

        fit_rows.append(
            {
                "player_id": r["player_id"],
                "full_name": r["full_name"],
                "pool_status": r["pool_status"],
                "retained_team": r["retained_team"],
                "serial_no": r["serial_no"],
                "set_no": r["set_no"],
                "eligible": r["eligible"],
                "country": r["country"],
                "is_overseas": is_os,
                "age": age,
                "capped_status": r["capped_status"],
                "batting_hand": r["batting_hand"],
                "bowling_profile": r["bowling_profile"],
                "primary_role": r["primary_role"],
                "best_fit_role": best_role,
                "best_fit_score": best_score,
                "matches_last_18m": matches_18m,
                "m_ipl_form": round(m_ipl_form, 4),
                "z_ipl_delta": round(z_ipl_delta, 4),
                "m_age": round(m_age, 4),
                "m_inactive_os": round(m_inactive_os, 4),
                "m_cap_stale": round(m_cap_stale, 4),
                "m_os_freelancer": round(m_os_freelancer, 4),
                "m_os_unproven": round(m_os_unproven, 4),
                "m_ipl_stagnation": round(m_ipl_stagnation, 4),
                "ipl_m_24_26": int(ipl_m_24_26),
                "is_injury_m26": is_injury_m26,
                "ipl_t20i_24m": ipl_t20i_24m,
                "w_elite": round(w_elite_val, 3),
                "ipl_proven_conf": round(ipl_proven_conf, 4),
                "is_multiformat_star": is_multiformat_star,
                "ipl_2026_top_tier": ipl_2026_top_tier,
                "w_matches": round(float(r["w_matches"]), 2),
                "wb_balls": round(wb, 1),
                "wk_balls": round(wk_b, 1),
                "shrunk_bat_avg": round(bat_avg, 2),
                "shrunk_bat_sr": round(bat_sr, 2),
                "shrunk_sr_vs_spin": round(sr_vs_spin, 2),
                "shrunk_sr_vs_pace": round(sr_vs_pace, 2),
                "shrunk_bowl_econ": round(bowl_econ, 2),
                "shrunk_bowl_avg": round(bowl_avg, 2),
                "s_hand_vers": round(s_hand_vers, 4),
                **{f"fit_{k}": v for k, v in fit_map.items()},
            }
        )

    return pd.DataFrame(fit_rows)


def run_stage4() -> pd.DataFrame:
    df_master = pd.read_parquet(CLEAN_DIR / "players_master.parquet")
    agg, ipl_traj = compute_weighted_player_stats(df_master)
    df_fits = score_all_players(df_master, agg, ipl_traj)
    out_path = CLEAN_DIR / "archetype_fits.parquet"
    df_fits.to_parquet(out_path, index=False)
    return df_fits


if __name__ == "__main__":
    df = run_stage4()
    print(f"Stage 4 COMPLETE: {len(df)} players scored (asymmetric recency, IPL trajectory, age curve).")
    # Inspect marquee auction players' new diagnostic multipliers
    auc = df[df["pool_status"] == "AUCTION"]
    check_names = [
        "Shimron Hetmyer",
        "Ben Stokes",
        "Rachin Ravindra",
        "Devon Conway",
        "Trent Boult",
        "Deepak Chahar",
        "Avesh Khan",
        "Matheesha Pathirana",
        "Anrich Nortje",
        "Allah Mohammad Ghazanfar",
        "Mujeeb Ur Rahman",
        "Maheesh Theekshana",
        "Rahul Tripathi",
        "Karun Nair",
        "Mayank Agarwal",
        "Duan Jansen",
        "Shai Hope",
        "Rahmanullah Gurbaz",
        "Sam Harper",
        "Ottneil Baartman",
    ]
    sub = auc[auc["full_name"].isin(check_names)].sort_values("best_fit_score", ascending=False)
    print("\n=== MARQUEE AUCTION PLAYERS: RECENCY, IPL FORM DELTA & AGE DECAY ===")
    print(
        sub[
            [
                "full_name",
                "country",
                "age",
                "matches_last_18m",
                "w_matches",
                "m_ipl_form",
                "m_age",
                "m_inactive_os",
                "ipl_2026_top_tier",
                "best_fit_role",
                "best_fit_score",
            ]
        ].to_string(index=False)
    )
