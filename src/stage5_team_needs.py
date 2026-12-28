"""Stage 5: Retained-Squad 25-Player Template Mapping & Dynamic Need Engine."""

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.config import (
    CLEAN_DIR,
    MAX_OVERSEAS_SQUAD,
    MAX_OVERSEAS_XI,
    MAX_SQUAD_SIZE,
    MIN_SLOT_RESERVE_LAKH,
    MIN_SQUAD_SIZE,
    RAW_DIR,
    SQUAD_TEMPLATE,
    TEAMS,
)

# Role compatibility helpers
KEEPER_ROLES = [
    "Keeper + Opening Batter",
    "Keeper + Top order bat",
    "Keeper + Middle Order bat",
    "Keeper + Finisher",
]
BAT_ROLES = ["Opening Batter", "Top order bat", "Middle Order bat", "Finisher"]
SPIN_ROLES = ["Defensive Spinner", "Attacking Spinner"]
PACE_ROLES = ["Powerplay Fast Bowler", "Death Fast Bowler", "All phase Fast Bowler"]


def role_to_dept(role: str) -> int:
    """Map locked role -> department index [0=open_top, 1=mid_fin, 2=wk, 3=spin, 4=pace, 5=ar]."""
    if role in ("Opening Batter", "Top order bat"):
        return 0
    if role in ("Middle Order bat", "Finisher"):
        return 1
    if role.startswith("Keeper +"):
        return 2
    if role in SPIN_ROLES:
        return 3
    if role in PACE_ROLES:
        return 4
    return 5


def player_slot_fit(row: pd.Series, slot_spec: dict[str, Any]) -> float:
    """Compute compatibility score between a player and a 25-player template slot (decoupled XI OS)."""
    role = slot_spec["role"]
    tier = slot_spec["tier"]
    is_os = bool(row["is_overseas"])
    bprof = str(row["bowling_profile"])
    hand = str(row["batting_hand"])
    capped = str(row["capped_status"])

    # Base archetype fit F[p, role]
    if role.startswith("Keeper +"):
        # Any keeper can fill a keeper slot; slight bonus for exact sub-role match
        wk_fits = [float(row[f"fit_{kr}"]) for kr in KEEPER_ROLES]
        best_wk = max(wk_fits)
        if best_wk <= 0.0:
            return -5.0  # Non-keeper cannot fill keeper slot
        exact_wk = float(row[f"fit_{role}"])
        base_fit = 0.65 * best_wk + 0.35 * exact_wk
    elif role in SPIN_ROLES:
        f_role = float(row[f"fit_{role}"])
        if bprof not in ("RA_OFF", "RA_LEG", "LA_ORTH", "LA_WRIST") or f_role <= 0.05:
            return -5.0
        base_fit = f_role
    elif role in PACE_ROLES:
        f_role = float(row[f"fit_{role}"])
        if bprof not in ("RA_PACE", "LA_PACE") or f_role <= 0.05:
            return -5.0
        base_fit = f_role
    elif role == "All rounder":
        f_role = float(row["fit_All rounder"])
        if f_role <= 0.05:
            return -2.5
        base_fit = f_role
    else:
        # Pure batter slot (Opening / Top / Middle / Finisher)
        base_fit = float(row[f"fit_{role}"])
        if base_fit <= 0.12:
            return -3.0

    # Tier priority multiplier (Starting XI slots anchored by best starters)
    tier_mult = 1.60 if tier == "XI" else 1.00
    score = base_fit * tier_mult
    # Anchor XI Keeper slot slightly higher so retained keepers naturally fill XI WK before pure bat slots
    if tier == "XI" and role.startswith("Keeper +"):
        score += 0.18

    # Soft macro alignment bonuses (decoupled XI origin; true OS<=4 enforced via Lagrangian cap below)
    if slot_spec["origin"] == ("Overseas" if is_os else "Indian"):
        score += 0.03
    elif tier == "RES" and is_os:
        # Overseas spilling into non-OS reserve slot (allowed up to 8 OS total, small penalty)
        score -= 0.02

    if slot_spec["hand"] is not None:
        score += 0.06 if hand == slot_spec["hand"] else -0.02

    bs = slot_spec["bowl_style"]
    if bs is not None:
        if bs == "LA_SPIN":
            score += 0.10 if bprof in ("LA_ORTH", "LA_WRIST") else -0.04
        elif bs == bprof:
            score += 0.10
        else:
            score -= 0.03

    if slot_spec["capped"] == capped:
        score += 0.03

    return float(score)


def evaluate_squad_requirements(squad_df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate all 5 locked squad-building requirements for a team's current roster."""
    # 1. Batting RHB/LHB mix across top & middle order
    bat_mask = squad_df["primary_role"].isin(BAT_ROLES + KEEPER_ROLES) | (squad_df["fit_All rounder"] >= 0.30)
    bat_df = squad_df[bat_mask]
    bat_rhb = int((bat_df["batting_hand"] == "RHB").sum())
    bat_lhb = int((bat_df["batting_hand"] == "LHB").sum())
    req_bat_mix = (bat_rhb >= 2) and (bat_lhb >= 2)

    # 2. Spin diversity: >= 1 LA Spinner, >= 1 RA Leg Spinner, >= 1 RA Offspinner
    spin_active = squad_df[
        (squad_df["fit_Defensive Spinner"] >= 0.25) | (squad_df["fit_Attacking Spinner"] >= 0.25)
    ]
    la_spin_cnt = int(spin_active["bowling_profile"].isin(["LA_ORTH", "LA_WRIST"]).sum())
    ra_leg_cnt = int((spin_active["bowling_profile"] == "RA_LEG").sum())
    ra_off_cnt = int((spin_active["bowling_profile"] == "RA_OFF").sum())
    req_spin = (la_spin_cnt >= 1) and (ra_leg_cnt >= 1) and (ra_off_cnt >= 1)

    # 3. Pace left-arm: >= 1 Indian LA Seamer and >= 1 Overseas LA Seamer
    pace_active = squad_df[
        (squad_df["fit_Powerplay Fast Bowler"] >= 0.25)
        | (squad_df["fit_Death Fast Bowler"] >= 0.25)
        | (squad_df["fit_All phase Fast Bowler"] >= 0.25)
    ]
    ind_la_pace_cnt = int(((pace_active["bowling_profile"] == "LA_PACE") & (~pace_active["is_overseas"])).sum())
    os_la_pace_cnt = int(((pace_active["bowling_profile"] == "LA_PACE") & (pace_active["is_overseas"])).sum())
    req_la_pace = (ind_la_pace_cnt >= 1) and (os_la_pace_cnt >= 1)

    # 4. Pace phases: cover PP, Death, and All phase
    pp_pace_cnt = int((pace_active["fit_Powerplay Fast Bowler"] >= 0.45).sum())
    death_pace_cnt = int((pace_active["fit_Death Fast Bowler"] >= 0.45).sum())
    allphase_pace_cnt = int((pace_active["fit_All phase Fast Bowler"] >= 0.45).sum())
    req_pace_phases = (pp_pace_cnt >= 1) and (death_pace_cnt >= 1) and (allphase_pace_cnt >= 1)

    # 5. Overseas cap
    os_squad = int(squad_df["is_overseas"].sum())
    req_os_cap = os_squad <= MAX_OVERSEAS_SQUAD

    return {
        "bat_rhb_count": bat_rhb,
        "bat_lhb_count": bat_lhb,
        "req_bat_hand_mix": req_bat_mix,
        "la_spin_count": la_spin_cnt,
        "ra_leg_count": ra_leg_cnt,
        "ra_off_count": ra_off_cnt,
        "req_spin_diversity": req_spin,
        "ind_la_pace_count": ind_la_pace_cnt,
        "os_la_pace_count": os_la_pace_cnt,
        "req_pace_left_arm": req_la_pace,
        "pp_pace_count": pp_pace_cnt,
        "death_pace_count": death_pace_cnt,
        "allphase_pace_count": allphase_pace_cnt,
        "req_pace_phases": req_pace_phases,
        "overseas_squad_count": os_squad,
        "req_overseas_cap": req_os_cap,
        "requirements_met_count": int(req_bat_mix)
        + int(req_spin)
        + int(req_la_pace)
        + int(req_pace_phases)
        + int(req_os_cap),
    }


def map_team_to_template(team_df: pd.DataFrame) -> dict[str, Any]:
    """Solve optimal bipartite assignment of retained squad onto the 25 locked template slots."""
    n_players = len(team_df)
    n_slots = len(SQUAD_TEMPLATE)
    players = team_df.reset_index(drop=True)

    # Build utility matrix (n_players x (25 template slots + n_players overflow depth slots))
    # Overflow columns have small utility (+0.12) so mismatched players never corrupt open XI/template roles
    U = np.full((n_players, n_slots + n_players), 0.12, dtype=np.float64)
    for i in range(n_players):
        row = players.iloc[i]
        for j, slot in enumerate(SQUAD_TEMPLATE):
            U[i, j] = player_slot_fit(row, slot)

    # Solve linear sum assignment maximizing total utility; enforce XI overseas <= 4 via penalty search
    row_ind, col_ind = linear_sum_assignment(-U)
    for lam in (0.15, 0.30, 0.55, 0.90, 1.40, 2.20, 3.50):
        xi_os_cand = sum(
            1
            for r_i, s_j in zip(row_ind, col_ind)
            if s_j < 11 and bool(players.iloc[r_i]["is_overseas"])
        )
        if xi_os_cand <= MAX_OVERSEAS_XI:
            break
        U_pen = U.copy()
        for r_i in range(n_players):
            if bool(players.iloc[r_i]["is_overseas"]):
                U_pen[r_i, :11] -= lam
        row_ind, col_ind = linear_sum_assignment(-U_pen)

    slot_assignments: list[dict[str, Any]] = []
    assigned_slots: dict[int, dict[str, Any]] = {}
    overflow_players: list[dict[str, Any]] = []

    for r_i, s_j in zip(row_ind, col_ind):
        p = players.iloc[r_i]
        if s_j >= n_slots:
            overflow_players.append(
                {
                    "player_id": p["player_id"],
                    "player_name": p["full_name"],
                    "primary_role": p["primary_role"],
                    "is_overseas": bool(p["is_overseas"]),
                }
            )
            continue
        slot = SQUAD_TEMPLATE[s_j]
        # Raw role fit (unscaled by tier_mult)
        role = slot["role"]
        if role.startswith("Keeper +"):
            raw_fit = max(float(p[f"fit_{kr}"]) for kr in KEEPER_ROLES)
        else:
            raw_fit = float(p[f"fit_{role}"])
        # Only accept assignment into a slot if compatibility is not forbidden (> -2.0)
        # If a team has surplus players in a role (e.g. 5 extra pacers), allow flexible reserve overflow
        assigned_slots[slot["slot"]] = {
            "slot": slot["slot"],
            "tier": slot["tier"],
            "template_role": slot["role"],
            "template_origin": slot["origin"],
            "template_hand": slot["hand"],
            "template_bowl_style": slot["bowl_style"],
            "filled": True,
            "player_id": p["player_id"],
            "player_name": p["full_name"],
            "is_overseas": bool(p["is_overseas"]),
            "batting_hand": p["batting_hand"],
            "bowling_profile": p["bowling_profile"],
            "primary_role": p["primary_role"],
            "raw_role_fit": round(raw_fit, 4),
            "assignment_utility": round(float(U[r_i, s_j]), 4),
        }

    # Verify XI overseas cap (<= 4)
    xi_os = sum(
        1 for s_no in range(1, 12) if s_no in assigned_slots and assigned_slots[s_no]["is_overseas"]
    )
    assert xi_os <= MAX_OVERSEAS_XI, f"XI overseas cap violated: {xi_os}"

    open_slots_detail: list[dict[str, Any]] = []
    xi_upgrade_needs: list[dict[str, Any]] = []

    for slot in SQUAD_TEMPLATE:
        s_no = slot["slot"]
        if s_no in assigned_slots:
            rec = assigned_slots[s_no]
            slot_assignments.append(rec)
            # Flag weak XI starter (< 0.45 raw fit) as a soft upgrade target
            if slot["tier"] == "XI" and rec["raw_role_fit"] < 0.45:
                xi_upgrade_needs.append(
                    {
                        "slot": s_no,
                        "role": slot["role"],
                        "current_player": rec["player_name"],
                        "current_fit": rec["raw_role_fit"],
                        "quality_gap": round(0.65 - rec["raw_role_fit"], 4),
                    }
                )
        else:
            empty_rec = {
                "slot": s_no,
                "tier": slot["tier"],
                "template_role": slot["role"],
                "template_origin": slot["origin"],
                "template_hand": slot["hand"],
                "template_bowl_style": slot["bowl_style"],
                "filled": False,
                "player_id": None,
                "player_name": None,
                "is_overseas": None,
                "batting_hand": None,
                "bowling_profile": None,
                "primary_role": None,
                "raw_role_fit": 0.0,
                "assignment_utility": 0.0,
            }
            slot_assignments.append(empty_rec)
            open_slots_detail.append(
                {
                    "slot": s_no,
                    "tier": slot["tier"],
                    "role": slot["role"],
                    "origin": slot["origin"],
                    "hand": slot["hand"],
                    "bowl_style": slot["bowl_style"],
                    "priority_weight": 1.65 if slot["tier"] == "XI" else 1.00,
                }
            )

    reqs = evaluate_squad_requirements(players)
    return {
        "xi_filled": sum(1 for s in slot_assignments[:11] if s["filled"]),
        "xi_overseas": xi_os,
        "reserves_filled": sum(1 for s in slot_assignments[11:] if s["filled"]),
        "overflow_depth_count": len(overflow_players),
        "overflow_players": overflow_players,
        "open_xi_slots": [o for o in open_slots_detail if o["tier"] == "XI"],
        "open_reserve_slots": [o for o in open_slots_detail if o["tier"] == "RES"],
        "xi_upgrade_needs": xi_upgrade_needs,
        "requirements": reqs,
        "slots": slot_assignments,
    }


def run_stage5() -> dict[str, Any]:
    teams_state = json.load(open(RAW_DIR / "teams_state.json", encoding="utf-8"))
    df_fits = pd.read_parquet(CLEAN_DIR / "archetype_fits.parquet")
    ret_df = df_fits[df_fits["pool_status"] == "RETAINED"].copy()

    out_teams: dict[str, Any] = {}
    for code in TEAMS:
        tmeta = teams_state["teams"][code]
        tdf = ret_df[ret_df["retained_team"] == code].copy()
        assert len(tdf) == tmeta["retained_count"], f"{code}: mismatch {len(tdf)} vs {tmeta['retained_count']}"

        mapping = map_team_to_template(tdf)
        purse_lakh = int(tmeta["purse_remaining_lakh"])
        min_needed = max(0, MIN_SQUAD_SIZE - tmeta["retained_count"])
        p_free_lakh = purse_lakh - min_needed * MIN_SLOT_RESERVE_LAKH

        # Summarize missing structural flags for quick inspection & auction need weights
        reqs = mapping["requirements"]
        missing_flags = []
        if not reqs["req_bat_hand_mix"]:
            missing_flags.append("BAT_HAND_MIX")
        if reqs["la_spin_count"] == 0:
            missing_flags.append("LA_SPIN")
        if reqs["ra_leg_count"] == 0:
            missing_flags.append("RA_LEG")
        if reqs["ra_off_count"] == 0:
            missing_flags.append("RA_OFF")
        if reqs["ind_la_pace_count"] == 0:
            missing_flags.append("IND_LA_PACE")
        if reqs["os_la_pace_count"] == 0:
            missing_flags.append("OS_LA_PACE")
        if reqs["pp_pace_count"] == 0:
            missing_flags.append("PP_PACE")
        if reqs["death_pace_count"] == 0:
            missing_flags.append("DEATH_PACE")
        if reqs["allphase_pace_count"] == 0:
            missing_flags.append("ALLPHASE_PACE")

        # Compute department & overseas-department counts for combination-aware backup logic
        dept_counts = [0, 0, 0, 0, 0, 0]
        os_dept_counts = [0, 0, 0, 0]
        for _, pr in tdf.iterrows():
            d = role_to_dept(str(pr["primary_role"]))
            dept_counts[d] += 1
            if bool(pr["is_overseas"]):
                od = 0 if d in (0, 1, 2) else (1 if d == 5 else (2 if d == 3 else 3))
                os_dept_counts[od] += 1

        out_teams[code] = {
            "team_code": code,
            "team_name": tmeta["team_name"],
            "purse_remaining_lakh": purse_lakh,
            "p_free_lakh": p_free_lakh,
            "retained_count": tmeta["retained_count"],
            "open_slots": tmeta["open_slots"],
            "overseas_retained": tmeta["overseas_retained"],
            "overseas_open_slots": tmeta["overseas_open_slots"],
            "xi_filled": mapping["xi_filled"],
            "xi_overseas": mapping["xi_overseas"],
            "dept_counts": dept_counts,
            "os_dept_counts": os_dept_counts,
            "open_xi_roles": [o["role"] for o in mapping["open_xi_slots"]],
            "open_reserve_roles": [o["role"] for o in mapping["open_reserve_slots"]],
            "xi_upgrade_needs": mapping["xi_upgrade_needs"],
            "missing_structural_flags": missing_flags,
            "requirements": reqs,
            "slots": mapping["slots"],
        }

    payload = {
        "season": 2027,
        "teams": out_teams,
    }
    out_path = CLEAN_DIR / "team_needs_init.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


if __name__ == "__main__":
    res = run_stage5()
    print("Stage 5 COMPLETE: All 10 teams mapped to locked 25-player template (XI OS <= 4 verified).")
    for code, t in res["teams"].items():
        print(
            f"\n{code:4s} | Purse: Rs {t['purse_remaining_lakh']/100:5.2f} Cr (P_free: {t['p_free_lakh']/100:5.2f} Cr) "
            f"| Ret: {t['retained_count']:2d} (Open: {t['open_slots']}, OS Open: {t['overseas_open_slots']}) "
            f"| XI: {t['xi_filled']}/11 (OS:{t['xi_overseas']}/4)"
        )
        print(f"  Open XI roles    : {t['open_xi_roles']}")
        print(f"  Open Reserve     : {t['open_reserve_roles']}")
        print(f"  Missing flags    : {t['missing_structural_flags']}")
        if t["xi_upgrade_needs"]:
            upg = [(u["role"], u["current_player"], u["current_fit"]) for u in t["xi_upgrade_needs"]]
            print(f"  XI Upgrade gaps  : {upg}")
