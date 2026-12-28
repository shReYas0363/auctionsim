"""Stage 2: Ball-by-ball Domestic & International T20 Stats Ingestion (with Pace/Spin & LHB/RHB Matchups)."""

import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import CACHE_DIR, CLEAN_DIR, RAW_DIR

CRICSHEET_DIR = CACHE_DIR / "cricsheet"
MIN_MATCH_DATE = "2021-01-01"

BOWLER_WICKET_KINDS = {
    "bowled",
    "caught",
    "caught and bowled",
    "lbw",
    "stumped",
    "hit wicket",
}

DOMESTIC_FEEDS = [
    ("sma_male_json.zip", "SMAT", "smat_elite"),
]

PERENNIAL_PLATE_TEAMS = {
    "Arunachal Pradesh",
    "Manipur",
    "Meghalaya",
    "Mizoram",
    "Nagaland",
    "Sikkim",
}

INTL_AND_LEAGUE_FEEDS = [
    ("ipl_male_json.zip", "IPL", "ipl"),
    ("t20s_male_json.zip", "T20I", "t20i"),
    ("sat_male_json.zip", "SA20", "tier1_os"),
    ("hnd_male_json.zip", "HUNDRED", "tier1_os"),
    ("bbl_male_json.zip", "BBL", "tier1_os"),
    ("psl_male_json.zip", "PSL", "tier1_os"),
    ("cpl_male_json.zip", "CPL", "tier1_os"),
    ("mlc_male_json.zip", "MLC", "tier1_os"),
    ("ilt_male_json.zip", "ILT20", "tier1_os"),
    ("ntb_male_json.zip", "BLAST", "tier2_os"),
    ("ssm_male_json.zip", "SSM", "tier2_os"),
    ("lpl_male_json.zip", "LPL", "tier2_os"),
    ("bpl_male_json.zip", "BPL", "tier2_os"),
]

MATCHUP_COLS = [
    "bat_vs_pace_balls",
    "bat_vs_pace_runs",
    "bat_vs_pace_outs",
    "bat_vs_spin_balls",
    "bat_vs_spin_runs",
    "bat_vs_spin_outs",
    "bowl_vs_lhb_balls",
    "bowl_vs_lhb_runs",
    "bowl_vs_lhb_wkts",
    "bowl_vs_rhb_balls",
    "bowl_vs_rhb_runs",
    "bowl_vs_rhb_wkts",
]


def _phase_key(over_idx: int, competition: str = "") -> str:
    if competition == "HUNDRED":
        if over_idx <= 4:
            return "pp"
        if over_idx <= 14:
            return "mid"
        return "death"
    if over_idx <= 5:
        return "pp"
    if over_idx <= 14:
        return "mid"
    return "death"


def build_style_lookups() -> tuple[dict[str, str], dict[str, str]]:
    """Build cricsheet_id -> bowler_type ('SPIN'/'PACE') and cricsheet_id -> bat_hand ('LHB'/'RHB')."""
    bowler_type: dict[str, str] = {}
    bat_hand: dict[str, str] = {}

    master_path = CLEAN_DIR / "players_master.parquet"
    if master_path.exists():
        m = pd.read_parquet(master_path)
        for _, r in m.dropna(subset=["cricsheet_id"]).iterrows():
            cid = str(r["cricsheet_id"])
            if r["batting_hand"] in ("RHB", "LHB"):
                bat_hand[cid] = str(r["batting_hand"])
            bp = str(r["bowling_profile"])
            if bp in ("RA_OFF", "RA_LEG", "LA_ORTH", "LA_WRIST"):
                bowler_type[cid] = "SPIN"
            elif bp in ("RA_PACE", "LA_PACE"):
                bowler_type[cid] = "PACE"

    parts = []
    for p in (RAW_DIR / "stats_intl.parquet", RAW_DIR / "stats_domestic.parquet"):
        if p.exists():
            df = pd.read_parquet(
                p,
                columns=["cricsheet_id", "bowl_balls", "bowl_mid_balls", "bowl_death_balls"],
            )
            parts.append(df)
    if parts:
        all_b = pd.concat(parts, ignore_index=True)
        agg = all_b.groupby("cricsheet_id", as_index=False).sum()
        for _, r in agg.iterrows():
            cid = str(r["cricsheet_id"])
            if cid in bowler_type or r["bowl_balls"] < 18:
                continue
            mid_sh = r["bowl_mid_balls"] / r["bowl_balls"]
            dth_sh = r["bowl_death_balls"] / r["bowl_balls"]
            bowler_type[cid] = "SPIN" if (mid_sh >= 0.50 and dth_sh <= 0.22) else "PACE"

    return bowler_type, bat_hand


def _empty_player_row(
    cricsheet_id: str,
    player_name: str,
    match_id: str,
    match_date: str,
    competition: str,
    league_tier: str,
    team: str,
    opponent: str,
    venue: str,
) -> dict[str, Any]:
    row = {
        "cricsheet_id": cricsheet_id,
        "player_name": player_name,
        "match_id": match_id,
        "match_date": match_date,
        "competition": competition,
        "league_tier": league_tier,
        "team": team,
        "opponent": opponent,
        "venue": venue,
        "bat_innings": 0,
        "bat_entry_pos": 0,
        "bat_balls": 0,
        "bat_runs": 0,
        "bat_4s": 0,
        "bat_6s": 0,
        "bat_dots": 0,
        "bat_dismissed": 0,
        "bat_pp_balls": 0,
        "bat_pp_runs": 0,
        "bat_pp_dismissed": 0,
        "bat_mid_balls": 0,
        "bat_mid_runs": 0,
        "bat_mid_dismissed": 0,
        "bat_death_balls": 0,
        "bat_death_runs": 0,
        "bat_death_dismissed": 0,
        "bowl_innings": 0,
        "bowl_balls": 0,
        "bowl_runs": 0,
        "bowl_wkts": 0,
        "bowl_dots": 0,
        "bowl_pp_balls": 0,
        "bowl_pp_runs": 0,
        "bowl_pp_wkts": 0,
        "bowl_pp_dots": 0,
        "bowl_mid_balls": 0,
        "bowl_mid_runs": 0,
        "bowl_mid_wkts": 0,
        "bowl_mid_dots": 0,
        "bowl_death_balls": 0,
        "bowl_death_runs": 0,
        "bowl_death_wkts": 0,
        "bowl_death_dots": 0,
        "wk_stumpings": 0,
        "catches": 0,
    }
    for mc in MATCHUP_COLS:
        row[mc] = 0
    return row


def parse_match_json(
    data: dict[str, Any],
    match_id: str,
    competition: str,
    league_tier: str,
    bowler_type_map: dict[str, str],
    bat_hand_map: dict[str, str],
) -> list[dict[str, Any]]:
    info = data.get("info", {})
    dates = info.get("dates", [])
    if not dates:
        return []
    match_date = str(dates[0])
    if match_date < MIN_MATCH_DATE:
        return []
    if info.get("gender", "male") != "male":
        return []

    registry = info.get("registry", {}).get("people", {})
    teams_list = info.get("teams", [])
    if len(teams_list) != 2:
        return []
    venue = str(info.get("venue", ""))
    players_by_team = info.get("players", {})

    eff_tier = league_tier
    if competition == "SMAT":
        ev = info.get("event", {})
        grp = str(ev.get("group") or "").lower()
        stage = str(ev.get("stage") or "").lower()
        if "plate" in grp:
            eff_tier = "smat_plate"
        elif "elite" in grp or any(k in stage for k in ("final", "quarter", "semi")):
            eff_tier = "smat_elite"
        elif any(tm in PERENNIAL_PLATE_TEAMS for tm in teams_list):
            eff_tier = "smat_plate"
        else:
            eff_tier = "smat_elite"

    player_team: dict[str, str] = {}
    for tm, plist in players_by_team.items():
        for pname in plist:
            player_team[pname] = tm

    rows: dict[str, dict[str, Any]] = {}

    def get_row(pname: str, fallback_team: str = "") -> dict[str, Any]:
        if pname not in rows:
            tm = player_team.get(pname, fallback_team)
            opp = teams_list[1] if tm == teams_list[0] else teams_list[0]
            cid = str(registry.get(pname, ""))
            rows[pname] = _empty_player_row(
                cid, pname, match_id, match_date, competition, eff_tier, tm, opp, venue
            )
        return rows[pname]

    for inn in data.get("innings", []):
        if inn.get("super_over"):
            continue
        bat_team = inn.get("team", "")
        bowl_team = teams_list[1] if bat_team == teams_list[0] else teams_list[0]
        seen_batters: list[str] = []
        seen_batters_set: set[str] = set()

        for over_obj in inn.get("overs", []):
            over_idx = int(over_obj.get("over", 0))
            ph = _phase_key(over_idx, competition)

            for d in over_obj.get("deliveries", []):
                batter = d.get("batter", "")
                non_striker = d.get("non_striker", "")
                bowler = d.get("bowler", "")

                for bname in (batter, non_striker):
                    if bname and bname not in seen_batters_set:
                        seen_batters_set.add(bname)
                        seen_batters.append(bname)
                        br = get_row(bname, bat_team)
                        br["bat_innings"] = 1
                        if br["bat_entry_pos"] == 0:
                            br["bat_entry_pos"] = len(seen_batters)

                extras = d.get("extras", {})
                wides = int(extras.get("wides", 0))
                noballs = int(extras.get("noballs", 0))
                byes = int(extras.get("byes", 0))
                legbyes = int(extras.get("legbyes", 0))
                penalty = int(extras.get("penalty", 0))

                runs = d.get("runs", {})
                bat_r = int(runs.get("batter", 0))
                tot_r = int(runs.get("total", 0))

                br = get_row(batter, bat_team)
                bw = get_row(bowler, bowl_team)
                b_cid = bw["cricsheet_id"]
                bat_cid = br["cricsheet_id"]
                btype = bowler_type_map.get(b_cid)
                bhand = bat_hand_map.get(bat_cid)

                if wides == 0:
                    br["bat_balls"] += 1
                    br[f"bat_{ph}_balls"] += 1
                    if bat_r == 0:
                        br["bat_dots"] += 1
                    if btype == "SPIN":
                        br["bat_vs_spin_balls"] += 1
                    elif btype == "PACE":
                        br["bat_vs_pace_balls"] += 1
                br["bat_runs"] += bat_r
                br[f"bat_{ph}_runs"] += bat_r
                if btype == "SPIN":
                    br["bat_vs_spin_runs"] += bat_r
                elif btype == "PACE":
                    br["bat_vs_pace_runs"] += bat_r

                if bat_r == 4 and not d.get("runs", {}).get("non_boundary"):
                    br["bat_4s"] += 1
                elif bat_r == 6 and not d.get("runs", {}).get("non_boundary"):
                    br["bat_6s"] += 1

                bw["bowl_innings"] = 1
                bowl_r = tot_r - byes - legbyes - penalty
                if wides == 0 and noballs == 0:
                    bw["bowl_balls"] += 1
                    bw[f"bowl_{ph}_balls"] += 1
                    if bowl_r == 0:
                        bw["bowl_dots"] += 1
                        bw[f"bowl_{ph}_dots"] += 1
                    if bhand == "LHB":
                        bw["bowl_vs_lhb_balls"] += 1
                    elif bhand == "RHB":
                        bw["bowl_vs_rhb_balls"] += 1
                bw["bowl_runs"] += bowl_r
                bw[f"bowl_{ph}_runs"] += bowl_r
                if bhand == "LHB":
                    bw["bowl_vs_lhb_runs"] += bowl_r
                elif bhand == "RHB":
                    bw["bowl_vs_rhb_runs"] += bowl_r

                for w in d.get("wickets", []):
                    kind = str(w.get("kind", "")).lower()
                    player_out = w.get("player_out", "")
                    if player_out:
                        out_r = get_row(player_out, bat_team)
                        if kind not in ("retired hurt", "retired not out"):
                            out_r["bat_dismissed"] = 1
                            out_r[f"bat_{ph}_dismissed"] = 1
                            if kind in BOWLER_WICKET_KINDS:
                                if btype == "SPIN":
                                    out_r["bat_vs_spin_outs"] += 1
                                elif btype == "PACE":
                                    out_r["bat_vs_pace_outs"] += 1
                    if kind in BOWLER_WICKET_KINDS:
                        bw["bowl_wkts"] += 1
                        bw[f"bowl_{ph}_wkts"] += 1
                        if bhand == "LHB":
                            bw["bowl_vs_lhb_wkts"] += 1
                        elif bhand == "RHB":
                            bw["bowl_vs_rhb_wkts"] += 1
                    for fdr in w.get("fielders", []):
                        fname = fdr.get("name", "")
                        if not fname:
                            continue
                        fr = get_row(fname, bowl_team)
                        if kind == "stumped":
                            fr["wk_stumpings"] += 1
                        elif kind == "caught":
                            fr["catches"] += 1

    for tm, plist in players_by_team.items():
        for pname in plist:
            get_row(pname, tm)

    return list(rows.values())


def ingest_feeds(
    feeds: list[tuple[str, str, str]],
    bowler_type_map: dict[str, str],
    bat_hand_map: dict[str, str],
) -> pd.DataFrame:
    all_rows: list[dict[str, Any]] = []
    for fname, comp, tier in feeds:
        zpath = CRICSHEET_DIR / fname
        if not zpath.exists() or zpath.stat().st_size < 1000:
            print(f"  [WARN] Missing or empty zip: {fname}")
            continue
        match_cnt = 0
        row_start = len(all_rows)
        min_d, max_d = "9999-99-99", "0000-00-00"
        with zipfile.ZipFile(zpath) as zf:
            for member in zf.namelist():
                if not member.endswith(".json"):
                    continue
                try:
                    data = json.loads(zf.read(member))
                except Exception:
                    continue
                match_id = f"{comp}_{Path(member).stem}"
                mrows = parse_match_json(data, match_id, comp, tier, bowler_type_map, bat_hand_map)
                if mrows:
                    match_cnt += 1
                    d = mrows[0]["match_date"]
                    if d < min_d:
                        min_d = d
                    if d > max_d:
                        max_d = d
                    all_rows.extend(mrows)
        print(
            f"  {comp:6s} ({tier:14s}): {match_cnt:4d} matches ({min_d} .. {max_d}) -> {len(all_rows)-row_start:6d} rows"
        )
    if not all_rows:
        return pd.DataFrame()
    df = pd.DataFrame(all_rows)
    df["match_date"] = pd.to_datetime(df["match_date"])
    return df


def run_stage2() -> tuple[pd.DataFrame, pd.DataFrame]:
    bowler_type_map, bat_hand_map = build_style_lookups()
    print(f"Matchup lookup ready: {len(bowler_type_map):,} bowlers (SPIN/PACE), {len(bat_hand_map):,} batters (LHB/RHB)")

    print("Ingesting Domestic T20 feeds (SMAT Elite & SMAT Plate + matchups)...")
    df_smat = ingest_feeds(DOMESTIC_FEEDS, bowler_type_map, bat_hand_map)
    if len(df_smat) > 0:
        print("  SMAT tier split:", dict(df_smat["league_tier"].value_counts()))

    dom_parts = [df_smat]
    for sub_name in ("bcci_u23_rows.parquet", "state_t20_rows.parquet"):
        sub_path = CACHE_DIR / sub_name
        if sub_path.exists():
            sub_df = pd.read_parquet(sub_path)
            for mc in MATCHUP_COLS:
                if mc not in sub_df.columns:
                    sub_df[mc] = 0
            print(f"  Loaded cached sub-tier feed {sub_name}: {len(sub_df):,} rows")
            dom_parts.append(sub_df)

    df_dom = pd.concat(dom_parts, ignore_index=True)
    dom_path = RAW_DIR / "stats_domestic.parquet"
    df_dom.to_parquet(dom_path, index=False)

    print("Ingesting International & Franchise T20 feeds (with matchups)...")
    df_intl = ingest_feeds(INTL_AND_LEAGUE_FEEDS, bowler_type_map, bat_hand_map)
    intl_path = RAW_DIR / "stats_intl.parquet"
    df_intl.to_parquet(intl_path, index=False)

    print(
        f"Saved {dom_path} ({len(df_dom):,} rows) | "
        f"vs_pace={df_dom['bat_vs_pace_balls'].sum():,}, vs_spin={df_dom['bat_vs_spin_balls'].sum():,}"
    )
    print(
        f"Saved {intl_path} ({len(df_intl):,} rows) | "
        f"vs_pace={df_intl['bat_vs_pace_balls'].sum():,}, vs_spin={df_intl['bat_vs_spin_balls'].sum():,}, "
        f"bowl_lhb={df_intl['bowl_vs_lhb_balls'].sum():,}, bowl_rhb={df_intl['bowl_vs_rhb_balls'].sum():,}"
    )
    return df_dom, df_intl


if __name__ == "__main__":
    run_stage2()
