"""Stage 2B: Ingest Official BCCI State U23 & Indian State T20 League Stats (TNPL, DPL, UPT20, etc.)."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config import CACHE_DIR, RAW_DIR

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}

# Verified 2025 & 2026 Indian State T20 League Series on Cricbuzz
STATE_T20_SERIES = [
    # 2026 Season
    (12620, "tamil-nadu-premier-league-2026", "TNPL"),
    (12851, "delhi-premier-league-2026", "DPL"),
    (12299, "t20-mumbai-2026", "T20_MUMBAI"),
    (12541, "maharaja-trophy-ksca-t20-2026", "MAHARAJA"),
    (12530, "madhya-pradesh-premier-league-2026", "MPPL"),
    (13073, "sher-e-punjab-t20-league-2026", "SHER_PUNJAB"),
    # 2025 Season
    (9866, "tamil-nadu-premier-league-2025", "TNPL"),
    (10581, "delhi-premier-league-2025", "DPL"),
    (10735, "uttar-pradesh-premier-league-2025", "UPT20"),
    (9875, "t20-mumbai-2025", "T20_MUMBAI"),
    (9944, "maharashtra-premier-league-2025", "MPL"),
    (10515, "maharaja-trophy-ksca-t20-2025", "MAHARAJA"),
    (10620, "kerala-cricket-league-2025", "KCL"),
    (10592, "andhra-premier-league-2025", "APL"),
    (10350, "pondicherry-premier-league-2025", "PPL"),
    (10014, "madhya-pradesh-premier-league-2025", "MPPL"),
    (10069, "chhattisgarh-cricket-premier-league-2025", "CCPL"),
]


def _overs_to_balls(overs_val: Any) -> int:
    try:
        s = str(overs_val).strip()
        if not s:
            return 0
        if "." in s:
            o_str, b_str = s.split(".", 1)
            return int(o_str) * 6 + int(b_str[:1])
        return int(float(s)) * 6
    except Exception:
        return 0


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        return int(float(str(v).strip()))
    except Exception:
        return default


def _make_row(
    source_id: str,
    player_name: str,
    match_id: str,
    match_date: str,
    competition: str,
    league_tier: str,
    team: str,
    opponent: str,
    venue: str,
) -> dict[str, Any]:
    return {
        "cricsheet_id": source_id,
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


def _allocate_phase_splits_from_totals(row: dict[str, Any]) -> None:
    """Estimate PP/Mid/Death phase splits cleanly from batting order & bowling totals when ball-by-ball isn't available."""
    if row["bat_balls"] > 0:
        pos = row["bat_entry_pos"] if row["bat_entry_pos"] > 0 else 4
        if pos <= 2:
            w_pp, w_mid, w_d = 0.55, 0.35, 0.10
        elif pos <= 3:
            w_pp, w_mid, w_d = 0.32, 0.52, 0.16
        elif pos <= 5:
            w_pp, w_mid, w_d = 0.08, 0.60, 0.32
        else:
            w_pp, w_mid, w_d = 0.02, 0.30, 0.68
        bb, br, bd = row["bat_balls"], row["bat_runs"], row["bat_dismissed"]
        row["bat_pp_balls"] = int(round(bb * w_pp))
        row["bat_mid_balls"] = int(round(bb * w_mid))
        row["bat_death_balls"] = max(0, bb - row["bat_pp_balls"] - row["bat_mid_balls"])
        row["bat_pp_runs"] = int(round(br * w_pp))
        row["bat_mid_runs"] = int(round(br * w_mid))
        row["bat_death_runs"] = max(0, br - row["bat_pp_runs"] - row["bat_mid_runs"])
        row["bat_mid_dismissed"] = bd

    if row["bowl_balls"] > 0:
        kb, kr, kw, kd = row["bowl_balls"], row["bowl_runs"], row["bowl_wkts"], row["bowl_dots"]
        # Balanced T20 default across phases (30% PP / 40% Mid / 30% Death)
        row["bowl_pp_balls"] = int(round(kb * 0.30))
        row["bowl_mid_balls"] = int(round(kb * 0.40))
        row["bowl_death_balls"] = max(0, kb - row["bowl_pp_balls"] - row["bowl_mid_balls"])
        row["bowl_pp_runs"] = int(round(kr * 0.28))
        row["bowl_mid_runs"] = int(round(kr * 0.38))
        row["bowl_death_runs"] = max(0, kr - row["bowl_pp_runs"] - row["bowl_mid_runs"])
        row["bowl_pp_wkts"] = int(round(kw * 0.30))
        row["bowl_mid_wkts"] = int(round(kw * 0.35))
        row["bowl_death_wkts"] = max(0, kw - row["bowl_pp_wkts"] - row["bowl_mid_wkts"])
        row["bowl_pp_dots"] = int(round(kd * 0.35))
        row["bowl_mid_dots"] = int(round(kd * 0.40))
        row["bowl_death_dots"] = max(0, kd - row["bowl_pp_dots"] - row["bowl_mid_dots"])


def fetch_bcci_u23_stats(force: bool = False) -> pd.DataFrame:
    """Fetch official BCCI Men's U23 white-ball match scorecards via BCCI public BFF API."""
    cache_path = CACHE_DIR / "bcci_u23_rows.parquet"
    if cache_path.exists() and not force:
        return pd.read_parquet(cache_path)

    sess = requests.Session()
    sess.headers.update(HEADERS)

    # 1. Discover all Men's Under-23 match GIDs from official BCCI match sitemaps
    gids: list[str] = []
    seen: set[str] = set()
    for i in range(10):
        try:
            r = sess.get(f"https://www.bcci.tv/sitemaps/matches-{i}.xml", timeout=15)
            for u in re.findall(r"<loc>(.*?)</loc>", r.text):
                ul = u.lower()
                if ("under-23" in ul or "u23" in ul) and "women" not in ul:
                    m = re.search(r"/matches/([0-9a-f\-]{36})/", u)
                    if m and m.group(1) not in seen:
                        seen.add(m.group(1))
                        gids.append(m.group(1))
        except Exception:
            continue

    print(f"Found {len(gids)} official BCCI Men's U23 match GIDs in sitemaps; fetching scorecards...")

    def fetch_one_u23(gid: str) -> list[dict[str, Any]]:
        try:
            r = sess.get(f"https://www.bcci.tv/api/bff/feed/v1/matches/{gid}/scorecard", timeout=12)
            if r.status_code != 200:
                return []
            payload = r.json().get("data", {})
            hdr = payload.get("matchCentreHeader", {})
            comp_name = str(hdr.get("competitionName") or hdr.get("title") or "")
            # Exclude red-ball multi-day CK Nayudu matches; keep white-ball U23 (T20 & One Day State A)
            comp_l = comp_name.lower()
            fmt = str(hdr.get("matchFormat") or "").upper()
            if "nayudu" in comp_l or "four day" in comp_l or fmt in ("TEST", "FC", "FIRST_CLASS", "MULTIDAY"):
                return []
            # Skip non-Indian U23 tours
            if "west indies" in comp_l or "pakistan" in comp_l or "england" in comp_l:
                return []

            is_t20 = "t20" in comp_l or "twenty20" in comp_l or fmt == "T20"
            start_dt = str(hdr.get("startDateTimeUtc") or hdr.get("startDate") or "")[:10]
            if not start_dt or start_dt < "2023-01-01":
                return []
            venue = str(hdr.get("groundName") or hdr.get("venueName") or "")

            innings = payload.get("innings") or payload.get("scorecard", {}).get("innings") or []
            if not innings:
                return []

            # Collect team names
            teams = [str(inn.get("teamName") or inn.get("battingTeamName") or "") for inn in innings[:2]]
            if len(teams) < 2:
                teams = [teams[0] if teams else "", ""]

            # Format translation for 50-over U23 State A Trophy -> T20-equivalent batting SR / bowling economy
            sr_scale = 1.00 if is_t20 else 1.32  # 50-over avg SR ~88 -> T20 ~116-125
            econ_scale = 1.00 if is_t20 else 1.42  # 50-over avg econ ~5.4 -> T20 ~7.7
            comp_tag = "U23_STATE_T20" if is_t20 else "U23_STATE_A_OD"

            prows: dict[str, dict[str, Any]] = {}

            def get_p(pid: str, pname: str, tm: str, opp: str) -> dict[str, Any]:
                key = f"BCCI_{pid}" if pid else f"BCCI_{pname.lower()}"
                if key not in prows:
                    prows[key] = _make_row(
                        key, pname, f"BCCI_U23_{gid[:12]}", start_dt, comp_tag, "state_u23", tm, opp, venue
                    )
                return prows[key]

            for idx_inn, inn in enumerate(innings[:2]):
                bat_tm = str(inn.get("teamName") or inn.get("battingTeamName") or teams[idx_inn])
                bowl_tm = teams[1 - idx_inn] if len(teams) >= 2 else ""

                for pos, br in enumerate(inn.get("battingRows") or [], start=1):
                    pname = str(br.get("playerName") or "").strip()
                    pid = str(br.get("playerId") or "").strip()
                    if not pname:
                        continue
                    balls = _safe_int(br.get("balls") or br.get("ballsFaced"))
                    runs = _safe_int(br.get("runs"))
                    fours = _safe_int(br.get("fours"))
                    sixes = _safe_int(br.get("sixes"))
                    if balls == 0 and runs == 0:
                        continue
                    row = get_p(pid, pname, bat_tm, bowl_tm)
                    row["bat_innings"] = 1
                    row["bat_entry_pos"] = pos
                    # Scale 50-over volume lightly so one 100-ball OD knock = ~35 T20 balls
                    vol_scale = 1.0 if is_t20 else 0.45
                    eff_balls = max(1, int(round(balls * vol_scale)))
                    eff_runs = int(round(runs * vol_scale * sr_scale))
                    row["bat_balls"] += eff_balls
                    row["bat_runs"] += eff_runs
                    row["bat_4s"] += int(round(fours * vol_scale))
                    row["bat_6s"] += int(round(sixes * vol_scale))
                    row["bat_dots"] += int(round(eff_balls * 0.38))
                    dism = str(br.get("dismissalText") or br.get("dismissal") or "").lower()
                    if dism and "not out" not in dism and "retired hurt" not in dism:
                        row["bat_dismissed"] = 1

                for bw in inn.get("bowlingRows") or []:
                    pname = str(bw.get("playerName") or "").strip()
                    pid = str(bw.get("playerId") or "").strip()
                    if not pname:
                        continue
                    balls = _overs_to_balls(bw.get("overs"))
                    runs = _safe_int(bw.get("runs") or bw.get("runsConceded"))
                    wkts = _safe_int(bw.get("wickets"))
                    dots = _safe_int(bw.get("dots") or bw.get("dotBalls"))
                    if balls == 0:
                        continue
                    row = get_p(pid, pname, bowl_tm, bat_tm)
                    row["bowl_innings"] = 1
                    vol_scale = 1.0 if is_t20 else 0.45
                    eff_balls = max(1, int(round(balls * vol_scale)))
                    eff_runs = int(round(runs * vol_scale * econ_scale))
                    eff_wkts = wkts if is_t20 else int(round(wkts * 0.72))
                    row["bowl_balls"] += eff_balls
                    row["bowl_runs"] += eff_runs
                    row["bowl_wkts"] += eff_wkts
                    row["bowl_dots"] += int(round(dots * vol_scale)) if dots > 0 else int(round(eff_balls * 0.36))

            out = list(prows.values())
            for r_obj in out:
                _allocate_phase_splits_from_totals(r_obj)
            return out
        except Exception:
            return []

    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for mrows in ex.map(fetch_one_u23, gids):
            if mrows:
                all_rows.extend(mrows)

    df = pd.DataFrame(all_rows)
    if len(df) > 0:
        df["match_date"] = pd.to_datetime(df["match_date"])
        df.to_parquet(cache_path, index=False)
    print(f"BCCI U23 white-ball ingested: {len(df):,} player-match rows across {df['match_id'].nunique() if len(df) else 0} matches")
    return df


def fetch_state_t20_league_stats(force: bool = False) -> pd.DataFrame:
    """Fetch complete match scorecards for 17 recent 2025-2026 Indian State T20 League seasons via Cricbuzz."""
    cache_path = CACHE_DIR / "state_t20_rows.parquet"
    if cache_path.exists() and not force:
        return pd.read_parquet(cache_path)

    sess = requests.Session()
    sess.headers.update(HEADERS)

    # 1. Discover all match IDs per state T20 series
    match_jobs: list[tuple[int, str, str]] = []
    for sid, slug, comp in STATE_T20_SERIES:
        try:
            r = sess.get(f"https://www.cricbuzz.com/cricket-series/{sid}/{slug}/matches", timeout=15)
            chunks = re.findall(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', r.text, re.S)
            dec = ""
            for c in chunks:
                try:
                    dec += json.loads('"' + c + '"')
                except Exception:
                    dec += c
            mids = sorted(set(re.findall(rf'"matchId":(\d+),"seriesId":{sid}\b', dec)))
            print(f"  {comp:12s} ({slug}): {len(mids):2d} matches")
            for mid in mids:
                match_jobs.append((int(mid), comp, slug))
        except Exception as e:
            print(f"  [WARN] Failed series {sid} ({slug}): {e}")

    print(f"Total Indian State T20 League matches to fetch: {len(match_jobs)}")

    def fetch_one_cb_match(job: tuple[int, str, str]) -> list[dict[str, Any]]:
        mid, comp, slug = job
        try:
            r = sess.get(f"https://www.cricbuzz.com/live-cricket-scorecard/{mid}/{slug}", timeout=15)
            if r.status_code != 200:
                return []
            chunks = re.findall(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', r.text, re.S)
            dec = ""
            for c in chunks:
                try:
                    dec += json.loads('"' + c + '"')
                except Exception:
                    dec += c

            idx = dec.find('"scorecardApiData":')
            if idx == -1:
                return []
            # Parse JSON object starting right after "scorecardApiData":
            obj_start = dec.find("{", idx)
            decoder = json.JSONDecoder()
            sc_api, _ = decoder.raw_decode(dec, obj_start)
            scorecards = sc_api.get("scoreCard") or []
            if not scorecards:
                return []

            mhdr = sc_api.get("matchHeader") or {}
            ts_ms = mhdr.get("matchStartTimestamp") or scorecards[0].get("timeScore") or 0
            if ts_ms:
                match_date = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            else:
                match_date = "2026-06-01" if "2026" in slug else "2025-08-01"
            venue = str((mhdr.get("venue") or {}).get("name") or "")

            prows: dict[str, dict[str, Any]] = {}

            def get_p(pid: str, pname: str, tm: str, opp: str) -> dict[str, Any]:
                key = f"CB_{pid}" if pid else f"CB_{pname.lower()}"
                if key not in prows:
                    prows[key] = _make_row(
                        key, pname, f"CB_{comp}_{mid}", match_date, comp, "state_t20_league", tm, opp, venue
                    )
                return prows[key]

            for sc in scorecards[:2]:
                bat_det = sc.get("batTeamDetails") or {}
                bowl_det = sc.get("bowlTeamDetails") or {}
                bat_tm = str(bat_det.get("batTeamName") or "")
                bowl_tm = str(bowl_det.get("bowlTeamName") or "")

                batsmen = bat_det.get("batsmenData") or {}
                # Sort by bat_1, bat_2, ...
                sorted_keys = sorted(
                    batsmen.keys(), key=lambda k: int(k.split("_")[1]) if "_" in k and k.split("_")[1].isdigit() else 99
                )
                for pos, k in enumerate(sorted_keys, start=1):
                    b = batsmen[k]
                    pname = str(b.get("batName") or "").strip()
                    pid = str(b.get("batId") or "").strip()
                    balls = _safe_int(b.get("balls"))
                    runs = _safe_int(b.get("runs"))
                    if not pname or (balls == 0 and runs == 0):
                        continue
                    row = get_p(pid, pname, bat_tm, bowl_tm)
                    row["bat_innings"] = 1
                    row["bat_entry_pos"] = pos
                    row["bat_balls"] += balls
                    row["bat_runs"] += runs
                    row["bat_4s"] += _safe_int(b.get("fours") or b.get("boundaries"))
                    row["bat_6s"] += _safe_int(b.get("sixes") or b.get("sixers"))
                    dots = _safe_int(b.get("dots"))
                    row["bat_dots"] += dots if dots > 0 else int(round(balls * 0.35))
                    out_desc = str(b.get("outDesc") or "").lower()
                    if out_desc and "not out" not in out_desc and "retired hurt" not in out_desc:
                        row["bat_dismissed"] = 1
                    if b.get("isKeeper"):
                        row["wk_stumpings"] += 1  # keeper signal

                bowlers = bowl_det.get("bowlersData") or {}
                for bw in bowlers.values():
                    pname = str(bw.get("bowlName") or "").strip()
                    pid = str(bw.get("bowlerId") or "").strip()
                    balls = _overs_to_balls(bw.get("overs"))
                    if not pname or balls == 0:
                        continue
                    row = get_p(pid, pname, bowl_tm, bat_tm)
                    row["bowl_innings"] = 1
                    row["bowl_balls"] += balls
                    row["bowl_runs"] += _safe_int(bw.get("runs"))
                    row["bowl_wkts"] += _safe_int(bw.get("wickets"))
                    dots = _safe_int(bw.get("dots"))
                    row["bowl_dots"] += dots if dots > 0 else int(round(balls * 0.36))

            out = list(prows.values())
            for r_obj in out:
                _allocate_phase_splits_from_totals(r_obj)
            return out
        except Exception:
            return []

    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=14) as ex:
        for mrows in ex.map(fetch_one_cb_match, match_jobs):
            if mrows:
                all_rows.extend(mrows)

    df = pd.DataFrame(all_rows)
    if len(df) > 0:
        df["match_date"] = pd.to_datetime(df["match_date"])
        df.to_parquet(cache_path, index=False)
    print(f"State T20 Leagues ingested: {len(df):,} player-match rows across {df['match_id'].nunique() if len(df) else 0} matches")
    return df


if __name__ == "__main__":
    df_u23 = fetch_bcci_u23_stats(force=True)
    df_st20 = fetch_state_t20_league_stats(force=True)
    print(f"\nStage 2B COMPLETE: U23={len(df_u23):,} rows, StateT20={len(df_st20):,} rows")
