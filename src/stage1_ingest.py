"""Stage 1: Official IPL 2027 Shortlist, Retained Squads & Deterministic News-Delta Patch Engine."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pdfplumber

from src.config import (
    AUCTION_DATE,
    CACHE_DIR,
    MAIN_PHASE_MAX_SET,
    MAX_OVERSEAS_SQUAD,
    MAX_SQUAD_SIZE,
    RAW_DIR,
    TEAMS,
)

PDF_PATH = CACHE_DIR / "TATA_IPL_2027_Auction_List_15th_December.pdf"
BFF_TEAMS_PATH = CACHE_DIR / "bff_teams.json"
BFF_TBA_PATH = CACHE_DIR / "bff_to_be_auctioned.json"


# Structured news-delta patches discovered via live Dec 15-16, 2026 verification.
# Applied deterministically without mutating any shortlist index or the #87 cutoff.
NEWS_DELTA_PATCHES = {
    "schema_version": "1.1",
    "applied_at_utc": "2026-12-16T04:35:00Z",
    "official_source_timestamp": "2026-12-16T01:21:53.715Z",
    "notes": (
        "Official TATA IPL 2027 Dec 15 shortlist PDF + Dec 16 BFF API already incorporate "
        "18 late additions (Sr. 283-300), 4 pre-PDF withdrawals (Sr. 3, 17, 75, 129), "
        "and retained-player pullouts for Mitchell Marsh (LSG +3.40 Cr -> 50.85 Cr) and "
        "Marco Jansen (PBKS +7.00 Cr -> 24.60 Cr). Patches below mark partial-availability "
        "and eve-of-auction withdrawn overseas players as eligible=False in place, and apply "
        "Liam Livingstone's Dec 16 morning IPL pullout (CSK +6.00 Cr -> 34.05 Cr, 7 open slots)."
    ),
    "player_patches": [
        {
            "serial_no": 1,
            "player_name": "Bevon Jacobs",
            "country": "New Zealand",
            "action": "set_ineligible",
            "eligible": False,
            "availability_pct": 10,
            "reason": "partial_availability_overseas_psl_post_may2",
            "source_urls": [
                "https://www.iplt20.com/auction/2027",
                "https://www.crictracker.com/",
                "https://www.thecricpanda.com/",
            ],
            "reported_at_utc": "2026-12-15T18:00:00Z",
        },
        {
            "serial_no": 2,
            "player_name": "Daryl Mitchell",
            "country": "New Zealand",
            "action": "set_ineligible",
            "eligible": False,
            "availability_pct": 0,
            "reason": "withdrawn_or_partial_overseas_psl_lahore_qalandars",
            "source_urls": [
                "https://www.rediff.com/",
                "https://www.crictracker.com/",
            ],
            "reported_at_utc": "2026-12-15T19:00:00Z",
        },
        {
            "serial_no": 5,
            "player_name": "Pathum Nissanka",
            "country": "Sri Lanka",
            "action": "set_ineligible",
            "eligible": False,
            "availability_pct": 25,
            "reason": "partial_availability_overseas_psl_karachi_kings_post_may2",
            "source_urls": [
                "https://www.hindustantimes.com/",
                "https://www.crictracker.com/",
            ],
            "reported_at_utc": "2026-12-15T18:30:00Z",
        },
        {
            "serial_no": 15,
            "player_name": "Wanindu Hasaranga",
            "country": "Sri Lanka",
            "action": "set_ineligible",
            "eligible": False,
            "availability_pct": 25,
            "reason": "partial_availability_overseas_psl_quetta_gladiators_post_may2",
            "source_urls": [
                "https://www.hindustantimes.com/",
                "https://www.crictracker.com/",
            ],
            "reported_at_utc": "2026-12-15T18:30:00Z",
        },
        {
            "serial_no": 79,
            "player_name": "Will Sutherland",
            "country": "Australia",
            "action": "set_ineligible",
            "eligible": False,
            "availability_pct": 0,
            "reason": "withdrawn_psl_quetta_gladiators",
            "source_urls": [
                "https://www.crex.com/",
            ],
            "reported_at_utc": "2026-12-15T17:00:00Z",
        },
    ],
    "retained_withdrawals_verified_in_official_feed": [
        {
            "team": "LSG",
            "player_name": "Mitchell Marsh",
            "purse_adjustment_cr": 3.40,
            "verified_purse_cr": 50.85,
            "verified_retained_count": 17,
            "verified_overseas_retained": 4,
            "source": "iplt20.com BFF API 2026-12-16T01:21:53Z",
        },
        {
            "team": "PBKS",
            "player_name": "Marco Jansen",
            "purse_adjustment_cr": 7.00,
            "verified_purse_cr": 24.60,
            "verified_retained_count": 18,
            "verified_overseas_retained": 5,
            "source": "iplt20.com BFF API 2026-12-16T01:21:53Z",
        },
    ],
    "retained_withdrawal_patches": [
        {
            "team": "CSK",
            "player_name": "Liam Livingstone",
            "purse_credit_lakh": 600,
            "purse_credit_cr": 6.00,
            "reason": "retired_from_ipl_psl_karachi_kings_deal",
            "source_urls": [
                "https://www.livemint.com/",
                "https://www.hindustantimes.com/",
                "https://www.newindianexpress.com/",
            ],
            "reported_at_utc": "2026-12-16T04:30:00Z",
        }
    ],
    "pre_pdf_removed_serials": [
        {"serial_no": 3, "note": "Removed prior to Dec 15 official PDF (withdrawn overseas)"},
        {"serial_no": 17, "note": "Removed prior to Dec 15 official PDF (withdrawn WK)"},
        {"serial_no": 75, "note": "Removed prior to Dec 15 official PDF (withdrawn AL)"},
        {"serial_no": 129, "note": "Removed prior to Dec 15 official PDF (withdrawn)"},
    ],
}


def _norm(s: str | None) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _to_int(s: str | None, default: int = 0) -> int:
    s = _norm(s)
    if not s or not re.match(r"^-?\d+$", s):
        return default
    return int(s)


def parse_shortlist_pdf(pdf_path: Path) -> list[dict[str, Any]]:
    """Parse official Dec 15 TATA IPL 2027 Auction List PDF."""
    records: list[dict[str, Any]] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables():
                for row in table[1:]:
                    if not row or not row[0] or not _norm(row[0]).isdigit():
                        continue
                    c = [_norm(x) for x in row]
                    serial_no = int(c[0])
                    set_no = int(c[1])
                    set_code = c[2]
                    first_name = c[3]
                    surname = c[4]
                    full_name = _norm(f"{first_name} {surname}")
                    country = c[5]
                    state_assoc = c[6]
                    dob = c[7]
                    age = _to_int(c[8], 0)
                    specialism = c[9]
                    batting_hand = c[10]  # RHB / LHB
                    bowling_profile = c[11]
                    test_caps = _to_int(c[12], 0)
                    odi_caps = _to_int(c[13], 0)
                    t20i_caps = _to_int(c[14], 0)
                    ipl_caps = _to_int(c[15], 0)
                    team_2026 = c[16]
                    ipl_2026_matches = _to_int(c[17], 0)
                    cua = c[18]  # Capped / Uncapped / Associate
                    base_price_lakh = _to_int(c[19], 30)

                    records.append(
                        {
                            "serial_no": serial_no,
                            "set_no": set_no,
                            "set_code": set_code,
                            "first_name": first_name,
                            "surname": surname,
                            "full_name": full_name,
                            "country": country,
                            "is_overseas": country.lower() != "india",
                            "state_association": state_assoc,
                            "dob": dob,
                            "age": age,
                            "specialism_raw": specialism,
                            "batting_hand_raw": batting_hand,
                            "bowling_profile_raw": bowling_profile,
                            "test_caps": test_caps,
                            "odi_caps": odi_caps,
                            "t20i_caps": t20i_caps,
                            "ipl_caps": ipl_caps,
                            "prev_team_2026": team_2026,
                            "ipl_2026_matches": ipl_2026_matches,
                            "capped_status": cua,
                            "base_price_lakh": base_price_lakh,
                            "is_main_phase": set_no <= MAIN_PHASE_MAX_SET,
                            "eligible": True,
                            "availability_pct": 100,
                            "ineligible_reason": None,
                        }
                    )
    # Sort strictly by official Set No., then original Serial No. within each set
    records.sort(key=lambda r: (r["set_no"], r["serial_no"]))
    for idx, r in enumerate(records, start=1):
        r["pool_order_index"] = idx
    return records


def enrich_shortlist_with_bff(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cross-reference PDF records against official iplt20.com BFF to-be-auctioned feed."""
    bff = json.load(open(BFF_TBA_PATH, encoding="utf-8"))["data"]["players"]
    by_serial = {int(p["serialNo"]): p for p in bff if p.get("serialNo") is not None}
    matched = 0
    for r in records:
        p = by_serial.get(r["serial_no"])
        if p:
            matched += 1
            r["ipl_id"] = str(p.get("id", ""))
            r["cricviz_id"] = str(p.get("cricvizId", "")) if p.get("cricvizId") else None
            r["profile_path"] = p.get("profilePath")
            # Cross-verify base price matches BFF (convert Cr -> Lakh)
            bff_bp_lakh = int(round(float(p["basePrice"]) * 100))
            if bff_bp_lakh != r["base_price_lakh"]:
                r["base_price_lakh_pdf"] = r["base_price_lakh"]
                r["base_price_lakh"] = bff_bp_lakh
        else:
            r["ipl_id"] = None
            r["cricviz_id"] = None
            r["profile_path"] = None
    assert matched == len(records), f"BFF match mismatch: {matched} vs {len(records)}"
    return records


def apply_news_patches(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically apply news-delta patches without shifting indices or #87 cutoff."""
    patch_by_sr = {p["serial_no"]: p for p in NEWS_DELTA_PATCHES["player_patches"]}
    applied = 0
    for r in records:
        patch = patch_by_sr.get(r["serial_no"])
        if patch:
            assert (
                patch["player_name"].lower() == r["full_name"].lower()
            ), f"Patch mismatch on sr={r['serial_no']}: {patch['player_name']} vs {r['full_name']}"
            r["eligible"] = bool(patch["eligible"])
            r["availability_pct"] = int(patch["availability_pct"])
            r["ineligible_reason"] = patch["reason"]
            applied += 1
    assert applied == len(patch_by_sr), f"Applied {applied} of {len(patch_by_sr)} patches"
    return records


def build_teams_state() -> dict[str, Any]:
    """Parse official 10-team retained squads and purses (strictly excluding historical retention prices)."""
    teams_meta = json.load(open(BFF_TEAMS_PATH, encoding="utf-8"))["data"]["teams"]
    meta_by_code = {t["shortName"]: t for t in teams_meta}

    teams_out: dict[str, Any] = {}
    for code in TEAMS:
        meta = meta_by_code[code]
        squad_raw = json.load(open(CACHE_DIR / f"bff_squad_{code}.json", encoding="utf-8"))["data"]["players"]

        # Intentionally exclude winningBid / retention price to respect no-historical-price constraint
        retained_players = []
        for p in squad_raw:
            nat = _norm(p.get("nationality"))
            is_os = bool(p.get("isOverseas")) or (nat.lower() != "india" and nat != "")
            retained_players.append(
                {
                    "ipl_id": str(p.get("id", "")),
                    "cricviz_id": str(p.get("cricvizId", "")) if p.get("cricvizId") else None,
                    "full_name": _norm(p.get("displayName")),
                    "country": nat if nat else ("Overseas" if is_os else "India"),
                    "is_overseas": is_os,
                    "specialism_raw": _norm(p.get("role")).upper(),
                    "capped_status": "Capped" if p.get("capped") else "Uncapped",
                    "age": p.get("age"),
                    "squad_status": p.get("squadStatus", "retained"),
                    "profile_path": p.get("profilePath"),
                }
            )

        retained_count = len(retained_players)
        overseas_retained = sum(1 for p in retained_players if p["is_overseas"])
        open_slots = MAX_SQUAD_SIZE - retained_count
        overseas_open_slots = MAX_OVERSEAS_SQUAD - overseas_retained
        purse_lakh = int(round(float(meta["purseRemaining"]) * 100))

        # Gate assertions against raw BFF summary counts before news-delta patches
        assert retained_count == meta["totalPlayers"], f"{code}: count mismatch {retained_count} vs {meta['totalPlayers']}"
        assert overseas_retained == meta["overseas"], f"{code}: OS mismatch {overseas_retained} vs {meta['overseas']}"

        capped_retained = int(meta["capped"])
        uncapped_retained = int(meta["uncapped"])

        # Apply post-feed retained-player withdrawal patches deterministically
        for rw in NEWS_DELTA_PATCHES.get("retained_withdrawal_patches", []):
            if rw["team"] != code:
                continue
            target_nm = rw["player_name"].lower()
            kept = [p for p in retained_players if p["full_name"].lower() != target_nm]
            assert len(kept) == len(retained_players) - 1, (
                f"Expected to remove 1 {rw['player_name']} from {code}, found {len(retained_players) - len(kept)}"
            )
            retained_players = kept
            purse_lakh += int(rw["purse_credit_lakh"])

        retained_count = len(retained_players)
        overseas_retained = sum(1 for p in retained_players if p["is_overseas"])
        open_slots = MAX_SQUAD_SIZE - retained_count
        overseas_open_slots = MAX_OVERSEAS_SQUAD - overseas_retained
        capped_retained = sum(1 for p in retained_players if p["capped_status"] == "Capped")
        uncapped_retained = sum(1 for p in retained_players if p["capped_status"] != "Capped")

        assert retained_count + open_slots == MAX_SQUAD_SIZE
        assert overseas_retained + overseas_open_slots == MAX_OVERSEAS_SQUAD

        teams_out[code] = {
            "team_code": code,
            "team_name": meta["name"],
            "team_id": str(meta["id"]),
            "purse_remaining_lakh": purse_lakh,
            "purse_remaining_cr": round(purse_lakh / 100.0, 2),
            "retained_count": retained_count,
            "open_slots": open_slots,
            "overseas_retained": overseas_retained,
            "overseas_open_slots": overseas_open_slots,
            "capped_retained": capped_retained,
            "uncapped_retained": uncapped_retained,
            "retained_players": retained_players,
        }

    return {
        "season": 2027,
        "as_of_date": AUCTION_DATE,
        "source": "iplt20.com official BFF API (2026-12-16T01:21:53Z)",
        "total_retained_players": sum(t["retained_count"] for t in teams_out.values()),
        "total_open_slots": sum(t["open_slots"] for t in teams_out.values()),
        "total_overseas_open_slots": sum(t["overseas_open_slots"] for t in teams_out.values()),
        "combined_purse_lakh": sum(t["purse_remaining_lakh"] for t in teams_out.values()),
        "teams": teams_out,
    }


def run_stage1() -> tuple[dict[str, Any], dict[str, Any]]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    shortlist = parse_shortlist_pdf(PDF_PATH)
    shortlist = enrich_shortlist_with_bff(shortlist)
    shortlist = apply_news_patches(shortlist)
    teams_state = build_teams_state()

    # Verify #87 cutoff integrity: last player in main phase (Set 12) must be serial_no == 87
    main_phase = [p for p in shortlist if p["is_main_phase"]]
    assert main_phase[-1]["serial_no"] == 87, f"Expected main phase end sr=87, got {main_phase[-1]['serial_no']}"
    assert main_phase[-1]["full_name"] == "Umran Malik"

    # Save news delta patches
    with open(RAW_DIR / "news_delta_patches.json", "w", encoding="utf-8") as f:
        json.dump(NEWS_DELTA_PATCHES, f, indent=2)

    pool_payload = {
        "season": 2027,
        "as_of_date": AUCTION_DATE,
        "source_pdf": PDF_PATH.name,
        "source_api": "https://www.iplt20.com/api/bff/auction/2027/to-be-auctioned",
        "total_players": len(shortlist),
        "eligible_players": sum(1 for p in shortlist if p["eligible"]),
        "ineligible_players": sum(1 for p in shortlist if not p["eligible"]),
        "main_phase_count": len(main_phase),
        "main_phase_cutoff_serial": 87,
        "num_sets": len({p["set_no"] for p in shortlist}),
        "players": shortlist,
    }
    with open(RAW_DIR / "auction_pool_patched.json", "w", encoding="utf-8") as f:
        json.dump(pool_payload, f, indent=2)

    with open(RAW_DIR / "teams_state.json", "w", encoding="utf-8") as f:
        json.dump(teams_state, f, indent=2)

    return pool_payload, teams_state


if __name__ == "__main__":
    pool, teams = run_stage1()
    print(f"Stage 1 COMPLETE:")
    print(f"  Shortlist: {pool['total_players']} total | {pool['eligible_players']} eligible | {pool['ineligible_players']} ineligible | {pool['num_sets']} sets")
    print(f"  Main phase (Sets 1-12): {pool['main_phase_count']} players, cutoff sr={pool['main_phase_cutoff_serial']}")
    print(f"  Teams: {teams['total_retained_players']} retained, {teams['total_open_slots']} open slots ({teams['total_overseas_open_slots']} OS), combined purse Rs {teams['combined_purse_lakh']/100:.2f} Cr")
    for code, t in teams["teams"].items():
        print(f"    {code:4s}: retained={t['retained_count']:2d} (OS={t['overseas_retained']}) | open={t['open_slots']:2d} (OS={t['overseas_open_slots']}) | purse=Rs {t['purse_remaining_cr']:5.2f} Cr")
    print("  Ineligible players flagged:")
    for p in pool["players"]:
        if not p["eligible"]:
            print(f"    sr={p['serial_no']:3d} Set {p['set_no']:2d} ({p['set_code']}) {p['full_name']} ({p['country']}): {p['ineligible_reason']}")
