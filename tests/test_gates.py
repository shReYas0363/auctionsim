"""Automated Stage-Gate & Domain-Constraint Verification Suite."""

import json

import pandas as pd

from src.config import CLEAN_DIR, LOCKED_ROLES, MAX_OVERSEAS_SQUAD, MAX_OVERSEAS_XI, MAX_SQUAD_SIZE, OUTPUTS_DIR, RAW_DIR, TEAMS


def test_stage1_gates():
    pool = json.load(open(RAW_DIR / "auction_pool_patched.json", encoding="utf-8"))
    teams = json.load(open(RAW_DIR / "teams_state.json", encoding="utf-8"))
    patches = json.load(open(RAW_DIR / "news_delta_patches.json", encoding="utf-8"))

    assert pool["total_players"] == 296
    assert pool["main_phase_cutoff_serial"] == 87
    assert pool["ineligible_players"] == len(patches["player_patches"]) == 5

    # Verify all 10 teams satisfy retained + open == 25 and no historical retention prices leaked
    assert len(teams["teams"]) == 10
    for code in TEAMS:
        t = teams["teams"][code]
        assert t["retained_count"] + t["open_slots"] == MAX_SQUAD_SIZE
        assert t["overseas_retained"] + t["overseas_open_slots"] == MAX_OVERSEAS_SQUAD
        for p in t["retained_players"]:
            assert "winningBid" not in p
            assert "retention_price" not in p
    csk = teams["teams"]["CSK"]
    assert csk["retained_count"] == 18
    assert csk["open_slots"] == 7
    assert csk["overseas_open_slots"] == 3
    assert csk["purse_remaining_lakh"] == 3405
    assert all(p["full_name"] != "Liam Livingstone" for p in csk["retained_players"])


def test_stage2_gates():
    df_dom = pd.read_parquet(RAW_DIR / "stats_domestic.parquet")
    df_intl = pd.read_parquet(RAW_DIR / "stats_intl.parquet")
    assert len(df_dom) > 5000
    assert len(df_intl) > 100000
    for df in (df_dom, df_intl):
        assert df["match_date"].notna().all()
        for col in [
            "bat_pp_balls",
            "bat_mid_balls",
            "bat_death_balls",
            "bowl_pp_balls",
            "bowl_mid_balls",
            "bowl_death_balls",
            "bat_vs_pace_balls",
            "bat_vs_spin_balls",
        ]:
            assert col in df.columns
            assert df[col].sum() > 0
    for col in ["bowl_vs_lhb_balls", "bowl_vs_rhb_balls"]:
        assert col in df_intl.columns
        assert df_intl[col].sum() > 10000
    assert (df_intl["competition"] == "HUNDRED").sum() > 1000, "Missing The Hundred rows in stats_intl"


def test_stage3_gates():
    df = pd.read_parquet(CLEAN_DIR / "players_master.parquet")
    assert df["player_id"].nunique() == len(df) == 477
    ret = df[df["pool_status"] == "RETAINED"]
    cap_auc = df[(df["pool_status"] == "AUCTION") & (df["capped_status"] == "Capped")]
    assert (ret["matches_t20"] > 0).mean() == 1.0
    assert (cap_auc["matches_t20"] > 0).mean() == 1.0
    for _, r in df.iterrows():
        assert r["primary_role"] in LOCKED_ROLES
        for role in json.loads(r["eligible_roles"]):
            assert role in LOCKED_ROLES


def test_stage4_gates():
    from src.stage4_archetypes import (
        HALF_LIFE_INDIAN_DAYS,
        HALF_LIFE_OVERSEAS_DAYS,
        LEAGUE_PARAMS,
        compute_age_decay_multiplier,
    )

    # Verify strict domestic tier ordering: smat_elite > smat_plate > state_u23 > state_t20_league
    tiers = ["smat_elite", "smat_plate", "state_u23", "state_t20_league"]
    for i in range(len(tiers) - 1):
        hi, lo = LEAGUE_PARAMS[tiers[i]], LEAGUE_PARAMS[tiers[i + 1]]
        assert hi[0] > lo[0], f"bat_sr_mult not monotonic: {tiers[i]} vs {tiers[i+1]}"
        assert hi[1] > lo[1], f"bat_avg_mult not monotonic: {tiers[i]} vs {tiers[i+1]}"
        assert hi[2] < lo[2], f"bowl_econ_add not monotonic: {tiers[i]} vs {tiers[i+1]}"
        assert hi[3] > lo[3], f"bowl_wpb_mult not monotonic: {tiers[i]} vs {tiers[i+1]}"
        assert hi[4] > lo[4], f"w_qual not monotonic: {tiers[i]} vs {tiers[i+1]}"

    # Verify IPL > Tier-1 OS > Tier-2 OS sample weights
    assert LEAGUE_PARAMS["ipl"][4] > LEAGUE_PARAMS["tier1_os"][4] > LEAGUE_PARAMS["tier2_os"][4]
    # Verify asymmetric recency half-lives
    assert 365.0 <= HALF_LIFE_INDIAN_DAYS <= 400.0
    assert 240.0 <= HALF_LIFE_OVERSEAS_DAYS <= 270.0
    # Verify age decay curve
    assert compute_age_decay_multiplier(32, is_pacer=True, is_ar_tag=False) == 1.0
    assert compute_age_decay_multiplier(36, is_pacer=True, is_ar_tag=False) < 0.93
    assert compute_age_decay_multiplier(34, is_pacer=False, is_ar_tag=False) == 1.0
    assert compute_age_decay_multiplier(38, is_pacer=False, is_ar_tag=False) < 0.95

    df = pd.read_parquet(CLEAN_DIR / "archetype_fits.parquet")
    assert len(df) == 477
    for mc in [
        "shrunk_sr_vs_spin",
        "shrunk_sr_vs_pace",
        "s_hand_vers",
        "m_cap_stale",
        "ipl_proven_conf",
        "m_os_freelancer",
        "ipl_t20i_24m",
        "m_ipl_stagnation",
        "ipl_m_24_26",
        "is_injury_m26",
    ]:
        assert mc in df.columns and df[mc].notna().all()
    ls = {r["league"]: r["w_qual"] for r in json.load(open(CLEAN_DIR / "league_strengths.json"))["leagues"]}
    assert ls["IPL"] > ls["T20I_TOP9"] > ls["HUNDRED"] > ls["BLAST"], f"Unexpected league order: {ls}"
    assert ls["SA20"] > ls["BLAST"], f"Expected SA20 > BLAST: {ls}"
    for nm in ("Daniel Sams", "Tom Curran", "Chris Green"):
        row = df[df["full_name"] == nm].iloc[0]
        assert row["m_os_freelancer"] < 0.85, f"Expected m_os_freelancer < 0.85 for {nm}, got {row['m_os_freelancer']}"
        assert row["ipl_proven_conf"] < 0.25, f"Expected ipl_proven_conf < 0.25 for {nm}, got {row['ipl_proven_conf']}"
    assert (df["m_ipl_form"] >= 0.88).all() and (df["m_ipl_form"] <= 1.05).all()
    for nm in ("Mayank Agarwal", "Rahul Tripathi"):
        row = df[df["full_name"] == nm].iloc[0]
        assert row["m_cap_stale"] < 0.95, f"Expected m_cap_stale < 0.95 for {nm}, got {row['m_cap_stale']}"
    for nm in ("Chetan Sakariya", "Karun Nair"):
        row = df[df["full_name"] == nm].iloc[0]
        assert row["m_ipl_stagnation"] < 0.90, f"Expected m_ipl_stagnation < 0.90 for {nm}, got {row['m_ipl_stagnation']}"
    for nm in ("Matheesha Pathirana", "Avesh Khan", "Deepak Chahar"):
        row = df[df["full_name"] == nm].iloc[0]
        assert row["m_ipl_stagnation"] == 1.0, f"Expected m_ipl_stagnation == 1.0 for {nm}, got {row['m_ipl_stagnation']}"
    auc_df = df[df["pool_status"] == "AUCTION"]
    unadkat_fit = float(auc_df[auc_df["full_name"] == "Jaydev Unadkat"].iloc[0]["best_fit_score"])
    raju_fit = float(auc_df[auc_df["full_name"] == "Satyanarayana Raju"].iloc[0]["best_fit_score"])
    assert unadkat_fit > raju_fit, f"Expected Unadkat ({unadkat_fit}) > Raju ({raju_fit})"
    # Verify multi-format / injury-rehab star (Ben Stokes) retains genuine All-rounder value (>= 0.35),
    # while T20 circuit freelancers (Sams, Curran, Green) remain heavily discounted (< 0.35)
    stokes = df[df["full_name"] == "Ben Stokes"].iloc[0]
    assert bool(stokes["is_multiformat_star"]), "Expected Ben Stokes is_multiformat_star == True"
    assert stokes["best_fit_score"] >= 0.35, f"Expected Ben Stokes >= 0.35, got {stokes['best_fit_score']}"
    for nm in ("Daniel Sams", "Tom Curran", "Chris Green"):
        assert df[df["full_name"] == nm].iloc[0]["best_fit_score"] < 0.35
    for role in LOCKED_ROLES:
        col = f"fit_{role}"
        assert col in df.columns
        assert df[col].min() >= 0.0
        assert df[col].max() <= 1.0


def test_stage5_gates():
    needs = json.load(open(CLEAN_DIR / "team_needs_init.json", encoding="utf-8"))
    assert len(needs["teams"]) == 10
    for code in TEAMS:
        t = needs["teams"][code]
        assert t["xi_overseas"] <= MAX_OVERSEAS_XI
        assert t["overseas_retained"] <= MAX_OVERSEAS_SQUAD
        assert len(t["slots"]) == 25


def test_stage6_gates():
    from src.stage6_mc_engine import prepare_inputs

    _, fits_norm, fits_raw, *_ = prepare_inputs()
    assert (fits_norm <= fits_raw * 1.25 + 1e-6).all(), "role_scale cap (<= 1.25) violated"

    players = pd.read_parquet(OUTPUTS_DIR / "mc_player_summary.parquet")
    teams = pd.read_parquet(OUTPUTS_DIR / "mc_team_rosters.parquet")
    report = (OUTPUTS_DIR / "diagnostics_report.md").read_text(encoding="utf-8")

    assert len(players) == 296
    assert len(teams) == 10
    # Ineligible / partial-availability overseas players must auto-pass 100% of the time
    inelig = players[~players["eligible"]]
    assert len(inelig) == 5
    assert (inelig["sold_prob"] == 0.0).all()

    # Hard squad size & overseas constraints satisfied in 100% of Monte Carlo runs
    assert (teams["pct_squad_18_to_25"] == 100.0).all()
    assert (teams["pct_os_le_8"] == 100.0).all()

    # League-wide purse utilization in ~85-95%
    tot_init = teams["initial_purse_lakh"].sum()
    tot_spent = teams["expected_spent_lakh"].sum()
    util = tot_spent / tot_init * 100.0
    assert 85.0 <= util <= 95.0, f"Purse utilization {util:.2f}% outside 85-95%"

    # Accelerated round (#88+) must clear meaningful players (>= 12 with sold_prob >= 0.05)
    accel_active = players[(players["set_no"] >= 13) & (players["sold_prob"] >= 0.05)]
    assert len(accel_active) >= 12, f"Expected >= 12 #88+ players with sold_prob >= 0.05, got {len(accel_active)}"

    # Discipline-asymmetric capped-vs-uncapped valuation checks
    ep = players.set_index("full_name")["expected_price_lakh"]
    assert min(ep["Sahil Parakh"], ep["Abishek Porel"]) > max(ep["Mayank Agarwal"], ep["Rahul Tripathi"]), (
        f"Top young uncapped batters ({ep['Sahil Parakh']:.1f}, {ep['Abishek Porel']:.1f}) "
        f"must out-price declining capped batters ({ep['Mayank Agarwal']:.1f}, {ep['Rahul Tripathi']:.1f})"
    )
    assert min(ep["Jaydev Unadkat"], ep["Deepak Chahar"], ep["Avesh Khan"]) > max(
        ep["Satyanarayana Raju"], ep["Vivek Shelar"]
    ), (
        f"Proven capped Indian pacers ({ep['Jaydev Unadkat']:.1f}, {ep['Deepak Chahar']:.1f}, {ep['Avesh Khan']:.1f}) "
        f"must exceed uncapped backups ({ep['Satyanarayana Raju']:.1f}, {ep['Vivek Shelar']:.1f})"
    )

    sp_map = players.set_index("full_name")["sold_prob"]
    us_map = players.set_index("full_name")["unsold_prob"]
    for nm in ("Daniel Sams", "Tom Curran", "Chris Green"):
        assert sp_map[nm] <= 0.35, f"Expected OS freelancer {nm} sold_prob <= 0.35, got {sp_map[nm]:.3f}"
    assert us_map["Matheesha Pathirana"] < 0.35, (
        f"Expected Matheesha Pathirana unsold_prob < 0.35, got {us_map['Matheesha Pathirana']:.3f}"
    )
    assert ep["Chetan Sakariya"] < 300.0, f"Expected Chetan Sakariya expected price < 300L, got {ep['Chetan Sakariya']:.1f}"
    assert ep["Karun Nair"] < 300.0, f"Expected Karun Nair expected price < 300L, got {ep['Karun Nair']:.1f}"

    # Required diagnostics report sections present
    assert "Top-15 Expected Highest-Paid Players" in report
    assert "Purse-Dominant Adversary Bidding Diagnostics" in report
    assert "Within-Set Order Effect" in report


if __name__ == "__main__":
    for fn in [
        test_stage1_gates,
        test_stage2_gates,
        test_stage3_gates,
        test_stage4_gates,
        test_stage5_gates,
        test_stage6_gates,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")
    print("ALL GATE TESTS PASSED.")
