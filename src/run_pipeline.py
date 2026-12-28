"""End-to-End Orchestrator for the IPL 2027 Monte Carlo Auction Simulator."""

import json
import sys

from src.stage1_ingest import run_stage1
from src.stage2_stats import run_stage2
from src.stage3_resolve_tag import run_stage3
from src.stage4_archetypes import run_stage4
from src.stage5_team_needs import run_stage5
from src.stage6_mc_engine import run_stage6


def main(n_runs: int = 10000) -> None:
    print("=== Stage 1: Shortlist Ingestion, Retained Squads & News-Delta Patch ===")
    pool, teams = run_stage1()
    print(
        f"  Shortlist={pool['total_players']} (eligible={pool['eligible_players']}, cutoff=#{pool['main_phase_cutoff_serial']}) | "
        f"Retained={teams['total_retained_players']} | Open={teams['total_open_slots']} | Purse=Rs {teams['combined_purse_lakh']/100:.2f} Cr"
    )

    print("\n=== Stage 2: Domestic & International Ball-by-Ball Stats ===")
    df_dom, df_intl = run_stage2()
    print(f"  Domestic={len(df_dom):,} rows | Intl/Leagues={len(df_intl):,} rows")

    print("\n=== Stage 3: Entity Resolution & 11-Role Tagging ===")
    df_master = run_stage3()
    print(f"  Master players={len(df_master)} | Unique IDs={df_master['player_id'].nunique()}")

    print("\n=== Stage 4: Recency-Weighted Stats & Archetype Fit Scoring ===")
    df_fits = run_stage4()
    print(f"  Scored players={len(df_fits)}")

    print("\n=== Stage 5: Retained-Squad 25-Slot Template Mapping & Dynamic Need Engine ===")
    needs = run_stage5()
    print(f"  Mapped teams={len(needs['teams'])}")

    print(f"\n=== Stage 6: Monte Carlo Auction Simulation ({n_runs:,} runs) ===")
    summary = run_stage6(n_runs=n_runs)
    print(json.dumps(summary, indent=2))
    assert summary["gate_all_pass"], f"Stage 6 gate failed: {summary}"
    print("\nALL 6 PIPELINE STAGES PASSED VERIFICATION.")


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    main(n_runs=runs)
