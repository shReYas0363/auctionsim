"""Global configuration, locked domain constraints, and 25-player template definition."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = RAW_DIR / "cache"
CLEAN_DIR = DATA_DIR / "clean"
OUTPUTS_DIR = ROOT_DIR / "outputs"

AUCTION_DATE = "2026-12-16"

# Official mini-auction rules (all monetary values stored in Rs Lakhs; 1 Cr = 100 L)
MIN_SQUAD_SIZE = 18
MAX_SQUAD_SIZE = 25
MAX_OVERSEAS_SQUAD = 8
MAX_OVERSEAS_XI = 4
MIN_SLOT_RESERVE_LAKH = 30  # Rs 30L mandatory lock per unfilled slot to reach 18
OVERSEAS_FEE_CAP_LAKH = 1800  # Full bid still deducts from purse even above 18 Cr
MAIN_PHASE_MAX_SET = 12  # Sets 1..12 end at List Sr. No. 87 (Umran Malik)

# Exact 11 locked roles (Keeper + [Any Batter Role] mapped as role family;
# we also track the exact batting sub-role for keepers)
LOCKED_ROLES = [
    "Opening Batter",
    "Top order bat",
    "Middle Order bat",
    "Finisher",
    "Keeper + Opening Batter",
    "Keeper + Top order bat",
    "Keeper + Middle Order bat",
    "Keeper + Finisher",
    "Defensive Spinner",
    "Attacking Spinner",
    "All rounder",
    "Powerplay Fast Bowler",
    "Death Fast Bowler",
    "All phase Fast Bowler",
]

# The 11 canonical archetype families matching the prompt taxonomy
CANONICAL_11_ROLES = [
    "Opening Batter",
    "Top order bat",
    "Middle Order bat",
    "Finisher",
    "Keeper + Batter",
    "Defensive Spinner",
    "Attacking Spinner",
    "All rounder",
    "Powerplay Fast Bowler",
    "Death Fast Bowler",
    "All phase Fast Bowler",
]

# Locked 25-player squad template (Slots 1-11: Starting XI; Slots 12-25: Reserves)
SQUAD_TEMPLATE = [
    # Starting XI (Slots 1-11)
    {"slot": 1, "tier": "XI", "capped": "Capped", "origin": "Indian", "hand": "RHB", "bowl_style": None, "role": "Opening Batter"},
    {"slot": 2, "tier": "XI", "capped": "Capped", "origin": "Overseas", "hand": "LHB", "bowl_style": None, "role": "Opening Batter"},
    {"slot": 3, "tier": "XI", "capped": "Capped", "origin": "Indian", "hand": "RHB", "bowl_style": None, "role": "Top order bat"},
    {"slot": 4, "tier": "XI", "capped": "Capped", "origin": "Indian", "hand": "LHB", "bowl_style": None, "role": "Middle Order bat"},
    {"slot": 5, "tier": "XI", "capped": "Capped", "origin": "Overseas", "hand": "RHB", "bowl_style": None, "role": "Middle Order bat"},
    {"slot": 6, "tier": "XI", "capped": "Capped", "origin": "Indian", "hand": "LHB", "bowl_style": None, "role": "Finisher"},
    {"slot": 7, "tier": "XI", "capped": "Capped", "origin": "Indian", "hand": "RHB", "bowl_style": None, "role": "Keeper + Middle Order bat"},
    {"slot": 8, "tier": "XI", "capped": "Capped", "origin": "Overseas", "hand": "RHB", "bowl_style": None, "role": "All rounder"},
    {"slot": 9, "tier": "XI", "capped": "Capped", "origin": "Indian", "hand": None, "bowl_style": "LA_SPIN", "role": "Attacking Spinner"},
    {"slot": 10, "tier": "XI", "capped": "Capped", "origin": "Overseas", "hand": None, "bowl_style": "RA_PACE", "role": "Powerplay Fast Bowler"},
    {"slot": 11, "tier": "XI", "capped": "Capped", "origin": "Indian", "hand": None, "bowl_style": "RA_PACE", "role": "Death Fast Bowler"},
    # Reserves (Slots 12-25)
    {"slot": 12, "tier": "RES", "capped": "Capped", "origin": "Indian", "hand": "LHB", "bowl_style": None, "role": "Opening Batter"},
    {"slot": 13, "tier": "RES", "capped": "Uncapped", "origin": "Indian", "hand": "RHB", "bowl_style": None, "role": "Top order bat"},
    {"slot": 14, "tier": "RES", "capped": "Capped", "origin": "Overseas", "hand": "LHB", "bowl_style": None, "role": "Keeper + Middle Order bat"},
    {"slot": 15, "tier": "RES", "capped": "Capped", "origin": "Indian", "hand": "RHB", "bowl_style": None, "role": "Finisher"},
    {"slot": 16, "tier": "RES", "capped": "Uncapped", "origin": "Indian", "hand": "LHB", "bowl_style": None, "role": "Middle Order bat"},
    {"slot": 17, "tier": "RES", "capped": "Capped", "origin": "Indian", "hand": "RHB", "bowl_style": None, "role": "All rounder"},
    {"slot": 18, "tier": "RES", "capped": "Uncapped", "origin": "Indian", "hand": None, "bowl_style": "RA_OFF", "role": "Defensive Spinner"},
    {"slot": 19, "tier": "RES", "capped": "Capped", "origin": "Indian", "hand": None, "bowl_style": "RA_LEG", "role": "Attacking Spinner"},
    {"slot": 20, "tier": "RES", "capped": "Uncapped", "origin": "Indian", "hand": None, "bowl_style": "LA_WRIST", "role": "Attacking Spinner"},
    {"slot": 21, "tier": "RES", "capped": "Capped", "origin": "Overseas", "hand": "LHB", "bowl_style": None, "role": "All rounder"},
    {"slot": 22, "tier": "RES", "capped": "Capped", "origin": "Indian", "hand": None, "bowl_style": "LA_PACE", "role": "Powerplay Fast Bowler"},
    {"slot": 23, "tier": "RES", "capped": "Capped", "origin": "Indian", "hand": None, "bowl_style": "RA_PACE", "role": "Death Fast Bowler"},
    {"slot": 24, "tier": "RES", "capped": "Uncapped", "origin": "Indian", "hand": None, "bowl_style": "RA_PACE", "role": "All phase Fast Bowler"},
    {"slot": 25, "tier": "RES", "capped": "Capped", "origin": "Overseas", "hand": None, "bowl_style": "LA_PACE", "role": "All phase Fast Bowler"},
]

TEAMS = ["CSK", "DC", "GT", "KKR", "LSG", "MI", "PBKS", "RCB", "RR", "SRH"]


def bid_increment_lakh(current_bid_lakh: int) -> int:
    """Official IPL mini-auction bid increment in Rs Lakhs."""
    if current_bid_lakh < 100:
        return 5
    if current_bid_lakh < 200:
        return 10
    if current_bid_lakh < 500:
        return 20
    return 25
