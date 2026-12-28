"""Stage 3: Cleaning, Entity Resolution (People Register + Cross-Checks) & 11-Role Tagging."""

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from src.config import CACHE_DIR, CLEAN_DIR, LOCKED_ROLES, RAW_DIR

PEOPLE_CSV = CACHE_DIR / "people.csv"
RETAINED_PROFILES_JSON = CACHE_DIR / "retained_profiles.json"

STATE_ASSOC_TO_SMAT_TEAM = {
    "ACA": {"Andhra", "Assam"},
    "BICA": {"Bihar"},
    "BCA": {"Baroda", "Bengal"},
    "CAB": {"Bengal"},
    "CSCS": {"Chhattisgarh"},
    "DDCA": {"Delhi"},
    "GCA": {"Gujarat", "Goa"},
    "HCA": {"Hyderabad", "Haryana"},
    "HPCA": {"Himachal Pradesh"},
    "JKCA": {"Jammu & Kashmir"},
    "JSCA": {"Jharkhand"},
    "KCA": {"Kerala"},
    "KSCA": {"Karnataka"},
    "MCA": {"Mumbai", "Maharashtra"},
    "MPCA": {"Madhya Pradesh"},
    "OCA": {"Odisha"},
    "PCA": {"Punjab"},
    "RCA": {"Rajasthan"},
    "SCA": {"Saurashtra"},
    "SSCB": {"Services"},
    "TNCA": {"Tamil Nadu"},
    "UPCA": {"Uttar Pradesh"},
    "UTCA": {"Chandigarh", "Uttarakhand"},
    "VCA": {"Vidarbha"},
    "RSPB": {"Railways"},
    "TCA": {"Tripura"},
}

STATE_ASSOC_TO_STATE_T20 = {
    "DDCA": {"DPL"},
    "TNCA": {"TNPL"},
    "UPCA": {"UPT20"},
    "MCA": {"T20_MUMBAI", "MPL"},
    "MPCA": {"MPPL"},
    "PCA": {"SHER_PUNJAB"},
    "KSCA": {"MAHARAJA"},
    "KCA": {"KCL"},
    "ACA": {"APL"},
    "CAP": {"PPL"},
    "CSCS": {"CCPL"},
}

STATE_ASSOC_TO_U23_KEYWORDS = {
    "ACA": {"andhra", "assam"},
    "BICA": {"bihar"},
    "BCA": {"baroda", "bengal"},
    "CAB": {"bengal"},
    "CAM": {"mizoram", "meghalaya", "manipur"},
    "CAP": {"puducherry", "pondicherry"},
    "CAU": {"uttarakhand"},
    "CSCS": {"chhattisgarh"},
    "DDCA": {"delhi"},
    "GCA": {"gujarat", "goa"},
    "HCA": {"hyderabad", "haryana"},
    "HPCA": {"himachal"},
    "JKCA": {"jammu"},
    "JSCA": {"jharkhand"},
    "KCA": {"kerala"},
    "KSCA": {"karnataka"},
    "MCA": {"mumbai", "maharashtra"},
    "MPCA": {"madhya pradesh"},
    "OCA": {"odisha"},
    "PCA": {"punjab"},
    "RCA": {"rajasthan"},
    "SCA": {"saurashtra"},
    "SSCB": {"services"},
    "TNCA": {"tamil nadu"},
    "UPCA": {"uttar pradesh"},
    "UTCA": {"chandigarh", "uttarakhand"},
    "VCA": {"vidarbha"},
}

COUNTRY_TO_LEAGUES = {
    "india": {"IPL", "SMAT", "T20I"},
    "australia": {"BBL", "IPL", "T20I", "MLC", "BLAST", "ILT20", "PSL"},
    "england": {"BLAST", "IPL", "T20I", "SA20", "ILT20", "BBL", "PSL", "CPL", "MLC"},
    "south africa": {"SA20", "IPL", "T20I", "CPL", "MLC", "ILT20", "BLAST", "PSL"},
    "new zealand": {"SSM", "IPL", "T20I", "MLC", "BLAST", "BBL", "PSL", "ILT20", "CPL"},
    "west indies": {"CPL", "IPL", "T20I", "ILT20", "MLC", "BPL", "PSL", "BBL", "SA20", "BLAST"},
    "sri lanka": {"LPL", "IPL", "T20I", "ILT20", "BPL", "PSL", "CPL", "BLAST"},
    "afghanistan": {"IPL", "T20I", "ILT20", "BBL", "CPL", "PSL", "SA20", "BPL", "LPL", "MLC"},
    "bangladesh": {"BPL", "T20I", "IPL", "LPL", "PSL"},
    "ireland": {"T20I", "BLAST", "IPL"},
    "zimbabwe": {"T20I", "ILT20", "PSL", "CPL", "BPL", "BLAST"},
    "netherlands": {"T20I", "BLAST"},
    "scotland": {"T20I", "BLAST"},
    "namibia": {"T20I", "ILT20", "SA20", "PSL"},
    "usa": {"MLC", "T20I"},
    "uae": {"ILT20", "T20I"},
    "singapore": {"T20I", "BBL", "IPL"},
    "nepal": {"T20I"},
    "italy": {"T20I", "BLAST"},
}

# Explicit cricket-convention name overrides where Cricsheet unique_name differs substantially
EXPLICIT_NAME_ALIASES = {
    "varun chakaravarthy": "CV Varun",
    "varun chakravarthy": "CV Varun",
    "suryakumar yadav": "SA Yadav",
    "tilak varma": "Tilak Varma",
    "n. tilak varma": "Tilak Varma",
    "prabhsimran singh": "Prabhsimran Singh",
    "t natarajan": "T Natarajan",
    "t. natarajan": "T Natarajan",
    "sai sudharsan": "B Sai Sudharsan",
    "sai kishore": "R Sai Kishore",
    "r sai kishore": "R Sai Kishore",
    "r. sai kishore": "R Sai Kishore",
    "allah mohammad ghazanfar": "AM Ghazanfar",
    "allah ghazanfar": "AM Ghazanfar",
    "vaibhav sooryavanshi": "V Suryavanshi",
    "vaibhav suryavanshi": "V Suryavanshi",
    "rasikh dar": "Rasikh Salam",
    "rasikh salam": "Rasikh Salam",
    "rasikh salam dar": "Rasikh Salam",
    "digvesh rathi": "Digvesh Singh",
    "digvesh singh rathi": "Digvesh Singh",
    "phil salt": "PD Salt",
    "philip salt": "PD Salt",
    "tim david": "TH David",
    "mitchell santner": "MJ Santner",
    "glenn phillips": "GD Phillips",
    "trent boult": "TA Boult",
    "ben stokes": "BA Stokes",
    "liam livingstone": "LS Livingstone",
    "jos buttler": "JC Buttler",
    "sam curran": "SM Curran",
    "tom curran": "TK Curran",
    "jofra archer": "JC Archer",
    "jacob bethell": "JG Bethell",
    "will jacks": "WG Jacks",
    "nicholas pooran": "N Pooran",
    "shimron hetmyer": "SO Hetmyer",
    "shai hope": "SD Hope",
    "rovman powell": "R Powell",
    "romario shepherd": "R Shepherd",
    "sherfane rutherford": "SE Rutherford",
    "sunil narine": "SP Narine",
    "andre russell": "AD Russell",
    "heinrich klaasen": "H Klaasen",
    "tristan stubbs": "T Stubbs",
    "aiden markram": "AK Markram",
    "david miller": "DA Miller",
    "kagiso rabada": "K Rabada",
    "anrich nortje": "A Nortje",
    "ryan rickelton": "RD Rickelton",
    "dewald brevis": "D Brevis",
    "pat cummins": "PJ Cummins",
    "josh hazlewood": "JR Hazlewood",
    "nathan ellis": "NT Ellis",
    "xavier bartlett": "XC Bartlett",
    "spencer johnson": "SH Johnson",
    "riley meredith": "RP Meredith",
    "rashid khan": "Rashid Khan",
    "noor ahmad": "Noor Ahmad",
    "mujeeb ur rahman": "Mujeeb Ur Rahman",
    "rahmanullah gurbaz": "Rahmanullah Gurbaz",
    "azmatullah omarzai": "Azmatullah Omarzai",
    "matheesha pathirana": "M Pathirana",
    "maheesh theekshana": "M Theekshana",
    "nuwan thushara": "N Thushara",
    "wanindu hasaranga": "PWH de Silva",
    "pathum nissanka": "P Nissanka",
    "devon conway": "DP Conway",
    "rachin ravindra": "R Ravindra",
    "lockie ferguson": "LH Ferguson",
    "matt henry": "MJ Henry",
    "jacob duffy": "JA Duffy",
    "kl rahul": "KL Rahul",
    "ms dhoni": "MS Dhoni",
    "khaleel ahmed": "KK Ahmed",
    "syed khaleel ahmed": "KK Ahmed",
    "mohammed siraj": "Mohammed Siraj",
    "mohammed shami": "Mohammed Shami",
    "nitesh kumar reddy": "K Nitish Kumar Reddy",
    "nitish kumar reddy": "K Nitish Kumar Reddy",
    "nitish reddy": "K Nitish Kumar Reddy",
    "vyshak vijaykumar": "V Vyshak",
    "vijaykumar vyshak": "V Vyshak",
    "suyash sharma": "Suyash Sharma",
    "harshit rana": "Harshit Rana",
    "mayank yadav": "Mayank Yadav",
    "ashutosh sharma": "Ashutosh Sharma",
    "shashank singh": "Shashank Singh",
    "nehal wadhera": "N Wadhera",
    "abhishek sharma": "Abhishek Sharma",
    "abhishek porel": "Abishek Porel",
    "abishek porel": "Abishek Porel",
    "dhruv jurel": "DC Jurel",
    "riyan parag": "R Parag",
    "yashasvi jaiswal": "YBK Jaiswal",
    "ruturaj gaikwad": "RD Gaikwad",
    "sanju samson": "SV Samson",
    "shivam dube": "S Dube",
    "ravindra jadeja": "RA Jadeja",
    "hardik pandya": "HH Pandya",
    "krunal pandya": "KH Pandya",
    "jasprit bumrah": "JJ Bumrah",
    "arshdeep singh": "Arshdeep Singh",
    "shreyas iyer": "SS Iyer",
    "venkatesh iyer": "VR Iyer",
    "rishabh pant": "RR Pant",
    "shubman gill": "Shubman Gill",
    "virat kohli": "V Kohli",
    "rohit sharma": "RG Sharma",
    "ishan kishan": "Ishan Kishan",
    "yuzvendra chahal": "YS Chahal",
    "kuldeep yadav": "Kuldeep Yadav",
    "ravi bishnoi": "Ravi Bishnoi",
    "washington sundar": "Washington Sundar",
    "axar patel": "AR Patel",
    "rinku singh": "RK Singh",
    "jitesh sharma": "JM Sharma",
    "rajat patidar": "RM Patidar",
    "devdutt padikkal": "D Padikkal",
    "yash dayal": "Yash Dayal",
    "bhuvneshwar kumar": "B Kumar",
    "harshal patel": "HV Patel",
    "avesh khan": "Avesh Khan",
    "deepak chahar": "DL Chahar",
    "rahul chahar": "RD Chahar",
    "mukesh kumar": "Mukesh Kumar",
    "prasidh krishna": "M Prasidh Krishna",
    "mohsin khan": "Mohsin Khan",
    "tushar deshpande": "TU Deshpande",
    "jaydev unadkat": "JD Unadkat",
    "akash deep": "Akash Deep",
    "umran malik": "Umran Malik",
    "shivam mavi": "Shivam Mavi",
    "kuldeep sen": "KR Sen",
    "navdeep saini": "NA Saini",
    "mayank agarwal": "MA Agarwal",
    "karun nair": "KK Nair",
    "deepak hooda": "DJ Hooda",
    "rahul tripathi": "RA Tripathi",
    "abhinav manohar": "A Manohar",
    "atharva taide": "A Taide",
    "cameron green": "C Green",
    "josh inglis": "JP Inglis",
    "marcus stoinis": "MP Stoinis",
    "glenn maxwell": "GJ Maxwell",
    "matthew short": "MW Short",
    "mitch owen": "MJ Owen",
    "mitchell owen": "MJ Owen",
    "cooper connolly": "C Connolly",
    "sam harper": "SB Harper",
    "joshua brown": "J Brown",
    "luke wood": "L Wood",
    "jordan cox": "JM Cox",
    "jamie overton": "J Overton",
    "brydon carse": "BA Carse",
    "liam dawson": "LA Dawson",
    "dan lawrence": "DW Lawrence",
    "wiaan mulder": "PWA Mulder",
    "corbin bosch": "C Bosch",
    "kwena maphaka": "KT Maphaka",
    "gerald coetzee": "G Coetzee",
    "donovan ferreira": "D Ferreira",
    "george linde": "GF Linde",
    "duan jansen": "D Jansen",
    "lhuan-dre pretorius": "LG Pretorius",
    "connor esterhuizen": "C Esterhuizen",
    "jordan hermann": "J Hermann",
    "tim robinson": "TB Robinson",
    "nathan smith": "NG Smith",
    "shamar joseph": "S Joseph",
    "shamar springer": "SK Springer",
    "keemo paul": "KMA Paul",
    "taskin ahmed": "Taskin Ahmed",
    "hasan mahmud": "Hasan Mahmud",
    "nahid rana": "Nahid Rana",
    "shamim hossain": "Shamim Hossain",
    "sonny baker": "S Baker",
    "mahli beardman": "M Beardman",
    "nikhil chaudhary": "N Chaudhary",
    "james coles": "JM Coles",
    "dian forrester": "D Forrester",
    "pavan rathnayake": "P Rathnayake",
    "sineth jayawardena": "S Jayawardena",
    "arab gul": "Arab Gul",
    "swastik chhikara": "S Chhikara",
    "anshul kamboj": "A Kamboj",
    "naman dhir": "Naman Dhir",
    "ayush badoni": "A Badoni",
    "abdul samad": "Abdul Samad",
    "shahbaz ahmad": "Shahbaz Ahmed",
    "shahbaz ahmed": "Shahbaz Ahmed",
    "ramandeep singh": "Ramandeep Singh",
    "angkrish raghuvanshi": "A Raghuvanshi",
    "aniket verma": "A Verma",
    "vipraj nigam": "V Nigam",
    "priyansh arya": "P Arya",
    "ashwani kumar": "A Kumar",
    "vignesh puthur": "V Puthur",
    "satyanarayana raju": "PVSN Raju",
    "sameer rizvi": "Sameer Rizvi",
    "robin minz": "R Minz",
    "kumar kushagra": "Kumar Kushagra",
    "anuj rawat": "Anuj Rawat",
    "prashant veer": "P Veer",
    "kartik sharma": "K Sharma",
    "ayush mhatre": "A Mhatre",
    "urvil patel": "Urvil Patel",
    "swapnil singh": "Swapnil Singh",
    "manav suthar": "MJ Suthar",
    "nishant sindhu": "Nishant Sindhu",
    "arshad khan": "Arshad Khan",
    "gurnoor brar": "Gurnoor Brar",
    "vaibhav arora": "VG Arora",
    "harpreet brar": "Harpreet Brar",
    "yash thakur": "Yash Thakur",
    "simarjeet singh": "Simarjeet Singh",
    "akash madhwal": "Akash Madhwal",
    "sandeep sharma": "Sandeep Sharma",
    "yudhvir singh": "Yudhvir Singh",
    "yudhvir singh charak": "Yudhvir Singh",
    "kunal rathore": "Kunal Singh Rathore",
    "shubham dubey": "SB Dubey",
    "shahrukh khan": "M Shahrukh Khan",
    "m shahrukh khan": "M Shahrukh Khan",
    "rahul tewatia": "R Tewatia",
    "jayant yadav": "J Yadav",
    "ishant sharma": "I Sharma",
    "karn sharma": "KV Sharma",
    "piyush chawla": "PP Chawla",
    "mayank markande": "M Markande",
    "shreyas gopal": "S Gopal",
    "deepak chahar": "DL Chahar",
    "ajinkya rahane": "AM Rahane",
    "manish pandey": "MK Pandey",
    "mohit sharma": "MM Sharma",
    "shardul thakur": "SN Thakur",
    "mukesh choudhary": "M Choudhary",
    "gurjapneet singh": "Gurjapneet Singh",
    "ramakrishna ghosh": "R Ghosh",
    "kamlesh nagarkoti": "KL Nagarkoti",
    "chetan sakariya": "C Sakariya",
    "umesh yadav": "UT Yadav",
    "mandeep singh": "Mandeep Singh",
    "sarfaraz khan": "SN Khan",
    "prithvi shaw": "PP Shaw",
    "tanush kotian": "T Kotian",
    "mahipal lomror": "MK Lomror",
    "vijay shankar": "V Shankar",
    "latham": "TWM Latham",
    "suryansh shedge": "S Shedge",
    "musheer khan": "Musheer Khan",
    "harnoor pannu": "Harnoor Singh",
    "pyla avinash": "P Avinash",
    "vishnu vinod": "Vishnu Vinod",
    "arjun tendulkar": "AS Tendulkar",
    "raj angad bawa": "RA Bawa",
    "shrijith krishnan": "KL Shrijith",
    "bevon jacobs": "B Jacobs",
    "daryl mitchell": "DJ Mitchell",
    "will sutherland": "WJ Sutherland",
    "dasun shanaka": "MD Shanaka",
    "ottneil baartman": "OEG Baartman",
    "chris green": "CJ Green",
    "zak foulkes": "ZGF Foulkes",
    "dushmantha chameera": "PVD Chameera",
    "jayden seales": "JNT Seales",
    "reece topley": "RJW Topley",
    "yash dalal": "Yashvardhan Dalal",
    "andries gous": "AGS Gous",
    "tom balkin": "Thomas Balkin",
}


def norm_name(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_batting_hand(raw: str | None) -> str:
    s = (raw or "").upper()
    if "LEFT" in s or "LHB" in s:
        return "LHB"
    return "RHB"


def norm_bowling_profile(raw: str | None, specialism: str = "") -> str:
    s = (raw or "").upper().strip()
    if not s or s in ("NONE", "N/A", "-"):
        return "NONE"
    is_left = "LEFT" in s or "SLA" in s or "CHINAMAN" in s
    is_spin = any(
        k in s
        for k in ["SPIN", "BREAK", "ORTHODOX", "UNORTHODOX", "CHINAMAN", "GOOGLY", "SLOW", "WRIST"]
    )
    is_pace = any(k in s for k in ["FAST", "MEDIUM", "SEAM", "PACE"])
    if is_spin:
        if is_left:
            if any(k in s for k in ["WRIST", "UNORTHODOX", "CHINAMAN", "LEG"]):
                return "LA_WRIST"
            return "LA_ORTH"
        else:
            if any(k in s for k in ["LEG", "WRIST", "GOOGLY"]):
                return "RA_LEG"
            return "RA_OFF"
    if is_pace:
        return "LA_PACE" if is_left else "RA_PACE"
    return "NONE"


def build_stats_index(df_stats: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Summarize each active cricsheet_id from stats for matching disambiguation & role tagging."""
    idx: dict[str, dict[str, Any]] = {}
    grp = df_stats.groupby("cricsheet_id", sort=False)
    for cid, g in grp:
        if not cid:
            continue
        names = list(g["player_name"].dropna().unique())
        comps = set(g["competition"].dropna().unique())
        teams = set(g["team"].dropna().unique())
        bat_b = int(g["bat_balls"].sum())
        bowl_b = int(g["bowl_balls"].sum())
        wk_st = int(g["wk_stumpings"].sum())
        matches = int(len(g))
        idx[cid] = {
            "cricsheet_id": cid,
            "names": names,
            "norm_names": [norm_name(n) for n in names],
            "comps": comps,
            "teams": teams,
            "matches": matches,
            "bat_balls": bat_b,
            "bowl_balls": bowl_b,
            "wk_stumpings": wk_st,
        }
    return idx


def resolve_player(
    full_name: str,
    country: str,
    state_assoc: str,
    prev_team: str,
    specialism: str,
    stats_idx: dict[str, dict[str, Any]],
    name_to_cids: dict[str, list[str]],
    people_exact: dict[str, list[str]],
    surname_to_cids: dict[str, list[str]],
) -> tuple[str | None, str]:
    """Resolve player name -> cricsheet_id with strict anti-false-merge cross-checks."""
    nfull = norm_name(full_name)
    ctry = country.lower().strip()
    allowed_comps = COUNTRY_TO_LEAGUES.get(ctry, set())
    smat_teams = STATE_ASSOC_TO_SMAT_TEAM.get(state_assoc.upper(), set()) if state_assoc else set()

    def compat_score(cid: str) -> float:
        info = stats_idx.get(cid)
        if not info:
            return 0.0
        score = 0.0
        # Country / league compatibility (strict!)
        if ctry == "india":
            if info["comps"] & {"IPL", "SMAT"} or "India" in info["teams"]:
                score += 5.0
            else:
                return -10.0  # Reject non-Indian stats player for Indian player
        else:
            if allowed_comps and (info["comps"] & allowed_comps):
                score += 3.0
            if country in info["teams"]:
                score += 4.0
        if smat_teams:
            if info["teams"] & smat_teams:
                score += 4.0
            elif "IPL" not in info["comps"] and "India" not in info["teams"] and info["comps"] == {"SMAT"}:
                # Candidate only played SMAT for a different state -> guard against shared-surname false merge
                score -= 3.5
        # Activity & role consistency
        if specialism == "BOWLER" and info["bowl_balls"] >= 18:
            score += 2.0
        elif specialism in ("BATTER", "WICKETKEEPER") and info["bat_balls"] >= 18:
            score += 2.0
        elif specialism == "ALL-ROUNDER" and info["bat_balls"] + info["bowl_balls"] >= 24:
            score += 1.5
        if specialism == "WICKETKEEPER" and info["wk_stumpings"] > 0:
            score += 3.0
        score += min(1.5, np.log1p(info["matches"]) * 0.35)
        return score

    # 0. Explicit verified alias table
    if nfull in EXPLICIT_NAME_ALIASES:
        alias_norm = norm_name(EXPLICIT_NAME_ALIASES[nfull])
        cands = name_to_cids.get(alias_norm, [])
        if cands:
            best = max(cands, key=compat_score)
            if compat_score(best) >= 0:
                return best, "explicit_alias"

    # 1. Exact normalized match in active stats
    cands = name_to_cids.get(nfull, [])
    if cands:
        scored = sorted([(compat_score(c), c) for c in cands], reverse=True)
        if scored[0][0] >= 0:
            return scored[0][1], "exact_stats"

    # 2. Exact match in People Register (even if 0 matches since 2021)
    pcands = [c for c in people_exact.get(nfull, []) if c in stats_idx]
    if pcands:
        scored = sorted([(compat_score(c), c) for c in pcands], reverse=True)
        if scored[0][0] >= 0:
            return scored[0][1], "exact_people"

    # 3. Initial + Surname (and Reversed Initial + Surname for South Indian names)
    parts = nfull.split()
    if len(parts) >= 2:
        first, last = parts[0], parts[-1]
        mid_init = parts[1][0] if len(parts) >= 3 else ""
        init_keys = {
            f"{first[0]} {last}",
            f"{first[0]}{mid_init} {last}".strip(),
            f"{last[0]} {first}",
            f"{first[:2]} {last}",
        }
        cand_set: set[str] = set()
        for k in init_keys:
            cand_set.update(name_to_cids.get(k, []))
        # Also check surname bucket where first initial matches
        for cid in surname_to_cids.get(last, []):
            for nm in stats_idx[cid]["norm_names"]:
                nparts = nm.split()
                if len(nparts) >= 2 and nparts[-1] == last and nparts[0][0] == first[0]:
                    # Guard: if candidate has full first name (>=3 chars), must be similar to first
                    if len(nparts[0]) >= 3 and fuzz.ratio(nparts[0], first) < 75:
                        continue
                    cand_set.add(cid)
        if cand_set:
            scored = sorted([(compat_score(c), c) for c in cand_set], reverse=True)
            # Require strong positive compatibility; reject weak/ambiguous initial-only matches
            if scored[0][0] >= 4.0 and (len(scored) == 1 or scored[0][0] >= scored[1][0] + 1.0):
                return scored[0][1], "initial_surname"

    # 4. High-threshold fuzzy full-name match inside surname bucket or active stats
    if len(parts) >= 2:
        last = parts[-1]
        best_cid, best_s = None, 0.0
        for cid in surname_to_cids.get(last, []):
            cs = compat_score(cid)
            if cs < 2.0:
                continue
            for nm in stats_idx[cid]["norm_names"]:
                r = fuzz.token_sort_ratio(nfull, nm)
                if r >= 88 and r + cs > best_s:
                    best_s = r + cs
                    best_cid = cid
        if best_cid:
            return best_cid, "fuzzy_surname"

    # 5. People Register exact match even with no post-2021 stats (still assigns canonical ID)
    if nfull in people_exact and len(people_exact[nfull]) == 1:
        return people_exact[nfull][0], "people_no_recent_stats"

    return None, "unmatched"


def tag_player_roles(
    specialism: str,
    bowling_profile: str,
    set_code: str,
    pstats: pd.DataFrame | None,
) -> tuple[str, list[str], dict[str, Any]]:
    """Assign primary_role and eligible_roles strictly within the locked 11-role taxonomy."""
    spec = specialism.upper().strip()
    is_wk = "KEEPER" in spec or spec == "WK"
    is_ar = "ALL" in spec
    is_bowler = spec == "BOWLER"
    is_batter = spec == "BATTER"
    is_spinner_style = bowling_profile in ("RA_OFF", "RA_LEG", "LA_ORTH", "LA_WRIST")
    is_pacer_style = bowling_profile in ("RA_PACE", "LA_PACE")

    # Compute summary stats if available
    meta = {
        "matches_t20": 0,
        "bat_innings": 0,
        "bat_balls": 0,
        "avg_entry_pos": np.nan,
        "bat_pp_share": np.nan,
        "bat_death_share": np.nan,
        "bowl_innings": 0,
        "bowl_balls": 0,
        "bowl_econ": np.nan,
        "bowl_sr": np.nan,
        "bowl_pp_share": np.nan,
        "bowl_mid_share": np.nan,
        "bowl_death_share": np.nan,
    }
    if pstats is not None and len(pstats) > 0:
        meta["matches_t20"] = int(len(pstats))
        meta["bat_innings"] = int(pstats["bat_innings"].sum())
        bat_b = int(pstats["bat_balls"].sum())
        meta["bat_balls"] = bat_b
        batted = pstats[pstats["bat_entry_pos"] > 0]
        if len(batted) > 0:
            meta["avg_entry_pos"] = float(batted["bat_entry_pos"].mean())
        if bat_b > 0:
            meta["bat_pp_share"] = float(pstats["bat_pp_balls"].sum() / bat_b)
            meta["bat_death_share"] = float(pstats["bat_death_balls"].sum() / bat_b)
        meta["bowl_innings"] = int(pstats["bowl_innings"].sum())
        bowl_b = int(pstats["bowl_balls"].sum())
        meta["bowl_balls"] = bowl_b
        if bowl_b > 0:
            bowl_r = float(pstats["bowl_runs"].sum())
            bowl_w = float(pstats["bowl_wkts"].sum())
            meta["bowl_econ"] = bowl_r * 6.0 / bowl_b
            meta["bowl_sr"] = bowl_b / bowl_w if bowl_w > 0 else 99.0
            meta["bowl_pp_share"] = float(pstats["bowl_pp_balls"].sum() / bowl_b)
            meta["bowl_mid_share"] = float(pstats["bowl_mid_balls"].sum() / bowl_b)
            meta["bowl_death_share"] = float(pstats["bowl_death_balls"].sum() / bowl_b)
        # Also detect keeper if >= 3 stumpings and not pure bowler
        if pstats["wk_stumpings"].sum() >= 3 and not is_bowler:
            is_wk = True

    def infer_bat_subroles() -> list[str]:
        pos = meta["avg_entry_pos"]
        pp_s = meta["bat_pp_share"]
        d_s = meta["bat_death_share"]
        if np.isnan(pos) or meta["bat_balls"] < 25:
            # Sensible default for low-sample/uncapped players
            return ["Middle Order bat", "Top order bat"]
        roles: list[str] = []
        if pos <= 2.35 or (not np.isnan(pp_s) and pp_s >= 0.50 and pos <= 2.7):
            roles.append("Opening Batter")
            if pos >= 2.05:
                roles.append("Top order bat")
        elif pos <= 3.75:
            roles.append("Top order bat")
            if pos <= 2.85:
                roles.append("Opening Batter")
            if pos >= 3.25:
                roles.append("Middle Order bat")
        elif pos <= 5.35:
            roles.append("Middle Order bat")
            if pos <= 4.15:
                roles.append("Top order bat")
            if pos >= 4.70 or (not np.isnan(d_s) and d_s >= 0.30):
                roles.append("Finisher")
        else:
            roles.append("Finisher")
            if pos <= 5.85:
                roles.append("Middle Order bat")
        return roles

    def infer_spin_roles() -> list[str]:
        sr = meta["bowl_sr"]
        econ = meta["bowl_econ"]
        is_wrist = bowling_profile in ("RA_LEG", "LA_WRIST")
        roles: list[str] = []
        if is_wrist:
            roles.append("Attacking Spinner")
            if not np.isnan(econ) and econ <= 7.45 and meta["bowl_balls"] >= 120:
                roles.append("Defensive Spinner")
        else:
            # Finger spinner (RA_OFF or LA_ORTH)
            if not np.isnan(sr) and sr <= 18.8 and meta["bowl_balls"] >= 120:
                roles.append("Attacking Spinner")
                if econ <= 7.90:
                    roles.append("Defensive Spinner")
            else:
                roles.append("Defensive Spinner")
                if not np.isnan(sr) and sr <= 21.5 and meta["bowl_balls"] >= 90:
                    roles.append("Attacking Spinner")
        return roles

    def infer_pace_roles() -> list[str]:
        pp_s = meta["bowl_pp_share"]
        mid_s = meta["bowl_mid_share"]
        d_s = meta["bowl_death_share"]
        if np.isnan(pp_s) or meta["bowl_balls"] < 36:
            return ["All phase Fast Bowler", "Powerplay Fast Bowler"]
        roles: list[str] = []
        is_all = (pp_s >= 0.24 and d_s >= 0.24) or (mid_s >= 0.30 and pp_s >= 0.20 and d_s >= 0.20)
        is_pp = pp_s >= 0.38
        is_death = d_s >= 0.30
        if is_death and d_s >= pp_s and d_s >= 0.36:
            roles.append("Death Fast Bowler")
            if is_all:
                roles.append("All phase Fast Bowler")
        elif is_pp and pp_s >= 0.44 and d_s < 0.25:
            roles.append("Powerplay Fast Bowler")
        elif is_all:
            roles.append("All phase Fast Bowler")
            if pp_s >= 0.34:
                roles.append("Powerplay Fast Bowler")
            if d_s >= 0.28:
                roles.append("Death Fast Bowler")
        elif is_pp:
            roles.append("Powerplay Fast Bowler")
            roles.append("All phase Fast Bowler")
        elif is_death:
            roles.append("Death Fast Bowler")
            roles.append("All phase Fast Bowler")
        else:
            roles.append("All phase Fast Bowler")
        return roles

    eligible: list[str] = []

    if is_wk:
        bat_subs = infer_bat_subroles()
        for sub in bat_subs:
            eligible.append(f"Keeper + {sub}")
        # Keepers can also serve in pure batting slots if needed
        eligible.append(bat_subs[0])
    elif is_ar:
        eligible.append("All rounder")
        # Add strong secondary role from data/style
        if meta["bat_balls"] >= 60:
            for r in infer_bat_subroles()[:1]:
                if r not in eligible:
                    eligible.append(r)
        if meta["bowl_balls"] >= 60:
            if is_spinner_style:
                for r in infer_spin_roles()[:1]:
                    if r not in eligible:
                        eligible.append(r)
            elif is_pacer_style:
                for r in infer_pace_roles()[:1]:
                    if r not in eligible:
                        eligible.append(r)
    elif is_bowler:
        if is_spinner_style or (set_code and ("SP" in set_code)):
            eligible.extend(infer_spin_roles())
        else:
            eligible.extend(infer_pace_roles())
        # Bowling all-rounder check (e.g., Shardul Thakur, Rashid Khan, Mitchell Santner)
        if meta["bat_balls"] >= 120 and meta["bat_innings"] >= 12 and meta["matches_t20"] > 0:
            if meta["bat_balls"] / max(1, meta["matches_t20"]) >= 6.0:
                eligible.append("All rounder")
    else:
        # Pure batter
        eligible.extend(infer_bat_subroles())
        # Part-time all-rounder check
        if (
            meta["bowl_balls"] >= 120
            and meta["matches_t20"] > 0
            and meta["bowl_balls"] / meta["matches_t20"] >= 7.0
        ):
            eligible.append("All rounder")

    # Deduplicate preserving order and validate strictly against LOCKED_ROLES
    clean_roles: list[str] = []
    for r in eligible:
        if r in LOCKED_ROLES and r not in clean_roles:
            clean_roles.append(r)
    assert len(clean_roles) >= 1, f"Empty roles for {specialism} / {bowling_profile}"
    return clean_roles[0], clean_roles, meta


def resolve_subtier_fallback(
    full_name: str,
    state_assoc: str,
    specialism: str,
    sub_idx: dict[str, dict[str, Any]],
    sub_name_to_ids: dict[str, list[str]],
    sub_surname_to_ids: dict[str, list[str]],
) -> tuple[list[str], str]:
    """Resolve uncapped Indian players lacking SMAT data against BCCI U23 & State T20 League feeds."""
    nfull = norm_name(full_name)
    sa = (state_assoc or "").upper().strip()
    allowed_t20 = STATE_ASSOC_TO_STATE_T20.get(sa, set())
    u23_kws = STATE_ASSOC_TO_U23_KEYWORDS.get(sa, set())

    def state_match_score(sid: str, is_u23: bool) -> float:
        info = sub_idx[sid]
        sc = 0.0
        if is_u23:
            team_str = " ".join(t.lower() for t in info["teams"])
            if u23_kws and any(k in team_str for k in u23_kws):
                sc += 5.0
            elif u23_kws:
                sc -= 2.0  # different state U23 team
        else:
            if allowed_t20 and (info["comps"] & allowed_t20):
                sc += 5.0
            elif allowed_t20:
                sc -= 1.5
        if specialism == "BOWLER" and info["bowl_balls"] >= 12:
            sc += 1.5
        elif specialism in ("BATTER", "WICKETKEEPER") and info["bat_balls"] >= 12:
            sc += 1.5
        elif specialism == "ALL-ROUNDER" and info["bat_balls"] + info["bowl_balls"] >= 18:
            sc += 1.0
        sc += min(1.0, np.log1p(info["matches"]) * 0.3)
        return sc

    def pick_best(is_u23: bool) -> str | None:
        prefix = "BCCI_" if is_u23 else "CB_"
        # 1. Exact full name match
        cands = [c for c in sub_name_to_ids.get(nfull, []) if c.startswith(prefix)]
        if cands:
            scored = sorted([(state_match_score(c, is_u23), c) for c in cands], reverse=True)
            if scored[0][0] >= 0.0:
                return scored[0][1]

        # 2. High-confidence fuzzy / initial-variation match ONLY when state/league matches!
        if (is_u23 and not u23_kws) or (not is_u23 and not allowed_t20):
            return None
        parts = nfull.split()
        if len(parts) >= 2:
            first, last = parts[0], parts[-1]
            # Check both last token and first token (handles South Indian initials like "R S Ambrish" vs "RS Ambrish" / "Athish SR" vs "SR Athish")
            pool_ids: set[str] = set()
            for tok in (last, first):
                if len(tok) >= 3:
                    for c in sub_surname_to_ids.get(tok, []):
                        if c.startswith(prefix):
                            pool_ids.add(c)
            best_c, best_val = None, 0.0
            for c in pool_ids:
                sc = state_match_score(c, is_u23)
                if sc < 3.5:  # Require confirmed state/league compatibility for fuzzy/initial match
                    continue
                for nm in sub_idx[c]["norm_names"]:
                    r_sort = fuzz.token_sort_ratio(nfull, nm)
                    # Also handle "r s ambrish" <-> "rs ambrish"
                    r_compact = fuzz.ratio(nfull.replace(" ", ""), nm.replace(" ", ""))
                    r = max(r_sort, r_compact)
                    if r >= 86 and (r + sc * 2.0) > best_val:
                        best_val = r + sc * 2.0
                        best_c = c
            if best_c:
                return best_c
        return None

    matched_ids: list[str] = []
    tags: list[str] = []
    u23_id = pick_best(is_u23=True)
    if u23_id:
        matched_ids.append(u23_id)
        tags.append("state_u23")
    st20_id = pick_best(is_u23=False)
    if st20_id:
        matched_ids.append(st20_id)
        tags.append("state_t20")

    if not matched_ids:
        return [], "unmatched"
    return matched_ids, "fallback_" + "+".join(tags)


def run_stage3() -> pd.DataFrame:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    pool = json.load(open(RAW_DIR / "auction_pool_patched.json", encoding="utf-8"))["players"]
    teams_data = json.load(open(RAW_DIR / "teams_state.json", encoding="utf-8"))["teams"]
    ret_profiles = json.load(open(RETAINED_PROFILES_JSON, encoding="utf-8"))

    df_dom = pd.read_parquet(RAW_DIR / "stats_domestic.parquet")
    df_intl = pd.read_parquet(RAW_DIR / "stats_intl.parquet")

    # Separate primary stats (SMAT Elite, SMAT Plate, IPL, T20I, Overseas leagues)
    # from sub-tier fallback stats (State U23, State T20 Leagues)
    df_smat = df_dom[df_dom["league_tier"].isin(["smat_elite", "smat_plate"])]
    df_subtier = df_dom[df_dom["league_tier"].isin(["state_u23", "state_t20_league"])]
    df_primary = pd.concat([df_smat, df_intl], ignore_index=True)

    # Build primary lookup indexes
    stats_idx = build_stats_index(df_primary)
    name_to_cids: dict[str, list[str]] = defaultdict(list)
    surname_to_cids: dict[str, list[str]] = defaultdict(list)
    for cid, info in stats_idx.items():
        for nm in info["norm_names"]:
            if cid not in name_to_cids[nm]:
                name_to_cids[nm].append(cid)
            parts = nm.split()
            if parts:
                last = parts[-1]
                if cid not in surname_to_cids[last]:
                    surname_to_cids[last].append(cid)

    # Build sub-tier fallback lookup indexes (BCCI U23 + State T20 Leagues)
    sub_idx = build_stats_index(df_subtier) if len(df_subtier) > 0 else {}
    sub_name_to_ids: dict[str, list[str]] = defaultdict(list)
    sub_surname_to_ids: dict[str, list[str]] = defaultdict(list)
    for sid, info in sub_idx.items():
        for nm in info["norm_names"]:
            if sid not in sub_name_to_ids[nm]:
                sub_name_to_ids[nm].append(sid)
            for tok in nm.split():
                if len(tok) >= 3 and sid not in sub_surname_to_ids[tok]:
                    sub_surname_to_ids[tok].append(sid)

    people_df = pd.read_csv(PEOPLE_CSV, low_memory=False)
    people_exact: dict[str, list[str]] = defaultdict(list)
    for _, row in people_df.iterrows():
        cid = str(row["identifier"])
        for col in ("name", "unique_name"):
            val = row.get(col)
            if isinstance(val, str) and val.strip():
                k = norm_name(val)
                if cid not in people_exact[k]:
                    people_exact[k].append(cid)

    stats_by_cid = {cid: g for cid, g in df_primary.groupby("cricsheet_id", sort=False)}
    sub_by_id = {sid: g for sid, g in df_subtier.groupby("cricsheet_id", sort=False)} if len(df_subtier) > 0 else {}

    def infer_top_tier(pstats: pd.DataFrame | None) -> str:
        if pstats is None or len(pstats) == 0:
            return "none"
        tiers = set(pstats["league_tier"].unique())
        for t in ("ipl", "t20i", "tier1_os", "tier2_os", "smat_elite", "smat_plate", "state_u23", "state_t20_league"):
            if t in tiers:
                return t
        return "other"

    master_rows: list[dict[str, Any]] = []
    seen_player_ids: set[str] = set()

    # 1. Retained players (182)
    for code, t in teams_data.items():
        for p in t["retained_players"]:
            prof = ret_profiles.get(p["ipl_id"], {})
            bat_hand = norm_batting_hand(prof.get("batting_style"))
            bowl_prof = norm_bowling_profile(prof.get("bowling_style"), p["specialism_raw"])
            cid, match_method = resolve_player(
                p["full_name"],
                p["country"],
                "",
                code,
                p["specialism_raw"],
                stats_idx,
                name_to_cids,
                people_exact,
                surname_to_cids,
            )
            pstats = stats_by_cid.get(cid) if cid else None
            src_ids = [cid] if (cid and pstats is not None) else []
            if p["specialism_raw"] in ("BATTER", "WICKETKEEPER") and (
                pstats is None or pstats["bowl_balls"].sum() < 24
            ):
                bowl_prof_eff = "NONE"
            else:
                bowl_prof_eff = bowl_prof

            prim_role, elig_roles, meta = tag_player_roles(
                p["specialism_raw"], bowl_prof_eff, "", pstats
            )
            pid = f"RET_{p['ipl_id']}"
            assert pid not in seen_player_ids, f"Duplicate player_id: {pid}"
            seen_player_ids.add(pid)

            master_rows.append(
                {
                    "player_id": pid,
                    "ipl_id": p["ipl_id"],
                    "cricsheet_id": cid,
                    "stats_source_ids": json.dumps(src_ids),
                    "stats_tier_top": infer_top_tier(pstats),
                    "match_method": match_method,
                    "full_name": p["full_name"],
                    "pool_status": "RETAINED",
                    "retained_team": code,
                    "serial_no": -1,
                    "pool_order_index": -1,
                    "set_no": -1,
                    "set_code": "RETAINED",
                    "is_main_phase": False,
                    "eligible": False,
                    "availability_pct": 100,
                    "ineligible_reason": None,
                    "base_price_lakh": 0,
                    "country": p["country"],
                    "is_overseas": bool(p["is_overseas"]),
                    "state_association": "",
                    "age": int(p["age"]) if p.get("age") else 0,
                    "capped_status": p["capped_status"],
                    "specialism_raw": p["specialism_raw"],
                    "batting_hand": bat_hand,
                    "bowling_profile": bowl_prof_eff,
                    "primary_role": prim_role,
                    "eligible_roles": json.dumps(elig_roles),
                    "t20i_caps": 0,
                    "ipl_caps": 0,
                    "test_caps": 0,
                    "odi_caps": 0,
                    "prev_team_2026": code,
                    "ipl_2026_matches": 0,
                    **meta,
                }
            )

    # 2. Auction shortlist players (296)
    for p in pool:
        bat_hand = norm_batting_hand(p["batting_hand_raw"])
        bowl_prof = norm_bowling_profile(p["bowling_profile_raw"], p["specialism_raw"])
        cid, match_method = resolve_player(
            p["full_name"],
            p["country"],
            p["state_association"],
            p["prev_team_2026"],
            p["specialism_raw"],
            stats_idx,
            name_to_cids,
            people_exact,
            surname_to_cids,
        )
        pstats = stats_by_cid.get(cid) if cid else None
        src_ids = [cid] if (cid and pstats is not None) else []

        if p["specialism_raw"] in ("BATTER", "WICKETKEEPER") and (
            pstats is None or pstats["bowl_balls"].sum() < 24
        ):
            bowl_prof_eff = "NONE"
        else:
            bowl_prof_eff = bowl_prof

        prim_role, elig_roles, meta = tag_player_roles(
            p["specialism_raw"], bowl_prof_eff, p["set_code"], pstats
        )
        pid = f"AUC_{p['serial_no']:03d}"
        assert pid not in seen_player_ids, f"Duplicate player_id: {pid}"
        seen_player_ids.add(pid)

        master_rows.append(
            {
                "player_id": pid,
                "ipl_id": p["ipl_id"],
                "cricsheet_id": cid,
                "stats_source_ids": json.dumps(src_ids),
                "stats_tier_top": infer_top_tier(pstats),
                "match_method": match_method,
                "full_name": p["full_name"],
                "pool_status": "AUCTION",
                "retained_team": None,
                "serial_no": int(p["serial_no"]),
                "pool_order_index": int(p["pool_order_index"]),
                "set_no": int(p["set_no"]),
                "set_code": p["set_code"],
                "is_main_phase": bool(p["is_main_phase"]),
                "eligible": bool(p["eligible"]),
                "availability_pct": int(p["availability_pct"]),
                "ineligible_reason": p["ineligible_reason"],
                "base_price_lakh": int(p["base_price_lakh"]),
                "country": p["country"],
                "is_overseas": bool(p["is_overseas"]),
                "state_association": p["state_association"],
                "age": int(p["age"]),
                "capped_status": p["capped_status"],
                "specialism_raw": p["specialism_raw"],
                "batting_hand": bat_hand,
                "bowling_profile": bowl_prof_eff,
                "primary_role": prim_role,
                "eligible_roles": json.dumps(elig_roles),
                "t20i_caps": int(p["t20i_caps"]),
                "ipl_caps": int(p["ipl_caps"]),
                "test_caps": int(p.get("test_caps", 0)),
                "odi_caps": int(p.get("odi_caps", 0)),
                "prev_team_2026": p.get("prev_team_2026", "") or "",
                "ipl_2026_matches": int(p.get("ipl_2026_matches", 0) or 0),
                **meta,
            }
        )

    df_master = pd.DataFrame(master_rows)

    # Gate checks & deduplication of primary cricsheet_id before fallback
    assert df_master["player_id"].nunique() == len(df_master), "Duplicate player_id detected!"
    non_null_cids = df_master.dropna(subset=["cricsheet_id"])
    dup_cids = non_null_cids[non_null_cids.duplicated(subset=["cricsheet_id"], keep=False)]
    if len(dup_cids) > 0:
        for cid, grp in dup_cids.groupby("cricsheet_id"):
            priority = {"explicit_alias": 0, "exact_stats": 1, "exact_people": 2, "initial_surname": 3, "fuzzy_surname": 4}
            ordered = grp.assign(_p=grp["match_method"].map(lambda m: priority.get(m, 9))).sort_values(["_p", "capped_status"])
            for drop_idx in ordered.index[1:]:
                df_master.loc[drop_idx, "cricsheet_id"] = None
                df_master.loc[drop_idx, "stats_source_ids"] = "[]"
                df_master.loc[drop_idx, "stats_tier_top"] = "none"
                df_master.loc[drop_idx, "match_method"] = "dedup_cleared"
                df_master.loc[drop_idx, "matches_t20"] = 0

    # 3. Sub-tier Domestic Fallback (State U23 + State T20 Leagues) ONLY for uncapped Indian players lacking SMAT data
    fb_matched = 0
    for idx, row in df_master.iterrows():
        if (
            row["pool_status"] == "AUCTION"
            and row["country"] == "India"
            and row["capped_status"] == "Uncapped"
            and row["matches_t20"] == 0
        ):
            fb_ids, fb_method = resolve_subtier_fallback(
                row["full_name"],
                row["state_association"],
                row["specialism_raw"],
                sub_idx,
                sub_name_to_ids,
                sub_surname_to_ids,
            )
            if fb_ids:
                fb_matched += 1
                sub_dfs = [sub_by_id[s] for s in fb_ids if s in sub_by_id]
                pstats = pd.concat(sub_dfs, ignore_index=True) if sub_dfs else None
                bowl_prof_eff = row["bowling_profile"]
                prim_role, elig_roles, meta = tag_player_roles(
                    row["specialism_raw"], bowl_prof_eff, row["set_code"], pstats
                )
                df_master.loc[idx, "stats_source_ids"] = json.dumps(fb_ids)
                df_master.loc[idx, "stats_tier_top"] = infer_top_tier(pstats)
                df_master.loc[idx, "match_method"] = fb_method
                df_master.loc[idx, "primary_role"] = prim_role
                df_master.loc[idx, "eligible_roles"] = json.dumps(elig_roles)
                for mk, mv in meta.items():
                    df_master.loc[idx, mk] = mv

    print(f"Sub-tier fallback (State U23 / State T20 Leagues) matched {fb_matched} uncapped Indian players without SMAT data.")

    # Verify 100% valid taxonomy tags
    for _, row in df_master.iterrows():
        assert row["primary_role"] in LOCKED_ROLES, f"Invalid role: {row['primary_role']}"
        for r in json.loads(row["eligible_roles"]):
            assert r in LOCKED_ROLES, f"Invalid eligible role: {r}"

    out_path = CLEAN_DIR / "players_master.parquet"
    df_master.to_parquet(out_path, index=False)
    return df_master


if __name__ == "__main__":
    df = run_stage3()
    ret = df[df["pool_status"] == "RETAINED"]
    auc = df[df["pool_status"] == "AUCTION"]
    auc_cap = auc[auc["capped_status"] == "Capped"]
    auc_main = auc[auc["is_main_phase"]]
    print(f"Stage 3 COMPLETE: {len(df)} master players (0 duplicate IDs)")
    print(f"  Retained matched w/ stats: {(ret['matches_t20'] > 0).sum()}/{len(ret)} ({(ret['matches_t20']>0).mean()*100:.1f}%)")
    print(f"  Auction ALL matched w/ stats: {(auc['matches_t20'] > 0).sum()}/{len(auc)} ({(auc['matches_t20']>0).mean()*100:.1f}%)")
    print(f"  Auction Capped matched w/ stats: {(auc_cap['matches_t20'] > 0).sum()}/{len(auc_cap)} ({(auc_cap['matches_t20']>0).mean()*100:.1f}%)")
    print(f"  Auction Main Phase (#1-87) matched w/ stats: {(auc_main['matches_t20'] > 0).sum()}/{len(auc_main)} ({(auc_main['matches_t20']>0).mean()*100:.1f}%)")
    print("\nPrimary Role distribution:")
    print(df["primary_role"].value_counts().to_string())
    print("\nUnmatched RETAINED players:")
    unm_ret = ret[ret["matches_t20"] == 0]
    for _, r in unm_ret.iterrows():
        print(f"  {r['retained_team']} | {r['full_name']} ({r['country']}, {r['capped_status']}, {r['specialism_raw']})")
    print("\nUnmatched CAPPED AUCTION players:")
    unm_cap = auc_cap[auc_cap["matches_t20"] == 0]
    for _, r in unm_cap.iterrows():
        print(f"  sr={r['serial_no']:3d} Set {r['set_no']:2d} | {r['full_name']} ({r['country']}, {r['base_price_lakh']}L, {r['specialism_raw']})")
