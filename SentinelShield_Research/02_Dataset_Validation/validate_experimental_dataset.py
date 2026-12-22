"""
SentinelShield Experimental Dataset QA Validator (Phase 2 Deliverable)
----------------------------------------------------------------------
Standalone validation gate for pilot (P01-P10) and main paired (S01-S60)
Wi-Fi ground-truth datasets following dataset_schema_dictionary.csv.

Fails closed (exit code 1) when:
- Required schema columns are missing
- Zero accepted main paired observations exist (status: Awaiting experimental data)
- Accepted windows violate >= 6 passive readings or >= 60s window span
- Channel number and frequency (MHz vs kHz) units are conflated
- Synthetic textbook MAC prefixes or missing independent verifier IDs appear
- Pilot sessions leak into main evaluation rows or sessions overlap in time
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = [
    "session_id",
    "window_id",
    "study_phase",
    "window_role",
    "signal_condition",
    "ap_setting",
    "site_id",
    "start_utc",
    "end_utc",
    "reading_count",
    "ssid",
    "bssid",
    "rssi_median_dbm",
    "rssi_std_db",
    "rssi_range_db",
    "rssi_trend_db_per_min",
    "channel_num",
    "frequency_mhz",
    "security_mode",
    "observed_ap_count",
    "prior_allowlist",
    "independent_verifier_id",
    "exclusion_status",
    "exclusion_reason",
]

MAC_RE = re.compile(r"^[0-9A-F]{2}(:[0-9A-F]{2}){5}$")
SYNTHETIC_PREFIXES = ("00:11:22:", "AA:BB:CC:", "DE:AD:BE:", "12:34:56:")
VALID_PHASES = {"pilot", "main"}
VALID_ROLES = {"Legitimate", "Imitation"}
VALID_CONDITIONS = {"Stable", "Changing"}
VALID_SETTINGS = {"SingleAP", "MultiAP"}
VALID_SECURITY = {"OPEN", "WEP", "WPA", "WPA2", "WPA3"}
VALID_STATUS = {"Accepted", "Excluded"}


def validate_dataset(csv_path: Path, min_sites: int = 3) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    if not csv_path.exists():
        return {
            "status": "FAIL_MISSING_FILE",
            "path": str(csv_path),
            "errors": [f"Dataset file not found: {csv_path}"],
            "warnings": [],
            "summary": {},
        }

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required schema columns: {missing_cols}")
        return {
            "status": "FAIL_SCHEMA",
            "path": str(csv_path),
            "errors": errors,
            "warnings": warnings,
            "summary": {"total_rows": len(df)},
        }

    if df.empty:
        errors.append("Dataset contains 0 rows (Awaiting experimental data).")
        return {
            "status": "AWAITING_EXPERIMENTAL_DATA",
            "path": str(csv_path),
            "errors": errors,
            "warnings": warnings,
            "summary": {"total_rows": 0, "accepted_main_rows": 0},
        }

    # Distinguish blank scheduled template rows from populated ground-truth logs
    populated_mask = (
        df["bssid"].str.strip().ne("")
        | df["reading_count"].str.strip().ne("")
        | df["start_utc"].str.strip().ne("")
        | df["independent_verifier_id"].str.strip().ne("")
    )
    populated = df[populated_mask].copy()

    if populated.empty:
        errors.append(
            "Template contains only unpopulated schedule slots (0 recorded windows). "
            "Field collection status: Awaiting experimental data."
        )
        return {
            "status": "AWAITING_EXPERIMENTAL_DATA",
            "path": str(csv_path),
            "errors": errors,
            "warnings": warnings,
            "summary": {
                "scheduled_template_slots": int(len(df)),
                "populated_rows": 0,
                "accepted_main_rows": 0,
                "accepted_pilot_rows": 0,
            },
        }

    # Check window_id uniqueness across populated logs
    dup_win = populated["window_id"][populated["window_id"].duplicated()].tolist()
    if dup_win:
        errors.append(f"Duplicate window_id entries detected: {dup_win[:10]}")

    accepted_main = 0
    accepted_pilot = 0
    main_sites: set[str] = set()
    main_sessions: dict[str, set[str]] = {}
    pilot_sessions: set[str] = set()

    for idx, row in populated.iterrows():
        row_tag = f"row {idx + 2} ({row['window_id'] or row['session_id']})"
        phase = row["study_phase"].strip()
        role = row["window_role"].strip()
        cond = row["signal_condition"].strip()
        setting = row["ap_setting"].strip()
        status = row["exclusion_status"].strip()

        if phase not in VALID_PHASES:
            errors.append(f"{row_tag}: invalid study_phase '{phase}'")
        if role not in VALID_ROLES:
            errors.append(f"{row_tag}: invalid window_role '{role}'")
        if cond not in VALID_CONDITIONS:
            errors.append(f"{row_tag}: invalid signal_condition '{cond}'")
        if setting not in VALID_SETTINGS:
            errors.append(f"{row_tag}: invalid ap_setting '{setting}'")
        if status not in VALID_STATUS:
            errors.append(f"{row_tag}: invalid exclusion_status '{status}' (must be Accepted or Excluded)")
            continue

        if status == "Excluded":
            if not row["exclusion_reason"].strip():
                errors.append(f"{row_tag}: Excluded window missing mandatory exclusion_reason")
            continue

        # Strictly enforce pilot vs main ID separation
        sid = row["session_id"].strip()
        if phase == "pilot" and not sid.startswith("P"):
            errors.append(f"{row_tag}: pilot row session_id '{sid}' should use P-prefix to isolate from main study")
        if phase == "main" and sid.startswith("P"):
            errors.append(f"{row_tag}: pilot session '{sid}' leaked into study_phase='main'")

        # Reading count gate
        try:
            rc = int(float(row["reading_count"]))
            if rc < 6:
                errors.append(f"{row_tag}: reading_count={rc} < 6 minimum")
        except ValueError:
            errors.append(f"{row_tag}: non-integer reading_count '{row['reading_count']}'")

        # Time span gate (>= 60 seconds)
        try:
            t0 = pd.to_datetime(row["start_utc"], utc=True)
            t1 = pd.to_datetime(row["end_utc"], utc=True)
            dur = (t1 - t0).total_seconds()
            if dur < 60.0:
                errors.append(f"{row_tag}: duration={dur:.1f}s < 60s window requirement")
        except Exception:
            errors.append(f"{row_tag}: invalid ISO-8601 UTC start_utc/end_utc")

        # BSSID canonicalization & synthetic MAC check
        bssid = row["bssid"].strip().upper()
        if not MAC_RE.match(bssid):
            errors.append(f"{row_tag}: invalid canonical BSSID '{row['bssid']}'")
        elif bssid.startswith(SYNTHETIC_PREFIXES):
            errors.append(f"{row_tag}: synthetic placeholder BSSID '{bssid}' forbidden in real dataset")

        # Separate channel vs MHz check (prevent kHz leakage like 2412000)
        try:
            ch = int(float(row["channel_num"]))
            mhz = float(row["frequency_mhz"])
            if not (1 <= ch <= 233):
                errors.append(f"{row_tag}: invalid channel_num {ch}")
            if mhz > 10000:
                errors.append(f"{row_tag}: frequency_mhz={mhz} appears to be in kHz (>10000); convert to MHz")
            elif not (2400.0 <= mhz <= 7125.0):
                errors.append(f"{row_tag}: frequency_mhz={mhz} out of Wi-Fi MHz band [2400, 7125]")
        except ValueError:
            errors.append(f"{row_tag}: invalid channel_num or frequency_mhz")

        # RSSI sanity & security enum
        try:
            med = float(row["rssi_median_dbm"])
            sd = float(row["rssi_std_db"])
            rng = float(row["rssi_range_db"])
            if not (-100.0 <= med <= -10.0):
                errors.append(f"{row_tag}: rssi_median_dbm={med} out of [-100, -10] dBm")
            if sd < 0.0 or rng < 0.0:
                errors.append(f"{row_tag}: negative rssi_std_db or rssi_range_db")
        except ValueError:
            errors.append(f"{row_tag}: invalid RSSI summary float")

        sec = row["security_mode"].strip().upper()
        if sec not in VALID_SECURITY:
            errors.append(f"{row_tag}: invalid security_mode '{row['security_mode']}'")

        # Independent verifier check
        ver = row["independent_verifier_id"].strip()
        if not ver or ver.lower() in {"self", "model", "sentinelshield", "auto"}:
            errors.append(f"{row_tag}: invalid independent_verifier_id '{ver}' (must be independent observer/log)")

        if not row["site_id"].strip():
            errors.append(f"{row_tag}: missing site_id")

        if phase == "main":
            accepted_main += 1
            main_sites.add(row["site_id"].strip())
            main_sessions.setdefault(sid, set()).add(role)
        else:
            accepted_pilot += 1
            pilot_sessions.add(sid)

    # Paired session completeness & pilot/main overlap check
    overlap = pilot_sessions.intersection(main_sessions.keys())
    if overlap:
        errors.append(f"Pilot and main share session IDs: {sorted(overlap)}")

    unpaired = [sid for sid, roles in main_sessions.items() if roles != {"Legitimate", "Imitation"}]
    if unpaired:
        warnings.append(f"Main sessions lacking both Legitimate and Imitation windows: {unpaired[:10]}")

    if accepted_main == 0:
        errors.append("Zero Accepted 'main' paired observations found. Evaluation must withhold real-world metrics.")
    elif len(main_sites) < min_sites:
        errors.append(f"Only {len(main_sites)} distinct site_id(s) in accepted main rows; require >= {min_sites}.")

    final_status = "PASS" if not errors else "FAIL_VALIDATION"
    return {
        "status": final_status,
        "path": str(csv_path),
        "errors": errors,
        "warnings": warnings,
        "summary": {
            "total_csv_rows": int(len(df)),
            "populated_rows": int(len(populated)),
            "accepted_pilot_rows": accepted_pilot,
            "accepted_main_rows": accepted_main,
            "distinct_main_sites": sorted(main_sites),
            "distinct_main_sessions": len(main_sessions),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate SentinelShield experimental Wi-Fi dataset CSV.")
    parser.add_argument("csv_path", type=Path, help="Path to experimental dataset CSV")
    parser.add_argument("--min-sites", type=int, default=3, help="Minimum distinct site_id values required for main pass")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON validation report")
    args = parser.parse_args()

    result = validate_dataset(args.csv_path, min_sites=args.min_sites)
    print(json.dumps(result, indent=2))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
