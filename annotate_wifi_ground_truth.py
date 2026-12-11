"""Create a separate, manually verified label file from a raw observation CSV.

Never infers labels from SSID/BSSID/signal/model output. Review every distinct
(session, SSID, BSSID) group and supply evidence notes. Raw input is unchanged.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

REQUIRED = {"SSID", "BSSID", "Session_ID"}
REQUIRED_METADATA_COLS = ("capture_session_id", "site_id", "label", "attack_type", "timestamp")
ALLOWED_BINARY_LABELS = {"Legit", "Fake"}


def normalize_and_validate_metadata(df: pd.DataFrame, require_populated_labels: bool = False) -> pd.DataFrame:
    """Backfill canonical metadata aliases where unambiguous and validate Phase 1 schema."""
    out = df.copy()
    if "capture_session_id" not in out.columns and "Session_ID" in out.columns:
        out["capture_session_id"] = out["Session_ID"]
    if "timestamp" not in out.columns and "Timestamp" in out.columns:
        out["timestamp"] = out["Timestamp"]
    if "label" not in out.columns and "Label" in out.columns:
        out["label"] = out["Label"]
    for col in REQUIRED_METADATA_COLS:
        if col not in out.columns:
            raise ValueError(f"Missing required metadata column: {col}")
        out[col] = out[col].fillna("").astype(str).str.strip()

    if out["capture_session_id"].eq("").any():
        raise ValueError("capture_session_id must be populated on all rows")
    if out["site_id"].eq("").any():
        raise ValueError("site_id must be populated on all rows")
    if out["timestamp"].eq("").any():
        raise ValueError("timestamp must be populated on all rows")

    if require_populated_labels:
        bad_labels = ~out["label"].isin(ALLOWED_BINARY_LABELS)
        if bad_labels.any():
            raise ValueError("All finalized rows must have label in {'Legit', 'Fake'}")
        fake_missing_type = (out["label"] == "Fake") & out["attack_type"].eq("")
        if fake_missing_type.any():
            raise ValueError("attack_type must be non-empty for all Fake rows")
    else:
        bad_nonempty = out["label"].ne("") & ~out["label"].isin(ALLOWED_BINARY_LABELS)
        if bad_nonempty.any():
            raise ValueError("Non-empty label values must be strictly 'Legit' or 'Fake'")
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="Raw observation CSV; will not be modified")
    ap.add_argument("--output", default="data/raw/wifi_observations_annotated.csv")
    args = ap.parse_args()
    source = Path(args.input)
    df = pd.read_csv(source, dtype=str, keep_default_na=False)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}")
    if "Label" not in df: df["Label"] = ""
    if "label_source" not in df: df["label_source"] = "unverified"
    if "capture_session_id" not in df: df["capture_session_id"] = df["Session_ID"]
    if "timestamp" not in df: df["timestamp"] = df.get("Timestamp", "")
    if "label" not in df: df["label"] = df["Label"]
    for col in ("experiment_id", "ground_truth_notes", "session_id", "site_id", "attack_type"):
        if col not in df: df[col] = ""
    keys = ["Session_ID", "SSID", "BSSID"]
    groups = df.groupby(keys, dropna=False, sort=True).groups
    print(f"Input rows: {len(df)}; distinct session/AP groups: {len(groups)}")
    print("Labels must be based on your own documented experiment/authorization, never model predictions.")
    for key, indices in groups.items():
        idx = list(indices)
        old = str(df.loc[idx[0], "Label"]).strip()
        cur_site = str(df.loc[idx[0], "site_id"]).strip()
        print(f"\nSession={key[0]!r} Site={cur_site or '(unset)'!r} SSID={key[1]!r} BSSID={key[2]!r} rows={len(idx)} current={old or '(blank)'}")
        print("Choose [l] Legit / [f] Fake (controlled, verified attack only) / [s] skip:")
        choice = input("> ").strip().lower()
        if choice == "s": continue
        mapping = {"l": "Legit", "f": "Fake"}
        if choice not in mapping:
            print("Invalid choice; left unchanged."); continue
        label = mapping[choice]
        site_id = cur_site or input("Site ID (required, e.g. campus_a): ").strip()
        attack_type = "benign" if label == "Legit" else input("Attack type (required for Fake, e.g. evil_twin / wpa3_downgrade): ").strip()
        experiment = input("Experiment ID (required): ").strip()
        notes = input("Ground-truth evidence/notes (required): ").strip()
        if not site_id or not attack_type or not experiment or not notes:
            print("Missing required provenance (site_id/attack_type/experiment_id/notes); left unverified."); continue
        df.loc[idx, "Label"] = label
        df.loc[idx, "label"] = label
        df.loc[idx, "label_source"] = "field_verified"
        df.loc[idx, "site_id"] = site_id
        df.loc[idx, "attack_type"] = attack_type
        df.loc[idx, "experiment_id"] = experiment
        df.loc[idx, "ground_truth_notes"] = notes
        # Research evaluator expects capture_session_id and lowercase session_id.
        df.loc[idx, "capture_session_id"] = str(key[0]).strip()
        df.loc[idx, "session_id"] = str(key[0]).strip()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved annotated copy to {out}; raw source was not changed.")
    print("Only rows with label in {'Legit', 'Fake'} and complete provenance may enter research splits.")

if __name__ == "__main__": main()
