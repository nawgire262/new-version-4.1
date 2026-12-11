"""Passive Wi-Fi scan collector for authorized research observations.

Captures visible beacon/scan metadata only. It does not connect to networks,
intercept traffic, or assign ground-truth labels automatically.
Run on the research laptop after installing the project's Wi-Fi dependencies.
"""
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
import argparse, csv, time, uuid

from scanner import select_wifi_interface

REQUIRED_METADATA_COLS = ("capture_session_id", "site_id", "label", "attack_type", "timestamp")
VALID_LABELS = {"", "Legit", "Fake"}
FIELDS = [
    "SSID",
    "BSSID",
    "RSSI",
    "Frequency_MHz",
    "Channel",
    "Security",
    "AP_Count",
    "Signal_Var",
    "Timestamp",
    "Session_ID",
    "Label",
    "label_source",
    "capture_session_id",
    "site_id",
    "label",
    "attack_type",
    "timestamp",
]


def validate_observation_schema(rows: list[dict]) -> None:
    """Enforce required Phase 1 capture metadata schema on collected rows."""
    for idx, row in enumerate(rows):
        for col in REQUIRED_METADATA_COLS:
            if col not in row:
                raise ValueError(f"Row {idx} missing required metadata column: {col}")
        if not str(row.get("capture_session_id", "")).strip():
            raise ValueError(f"Row {idx} has empty capture_session_id")
        if not str(row.get("site_id", "")).strip():
            raise ValueError(f"Row {idx} has empty site_id")
        if not str(row.get("timestamp", "")).strip():
            raise ValueError(f"Row {idx} has empty timestamp")
        lbl = str(row.get("label", "")).strip()
        if lbl not in VALID_LABELS:
            raise ValueError(f"Row {idx} has invalid label={lbl!r}; expected Legit, Fake, or blank pre-annotation")


def frequency_to_channel(freq):
    if freq == 2484: return 14
    if 2412 <= freq <= 2472: return round((freq - 2407) / 5)
    if 5000 <= freq < 5925: return round((freq - 5000) / 5)
    if 5925 <= freq <= 7125: return round((freq - 5950) / 5)
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="scan-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--site-id", required=True, help="Physical site identifier (e.g. campus_building_a) for multi-site evaluation.")
    parser.add_argument("--scans", type=int, default=5)
    parser.add_argument("--delay", type=float, default=2.5)
    parser.add_argument("--output", default="data/raw/wifi_observations.csv")
    args = parser.parse_args()
    site_id = str(args.site_id).strip()
    if not site_id:
        raise SystemExit("ERROR: --site-id must be a non-empty site identifier.")
    session_id = str(args.session).strip() or ("scan-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    try:
        import pywifi
    except ImportError as exc:
        raise SystemExit("pywifi is missing in this environment. Install project requirements first.") from exc
    iface = select_wifi_interface(pywifi.PyWiFi().interfaces())
    if iface is None:
        raise SystemExit("No supported Wi-Fi interface was found.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    existed = output.exists() and output.stat().st_size > 0
    history = defaultdict(list)
    observations = []
    for _ in range(max(1, args.scans)):
        iface.scan()
        time.sleep(max(1.0, args.delay))
        for net in iface.scan_results():
            bssid = str(getattr(net, "bssid", "") or "").upper()
            ssid = str(getattr(net, "ssid", "") or "")
            try: rssi = float(getattr(net, "signal"))
            except (TypeError, ValueError): continue
            try: freq = float(getattr(net, "freq"))
            except (TypeError, ValueError): freq = 0.0
            if freq > 10000: freq /= 1000.0
            key = (ssid, bssid)
            history[key].append(rssi)
            akm = getattr(net, "akm", [])
            security = "OPEN" if not akm else "WPA2_OR_OTHER"
            ts_iso = datetime.now(timezone.utc).isoformat()
            observations.append({
                "SSID": ssid,
                "BSSID": bssid,
                "RSSI": rssi,
                "Frequency_MHz": freq,
                "Channel": frequency_to_channel(freq),
                "Security": security,
                "Timestamp": ts_iso,
                "Session_ID": session_id,
                "Label": "",
                "label_source": "unverified",
                "capture_session_id": session_id,
                "site_id": site_id,
                "label": "",
                "attack_type": "",
                "timestamp": ts_iso,
            })

    # Keep the last observation per scan result and attach the session-level
    # signal variance and SSID-level AP count. No labels are inferred.
    latest = {}
    for row in observations:
        latest[(row["SSID"], row["BSSID"])] = row
    ap_counts = defaultdict(set)
    for ssid, bssid in latest:
        ap_counts[ssid].add(bssid)
    rows = []
    for key, row in latest.items():
        signals = history[key]
        row["AP_Count"] = len(ap_counts[row["SSID"]])
        mean = sum(signals) / len(signals)
        row["Signal_Var"] = sum((x - mean) ** 2 for x in signals) / len(signals) if len(signals) > 1 else 0.0
        rows.append(row)
    validate_observation_schema(rows)
    with output.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not existed: writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} observations to {output}")
    print("Labels remain blank/unverified. Verify ground truth and edit Label/label_source only after the controlled experiment.")

if __name__ == "__main__":
    main()
