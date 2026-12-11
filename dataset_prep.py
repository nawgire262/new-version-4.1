"""Clean the labeled Wi-Fi table before training or evaluation.

`wifi_dataset.csv` has a header and no rows. The labeled rows live in
`training_dataset.csv`. This module does not invent scans. It only
normalizes units and corrects labels that the rows themselves contradict.

Channel: values at or above 10000 are kHz (2412000 -> 2412 MHz). Live
inference already feeds frequency in MHz.

Labels:
- Secured multi-AP rows (WPA2/WPA3, RSSI no stronger than -55 dBm,
  AP_Count >= 4, four or more rows for that SSID, real MAC) labeled
  Fake are treated as a normal campus deployment and relabeled Legit.
  That covers the Pillai rows and the same pattern on Guest and PHCET.
- Hand-typed placeholder MACs (AA:BB:CC:..., 11:22:33:..., and the
  same textbook sequences) are marked synthetic. An OPEN placeholder
  with a strong signal and high Signal_Var that was labeled Legit is
  relabeled Fake so it matches the other hand-typed OPEN rows.
- Placeholder rows are not field-captured evil twins. Evaluation must
  not turn them into a detection score.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

LABELED_DATASET = "training_dataset.csv"
MIN_REAL_PER_CLASS = 15
MIN_DISTINCT_SITES = 3
REAL_SCAN_REQUIREMENT = (
    "Real scans across >= 3 distinct sites (site_id) are still required before any detection score is meaningful: "
    "capture your own hotspot cloned as an evil twin across multiple sites and label those BSSIDs Fake, "
    "and capture ordinary campus or office scans, including dense multi-AP SSIDs, and label those Legit. "
    "Append verified rows to data/raw/wifi_observations_annotated.csv or training_dataset.csv and run evaluation.py again."
)

_PLACEHOLDER_PREFIXES = (
    "AA:BB:CC:",
    "DD:EE:FF:",
    "11:22:33:",
    "22:33:44:",
    "33:44:55:",
    "44:55:66:",
    "00:11:22:",
    "66:77:88:",
)


def canonical_bssid(value: object) -> str:
    text = str(value or "").strip().upper().rstrip(":")
    parts = [part for part in text.split(":") if part]
    if len(parts) == 6 and all(len(part) == 2 and all(ch in "0123456789ABCDEF" for ch in part) for part in parts):
        return ":".join(parts)
    return text


def is_placeholder_mac(value: object) -> bool:
    mac = canonical_bssid(value)
    return any(mac.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def canonical_security(value: object) -> str:
    text = str(value or "OPEN").strip().upper()
    if text in {"OPEN", "NONE", "OPN", ""}:
        return "OPEN"
    if "WPA3" in text:
        return "WPA3"
    if "WPA" in text:
        return "WPA2"
    if "WEP" in text:
        return "WEP"
    return text


def channel_to_mhz(value: float) -> float:
    """Return a Wi-Fi frequency in MHz. kHz exports are divided by 1000."""
    frequency = float(value)
    if frequency >= 10000:
        frequency = frequency / 1000.0
    return round(frequency, 3)


def _usable_labeled_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        frame = pd.read_csv(path, on_bad_lines="skip")
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        return False
    return not frame.empty and "Label" in frame.columns and frame["Label"].notna().any()


def resolve_dataset(path: str | Path | None = None) -> Path:
    """Use the requested file when it has labels, otherwise the labeled CSV."""
    requested = Path(path) if path else Path(LABELED_DATASET)
    if _usable_labeled_file(requested):
        return requested
    fallback = Path(LABELED_DATASET)
    if requested.resolve() != fallback.resolve() and _usable_labeled_file(fallback):
        return fallback
    return requested


def prepare_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    data = frame.copy()
    rows_in = int(len(data))
    for column in ("SSID", "BSSID", "Security", "Label"):
        if column not in data.columns:
            data[column] = ""
    data["SSID"] = data["SSID"].fillna("").astype(str)
    data["BSSID"] = data["BSSID"].map(canonical_bssid)
    data["Security"] = data["Security"].map(canonical_security)
    data["label_original"] = data["Label"].fillna("").astype(str).str.strip()
    data["Label"] = data["label_original"].replace({"SAFE": "Legit", "ROGUE": "Fake"})
    data = data[data["Label"].isin(["Legit", "Fake"])].copy()
    for column in ("RSSI", "Channel", "AP_Count", "Signal_Var"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["RSSI", "Channel", "AP_Count", "Signal_Var"]).copy()
    data["channel_was_khz"] = data["Channel"] >= 10000
    data.loc[data["channel_was_khz"], "Channel"] = data.loc[data["channel_was_khz"], "Channel"] / 1000.0
    data["Channel"] = data["Channel"].round(3)
    data["synthetic_placeholder"] = data["BSSID"].map(is_placeholder_mac)
    if "site_id" not in data.columns:
        data["site_id"] = ""
    data["site_id"] = data["site_id"].fillna("").astype(str).str.strip()
    if "capture_session_id" not in data.columns:
        data["capture_session_id"] = data["Session_ID"].fillna("").astype(str).str.strip() if "Session_ID" in data.columns else ""
    else:
        data["capture_session_id"] = data["capture_session_id"].fillna("").astype(str).str.strip()
    data["label_action"] = "kept"
    # Rows you captured and verified yourself must never be re-labelled by the
    # legacy heuristics below. Mark them label_source = field_verified.
    if "label_source" in data.columns:
        verified = data["label_source"].fillna("").astype(str).str.strip().str.lower().eq("field_verified")
    else:
        verified = pd.Series(False, index=data.index)
    ssid_key = data["SSID"].str.strip().str.casefold()
    ssid_counts = ssid_key.value_counts()
    campus = (
        (data["Label"] == "Fake")
        & (data["Security"] != "OPEN")
        & (data["RSSI"] <= -55)
        & (data["AP_Count"] >= 4)
        & ssid_key.map(ssid_counts).ge(4)
        & ~data["synthetic_placeholder"]
        & ~verified
    )
    data.loc[campus, "Label"] = "Legit"
    data.loc[campus, "label_action"] = "relabeled_legit_campus"
    inconsistent = (
        (data["Label"] == "Legit")
        & data["synthetic_placeholder"]
        & (data["Security"] == "OPEN")
        & (data["Signal_Var"] >= 15)
        & (data["RSSI"] >= -50)
        & ~verified
    )
    data.loc[inconsistent, "Label"] = "Fake"
    data.loc[inconsistent, "label_action"] = "relabeled_fake_open_placeholder"
    data = data.reset_index(drop=True)
    real = data.loc[~data["synthetic_placeholder"]]
    site_ids = sorted(s for s in real["site_id"].astype(str).str.strip().unique() if s) if "site_id" in real.columns else []
    audit = {
        "rows_in": rows_in,
        "rows_out": int(len(data)),
        "channel_khz_converted": int(data["channel_was_khz"].sum()),
        "campus_rows_relabeled_legit": int((data["label_action"] == "relabeled_legit_campus").sum()),
        "pillai_rows_relabeled_legit": int(
            ((data["SSID"].str.strip().str.casefold() == "pillai") & (data["label_action"] == "relabeled_legit_campus")).sum()
        ),
        "open_placeholder_relabeled_fake": int((data["label_action"] == "relabeled_fake_open_placeholder").sum()),
        "synthetic_placeholder_rows": int(data["synthetic_placeholder"].sum()),
        "real_legit_rows": int((real["Label"] == "Legit").sum()),
        "real_fake_rows": int((real["Label"] == "Fake").sum()),
        "distinct_sites": int(len(site_ids)),
        "site_ids": site_ids,
        "labels_after": {str(label): int(count) for label, count in data["Label"].value_counts().items()},
    }
    return data, audit


def training_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop placeholder MACs labeled Legit. They are not real normal scans."""
    placeholder = frame["synthetic_placeholder"].astype(bool) if "synthetic_placeholder" in frame.columns else False
    drop = placeholder & (frame["Label"] == "Legit")
    return frame.loc[~drop].reset_index(drop=True)


def quality_gate(frame: pd.DataFrame) -> tuple[bool, str]:
    """Refuse a detection score when the positive class is synthetic or tiny."""
    work = frame.copy()
    if "synthetic_placeholder" not in work.columns:
        work["synthetic_placeholder"] = False
    work["synthetic_placeholder"] = work["synthetic_placeholder"].astype(bool)
    real = work.loc[~work["synthetic_placeholder"]]
    real_fake = int((real["Label"] == "Fake").sum())
    real_legit = int((real["Label"] == "Legit").sum())
    fake_rows = work.loc[work["Label"] == "Fake"]
    placeholder_fake = int(fake_rows["synthetic_placeholder"].sum()) if len(fake_rows) else 0
    reasons = []
    if real_fake < MIN_REAL_PER_CLASS or real_legit < MIN_REAL_PER_CLASS:
        reasons.append(
            f"field-captured class counts are Legit={real_legit} and Fake={real_fake}; "
            f"at least {MIN_REAL_PER_CLASS} non-placeholder rows are required in each class."
        )
    if len(fake_rows) and placeholder_fake / len(fake_rows) > 0.5:
        reasons.append(
            f"{placeholder_fake} of {len(fake_rows)} Fake rows are hand-typed placeholder MACs, not captured evil twins."
        )
    site_series = real["site_id"].fillna("").astype(str).str.strip() if "site_id" in real.columns else pd.Series([], dtype=str)
    distinct_sites = int(site_series[site_series.ne("")].nunique()) if len(site_series) else 0
    if distinct_sites < MIN_DISTINCT_SITES:
        reasons.append(
            f"multi-site capture coverage has {distinct_sites} distinct site_id values; "
            f"at least {MIN_DISTINCT_SITES} distinct site_id values are required."
        )
    if reasons:
        return False, " ".join(reasons)
    return True, ""


def load_clean_dataset(path: str | Path | None = None) -> tuple[pd.DataFrame, dict]:
    requested = Path(path) if path else Path(LABELED_DATASET)
    source = resolve_dataset(requested)
    if not _usable_labeled_file(source):
        empty = pd.DataFrame(columns=["SSID", "BSSID", "RSSI", "Channel", "Security", "AP_Count", "Signal_Var", "Label"])
        return empty, {"rows_in": 0, "requested": str(requested), "source": str(source), "real_fake_rows": 0, "real_legit_rows": 0}
    frame, audit = prepare_dataset(pd.read_csv(source, on_bad_lines="skip"))
    audit["requested"] = str(requested)
    audit["source"] = str(source)
    return frame, audit


def _channel_number_to_mhz(value: float) -> float:
    freq = float(value)
    if freq >= 10000:
        return round(freq / 1000.0, 3)
    if freq >= 2000:
        return round(freq, 3)
    ch = int(round(freq))
    if 1 <= ch <= 13:
        return float(2407 + 5 * ch)
    if ch == 14:
        return 2484.0
    if 36 <= ch <= 165:
        return float(5000 + 5 * ch)
    return 2437.0


def map_awid3_frame(frame: pd.DataFrame, management_only: bool = True) -> pd.DataFrame:
    """Map AWID3/AWID2 real-capture CSV columns onto SentinelShield's Group A-D feature schema.

    When management_only=True and IEEE 802.11 frame type/subtype fields exist, filters
    strictly to management-frame metadata (type == 0 or management subtypes).
    Never writes back to training_dataset.csv. Keeps external captures isolated.
    """
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["SSID", "BSSID", "RSSI", "Channel", "Security", "AP_Count", "Signal_Var", "Label"])

    lower_map = {col.strip().lower(): col for col in frame.columns}
    work_in = frame
    if management_only:
        if "wlan.fc.type" in lower_map:
            fc_type = pd.to_numeric(work_in[lower_map["wlan.fc.type"]], errors="coerce")
            mgmt_mask = fc_type == 0
            if mgmt_mask.any():
                work_in = work_in.loc[mgmt_mask].copy()
        elif "wlan.fc.type_subtype" in lower_map:
            sub_col = work_in[lower_map["wlan.fc.type_subtype"]].astype(str).str.strip().str.lower()
            mgmt_tokens = {f"0x{i:02x}" for i in range(16)} | {str(i) for i in range(16)} | {
                "beacon", "probe_req", "probe_resp", "deauth", "disassoc", "auth", "assoc_req", "assoc_resp",
            }
            mgmt_mask = sub_col.isin(mgmt_tokens)
            if mgmt_mask.any():
                work_in = work_in.loc[mgmt_mask].copy()
    frame = work_in

    def _pick(*candidates: str, default: object = None) -> pd.Series:
        for cand in candidates:
            if cand.lower() in lower_map:
                return frame[lower_map[cand.lower()]]
        return pd.Series([default] * len(frame), index=frame.index)

    out = pd.DataFrame(index=frame.index)
    out["SSID"] = _pick("SSID", "wlan.ssid", "essid", default="Unknown_SSID").fillna("").astype(str)
    out["BSSID"] = _pick("BSSID", "wlan.bssid", "wlan.sa", "mac", default="00:00:00:00:00:00").map(canonical_bssid)
    sess_raw = _pick("capture_session_id", "Session_ID", "session_id", default="").fillna("").astype(str).str.strip()
    out["capture_session_id"] = sess_raw.where(sess_raw.ne(""), "awid_sess_" + (out["BSSID"] + "::" + out["SSID"]))
    out["group_key"] = out["BSSID"].astype(str) + "::" + out["capture_session_id"].astype(str)

    raw_rssi = pd.to_numeric(_pick("RSSI", "radiotap.dbm_antsignal", "rssi_dbm", default=-65.0), errors="coerce").fillna(-65.0)
    out["RSSI"] = raw_rssi.astype(float)

    raw_ch = pd.to_numeric(_pick("Channel", "wlan_radio.frequency", "wlan_radio.channel", "frequency_mhz", default=2437.0), errors="coerce").fillna(2437.0)
    out["Channel"] = raw_ch.map(_channel_number_to_mhz)

    raw_sec = _pick("Security", "wlan.rsn.akms.type", "encryption", "privacy", default="WPA2")
    out["Security"] = raw_sec.map(canonical_security)

    # Raw labels: preserve detailed class while normalizing Legit vs Fake
    raw_lbl = _pick("Label", "class", "label", "attack_type", default="Normal").fillna("Normal").astype(str).str.strip()
    out["attack_label"] = raw_lbl
    legit_tokens = {"normal", "legit", "benign", "safe", "0"}
    out["Label"] = raw_lbl.map(lambda v: "Legit" if v.lower() in legit_tokens else "Fake")

    # Derive AP_Count & Signal_Var across visible BSSIDs when omitted
    ap_raw = pd.to_numeric(_pick("AP_Count", "ap_count", default=None), errors="coerce")
    if ap_raw.isna().all():
        bssid_per_ssid = out.groupby(out["SSID"].str.casefold())["BSSID"].transform("nunique").clip(lower=1)
        out["AP_Count"] = bssid_per_ssid.astype(int)
    else:
        out["AP_Count"] = ap_raw.fillna(1).astype(int)

    var_raw = pd.to_numeric(_pick("Signal_Var", "signal_var", default=None), errors="coerce")
    if var_raw.isna().all():
        bssid_var = out.groupby("BSSID")["RSSI"].transform("var").fillna(2.5)
        out["Signal_Var"] = bssid_var.astype(float)
    else:
        out["Signal_Var"] = var_raw.fillna(2.5).astype(float)

    # Optional Layer-2 / Group C & D AWID3 columns
    out["bfs"] = pd.to_numeric(_pick("bfs", "BFS", "frame.len", default=240.0), errors="coerce").fillna(240.0)
    out["beacon_interval"] = pd.to_numeric(_pick("beacon_interval", "Beacon_Interval", "wlan.fixed.beacon", default=100.0), errors="coerce").fillna(100.0)
    out["supported_rates_count"] = pd.to_numeric(_pick("supported_rates_count", "Supported_Rates", default=8), errors="coerce").fillna(8).astype(int)
    out["cipher_suites_count"] = pd.to_numeric(_pick("cipher_suites_count", "Cipher_Suites", default=1), errors="coerce").fillna(1).astype(int)

    seq_raw = pd.to_numeric(_pick("seq_delta", "Seq_Delta", default=None), errors="coerce")
    if seq_raw.isna().all() and "wlan.seq" in lower_map:
        wlan_seq = pd.to_numeric(frame[lower_map["wlan.seq"]], errors="coerce").fillna(0).astype(int)
        prev = wlan_seq.groupby(out["BSSID"]).shift(1).fillna(wlan_seq).astype(int)
        out["seq_delta"] = ((wlan_seq - prev) & 0xFFF).astype(int)
    else:
        out["seq_delta"] = seq_raw.fillna(1).astype(int)

    deauth_raw = pd.to_numeric(_pick("deauth_count", "Deauth_Count", default=None), errors="coerce")
    if deauth_raw.isna().all() and "wlan.fc.type_subtype" in lower_map:
        sub = frame[lower_map["wlan.fc.type_subtype"]].astype(str).str.lower()
        is_deauth = sub.isin({"0x0c", "0x0a", "12", "10", "deauth", "disassoc"}).astype(int)
        out["deauth_count"] = (is_deauth.groupby(out["BSSID"]).transform("sum")).astype(int)
    else:
        out["deauth_count"] = deauth_raw.fillna(0).astype(int)

    out["label_source"] = "real_capture_external"
    return out.reset_index(drop=True)
