# Missing-Data Handling, Inclusion, and Exclusion Criteria

All incoming wireless observations from `P01-P10` (pilot) and `S01-S60` (main paired study) are filtered deterministically by `validate_experimental_dataset.py` prior to `split_experimental_sessions.py`.

## 1. Mandatory Inclusion Criteria (All Must Hold)
1. **Valid Paired Structure:** Every main session `S01..S60` comprises two temporally non-overlapping 60-second windows (`<session_id>_LEG` and `<session_id>_IMI`) captured under the designated `(signal_condition, ap_setting)` schedule cell.
2. **Minimum Observation Density:** Each 60-second window MUST contain `reading_count >= 6` valid timestamped passive scan observations.
3. **Duration Floor:** `end_utc - start_utc >= 60` seconds.
4. **Canonical Identity & Hardware Hygiene:** `bssid` conforms to `AA:BB:CC:DD:EE:FF` and does not match synthetic dummy prefixes (`00:11:22:`, `AA:BB:CC:`, `DE:AD:BE:`, `12:34:56:`).
5. **Separated Channel & Frequency:** `channel_num` is a valid IEEE 802.11 channel (`1..233`), and `frequency_mhz` lies strictly inside `[2400, 7125]` MHz (any raw kHz values must be normalized to MHz before ingestion).
6. **Independent Ground Truth:** `independent_verifier_id` identifies an authorized second reviewer or external AP hardware log — never `self`, `model`, `sentinelshield`, or `auto`.
7. **Spatial Diversity:** Multi-site readiness requires accepted main captures across `>= 3` distinct `site_id` venues.

## 2. Deterministic Exclusion Rules (`exclusion_status = Excluded`)
- A window MUST be marked `Excluded` with a non-empty `exclusion_reason` if:
  - Scanner adapter crashes, driver hangs, or `< 6` passive readings are logged in 60 seconds.
  - Rogue test AP fails to broadcast on schedule or overlaps temporally with the legitimate baseline window.
  - Packet/RSSI logs exhibit corrupt timestamps or unrecoverable unit errors.
- **No Silent Row Dropping:** Excluded windows remain preserved in the audit log with `exclusion_status=Excluded` so total protocol attrition is transparently reported in Section IX/XI of the manuscript.

## 3. Missing-Data Imputation Policy (In-Fold Only)
- Core telemetry fields (`rssi_median_dbm`, `channel_num`, `security_mode`, `observed_ap_count`) must be non-null for `Accepted` windows.
- Derived summary statistics (e.g., if optional secondary telemetry were absent) are imputed strictly using **training-fold medians/modes** inside each CV fold — never using full-dataset statistics, test-fold distributions, or synthetic interpolation across `Legitimate` and `Imitation` classes.
