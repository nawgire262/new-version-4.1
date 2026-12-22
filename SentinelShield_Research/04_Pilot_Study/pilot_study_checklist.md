# Pilot Study Checklist (`P01-P10` Calibration Phase)

**Status:** `Awaiting experimental data` / `Awaiting supervisor approval`  
**Template Artifact:** `04_Pilot_Study/pilot_10_pairs_template.csv` (pre-allocated slots `P01`–`P10`, `20` windows)

## Pre-Execution Supervisor Gates
- [ ] Written supervisor approval obtained for isolated testbed SSID/BSSID operation across `>= 3` `site_id` campus zones.
- [ ] Pre-enrolled authorized BSSID allowlist (`prior_allowlist`) exported and timestamp-hashed before `P01` starts.
- [ ] Independent verifier (`independent_verifier_id`) assigned who does not inspect SentinelShield UI output during capture.

## Pilot Execution & Operational Verification Checks (`P01-P10`)
- [ ] Verify commodity WLAN adapter (`verify_setup.py`) detects local baseline APs without mock mode enabled.
- [ ] Confirm `frequency_mhz` (`2400–7125` MHz) and `channel_num` (`1–233`) parse cleanly without kHz unit drift (`>10000`).
- [ ] Confirm every 60-second window logs `reading_count >= 6` distinct scan timestamps.
- [ ] Confirm `Stable` vs `Changing` RF movement SOP creates measurable `rssi_std_db` separation in pilot windows.
- [ ] Confirm zero residual cache contamination between `<SID>_LEG` and `<SID>_IMI` during the 30-second cooldown gap.
- [ ] Execute `python 02_Dataset_Validation/validate_experimental_dataset.py 04_Pilot_Study/pilot_10_pairs_template.csv --min-sites 1` and resolve all warnings before starting main `S01-S60` sessions.
- [ ] Archive pilot logs strictly inside `04_Pilot_Study/` — **never merge `P01-P10` into `S01-S60` training or test splits**.
