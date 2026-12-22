# Raj Mhatre — Task Checklist (WLAN Scanner Hardware & Field Data Acquisition Lead)

## Completed Preparation Tasks
- [x] Review experimental protocol (`03_Experimental_Protocol/experimental_protocol_complete.md`) and 24-column data dictionary (`dataset_schema_dictionary.csv`).
- [x] Verify pilot (`P01-P10`) and main (`S01-S60`) schedule sheets (`SentinelShield_Experimental_Collection_Templates.xlsx`).

## Pending Physical Capture Gates (`Awaiting supervisor approval`)
- [ ] Obtain supervisor written authorization and confirm isolated testbed SSIDs/BSSIDs across `>= 3` `site_id` campus locations.
- [ ] Run `verify_setup.py` + `fast_wifi_scanner.py` on collection laptop and verify live adapter `TC01` output without mock mode.
- [ ] Execute `10` Pilot pairs (`P01-P10`, `20` 60-second windows) verifying `reading_count >= 6` and MHz (never kHz) logging.
- [ ] Enforce 30-second cooldown/cache flush between `_LEG` and `_IMI` windows.
- [ ] Execute `60` Main paired sessions (`S01-S60`: `15` Stable+SingleAP, `15` Stable+MultiAP, `15` Changing+SingleAP, `15` Changing+MultiAP).
- [ ] Record any dropped/failed hardware windows honestly as `Exclusion_status = Excluded` with mandatory `exclusion_reason`.
