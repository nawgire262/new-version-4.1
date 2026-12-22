# SentinelShield Authorized Experimental Protocol (Section IX Alignment)

**Protocol Status:** `Awaiting experimental data` & `Awaiting supervisor approval`  
**Scope:** Authorized campus/laboratory passive 802.11 monitoring using SentinelShield Multi-Parameter Wi-Fi Detection Framework (`paper-artifact` branch).

---

## 1. Ethical & Authorization Safeguards
1. All test impersonation (`Imitation`) transmissions MUST be restricted to dedicated isolated testbed SSIDs/BSSIDs owned by the institution inside authorized lab chambers/rooms (`>= 3` `site_id` locations) under written supervisor sign-off.
2. Zero active deauthentication floods or denial-of-service transmissions targeting third-party/public SSIDs are permitted.
3. No payload capture or packet decryption is performed; only broadcast IEEE 802.11 management metadata (`RSSI`, `channel_num`, `frequency_mhz`, `security_mode`, `bssid`, `ssid`) is logged locally.

## 2. Provisional Target Matrix (Matched 60-Pair / 120-Window Design)
| Requirement | Target Count | Notes |
|---|---|---|
| Pilot Calibration Sessions (`P01-P10`) | `10` pairs (`20` windows) | Hardware/SOP tuning only; **excluded** from main evaluation |
| Main Paired Sessions (`S01-S60`) | `60` pairs (`120` windows) | `2` non-overlapping 60s windows per session (`_LEG`, `_IMI`) |
| `Stable` Signal Condition Sessions | `30` pairs (`60` windows) | Stationary AP & receiver geometry (`15` Single-AP, `15` Multi-AP) |
| `Changing` Signal Condition Sessions | `30` pairs (`60` windows) | Controlled pedestrian walking/attenuation (`15` Single-AP, `15` Multi-AP) |
| `SingleAP` Topology Sessions | `30` pairs (`60` windows) | One legitimate baseline BSSID for the target SSID |
| `MultiAP` Topology Sessions | `30` pairs (`60` windows) | Two or more authorized enterprise/campus BSSIDs sharing SSID |
| Observation Window Duration | `60` seconds / window | Minimum `>= 6` passive readings per window |

## 3. Standardized Session Execution Workflow
1. **Pre-Freeze Baseline (`prior_allowlist`):** Before each session starts, record authorized legimate BSSID(s), channel(s), and security suite in `prior_allowlist` (`1` = matches pre-enrolled institutional list, `0` = unlisted/spoofed). Freeze allowlist before scanning begins.
2. **Legitimate Window (`<SID>_LEG`, 60s):** Power ON only authorized AP(s); capture passive observations via commodity WLAN adapter; verify `reading_count >= 6`.
3. **Cooldown & Isolation Check (30s):** Flush transient UI buffers; confirm zero residual beacon cache contamination.
4. **Imitation Window (`<SID>_IMI`, 60s):** Enable authorized isolated Evil Twin test AP matching target test SSID (varying BSSID/security/channel/power profile per cell schedule); execute passive scan for 60s.
5. **Independent Verification Sign-Off:** Second team member / independent logger countersigns `independent_verifier_id` against ground truth in `independent_ground_truth_form.md`.
6. **Automated QA Gate:** Run `python 02_Dataset_Validation/validate_experimental_dataset.py <csv_path> --min-sites 3` and verify exit code `0`.

## 4. Primary Pre-Specified Hypothesis & Threshold Rule
- **Primary Paired Comparison:** Arm A (`RF1_Signal` signal-strength baseline) vs Arm B (`RF5` / `Stack5` multi-parameter detector) evaluated identically on connected `(session_id, bssid)` disjoint outer folds (`split_experimental_sessions.py`).
- **Validation Threshold Policy:** Decision thresholds are calibrated strictly inside inner training/validation splits to target `<= 5.0%` validation FPR, and actual realized held-out test FPR (overall, Single-AP, and Multi-AP) is reported without post-hoc test tuning.
