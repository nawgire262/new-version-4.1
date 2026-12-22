# SentinelShield Dataset Quality Assessment (Phase 1 & Phase 2)

**Field Data Status:** `Awaiting experimental data` (0 recorded field sessions in `data/processed/clean_wifi_dataset.csv`)  
**Existing Benchmark Status:** Audited 230-row semi-synthetic artifact (`140` presumed `Legit` + `90` generated `Fake`, `80` unique SSIDs)

---

## 1. Current Repository Data Inventory
1. **`data/processed/clean_wifi_dataset.csv`:** Present with header schema only (`0` data rows). Triggers fail-closed `METRICS_WITHHELD` in `evaluation.py`.
2. **`training_dataset.csv`:** Contains `151` total rows, yielding `140` presumed `Legit` captures (`82` Single-AP with `AP_Count == 1`, `58` Multi-AP with `AP_Count >= 2`), `0` independently verified hardware `Fake` AP rows, and `0` `site_id` tags.
3. **Semi-Synthetic Benchmark (`230` rows):** Constructed from `140` real `Legit` baselines combined with `90` simulated `Fake` attacks (`attack_simulator.py`).

## 2. Structural Biases & Leakage Risks Identified
- **AP_Count Structural Confounding (`ISS-02`):** In the 230-row benchmark, `100.0%` (`90/90`) of generated `Fake` rows possess `AP_Count >= 2`, whereas `58.57%` (`82/140`) of `Legit` rows have `AP_Count == 1`. Consequently, `RF4C_PlusAPCount` and `RF5` assign `0.3129` Gini importance to `AP_Count` (`KS = 0.5857`, `p = 5.5e-18`), compressing Single-AP FPR to `0.00%` while elevating Multi-AP FPR to `15.17%` (`RF5`) and `15.86%` (`Stack5`) vs `7.07%` for `RF1_Signal`.
- **Frequency Unit Hygiene Risk:** Raw OS / driver scans sometimes emit radio frequency in kHz (e.g., `2412000`) vs MHz (`2412`) or conflate it with 802.11 channel indices (`1..165`). `dataset_schema_dictionary.csv` and `validate_experimental_dataset.py` mandate strict separation of `channel_num` (int) and `frequency_mhz` (`[2400, 7125]`), rejecting kHz leakage (`> 10000`).
- **Session vs. Observation Grouping:** Repeated beacons or 5s windows from the same session (`session_id`) or hardware radio (`bssid`) are autocorrelated. Random row-level CV leaks target signal identity across folds; therefore, `split_experimental_sessions.py` enforces connected `(session_id, bssid)` grouping via `StratifiedGroupKFold`.
- **Pilot vs. Main Isolation:** Pilot runs (`P01-P10`) calibrate hardware/SOP timing and MUST never enter the main 60-pair (`S01-S60`) validation or held-out test partitions.

## 3. Fail-Closed Automated Enforcement
Running `validate_experimental_dataset.py` against `03_Experimental_Protocol/main_60_pair_collection_template.csv` immediately verifies schema compliance and fails closed with `AWAITING_EXPERIMENTAL_DATA` (exit code `1`) until verified paired physical captures (`>= 6` readings per 60s window, independent verifier ID, `>= 3` `site_id`s) are entered.
