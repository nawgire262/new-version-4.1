# SentinelShield Phase 1 Project Verification Report

**Project:** SentinelShield: A Commodity-Hardware Multi-Parameter Wi-Fi Detection Framework for Rogue Access Point and Evil Twin Attacks  
**Repository Snapshot:** `SentinelShield-WiFi-Threat-Detection-Latest/SentinelShield-WiFi-Threat-Detection` (branch `paper-artifact`)  
**Audit Classification:** Static Code Verification + Offline Semi-Synthetic Benchmark Reproduction (`Status: Field validation awaiting experimental data`)

---

## 1. Executive Summary
A full source-to-claim verification audit was conducted across the SentinelShield codebase (`19` core Python modules, `41` supporting Python scripts, `18` test files) and existing project documentation (`SentinelShield_IEEE_Manuscript.pdf`, `SentinelShield_15_Day_Plan.pdf`, `AUDIT_REPORT.md`, `HYBRID_PIPELINE_VALIDATION.md`, `RESEARCH_GROUND_TRUTH_PROTOCOL.md`, `THESIS_TERMINOLOGY.md`).

Key conclusions:
1. **Production Architecture (100% Local, Zero-Cloud):** The `paper-artifact` branch cleanly enforces a 100% client-side, local **Multi-Parameter Wi-Fi Detection Framework** using commodity WLAN adapter scans, persistent SQLite/JSON baseline tracking (`WiFiFingerprintStore`), temporal sliding-window tracking (`TemporalAnalyzer`), hybrid ML inference (`ExistingModelEvidence`, `ml_ensemble.py`), heuristic + ML score fusion (`EvidenceFusion`), adaptive thresholds (`adaptive_thresholds.py`), and local occlusion XAI (`xai_explain.py`).
2. **Exact Offline Benchmark Reproduction:** The 230-row semi-synthetic benchmark (`140` presumed `Legit` records from `training_dataset.csv` covering `82` single-AP and `58` multi-AP entries, paired with `90` generated `Fake` records across `80` unique SSIDs) reproduces manuscript Tables I–II bit-for-bit across all 10 `StratifiedGroupKFold` partitions (`seeds 42..51`): `RF1_Signal` `83.22%` Acc (`15.29%` Overall FPR, `7.07%` Multi-AP FPR), `RF5` `93.13%` Acc (`6.29%` Overall FPR, `15.17%` Multi-AP FPR), and `Stack5` `93.09%` Acc (`6.79%` Overall FPR, `15.86%` Multi-AP FPR).
3. **Critical Ground-Truth Gap:** `data/processed/clean_wifi_dataset.csv` currently contains `0` populated data rows, and `training_dataset.csv` contains `0` independently captured `Fake` rows and `0` `site_id` labels (`evaluation.py` correctly fails closed with `METRICS_WITHHELD`). Therefore, **zero real-world field detection claims can be published until physical paired sessions (`P01-P10`, `S01-S60`) are recorded and independently verified**.
4. **Live Fusion vs. Offline 21-Feature Divergence:** `EvidenceFusion` applies `weights['ml'] = 0.03` in `runtime_config.py`. On held-out unseen SSIDs lacking pre-enrolled baselines, `Client5_Fusion` scores `0.00%` recall (`0.00%` FPR), whereas offline `Fusion21` (`0.72*p + 0.28*r` over 21 generated simulator attributes) reaches `100.00%` Acc — proving `Fusion21` is an offline simulator artifact rather than the live 5-input client scorer.

---

## 2. Implemented, Partially Implemented, and Missing Features

| Component / Module | Status | Implementation Evidence | Verification Notes |
|---|---|---|---|
| `fast_wifi_scanner.py` / `scan_controller.py` | **Implemented (Static + Partial Hardware Check)** | Multi-mode scan controller (`Fast`, `Balanced`, `Deep`), Windows WLAN / Linux fallback | Full physical field campaign across 3+ sites pending |
| `ml_ensemble.py` / `ensemble_contract.py` | **Implemented & Offline Verified** | 5-feature contract (`RSSI`, `Channel`, `Security`, `AP_Count`, `Signal_Variance`) + RF + KNN + Isolation Forest -> LR stack | In-fold KMeans-SMOTE (`[19]`) + Legit-only IF (`[16]`) reproduced |
| `evidence_fusion.py` / `runtime_config.py` | **Implemented (Threshold Mismatch Identified)** | Combines fingerprint, temporal, ML (`0.03`), density, and context scores | Without prior baseline enrollment, unseen APs cannot reach `medium=30.0` via ML alone |
| `adaptive_thresholds.py` | **Implemented (Partially Benchmarked)** | MAD-based adaptive risk boundaries (`T = median + k*MAD`) | Threshold stability on multi-site field data pending |
| `temporal_analyzer.py` | **Implemented** | Sliding window RSSI mean, standard deviation, jump threshold | Window sensitivity requires paired `Changing` vs `Stable` lab captures |
| `xai_explain.py` | **Implemented (Honest Local Occlusion)** | Uses `local_occlusion` against `explanation_baseline.pkl` + RF `feature_importances_` | Distinct from offline `TreeSHAP`; Spearman correlation verified offline only |
| `evaluation.py` | **Implemented (Fail-Closed Verified)** | Outputs `METRICS_WITHHELD` when real `Fake` or `<3` sites are missing | Correctly blocks premature publication claims |
| Live Multi-Site Paired Dataset (`S01-S60`) | **Awaiting Experimental Data** | `data/processed/clean_wifi_dataset.csv` has 0 rows | Requires physical collection by team + independent verifier |

---

## 3. Model Architecture, Input Features, and Decision Logic
- **Production 5-Feature ML Contract (`ensemble_contract.py`):**
  1. `RSSI` (dBm numeric)
  2. `Channel` (802.11 integer channel; separated from frequency MHz/kHz)
  3. `Security` (encoded suite: Open/WEP/WPA/WPA2/WPA3)
  4. `AP_Count` (distinct BSSIDs observed sharing an SSID)
  5. `Signal_Variance` (temporal RSSI variance proxy)
- **Ensemble Topology:** Base learners (`RandomForestClassifier`, `KNeighborsClassifier`, `IsolationForest` trained strictly on non-SMOTEd `Legit` records) feed a calibrated `LogisticRegression` meta-learner (`Stack5`).
- **Pre-Conditioned Data Pipeline Leakage Checks:** Within `13_Reproducibility_Package/run_experimental_benchmark.py`, grouping is enforced via `StratifiedGroupKFold(groups=SSID)`, and scaling, encoding, K-Means SMOTE oversampling, and Isolation Forest fitting run strictly inside each training fold.

---

## 4. Discrepancies Between Manuscript Claims and Implementation Evidence
1. **Runtime Environment Skew:** `model_card.json` records `scikit-learn 1.9.1`, whereas the inspected workstation Python 3.14 environment runs `scikit-learn 1.9.0`. Serialization/deserialization compatibility must be pinned cleanly in `environment_and_seed_manifest.json`.
2. **Citation Tracking Gaps:** Originally cited artifacts `predictions.csv`, `sensitivity.csv`, and `reference_map.csv` from `SentinelShield_15_Day_Plan.pdf` p. 6 did not exist in the repo snapshot and have now been cleanly generated inside `SentinelShield_Research/05_Model_Evaluation/` and `11_Reference_Verification/`.
3. **Reference `[4]` Crossref Gap:** `10.3745/JIPS.03.0137` (`Seo et al., 2020`) returns HTTP failure in automated Crossref API queries because KIPS JIPS did not register this record in Crossref; it was directly verified against local source PDF `journal_jips_16-3_1832757858.pdf` p. 1.
4. **Terminology Enforcement:** Strict adherence to **Multi-Parameter Wi-Fi Detection Framework** is verified across all newly authored research deliverables.
