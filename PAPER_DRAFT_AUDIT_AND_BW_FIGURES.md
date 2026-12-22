# SentinelShield Research Paper Audit, Missing Data & Black-and-White Figures Summary

**Framework:** SentinelShield — A Commodity-Hardware Multi-Parameter Wi-Fi Detection Framework  
**Branch:** `paper-artifact` (100% Local, Zero-Cloud Scope)  
**Generated:** 2026-12-11

---

## 1. Missing / Mismatched Reference Metadata (Verified from Source PDFs)

Direct inspection of page 1 across your PDF archive (`C:\Users\OM\Downloads\new papers`) resolved the incomplete and mismatched citations `[3]`–`[13]` in your draft:

| Ref | Issue in Draft | Exact Verified Metadata (Source PDF p. 1) |
|---|---|---|
| **[3]** | Listed `R. Banakh et al.` with incorrect title `"Multi-sensor IoT RSSI collection..."` & missing DOI | **R. Banakh** (sole author), *"Machine Learning-Based Evil Twin Attack Detection and Attacker Position Classification Using an IoT Sensor Network in Non-Urban Terrain"*, MDPI *Future Internet*, vol. 18, no. 10, art. 539, Oct. 2026, `doi: 10.3390/fi18100539` (`futureinternet-18-00539.pdf`) |
| **[4]** | Listed `R. Banakh et al.` with missing venue, year & DOI | **R. Banakh** (sole author), *"Passive RSSI monitoring as Evil Twin attack detection in Wi-Fi Networks: Limitations and Challenges"*, in *Proc. 2026 16th Int. Conf. on Advanced Computer Information Technologies (ACIT)*, p. 909, 2026, `doi: 10.1109/ACIT69831.2026.11699938` |
| **[5]** | Missing DOI | **W. Liu and P. Papadimitratos**, *"Position-based Rogue Access Point Detection"*, *IEEE EuroS&PW*, pp. 436–442, 2024, `doi: 10.1109/EuroSPW61312.2024.00055` |
| **[7]** | Placeholder `"SMART Authors"` & missing quantitative rate in Table I | **T. Sun, Q. Lu, H. Zhang, Q. Su, and X. Ge**, *"SMART: a practical and robust client-side RAP detection approach"*, *IEEE ICCCN*, 2025, `doi: 10.1109/ICCCN65249.2025.11133968` (**100%** detection in low/medium traffic; **98.33%** in high traffic across open and encrypted networks) |
| **[8]** | Missing volume, issue & article number | **A. Tareef et al.**, *PLOS ONE*, vol. 20, no. 9, art. e0331443, Sep. 2025, `doi: 10.1371/journal.pone.0331443` |
| **[9]** | Wrong first initial (`Z. Chen et al.`) & `"Verify exact author list"` note | **J. Chen, J. Zhang, R. Qian, J. Yuan, and Y. Ren**, *"An Anomaly Detection Method for Wireless Sensor Networks Based on the Improved Isolation Forest"*, MDPI *Applied Sciences*, vol. 13, no. 2, art. 702, 2023, `doi: 10.3390/app13020702` |
| **[10]** | Placeholder `"Public Wi-Fi AWID2 Evil Twin Authors"` & guessed title | **J. D. A. S. K. Nanayakkara, R. A. P. M. Perera, M. M. P. R. M. Bandara, K. Yapa, M. S. Mawjood, and D. Siriwardana**, *"Enhanced Detection of Evil Twin Attacks in Public Wi-Fi Networks Using Machine Learning Algorithms"*, *Proc. 2024 9th Int. Conf. on Information Technology Research (ICITR)*, 2024, `doi: 10.1109/ICITR64794.2024.10857762` (**99.9186%** RF accuracy over 24/153 AWID2 features) |
| **[13]** | Missing 4th author & missing 14-class AWID3 scope | **Ş. Şolpan, H. Gündüz, K. Küçük, and F. Özyurt**, *"A hybrid feature fusion approach for multiclass Wi-Fi intrusion detection using classical machine learning"*, *Int. J. Inf. Secur.*, vol. 25, art. 72, Mar. 2026, `doi: 10.1007/s10207-026-01224-2` (24 configs, 14-class AWID3 task, XGBoost > 0.98 Acc/F1) |

---

## 2. Exact System Outcomes Missing from the Draft Text & Tables

### A. Statistical Significance & 95% Cluster-Bootstrap CIs (`results/significance_tests.csv`)
Computed by `ablation_study.py` and omitted from the draft:
- **`F5 (All) + M6 (Full)` vs. `F0 (BFS < TSV)`:** `+0.1491` F1 gain (`95% CI [0.0939, 0.2052]`, paired *t* = `7.1775`, **`p = 0.001995`**, McNemar `p < 0.001`, `29` vs. `0` discordant pairs).
- **`F5 (All) + M6 (Full)` vs. `F5 (All) + M3 (IF)`:** `+0.2080` F1 gain (`95% CI [0.1561, 0.2776]`, paired *t* = `9.0400`, **`p = 0.000830`**).
- **`F5 (All) + M6 (Full)` vs. `F5 (All) + M8 (BS-iForest)`:** `+0.2818` F1 gain (`95% CI [0.2186, 0.3500]`, paired *t* = `19.8121`, **`p = 0.000038`**).
- **`F5 (All) + M6 (Full)` vs. `M2 (KNN)` / `M7 (XGBoost)`:** `+0.0232` (`p = 0.1018`) and `+0.0162` (`p = 0.2019`).

### B. Beacon-Padding Evasion Scenario (`results/ablation_metrics.csv` — New Fig. 10)
Under `Beacon_Padding_Evasion` (`pad_beacon=True`):
- **`F0 (BFS < TSV)`:** Recall drops from **92.22% → 17.78%** (`F1 = 25.01%`, `FPR = 15.71%`).
- **`F3 (A+B) + M5`:** Sustains **95.56%** recall (`F1 = 95.52%`, `FPR = 2.86%`).
- **`F4 (A+B+C) + M5`:** Sustains **100.00%** recall (`F1 = 100.00%`, `FPR = 0.00%`).
- **`SentinelShield F5 + M6 (Full)`:** Sustains **98.89%** recall (`F1 = 99.43%`, `FPR = 0.00%`).
- **`F5 + M9 (XGB+BS-iF Full)`:** Sustains **100.00%** recall (`F1 = 99.46%`, `FPR = 0.71%`).

### C. Additional Evaluated Baselines Omitted from Section V-A (`results/ablation_metrics.csv`)
- **`M12 (LightGBM)`:** `98.70%` Accuracy, `98.38%` F1, `97.32%` PR-AUC, `97.38%` MCC, `1.43%` FPR.
- **`M9 (XGB+BS-iF Full)`:** `99.57%` Accuracy, `99.46%` F1, `100.00%` PR-AUC, `99.12%` MCC, `0.71%` FPR.
- **Leave-One-Attack-Out (`ablation_metrics.csv`):** `F5 + M5 / M6` achieves **98.89% recall / 99.43% F1 / 0.00% FPR**, outperforming supervised-only `M4 (RF+KNN)` at **95.56% recall**.

### D. RFE Feature-Pruning Curve (`results/rfe_pruning_curve.csv` — New Fig. 11)
- `k=19`: `99.43%` F1, `99.10` MCC
- `k=15`, `12`, `9`, `6`, `4`: **100.00% F1 / 100.00 MCC** (down to `k=4`: `temporal_rssi_drift`, `deauth_count`, `seq_delta`, `bfs`)
- `k=2` (`deauth_count`, `seq_delta`): `98.95%` F1, `98.28` MCC

### E. Missing Timing, Heap, XAI, and Temporal MTTD Details
- **`results/latency_footprint.csv` (`VERIFIED_REAL`):**
  - `10 APs`: `p50 = 88.23 / 89.11 ms`, `p99 = 93.05 / 93.31 ms`, loaded RAM `1.28 / 1.25 MB`.
  - `50 APs`: `p50 = 105.90 / 105.48 ms`, `p99 = 108.54 / 108.36 ms`, loaded RAM `1.30 / 1.25 MB`.
  - `120 APs`: `p50 = 137.27 / 135.51 ms`, `p99 = 150.93 / 140.60 ms`, loaded RAM `1.37 / 1.35 MB` (`cpu_pct = 97.96%–100%`, core models `1.8776 MB`, total artifacts `1.8792 MB`).
- **`results/xai_correlation_audit.csv`:** Evaluated on `n=30` samples × `5` features (`shap_backend = exact_permutation_shapley`), `local_occlusion` latency = **`33.42 ms`** vs. exact permutation Shapley **`41.55 ms/sample` (`1246.54 ms` total)**; `spearman_rank_corr_mean = 0.9492 ± 0.0954`, `treeshap_verified_lt_2s = False`.
- **`results/temporal_window_sweep.csv`:** Mean-Time-to-Detect (`mttd_seconds`) at `w=3`: `29.21 s` (`5s`), `38.12 s` (`15s`), `60.25 s` (`30s`), `120.00 s` (`60s`), vs. `w=1` baseline FPR (`20.0%–23.3%`).
- **Table II Precision Clarification (`results/selftest/cv_per_fold.csv`):** Table II reports **pooled counts** (`N=240`, Hybrid `FPR = 1/168 = 0.60%`, `F1 = 97.2%`; iForest pooled `F1 = 76.6%`), while Fig. 3B plots **macro fold-averaged** scores across 2 seeds × 3 folds (Hybrid `F1 = 97.1%`, iForest `F1 = 70.6%`).

---

## 3. Structural & Pre-Submission Fixes Needed in Draft
1. **Sequential Figure Numbering:** In Section V-A, **Fig. 7** (`fig07_confusion_matrices`) was inserted right after Fig. 3 (before Figs. 4, 5, and 6). Renumber figures strictly sequentially in order of first mention.
2. **Editorial Notes Cleanup:** Remove the `"Pre-Compile Action Items"` block at the bottom of your draft before Overleaf/IEEEtran export.
3. **Real Multi-Site + AWID3 Gate (`BLOCKED_ON_HUMAN_CAPTURE`):** `data/processed/clean_wifi_dataset.csv` currently has `0` data rows (`evaluation.py` exits `2`: `METRICS_WITHHELD`) and `AWID3_DIR` is unset (no raw AWID3 CSVs on disk). Once real field captures across ≥ 3 `site_id`s and public AWID3 extracts are supplied, run:
   ```powershell
   $env:AWID3_DIR = "C:\path\to\awid3_csvs"
   python validate_awid3.py --data-dir "$env:AWID3_DIR" --out results/awid3_validation.csv
   python split_research_dataset.py
   python evaluation.py
   python ablation_study.py --real-dataset data/processed/clean_wifi_dataset.csv
   python generate_paper_figures.py
   ```

---

## 4. Generated Black & White IEEE Figures (`results/paper_figures_bw/`)

All 11 publication figures (`fig01`–`fig11`) were generated in monochrome print style (grayscale + bar hatch patterns + hollow/filled markers + `Greys` confusion matrix) via `python generate_paper_figures.py` (exit code `0`) and verified against `tests/test_paper_hygiene.py` (`OK`):

- **Manifest:** `results/paper_figures_bw/figure_manifest.json`
- `fig01_architecture` (`VERIFIED_REAL`): `results/paper_figures_bw/fig01_architecture.png` / `.pdf`
- `fig02_workflow_flowchart` (`VERIFIED_REAL`): `results/paper_figures_bw/fig02_workflow_flowchart.png` / `.pdf`
- `fig03_model_comparison_bar` (`PRELIMINARY_SELFTEST`): `results/paper_figures_bw/fig03_model_comparison_bar.png` / `.pdf`
- `fig04_ablation_zeroday_bar` (`PRELIMINARY_SELFTEST`): `results/paper_figures_bw/fig04_ablation_zeroday_bar.png` / `.pdf`
- `fig05_noise_fpr_twoline` (`PRELIMINARY_SELFTEST`): `results/paper_figures_bw/fig05_noise_fpr_twoline.png` / `.pdf`
- `fig06_scan_latency_twoline` (`VERIFIED_REAL`): `results/paper_figures_bw/fig06_scan_latency_twoline.png` / `.pdf`
- `fig07_confusion_matrices` (`PRELIMINARY_SELFTEST`): `results/paper_figures_bw/fig07_confusion_matrices.png` / `.pdf`
- `fig08_xai_importance_bar` (`PRELIMINARY_SELFTEST`): `results/paper_figures_bw/fig08_xai_importance_bar.png` / `.pdf`
- `fig09_window_imbalance_twoline` (`PRELIMINARY_SELFTEST`): `results/paper_figures_bw/fig09_window_imbalance_twoline.png` / `.pdf`
- `fig10_beacon_padding_evasion` (`PRELIMINARY_SELFTEST`, **New**): `results/paper_figures_bw/fig10_beacon_padding_evasion.png` / `.pdf`
- `fig11_rfe_pruning_twoline` (`PRELIMINARY_SELFTEST`, **New**): `results/paper_figures_bw/fig11_rfe_pruning_twoline.png` / `.pdf`
