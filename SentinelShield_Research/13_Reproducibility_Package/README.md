# SentinelShield Research Reproducibility Package (`13_Reproducibility_Package`)

This directory contains the deterministic scripts needed to regenerate every offline benchmark table, statistical test, figure, bibliography check, experimental QA validator, and revised manuscript artifact inside `SentinelShield_Research/`.

## 1. Execution Order (1-Command Reproduction)
Run from the workspace root (`SentinelShield-WiFi-Threat-Detection-Latest/`):

```powershell
& "C:\Program Files\Python314\python.exe" .\SentinelShield_Research\13_Reproducibility_Package\run_experimental_benchmark.py
& "C:\Program Files\Python314\python.exe" .\SentinelShield_Research\13_Reproducibility_Package\build_figures_and_refs.py
& "C:\Program Files\Python314\python.exe" .\SentinelShield_Research\13_Reproducibility_Package\build_manuscript_and_reports.py
```

## 2. Fail-Closed Field Data Gate Verification
Before accepting any physical captures (`P01-P10` or `S01-S60`):

```powershell
& "C:\Program Files\Python314\python.exe" .\SentinelShield_Research\02_Dataset_Validation\validate_experimental_dataset.py .\SentinelShield_Research\03_Experimental_Protocol\main_60_pair_collection_template.csv --min-sites 3
```

- When unpopulated, this MUST exit non-zero (`1`) with status `AWAITING_EXPERIMENTAL_DATA`.
- Once verified multi-site sessions (`>= 6` passive readings/60s, MHz units, independent verifier IDs, `>= 3` sites) populate the CSV and pass with exit `0`, run:

```powershell
& "C:\Program Files\Python314\python.exe" .\SentinelShield_Research\03_Experimental_Protocol\split_experimental_sessions.py <verified_main_csv> --out-dir .\SentinelShield_Research\03_Experimental_Protocol\
```

## 3. Environment & Seed Manifest
Full dependency pins (`Python 3.14`, `scikit-learn 1.9.0` runtime vs `model_card.json` `1.9.1`, `seeds 42..51`) are logged inside `07_Statistical_Analysis/environment_and_seed_manifest.json`.
