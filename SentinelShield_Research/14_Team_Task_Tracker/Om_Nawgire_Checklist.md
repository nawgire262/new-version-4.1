# Om Nawgire — Task Checklist (ML Pipeline, Statistical Validation & Manuscript Lead)

## Completed Automated & Offline Tasks
- [x] Verify `paper-artifact` zero-cloud repository hygiene (`tests/test_paper_hygiene.py`).
- [x] Build & run `13_Reproducibility_Package/run_experimental_benchmark.py` (all 14 models x 10 `StratifiedGroupKFold` seeds `42..51`).
- [x] Verify Multi-AP false-positive root cause (`AP_Count` gini `0.3129`, `KS=0.5857`, crossover `q=55.3%`, McNemar `p=1.0` vs `RF5`).
- [x] Package standalone `validate_experimental_dataset.py` and `split_experimental_sessions.py`.
- [x] Assemble 20-section revised manuscript (`.tex`, `.docx`, `.pdf`) with separate reporting of semi-synthetic vs pending results.

## Pending Human & Physical Execution Gates (`Awaiting experimental data`)
- [ ] Pin `scikit-learn` runtime consistently (`1.9.0` vs `model_card.json` `1.9.1`) across team laptops before pilot start.
- [ ] Freeze `prior_allowlist` baseline JSON before every paired capture session (`P01-P10`, `S01-S60`).
- [ ] Run `validate_experimental_dataset.py` and `evaluation.py` once `S01-S60` CSV is populated across `>= 3` sites (confirm exit `0`).
- [ ] Execute `split_experimental_sessions.py` and re-evaluate **Arm A (`RF1_Signal`) vs Arm B (`RF5`/`Stack5`)** on real paired folds.
- [ ] Populate Section XII-B of `SentinelShield_Revised_IEEE.tex` strictly from real verified outputs before submission.
