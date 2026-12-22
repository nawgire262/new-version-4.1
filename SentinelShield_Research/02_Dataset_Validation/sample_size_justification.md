# Sample Size Justification Procedure (60 Paired Sessions / 120 Windows)

**Study Status:** `Awaiting experimental data` / `Awaiting supervisor approval`

## 1. Design Structure
Following Section IX of `SentinelShield_IEEE_Manuscript.pdf` and `SentinelShield_15_Day_Plan.pdf`:
- **Pilot Calibration Phase:** `10` paired pilot sessions (`P01-P10`, `20` 60-second windows) isolated strictly from main evaluation.
- **Main Paired Factorial Matrix:** `60` paired sessions (`S01-S60`, `120` 60-second windows) split evenly across two orthogonal physical factors:
  - `Stable + SingleAP`: `15` pairs (`30` windows)
  - `Stable + MultiAP`: `15` pairs (`30` windows)
  - `Changing + SingleAP`: `15` pairs (`30` windows)
  - `Changing + MultiAP`: `15` pairs (`30` windows)
- Totals: `30` Stable vs `30` Changing sessions; `30` Single-AP vs `30` Multi-AP sessions (`15` pairs per factorial cell).

## 2. Statistical Power & Precision Rationale
1. **Primary Paired Sensitivity Comparison (McNemar Exact Test on Paired Sessions):**
   - For the primary paired design comparing **Arm A** (signal-strength baseline `RF1_Signal`) vs **Arm B** (proposed multi-parameter detector `RF5`/`Stack5`) on the `60` matched Imitation (`_IMI`) windows (where each session forms a matched pair under identical physical RF topology):
   - Treating 60 paired Imitation observations with ~12–15% expected discordant prediction rate (`p_10 - p_01`), a two-sided exact binomial/McNemar test at `alpha = 0.05` provides sufficient sensitivity to detect a ~15-percentage-point recall improvement (~80% statistical power when discordant direction strongly favors Arm B, as observed in our semi-synthetic `RF1` vs `RF5` gap of `80.89%` -> `92.22%`).
2. **Subgroup Precision for Multi-AP False-Positive Rate (`n = 30` Paired Multi-AP Legitimate Windows):**
   - With `30` independent Legitimate Multi-AP windows (`15` Stable + `15` Changing), an observed Multi-AP FPR of `10%` (`3/30`) yields an exact Clopper-Pearson 95% binomial CI of `[2.1%, 26.5%]`; if controlled to `<= 1/30` (`3.3%`), upper 95% confidence bound tightens below `17.2%`.
3. **Subgroup Balance Across `SingleAP` vs `MultiAP`:**
   - Unlike the existing 230-row semi-synthetic artifact (where `100%` of `Fake` records sit in `MultiAP`), pairing equal `SingleAP` and `MultiAP` counts (`30` each) across both `Legitimate` and `Imitation` windows eliminates structural `AP_Count` class leakage by experimental design.
4. **Effective Sample Size Under Session Grouping:**
   - Because each 60-second window contains `>= 6` readings summarized to one window observation (`120` total observations from `60` physical sessions), `split_experimental_sessions.py` groups by connected `(session_id, bssid)` components so effective degrees of freedom are never artificially inflated by raw frame replication.
