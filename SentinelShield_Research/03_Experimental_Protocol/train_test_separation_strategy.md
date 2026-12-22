# Training, Validation, and Testing Separation Strategy (Zero-Leakage Guarantee)

To ensure publishable statistical validity and eliminate leakage present in naive row-level cross-validation:

1. **Pilot Exclusion Gate:** `P01-P10` sessions (`study_phase == 'pilot'`) are physically isolated and barred from entering `main_session_disjoint_folds.csv` via `split_experimental_sessions.py`.
2. **Connected-Component Group Splits (`(session_id, bssid)`):**
   - Paired `_LEG` and `_IMI` windows sharing a `session_id` stay together in the same fold.
   - Any repeated physical BSSID appearing across sessions is merged via Union-Find (`build_connected_groups`) into one inseparable group component before running `StratifiedGroupKFold`.
   - Runtime assertions verify `tr_sessions.isdisjoint(te_sessions)` and `tr_bssids.isdisjoint(te_bssids)` on every fold.
3. **Strict In-Fold Preprocessing & Resampling:**
   - `OrdinalEncoder` / `LabelEncoder` mappings, `StandardScaler` means/variances, K-Means SMOTE synthetic oversampling, and `IsolationForest` normal-only fitting execute **strictly inside each outer/inner training partition**.
4. **Validation Threshold Selection vs. Held-Out Test Reporting:**
   - Target `<= 5%` FPR probability cutoffs are calibrated solely on training/inner-validation folds; final test predictions use those locked thresholds once per outer fold without post-hoc test feedback.
5. **No Statistical Double-Counting:**
   - Ten seeded splits (`seeds 42..51`) over the same 230-row semi-synthetic cohort measure **partition stability** (`errors min..max`), NEVER 10 independent physical replications (`230 * 10 = 2300` sample inflation is strictly forbidden).
