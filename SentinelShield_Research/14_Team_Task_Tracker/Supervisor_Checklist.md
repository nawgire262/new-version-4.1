# Project Supervisor — Review & Approval Checklist

**Status:** `Awaiting supervisor approval`

## 1. Pre-Collection Authorization Gates
- [ ] Review and approve `03_Experimental_Protocol/experimental_protocol_complete.md` (strictly isolated authorized SSIDs/BSSIDs, zero active deauth attacks against public/third-party networks).
- [ ] Designate `>= 3` physical institutional `site_id` testbed zones (single-AP & multi-AP campus/lab locations).
- [ ] Confirm independent observer / hardware controller verification arrangement (`independent_ground_truth_form.md`).

## 2. Pilot & Data Quality Gates (`P01-P10`)
- [ ] Inspect pilot QA report from `validate_experimental_dataset.py` (`reading_count >= 6`, MHz vs channel separation, zero `P`-to-`main` leakage).
- [ ] Authorize transition from pilot calibration (`P01-P10`) to main 60-pair acquisition (`S01-S60`).

## 3. Pre-Submission Scientific Sign-Off
- [ ] Verify real `evaluation.py` exit `0` run (`METRICS_WITHHELD` cleared across `>= 3` sites).
- [ ] Confirm Section XII separates offline semi-synthetic findings (`93.13%` Acc / `15.17%` Multi-AP FPR) cleanly from real held-out experimental performance.
- [ ] Sign off on target journal/conference choice (`12_Publication_Readiness/venue_recommendations.md`) and AI/author disclosures.
