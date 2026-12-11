"""Phase 2-5 unit & integration tests for GroupKFold, Downgrade MAD, BS-iForest/LOF, Temporal Sweep, and XAI audit."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import ablation_study as ab
from adaptive_thresholds import mad_threshold, management_frame_entropy
from anomaly_detector import BoxPlotIsolationForest, HybridIForestLOF
from ml_ensemble import HybridEnsembleDetector
from scapy_capture import normalize_frame_length
from temporal_analyzer import evaluate_consecutive_window_alarm, run_temporal_window_sweep
from threat_analyzer import AdvancedThreatAnalyzer
from xai_explain import audit_occlusion_vs_treeshap


class Phase3And4Tests(unittest.TestCase):
    def test_groupkfold_zero_session_or_bssid_leakage(self):
        df = ab.build_ablation_dataset(seed=42)
        groups = ab.get_cv_groups(df)
        splits = ab.make_group_cv_splits(df, n_splits=5)
        self.assertGreaterEqual(len(splits), 2)
        for tr_idx, te_idx in splits:
            self.assertTrue(set(groups[tr_idx]).isdisjoint(set(groups[te_idx])))

    def test_wpa3_downgrade_mad_entropy_and_frame_norm(self):
        # Frame normalization across encryption overheads
        self.assertEqual(normalize_frame_length(120, "OPEN", is_encrypted=False), 120.0)
        self.assertEqual(normalize_frame_length(120, "WEP", is_encrypted=True), 112.0)
        self.assertEqual(normalize_frame_length(120, "TKIP", is_encrypted=True), 100.0)
        self.assertEqual(normalize_frame_length(120, "CCMP", is_encrypted=True), 104.0)

        # MAD threshold & management-frame entropy
        mad = mad_threshold([10.0, 11.0, 10.5, 10.2, 11.5], k=3.0)
        self.assertGreater(mad["threshold"], mad["median"])
        ent = management_frame_entropy(["WPA3", "WPA2", "OPEN", "WEP"])
        self.assertAlmostEqual(ent, 2.0, places=3)

        # RSN downgrade detection
        analyzer = AdvancedThreatAnalyzer()
        sc, reasons, meta = analyzer.analyze_wpa3_downgrade_and_rsn(
            security_mode="WPA2",
            baseline_security="WPA3",
            rsn_sae_present=False,
            rsn_wpa2_present=True,
            rsn_sequence=["WPA3", "WPA2", "OPEN", "WPA"],
            mad_values=[10.0, 10.5, 11.0, 10.2],
            observed_val=28.0,
        )
        self.assertGreaterEqual(sc, 70)
        self.assertTrue(any("WPA3" in r for r in reasons))
        self.assertIsNotNone(meta["mad"])

    def test_bs_iforest_and_iforest_lof_and_ensemble_modes(self):
        rng = np.random.default_rng(7)
        X_legit = rng.normal(0.0, 1.0, size=(50, 5))
        # Inject an extreme outlier inside Legit that BS-iForest should ignore
        X_legit[0] = 25.0
        bs = BoxPlotIsolationForest(n_estimators=50, random_state=7).fit(X_legit)
        hyb = HybridIForestLOF(n_estimators=50, n_neighbors=10, random_state=7).fit(X_legit)
        X_atk = rng.normal(6.0, 1.0, size=(10, 5))
        self.assertLess(float(np.mean(bs.decision_function(X_atk))), float(np.mean(bs.decision_function(X_legit[1:]))))
        self.assertLess(float(np.mean(hyb.decision_function(X_atk))), float(np.mean(hyb.decision_function(X_legit[1:]))))

        rows = []
        for i in range(25):
            rows.append({"RSSI": -68.0 + (i % 4), "Channel": 5180, "Security": "WPA2", "AP_Count": 3, "Signal_Var": 1.5, "Label": "Legit"})
            rows.append({"RSSI": -35.0 - (i % 3), "Channel": 2437, "Security": "OPEN", "AP_Count": 1, "Signal_Var": 18.0, "Label": "Fake"})
        df = pd.DataFrame(rows)
        for mode in ("bs_iforest", "iforest_lof"):
            det = HybridEnsembleDetector(n_estimators=25, random_state=42, isolation_mode=mode)
            self.assertTrue(det.train_frame(df, compute_importance=False))
            probs = det.predict_frame(df.iloc[:4])
            self.assertEqual(len(probs), 4)

    def test_temporal_window_sweep_and_xai_correlation(self):
        samples_atk = [(t * 2.5, -55.0 + (12.0 if t % 2 == 0 else -12.0)) for t in range(15)]
        flagged, t_det = evaluate_consecutive_window_alarm(samples_atk, window_seconds=15.0, min_consecutive_windows=2)
        self.assertTrue(flagged)
        self.assertIsNotNone(t_det)

        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "temp.csv"
            png_p = Path(td) / "temp.png"
            sw = run_temporal_window_sweep(out_csv=csv_p, out_plot=png_p, seed=42)
            self.assertEqual(len(sw), 12)  # 4 windows x 3 w
            self.assertTrue(csv_p.is_file())
            self.assertTrue(png_p.is_file())

            xai_csv = Path(td) / "xai.csv"
            audit = audit_occlusion_vs_treeshap(out_csv=xai_csv, seed=42)
            self.assertTrue(xai_csv.is_file())
            self.assertGreaterEqual(audit["top5_agreement"], 0.8)
            self.assertGreater(audit["spearman_rank_corr_mean"], 0.5)


if __name__ == "__main__":
    unittest.main()
