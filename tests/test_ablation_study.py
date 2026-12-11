"""Unit and leakage-safety tests for SentinelShield BFS extraction and ablation study."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import ablation_study as ab
from attack_simulator import AttackSimulator
from layer2_monitor import extract_beacon_frame_size as l2_extract_bfs
from scapy_capture import compute_sequence_delta, extract_beacon_frame_size, extract_beacon_metadata
from threat_analyzer import AdvancedThreatAnalyzer
import evaluation as ev
import validate_awid3 as va


class BFSAndSimulatorTests(unittest.TestCase):
    def test_scapy_beacon_frame_size_extraction(self):
        from scapy.all import Dot11, Dot11Beacon, Dot11Elt, RadioTap

        dot11_small = (
            Dot11(type=0, subtype=8, addr1="ff:ff:ff:ff:ff:ff", addr2="de:ad:be:ef:00:01", addr3="de:ad:be:ef:00:01")
            / Dot11Beacon(beacon_interval=100, cap="ESS")
            / Dot11Elt(ID="SSID", info="Campus_WiFi")
            / Dot11Elt(ID="Rates", info=b"\x82\x84\x8b\x96")
        )
        pkt_small = RadioTap() / dot11_small
        bfs_small = extract_beacon_frame_size(pkt_small)
        self.assertEqual(bfs_small, len(bytes(dot11_small)))
        self.assertEqual(l2_extract_bfs(pkt_small), bfs_small)

        meta = extract_beacon_metadata(pkt_small)
        self.assertEqual(meta["beacon_interval"], 100)
        self.assertEqual(meta["supported_rates_count"], 4)

        # Vendor IE padding simulates pad_beacon=True inflating frame size
        pkt_padded = pkt_small / Dot11Elt(ID=221, info=b"\x00\x50\xf2\x01" + b"\x00" * 160)
        bfs_padded = extract_beacon_frame_size(pkt_padded)
        self.assertGreater(bfs_padded, bfs_small + 150)

    def test_threat_analyzer_bfs_vector(self):
        analyzer = AdvancedThreatAnalyzer(bfs_tsv=150)
        base_net = {
            "ssid": "CorpNet",
            "bssid": "00:1A:2B:3C:4D:5E",
            "rssi": -55,
            "channel": 6,
            "security": "WPA2",
            "rssi_history": [-55, -56, -54],
            "bssid_list": ["00:1A:2B:3C:4D:5E"],
            "signal_strengths": [-55],
        }
        res_without = analyzer.calculate_overall_threat(base_net)
        self.assertNotIn("beacon_frame_size", res_without["vectors"])

        res_small = analyzer.calculate_overall_threat({**base_net, "bfs": 84})
        self.assertIn("beacon_frame_size", res_small["vectors"])
        self.assertGreater(res_small["total_threat_score"], res_without["total_threat_score"])

        res_large = analyzer.calculate_overall_threat({**base_net, "bfs": 260})
        self.assertEqual(res_large["vectors"]["beacon_frame_size"]["score"], 0)

    def test_attack_simulator_default_and_padded_bfs(self):
        sim = AttackSimulator()
        baseline = pd.DataFrame([
            {
                "SSID": "Campus_Secure_WiFi",
                "BSSID": "AC:86:74:11:22:33",
                "RSSI": -64.0,
                "Channel": 6,
                "Security": "WPA2-PSK",
                "AP_Count": 1,
                "BFS": 258,
            }
        ])
        unpadded = sim.generate_attack_scan("evil_twin_signal_boost", baseline, "Campus_Secure_WiFi", pad_beacon=False)
        rogue_unpadded = unpadded.iloc[0]
        self.assertLess(int(rogue_unpadded["BFS"]), 110)
        self.assertFalse(bool(rogue_unpadded["BFS_Padded"]))

        padded = sim.generate_attack_scan("evil_twin_signal_boost", baseline, "Campus_Secure_WiFi", pad_beacon=True)
        rogue_padded = padded.iloc[0]
        self.assertGreaterEqual(int(rogue_padded["BFS"]), 240)
        self.assertTrue(bool(rogue_padded["BFS_Padded"]))

    def test_wpa3_transition_downgrade_and_sequence_delta(self):
        # Sequence-number gap helper with 12-bit wrap-around
        self.assertEqual(compute_sequence_delta(100, 101), 1)
        self.assertEqual(compute_sequence_delta(4095, 2), 3)
        self.assertEqual(compute_sequence_delta(100, 220), 120)

        from scapy.all import Dot11, Dot11Beacon, Dot11Elt, RadioTap
        from layer2_monitor import _PacketAccumulator

        acc = _PacketAccumulator(interface="wlan0mon", window_seconds=10.0)
        bssid = "00:11:22:33:44:55"
        pkt1 = (
            RadioTap()
            / Dot11(type=0, subtype=8, SC=(10 << 4), addr1="ff:ff:ff:ff:ff:ff", addr2=bssid, addr3=bssid)
            / Dot11Beacon(beacon_interval=100, cap="ESS")
            / Dot11Elt(ID="SSID", info="Campus_WiFi")
        )
        pkt2 = (
            RadioTap()
            / Dot11(type=0, subtype=8, SC=(160 << 4), addr1="ff:ff:ff:ff:ff:ff", addr2=bssid, addr3=bssid)
            / Dot11Beacon(beacon_interval=100, cap="ESS")
            / Dot11Elt(ID="SSID", info="Campus_WiFi")
        )
        acc._handle_packet(pkt1)
        acc._handle_packet(pkt2)
        seq_stats = acc.get_sequence_gap_stats(bssid)
        self.assertIsNotNone(seq_stats)
        self.assertEqual(seq_stats["last_seq_delta"], 150)
        self.assertEqual(seq_stats["max_seq_delta"], 150)
        self.assertGreaterEqual(seq_stats["seq_jump_count"], 1)

        # WPA3 Transition Downgrade simulation scenario
        sim = AttackSimulator()
        baseline = pd.DataFrame([
            {
                "SSID": "Campus_WPA3",
                "BSSID": "AC:86:74:AA:BB:CC",
                "RSSI": -60.0,
                "Channel": 36,
                "Security": "WPA3",
                "AP_Count": 2,
                "BFS": 256,
            }
        ])
        downgrade = sim.generate_attack_scan("wpa3_transition_downgrade", baseline, "Campus_WPA3")
        row = downgrade.iloc[0]
        self.assertIn("WPA3", str(row["Reasons"]))
        self.assertIn(row["Security"], ("WPA2", "WPA2-PSK", "OPEN"))
        self.assertGreaterEqual(int(row["Deauth_Count"]), 20)
        self.assertGreaterEqual(float(row["Seq_Delta"]), 50.0)
        self.assertGreaterEqual(float(row["Threat_Score"]), 85.0)


class AblationLeakageAndRunTests(unittest.TestCase):
    def test_no_smote_leakage_across_folds(self):
        rng = np.random.default_rng(7)
        X = rng.normal(0.0, 1.0, size=(80, 5))
        y = np.array([0] * 60 + [1] * 20)
        tr_idx = np.arange(0, 64)
        te_idx = np.arange(64, 80)

        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te_orig = X[te_idx].copy()

        X_bal_1, y_bal_1, _ = ab.apply_kmeans_smote(X_tr, y_tr, random_state=42)

        # Mutate validation rows wildly and verify SMOTE output on train fold is bit-identical
        X_mut = X.copy()
        X_mut[te_idx] = 9999.0
        X_bal_2, y_bal_2, _ = ab.apply_kmeans_smote(X_mut[tr_idx], y_tr, random_state=42)

        np.testing.assert_allclose(X_bal_1, X_bal_2)
        np.testing.assert_array_equal(y_bal_1, y_bal_2)
        # Ensure balanced count matches majority count in training fold only (never test rows)
        self.assertEqual(int((y_bal_1 == 1).sum()), int((y_tr == 0).sum()))
        # Validation rows must not appear in synthetic SMOTE rows
        synth_only = X_bal_1[len(X_tr):]
        for row in X_te_orig:
            self.assertFalse(np.any(np.all(np.isclose(synth_only, row), axis=1)))

    def test_dry_run_generates_all_outputs(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.object(ab, "RESULTS_DIR", Path(tmp_dir)):
                summary = ab.run_ablation_suite(dry_run=True, seed=42)
                for key in ("metrics_csv", "significance_csv", "shap_plot", "noise_plot", "padding_plot"):
                    path = Path(summary[key])
                    self.assertTrue(path.is_file(), f"Missing output file: {path}")
                    self.assertGreater(path.stat().st_size, 0)

                metrics_df = pd.read_csv(summary["metrics_csv"])
                self.assertIn("Standard_CV", metrics_df["scenario"].values)
                self.assertIn("Beacon_Padding_Evasion", metrics_df["scenario"].values)
                self.assertIn("Leave_One_Attack_Out", metrics_df["scenario"].values)
                self.assertTrue(any(s.startswith("Multipath_Noise_") for s in metrics_df["scenario"].values))
                configs = set(metrics_df["configuration"].values)
                self.assertIn("F5 (All) + M7 (XGBoost)", configs)
                self.assertIn("F5 (All) + M8 (BS-iForest)", configs)
                self.assertIn("F5 (All) + M9 (XGB+BS-iF Full)", configs)
                self.assertIn("seq_delta", ab.GROUP_C_FEATURES)

                sig_df = pd.read_csv(summary["significance_csv"])
                self.assertIn("F5 (All) + M9 (XGB+BS-iF Full)", set(sig_df["proposed"].values))

    def test_awid3_isolated_validation_and_latency_profiler(self):
        rng = np.random.default_rng(11)
        n_half = 25
        legit_rows = [
            {
                "frame.len": int(rng.integers(220, 290)),
                "radiotap.dbm_antsignal": float(rng.normal(-62, 3.0)),
                "radiotap.channel.freq": 5180 if (i % 2 == 0) else 2437,
                "wlan.fc.type_subtype": "0x08",
                "wlan.ssid": "Campus_Legit",
                "wlan.bssid": f"AC:86:74:00:01:{i:02x}",
                "wlan.rsn.akms": "00-0f-ac:8",
                "Label": "Normal",
            }
            for i in range(n_half)
        ]
        evil_rows = [
            {
                "frame.len": int(rng.integers(76, 104)),
                "radiotap.dbm_antsignal": float(rng.normal(-41, 4.5)),
                "radiotap.channel.freq": 2437,
                "wlan.fc.type_subtype": "0x08",
                "wlan.ssid": "Campus_Legit",
                "wlan.bssid": f"DE:AD:BE:10:01:{i:02x}",
                "wlan.rsn.akms": "",
                "wlan.deauth_count": int(rng.integers(12, 45)),
                "wlan.seq_delta": int(rng.integers(60, 240)),
                "Label": "Evil_Twin" if (i % 2 == 0) else "Rogue_AP",
            }
            for i in range(n_half)
        ]
        raw_awid = pd.DataFrame(legit_rows + evil_rows)

        with tempfile.TemporaryDirectory() as tmp_dir:
            awid_csv = Path(tmp_dir) / "awid3_out.csv"
            bench_df = va.evaluate_awid3_dataframe(raw_awid, n_splits=3, seed=42, out_csv=awid_csv)
            self.assertTrue(awid_csv.is_file())
            self.assertGreaterEqual(len(bench_df), 4)
            self.assertIn("F5 (All A-D) + M6 (Full SentinelShield)", set(bench_df["configuration"].values))

            lat_csv = Path(tmp_dir) / "latency_out.csv"
            lat_res = ev.profile_inference_latency_and_footprint(n_trials=25, out_csv=lat_csv)
            self.assertTrue(lat_csv.is_file())
            self.assertGreater(lat_res["ml_inference_mean_ms"], 0.0)
            self.assertGreater(lat_res["xai_local_occlusion_mean_ms"], 0.0)
            self.assertGreater(lat_res["all_artifacts_disk_mb"], 0.0)


if __name__ == "__main__":
    unittest.main()
