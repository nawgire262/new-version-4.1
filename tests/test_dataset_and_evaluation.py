import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from annotate_wifi_ground_truth import normalize_and_validate_metadata
from collect_wifi_observations import REQUIRED_METADATA_COLS, validate_observation_schema
from dataset_prep import load_clean_dataset, prepare_dataset, quality_gate
from evaluation import WITHHELD, held_out_scores, main as eval_main
from split_research_dataset import build_session_disjoint_splits

ROOT = Path(__file__).resolve().parents[1]


class DatasetCleaningTests(unittest.TestCase):
    def test_channel_units_and_justified_label_corrections(self):
        rows = []
        for index in range(4):
            rows.append({
                "SSID": "Pillai",
                "BSSID": f"70:a7:41:82:d3:9{index}:",
                "RSSI": -82,
                "Channel": 5765000,
                "Security": "WPA2",
                "AP_Count": 8,
                "Signal_Var": 19,
                "Label": "Fake",
            })
        rows.append({
            "SSID": "Raj",
            "BSSID": "AA:BB:CC:11:22:34",
            "RSSI": -32,
            "Channel": 2412,
            "Security": "OPEN",
            "AP_Count": 2,
            "Signal_Var": 28,
            "Label": "Fake",
        })
        rows.append({
            "SSID": "OfficeWiFi",
            "BSSID": "AA:BB:CC:11:22:33",
            "RSSI": -41.8,
            "Channel": 2412,
            "Security": "OPEN",
            "AP_Count": 2,
            "Signal_Var": 27,
            "Label": "Legit",
        })
        frame, audit = prepare_dataset(pd.DataFrame(rows))
        campus = frame[frame["SSID"] == "Pillai"]
        self.assertTrue((campus["Channel"] == 5765).all())
        self.assertTrue((campus["Label"] == "Legit").all())
        self.assertTrue(campus["BSSID"].str.fullmatch(r"([0-9A-F]{2}:){5}[0-9A-F]{2}").all())
        self.assertEqual(int(audit["campus_rows_relabeled_legit"]), 4)
        placeholder = frame[frame["BSSID"] == "AA:BB:CC:11:22:34"].iloc[0]
        self.assertTrue(bool(placeholder["synthetic_placeholder"]))
        self.assertEqual(placeholder["Label"], "Fake")
        self.assertEqual(float(placeholder["Channel"]), 2412.0)
        corrected = frame[frame["BSSID"] == "AA:BB:CC:11:22:33"].iloc[0]
        self.assertEqual(corrected["Label"], "Fake")
        self.assertEqual(corrected["label_action"], "relabeled_fake_open_placeholder")

    def test_shipped_labels_are_too_dirty_for_a_detection_score(self):
        frame, audit = load_clean_dataset(ROOT / "training_dataset.csv")
        self.assertEqual(audit["pillai_rows_relabeled_legit"], 18)
        self.assertGreaterEqual(audit["campus_rows_relabeled_legit"], 40)
        self.assertEqual(audit["real_fake_rows"], 0)
        self.assertGreater(audit["channel_khz_converted"], 100)
        allowed, reason = quality_gate(frame)
        self.assertFalse(allowed)
        self.assertIn("placeholder", reason)

    def test_evaluation_script_fails_closed_without_a_score(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "evaluation.py")],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(WITHHELD, result.stdout)
        self.assertIn("own hotspot", result.stdout)
        self.assertNotIn("Held-out precision", result.stdout)
        self.assertIsNone(re.search(r"(Precision|Recall|F1|Accuracy)\s*[:=]", result.stdout))
        self.assertNotIn("accuracy_score", (ROOT / "evaluation.py").read_text(encoding="utf-8"))

    def test_held_out_helper_scores_only_the_test_split(self):
        import sklearn.metrics as metrics

        def _refuse_accuracy(*_args, **_kwargs):
            raise AssertionError("accuracy was requested")

        original = metrics.accuracy_score
        metrics.accuracy_score = _refuse_accuracy
        try:
            rows = []
            for index in range(40):
                rows.append({
                    "RSSI": -75, "Channel": 2412, "Security": "WPA2",
                    "AP_Count": 1, "Signal_Var": 2, "Label": "Legit",
                })
                rows.append({
                    "RSSI": -25, "Channel": 2412, "Security": "OPEN",
                    "AP_Count": 1, "Signal_Var": 30, "Label": "Fake",
                })
            scores = held_out_scores(pd.DataFrame(rows), n_estimators=20, random_state=42)
        finally:
            metrics.accuracy_score = original
        self.assertEqual(scores["split"], "held_out")
        self.assertEqual(scores["test_rows"], 24)
        self.assertNotIn("training_accuracy", scores)
        for name in ("precision", "recall", "f1", "false_positive_rate"):
            self.assertGreaterEqual(scores[name], 0.0)
            self.assertLessEqual(scores[name], 1.0)


class Phase1SchemaAndGateTests(unittest.TestCase):
    def test_collect_and_annotate_metadata_enforcement(self):
        good_row = {
            "capture_session_id": "sess-01",
            "site_id": "site_a",
            "label": "",
            "attack_type": "",
            "timestamp": "2026-12-11T10:00:00+00:00",
        }
        validate_observation_schema([good_row])

        missing_col = dict(good_row)
        del missing_col["site_id"]
        with self.assertRaises(ValueError):
            validate_observation_schema([missing_col])

        bad_label = dict(good_row, label="Maybe")
        with self.assertRaises(ValueError):
            validate_observation_schema([bad_label])

        df_bad = pd.DataFrame([
            {
                "SSID": "Corp",
                "BSSID": "A4:50:46:11:22:33",
                "Session_ID": "sess-1",
                "capture_session_id": "sess-1",
                "site_id": "site_a",
                "label": "Fake",
                "attack_type": "",
                "timestamp": "2026-12-11T10:00:00Z",
            }
        ])
        with self.assertRaises(ValueError):
            normalize_and_validate_metadata(df_bad, require_populated_labels=True)

        df_ok = df_bad.copy()
        df_ok["attack_type"] = "evil_twin"
        norm = normalize_and_validate_metadata(df_ok, require_populated_labels=True)
        self.assertTrue(set(REQUIRED_METADATA_COLS).issubset(norm.columns))

    def _make_multisite_rows(self, n_sites: int = 3) -> pd.DataFrame:
        sites = [f"site_{i}" for i in range(1, n_sites + 1)]
        rows = []
        for idx in range(18):
            site = sites[idx % n_sites]
            sess = f"sess-legit-{idx % 6}"
            rows.append({
                "SSID": "CampusNet",
                "BSSID": f"A4:50:46:10:{idx:02X}:01",
                "RSSI": -64.0 - (idx % 4),
                "Channel": 5180,
                "Security": "WPA2",
                "AP_Count": 4,
                "Signal_Var": 1.8,
                "Label": "Legit",
                "label": "Legit",
                "label_source": "field_verified",
                "synthetic_placeholder": False,
                "capture_session_id": sess,
                "Session_ID": sess,
                "site_id": site,
                "attack_type": "benign",
                "timestamp": "2026-12-11T10:00:00Z",
            })
        for idx in range(18):
            site = sites[idx % n_sites]
            sess = f"sess-fake-{idx % 6}"
            rows.append({
                "SSID": "CampusNet",
                "BSSID": f"B8:27:EB:20:{idx:02X}:02",
                "RSSI": -36.0 - (idx % 3),
                "Channel": 2437,
                "Security": "OPEN",
                "AP_Count": 2,
                "Signal_Var": 14.5,
                "Label": "Fake",
                "label": "Fake",
                "label_source": "field_verified",
                "synthetic_placeholder": False,
                "capture_session_id": sess,
                "Session_ID": sess,
                "site_id": site,
                "attack_type": "evil_twin",
                "timestamp": "2026-12-11T10:05:00Z",
            })
        return pd.DataFrame(rows)

    def test_multisite_gate_and_session_disjoint_splits(self):
        # 2 sites must fail quality_gate, evaluation.py (exit 2), and split_research_dataset
        df_two = self._make_multisite_rows(n_sites=2)
        prep_two, audit_two = prepare_dataset(df_two)
        self.assertEqual(audit_two["distinct_sites"], 2)
        allowed_two, reason_two = quality_gate(prep_two)
        self.assertFalse(allowed_two)
        self.assertIn("site_id", reason_two)

        with tempfile.TemporaryDirectory() as td:
            csv_two = Path(td) / "two_sites.csv"
            df_two.to_csv(csv_two, index=False)
            self.assertEqual(eval_main([str(csv_two)]), 2)

            with self.assertRaises(SystemExit):
                build_session_disjoint_splits(df_two)

            # 3 sites with >= 15 real Legit and Fake rows passes evaluation (exit 0) and splits cleanly
            df_three = self._make_multisite_rows(n_sites=3)
            csv_three = Path(td) / "three_sites.csv"
            df_three.to_csv(csv_three, index=False)
            self.assertEqual(eval_main([str(csv_three)]), 0)

            train, val, test, rep = build_session_disjoint_splits(df_three)
            self.assertEqual(len(rep["distinct_sites"]), 3)
            self.assertTrue(set(train["capture_session_id"]).isdisjoint(val["capture_session_id"]))
            self.assertTrue(set(train["capture_session_id"]).isdisjoint(test["capture_session_id"]))
            self.assertTrue(set(val["capture_session_id"]).isdisjoint(test["capture_session_id"]))


if __name__ == "__main__":
    unittest.main()
