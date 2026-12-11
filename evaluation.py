"""Held-out evaluation for the Wi-Fi ensemble.

The script reports precision, recall, F1, and false-positive rate on a
stratified holdout only when the cleaned labels are large enough to support
that claim. It never scores the training split.

The current labeled file does not meet that bar: after unit fixes and the
campus-label correction, the remaining Fake rows are hand-typed placeholders.
In that case the script exits 2 and prints no detection score.
"""

from __future__ import annotations

import pickle
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from dataset_prep import REAL_SCAN_REQUIREMENT, load_clean_dataset, quality_gate
from ml_ensemble import HybridEnsembleDetector

WITHHELD = "METRICS_WITHHELD"


def held_out_scores(frame: pd.DataFrame, test_size: float = 0.3, n_estimators: int = 200, random_state: int = 42) -> dict:
    """Train on the training split and score only the holdout."""
    labels = frame["Label"].astype(str)
    if labels.nunique() < 2:
        raise ValueError("held-out evaluation needs both labels")
    train_frame, test_frame = train_test_split(
        frame, test_size=test_size, random_state=random_state, stratify=labels
    )
    detector = HybridEnsembleDetector(n_estimators=n_estimators, random_state=random_state)
    if not detector.train_frame(train_frame.reset_index(drop=True), compute_importance=False):
        raise RuntimeError("held-out training split could not be fit")
    probabilities = detector.predict_frame(test_frame.reset_index(drop=True))
    y_true = (test_frame["Label"].astype(str) == "Fake").to_numpy(dtype=int)
    y_pred = (np.asarray(probabilities) >= 0.5).astype(int)
    true_negative, false_positive, _false_negative, _true_positive = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    negatives = false_positive + true_negative
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": float(false_positive / negatives) if negatives else 0.0,
        "test_rows": int(len(test_frame)),
        "test_fake": int(y_true.sum()),
        "test_legit": int(len(y_true) - y_true.sum()),
        "split": "held_out",
    }


def _print_audit(audit: dict) -> None:
    print(f"Source file: {audit.get('source', 'unknown')}")
    print(f"Rows read: {int(audit.get('rows_in', 0))}")
    print(f"Channel values converted from kHz to MHz: {int(audit.get('channel_khz_converted', 0))}")
    print(
        "Campus multi-AP rows relabeled Legit: "
        f"{int(audit.get('campus_rows_relabeled_legit', 0))} "
        f"(Pillai: {int(audit.get('pillai_rows_relabeled_legit', 0))})"
    )
    print(f"Hand-typed OPEN placeholders relabeled Fake: {int(audit.get('open_placeholder_relabeled_fake', 0))}")
    print(f"Fake rows that are not placeholders: {int(audit.get('real_fake_rows', 0))}")
    print(f"Distinct non-placeholder site_id values: {int(audit.get('distinct_sites', 0))}")
    print("wifi_dataset.csv is header-only and is not used as a labeled evaluation set.")


def profile_inference_latency_and_footprint(
    model_dir: str | Path | None = None,
    n_trials: int = 200,
    out_csv: str | Path | None = None,
) -> dict:
    """Measure per-AP ensemble inference latency, local_occlusion XAI latency, and model footprint."""
    from ensemble_contract import FEATURES, score_features
    from ml_evidence import ExistingModelEvidence

    root = Path(model_dir) if model_dir is not None else Path(__file__).resolve().parent
    artifact_names = [
        "rf_model.pkl",
        "knn_model.pkl",
        "iso_model.pkl",
        "meta_model.pkl",
        "le_security.pkl",
        "le_label.pkl",
        "scaler.pkl",
        "meta_scaler.pkl",
        "explanation_baseline.pkl",
    ]
    core_names = ["rf_model.pkl", "knn_model.pkl", "iso_model.pkl", "meta_model.pkl"]

    total_disk_bytes = sum((root / name).stat().st_size for name in artifact_names if (root / name).exists())
    core_disk_bytes = sum((root / name).stat().st_size for name in core_names if (root / name).exists())

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    evidence = ExistingModelEvidence(model_dir=root)
    snap_after = tracemalloc.take_snapshot()
    if not was_tracing:
        tracemalloc.stop()

    ram_delta_bytes = sum(max(0, stat.size_diff) for stat in snap_after.compare_to(snap_before, "lineno"))
    if ram_delta_bytes == 0:
        # Fallback if joblib/sklearn allocations happen inside C buffers
        loaded_objs = [
            evidence.rf,
            evidence.knn,
            evidence.isolation,
            evidence.meta,
            evidence.security_encoder,
            evidence.label_encoder,
            evidence.feature_scaler,
            evidence.meta_scaler,
            evidence.baseline,
        ]
        ram_delta_bytes = sum(len(pickle.dumps(obj)) for obj in loaded_objs if obj is not None)

    if not evidence.available:
        raise RuntimeError(f"Pretrained ML artifacts are unavailable in {root}")

    fake_class = int(evidence.label_encoder.transform(["Fake"])[0])
    security_classes = list(evidence.security_encoder.classes_)

    def _to_raw_matrix(obs: dict[str, Any], ap_cnt: int, sig_var: float) -> np.ndarray:
        sec = str(obs.get("security") or "OPEN").upper()
        sec = {"WPA/WPA2": "WPA2", "SECURED": "WPA2", "WPA/WPA2/WPA3": "WPA3"}.get(sec, sec)
        if sec not in security_classes:
            sec = "WPA2" if sec != "OPEN" and "WPA2" in security_classes else "Open" if "Open" in security_classes else security_classes[0]
        feat_map = {
            "RSSI": float(obs.get("rssi_dbm") if obs.get("rssi_dbm") is not None else -80),
            "Channel": float(obs.get("frequency_mhz") or 0),
            "Security_enc": int(evidence.security_encoder.transform([sec])[0]),
            "AP_Count": int(ap_cnt),
            "Signal_Var": float(sig_var),
        }
        return np.array([[feat_map[name] for name in FEATURES]], dtype=float)

    sample_obs = {
        "rssi_dbm": -58,
        "frequency_mhz": 5180,
        "security": "WPA2",
    }
    sample_raw = _to_raw_matrix(sample_obs, ap_cnt=6, sig_var=2.4)

    # Warm-up calls to exclude one-time cache/allocator overhead.
    for _ in range(10):
        score_features(
            evidence.rf, evidence.knn, evidence.isolation, evidence.meta,
            evidence.feature_scaler, evidence.meta_scaler, fake_class, sample_raw,
        )
        evidence._explain(sample_raw[0], fake_class=fake_class)

    n_trials = max(20, int(n_trials))
    inf_ms: list[float] = []
    xai_ms: list[float] = []
    for i in range(n_trials):
        obs = {
            "rssi_dbm": -75 + (i % 35),
            "frequency_mhz": 2437 if (i % 2 == 0) else 5180,
            "security": "WPA2" if (i % 3) else "OPEN",
        }
        raw_mat = _to_raw_matrix(obs, ap_cnt=1 + (i % 15), sig_var=0.5 + (i % 8) * 0.7)

        t0 = time.perf_counter()
        score_features(
            evidence.rf, evidence.knn, evidence.isolation, evidence.meta,
            evidence.feature_scaler, evidence.meta_scaler, fake_class, raw_mat,
        )
        inf_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        evidence._explain(raw_mat[0], fake_class=fake_class)
        xai_ms.append((time.perf_counter() - t1) * 1000.0)

    inf_arr = np.asarray(inf_ms, dtype=float)
    xai_arr = np.asarray(xai_ms, dtype=float)
    summary = {
        "trials": n_trials,
        "ml_inference_mean_ms": round(float(np.mean(inf_arr)), 4),
        "ml_inference_p95_ms": round(float(np.percentile(inf_arr, 95)), 4),
        "xai_local_occlusion_mean_ms": round(float(np.mean(xai_arr)), 4),
        "xai_local_occlusion_p95_ms": round(float(np.percentile(xai_arr, 95)), 4),
        "total_combined_mean_ms": round(float(np.mean(inf_arr + xai_arr)), 4),
        "total_combined_p95_ms": round(float(np.percentile(inf_arr + xai_arr, 95)), 4),
        "core_models_disk_mb": round(core_disk_bytes / (1024 * 1024), 4),
        "all_artifacts_disk_mb": round(total_disk_bytes / (1024 * 1024), 4),
        "loaded_ram_footprint_mb": round(ram_delta_bytes / (1024 * 1024), 4),
    }

    target_csv = (
        Path(out_csv)
        if out_csv is not None
        else Path(__file__).resolve().parent / "results" / "latency_footprint.csv"
    )
    target_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).to_csv(target_csv, index=False)
    summary["output_csv"] = str(target_csv)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    if "--profile-latency" in args:
        idx = args.index("--profile-latency")
        out_csv = None
        if "--out" in args:
            out_idx = args.index("--out")
            if out_idx + 1 < len(args):
                out_csv = args[out_idx + 1]
        trials = 200
        if "--trials" in args:
            t_idx = args.index("--trials")
            if t_idx + 1 < len(args):
                trials = int(args[t_idx + 1])
        res = profile_inference_latency_and_footprint(n_trials=trials, out_csv=out_csv)
        print(
            f"ML Ensemble Latency: mean={res['ml_inference_mean_ms']:.3f} ms, "
            f"p95={res['ml_inference_p95_ms']:.3f} ms"
        )
        print(
            f"Live local_occlusion XAI Latency: mean={res['xai_local_occlusion_mean_ms']:.3f} ms, "
            f"p95={res['xai_local_occlusion_p95_ms']:.3f} ms"
        )
        print(
            f"Model Footprint: core={res['core_models_disk_mb']:.3f} MB disk, "
            f"all_9_artifacts={res['all_artifacts_disk_mb']:.3f} MB disk, "
            f"ram={res['loaded_ram_footprint_mb']:.3f} MB"
        )
        print(f"Exported latency footprint to {res['output_csv']}")
        return 0

    if "--awid3" in args:
        a_idx = args.index("--awid3")
        if a_idx + 1 >= len(args):
            print("Usage: python evaluation.py --awid3 <awid3_or_real_capture.csv> [--out <csv>]")
            return 2
        awid_path = args[a_idx + 1]
        out_csv = None
        if "--out" in args:
            out_idx = args.index("--out")
            if out_idx + 1 < len(args):
                out_csv = args[out_idx + 1]
        from validate_awid3 import RESULTS_DIR as _AWID_RESULTS_DIR, evaluate_awid3_file

        target_csv = Path(out_csv) if out_csv else (_AWID_RESULTS_DIR / "awid3_validation_metrics.csv")
        out_df = evaluate_awid3_file(awid_path, out_csv=target_csv)
        first = out_df.iloc[0]
        print(
            f"AWID3/Real-Capture Benchmark ({int(first['dataset_rows'])} rows: "
            f"Fake={int(first['fake_rows'])}, Legit={int(first['legit_rows'])})"
        )
        print(out_df[["configuration", "precision_fmt", "recall_fmt", "f1_fmt", "roc_auc_fmt", "fpr_fmt"]].to_string(index=False))
        print(f"Exported AWID3 benchmark table to {target_csv}")
        return 0

    requested = args[0] if args else "training_dataset.csv"
    frame, audit = load_clean_dataset(requested)
    _print_audit(audit)
    allowed, reason = quality_gate(frame)
    if not allowed:
        print(WITHHELD)
        print("No held-out detection score is printed. The labeled file is too small and too dirty for an honest one.")
        print(reason)
        print(REAL_SCAN_REQUIREMENT)
        return 2
    scores = held_out_scores(frame)
    print(f"Held-out precision: {scores['precision']:.4f}")
    print(f"Held-out recall: {scores['recall']:.4f}")
    print(f"Held-out F1: {scores['f1']:.4f}")
    print(f"Held-out false-positive rate: {scores['false_positive_rate']:.4f}")
    print(f"Holdout rows: {scores['test_rows']} (Fake {scores['test_fake']}, Legit {scores['test_legit']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
