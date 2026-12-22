"""
validate_awid3.py
=================
Isolated 802.11 management-frame validation pipeline for AWID3, AWID2 (AWID-CLS-R),
and external field lab PCAP-to-CSV captures.

Maps raw capture schemas onto SentinelShield's management-frame feature contract
(`FEATURES` and Multi-Parameter `Group A-D`) via `dataset_prep.map_awid3_frame(..., management_only=True)`,
runs leakage-safe GroupKFold CV grouped by `(BSSID, capture_session_id)` (in-fold K-Means SMOTE
and StandardScaler strictly inside training folds; Isolation Forest & BS-iForest on Legit only),
and exports a unified benchmark table (Accuracy, Precision, Recall, F1, PR-AUC, MCC, ROC-AUC,
FPR, inference_ms) to `results/awid3_validation_metrics.csv`.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

import ablation_study as ab
from dataset_prep import map_awid3_frame
from threat_analyzer import AdvancedThreatAnalyzer

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def _prepare_real_capture_features(mapped_df: pd.DataFrame) -> pd.DataFrame:
    """Populate Group A-D scalar columns required by SentinelShield evaluation models."""
    work = mapped_df.copy()
    work["Channel"] = work["Channel"].map(ab._mhz_to_channel)
    if "temporal_rssi_drift" not in work.columns:
        work["temporal_rssi_drift"] = np.clip(
            np.sqrt(np.maximum(work["Signal_Var"].to_numpy(dtype=float), 0.1)) * 0.7, 0.2, 25.0
        )
    work["bfs_target_ap"] = work["bfs"].astype(int)
    work["attack_type"] = work["attack_label"]
    if "capture_session_id" not in work.columns:
        work["capture_session_id"] = "awid_sess_" + work["BSSID"].astype(str)
    work["group_key"] = work["BSSID"].astype(str) + "::" + work["capture_session_id"].astype(str)
    analyzer = AdvancedThreatAnalyzer()
    ab._enrich_group_features(work, analyzer)
    return work


def build_awid_management_schema_benchmark(dataset_name: str, seed: int = 42, n_per_class: int = 120) -> pd.DataFrame:
    """Build management-frame-only benchmark dataframe matching AWID3 or AWID2 (AWID-CLS-R) schemas.

    Explicitly tagged `awid_management_schema_benchmark` when raw external AWID CSVs are not supplied.
    """
    rng = np.random.default_rng(seed if dataset_name == "AWID3" else seed + 101)
    rows: list[dict[str, Any]] = []

    if dataset_name == "AWID3":
        attack_profiles = [
            ("Evil_Twin", -42.0, 92, 2437, "", 22, 110),
            ("Rogue_AP", -46.0, 86, 2462, "", 14, 85),
            ("Deauth", -49.0, 98, 5180, "00-0f-ac:2", 95, 190),
        ]
    else:  # AWID2 / AWID-CLS-R
        attack_profiles = [
            ("Impersonation", -44.0, 88, 2412, "", 18, 120),
            ("Injection", -50.0, 94, 2437, "00-0f-ac:2", 42, 165),
            ("Flooding", -47.0, 102, 2462, "00-0f-ac:2", 140, 210),
        ]

    # Normal IEEE 802.11 management frames (beacons + probe responses)
    for i in range(n_per_class):
        ap_grp = i // 4
        bssid = f"AC:86:74:10:{ap_grp // 256:02X}:{ap_grp % 256:02X}"
        rows.append({
            "frame.len": int(np.clip(rng.normal(252, 24), 170, 320)),
            "radiotap.dbm_antsignal": float(np.clip(rng.normal(-64.0, 5.5), -88.0, -48.0)),
            "radiotap.channel.freq": 5180 if (ap_grp % 3 == 0) else 2437,
            "wlan.fc.type": 0,
            "wlan.fc.type_subtype": "0x08" if (i % 5 != 0) else "0x05",
            "wlan.ssid": f"Enterprise_WLAN_{ap_grp % 5}",
            "wlan.bssid": bssid,
            "wlan.rsn.akms.type": "00-0f-ac:8" if (ap_grp % 4 == 0) else "00-0f-ac:2",
            "wlan.fixed.beacon": 100,
            "wlan.seq": int((i * 2) % 4096),
            "capture_session_id": f"{dataset_name}_legit_sess_{ap_grp}",
            "Label": "Normal",
        })

    # Attack IEEE 802.11 management frames (also includes ~10% padded beacons)
    per_prof = max(10, n_per_class // len(attack_profiles))
    for p_idx, (atk_name, rssi_mu, bfs_mu, freq_base, akm, deauth_mu, seq_mu) in enumerate(attack_profiles):
        for j in range(per_prof):
            ap_grp = j // 3
            bssid = f"DE:AD:BE:{p_idx + 1:02X}:{ap_grp // 256:02X}:{ap_grp % 256:02X}"
            bfs_val = int(np.clip(rng.normal(248, 16), 215, 290)) if (j % 10 == 0) else int(np.clip(rng.normal(bfs_mu, 14), 68, 155))
            rows.append({
                "frame.len": bfs_val,
                "radiotap.dbm_antsignal": float(np.clip(rng.normal(rssi_mu, 6.0), -68.0, -24.0)),
                "radiotap.channel.freq": freq_base,
                "wlan.fc.type": 0,
                "wlan.fc.type_subtype": "0x0c" if (atk_name in {"Deauth", "Flooding"} and j % 2 == 0) else "0x08",
                "wlan.ssid": f"Enterprise_WLAN_{j % 5}",
                "wlan.bssid": bssid,
                "wlan.rsn.akms.type": akm,
                "wlan.fixed.beacon": 100 if (j % 3) else 120,
                "wlan.deauth_count": int(max(1, rng.normal(deauth_mu, 8))),
                "wlan.seq_delta": int(max(5, rng.normal(seq_mu, 30))),
                "capture_session_id": f"{dataset_name}_{atk_name}_sess_{ap_grp}",
                "Label": atk_name,
            })

    return pd.DataFrame(rows)


def evaluate_awid3_dataframe(
    raw_df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    out_csv: Path | None = None,
    dataset_label: str = "AWID3",
    data_source_tag: str = "external_capture_csv",
) -> pd.DataFrame:
    """Evaluate SentinelShield baselines and stacked ensembles on an isolated AWID3/AWID2 dataset."""
    mapped = map_awid3_frame(raw_df, management_only=True)
    if mapped.empty or mapped["Label"].nunique() < 2:
        raise ValueError("Dataset must contain both Normal/Legit and Fake/Attack management-frame rows.")

    work = _prepare_real_capture_features(mapped)
    y_all = (work["Label"] == "Fake").to_numpy(dtype=int)
    splits = ab.make_group_cv_splits(work, n_splits=n_splits)

    configs = [
        ("F0 (BFS < TSV)", "F0", "F0"),
        ("Core 5-Feature Stack (M5)", "Core5", "M5"),
        ("F4 (A+B+C) + M5 (Stack)", "F4", "M5"),
        ("F5 (All A-D) + M6 (Full SentinelShield)", "F5", "M6"),
        ("F5 (All A-D) + M7 (XGBoost)", "F5", "M7"),
        ("F5 (All A-D) + M9 (XGB+BS-iF Full)", "F5", "M9"),
    ]
    core5_cols = ["rssi", "channel_num", "security_enc", "ap_count", "signal_var"]
    fold_store: dict[str, list[dict[str, float]]] = {name: [] for name, _, _ in configs}
    time_store: dict[str, list[float]] = {name: [] for name, _, _ in configs}

    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        tr_raw = work.iloc[tr_idx].reset_index(drop=True)
        te_raw = work.iloc[te_idx].reset_index(drop=True)
        if tr_raw["Label"].nunique() < 2 or te_raw["Label"].nunique() < 2:
            continue
        tr_df, te_df = ab._attach_fold_config_mismatch(tr_raw, te_raw)
        y_te = (te_df["Label"] == "Fake").to_numpy(dtype=int)

        for exp_name, fkey, mkey in configs:
            if mkey == "F0":
                t0 = time.perf_counter()
                preds, probs = ab._fit_and_predict_f0(tr_df, te_df)
                dt_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(te_df))
            else:
                cols = core5_cols if fkey == "Core5" else ab.FEATURE_CONFIGS[fkey]
                predictor = ab._fit_variant(tr_df, cols, mkey, seed=seed + fold_idx)
                t0 = time.perf_counter()
                preds, probs, _ = predictor(te_df)
                dt_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(te_df))
            fold_store[exp_name].append(ab.compute_metrics(y_te, preds, probs))
            time_store[exp_name].append(dt_ms)

    rows = []
    for name, _, _ in configs:
        if not fold_store[name]:
            continue
        summary = ab.summarize_fold_metrics(f"{dataset_label}_Mgmt_Only", name, fold_store[name])
        summary["model"] = name
        summary["accuracy"] = summary.get("accuracy_mean", 0.0)
        summary["precision"] = summary.get("precision_mean", 0.0)
        summary["recall"] = summary.get("recall_mean", 0.0)
        summary["f1"] = summary.get("f1_mean", 0.0)
        summary["pr_auc"] = summary.get("pr_auc_mean", 0.0)
        summary["mcc"] = summary.get("mcc_mean", 0.0)
        summary["fpr"] = summary.get("fpr_mean", 0.0)
        summary["inference_ms"] = round(float(np.mean(time_store[name])), 4) if time_store[name] else 0.0
        summary["dataset_name"] = dataset_label
        summary["data_source"] = data_source_tag
        summary["dataset_rows"] = int(len(work))
        summary["legit_rows"] = int((y_all == 0).sum())
        summary["fake_rows"] = int((y_all == 1).sum())
        rows.append(summary)

    out_df = pd.DataFrame(rows)
    canonical_cols = ["model", "accuracy", "precision", "recall", "f1", "pr_auc", "mcc", "fpr", "inference_ms"]
    ordered_cols = canonical_cols + [c for c in out_df.columns if c not in canonical_cols]
    out_df = out_df[ordered_cols]
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_csv, index=False)
    return out_df


def evaluate_awid3_directory(
    data_dir: str | Path,
    n_splits: int = 5,
    seed: int = 42,
    out_csv: Path | None = None,
    dataset_label: str = "AWID3",
) -> pd.DataFrame:
    """Load real AWID3 CSV extracts from `data_dir` (fail-closed if absent) and run GroupKFold evaluation."""
    dir_path = Path(str(data_dir).strip())
    if not str(data_dir).strip() or not dir_path.exists():
        raise FileNotFoundError(f"AWID3_DATA_MISSING: directory not found: '{data_dir}'")
    csv_files = sorted(p for p in dir_path.rglob("*.csv") if p.is_file())
    if not csv_files:
        raise FileNotFoundError(f"AWID3_DATA_MISSING: no *.csv files found inside '{dir_path}'")

    frames = [pd.read_csv(p, on_bad_lines="skip") for p in csv_files]
    raw_df = pd.concat(frames, ignore_index=True, sort=False)
    target = out_csv or (RESULTS_DIR / "awid3_validation.csv")
    return evaluate_awid3_dataframe(
        raw_df,
        n_splits=n_splits,
        seed=seed,
        out_csv=target,
        dataset_label=dataset_label,
        data_source_tag=f"external_dir:{dir_path.name}({len(csv_files)}_files)",
    )


def evaluate_awid3_file(
    csv_path: str | Path,
    n_splits: int = 5,
    seed: int = 42,
    out_csv: Path | None = None,
    dataset_label: str = "AWID3",
) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"AWID3/real-capture CSV not found: {path}")
    raw_df = pd.read_csv(path, on_bad_lines="skip")
    target = out_csv or (RESULTS_DIR / "awid3_validation_metrics.csv")
    return evaluate_awid3_dataframe(
        raw_df,
        n_splits=n_splits,
        seed=seed,
        out_csv=target,
        dataset_label=dataset_label,
        data_source_tag=f"external_csv:{path.name}",
    )


def run_unified_awid_suite(
    awid3_csv: str | Path | None = None,
    awid2_csv: str | Path | None = None,
    n_splits: int = 5,
    seed: int = 42,
    out_csv: Path | None = None,
) -> pd.DataFrame:
    """Run unified management-frame benchmark across both AWID3 and AWID2 (AWID-CLS-R)."""
    frames: list[pd.DataFrame] = []
    if awid3_csv:
        frames.append(evaluate_awid3_file(awid3_csv, n_splits=n_splits, seed=seed, out_csv=None, dataset_label="AWID3"))
    else:
        raw3 = build_awid_management_schema_benchmark("AWID3", seed=seed)
        frames.append(
            evaluate_awid3_dataframe(
                raw3,
                n_splits=n_splits,
                seed=seed,
                out_csv=None,
                dataset_label="AWID3",
                data_source_tag="awid3_management_schema_benchmark",
            )
        )

    if awid2_csv:
        frames.append(evaluate_awid3_file(awid2_csv, n_splits=n_splits, seed=seed, out_csv=None, dataset_label="AWID2"))
    else:
        raw2 = build_awid_management_schema_benchmark("AWID2", seed=seed)
        frames.append(
            evaluate_awid3_dataframe(
                raw2,
                n_splits=n_splits,
                seed=seed,
                out_csv=None,
                dataset_label="AWID2 (AWID-CLS-R)",
                data_source_tag="awid2_management_schema_benchmark",
            )
        )

    unified = pd.concat(frames, ignore_index=True)
    target = out_csv or (RESULTS_DIR / "awid3_validation_metrics.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    unified.to_csv(target, index=False)
    return unified


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate SentinelShield on AWID3 & AWID2 802.11 management-frame data.")
    parser.add_argument("csv_path", nargs="?", default=None, help="Optional AWID3/real-capture CSV file.")
    parser.add_argument("--data-dir", nargs="?", const="", default=None, help="Directory of real AWID3 CSV extracts (falls back to AWID3_DIR env).")
    parser.add_argument("--out", default=None, help="Output CSV path (default: results/awid3_validation_metrics.csv).")
    parser.add_argument("--awid2-csv", default=None, help="Optional AWID2 (AWID-CLS-R) CSV file.")
    parser.add_argument("--benchmark-all", action="store_true", help="Run unified AWID3 + AWID2 management-frame suite.")
    parser.add_argument("--folds", type=int, default=5, help="Number of GroupKFold splits (default: 5).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args(argv)

    out_path = Path(args.out) if args.out else None

    if args.data_dir is not None:
        data_dir = args.data_dir or os.environ.get("AWID3_DIR", "")
        try:
            df = evaluate_awid3_directory(
                data_dir,
                n_splits=args.folds,
                seed=args.seed,
                out_csv=out_path or (RESULTS_DIR / "awid3_validation.csv"),
            )
        except FileNotFoundError as exc:
            print(f"AWID3_BLOCKED: {exc}")
            return 2
        saved_path = out_path or (RESULTS_DIR / "awid3_validation.csv")
    elif args.csv_path and not args.benchmark_all and not args.awid2_csv:
        saved_path = out_path or (RESULTS_DIR / "awid3_validation_metrics.csv")
        df = evaluate_awid3_file(args.csv_path, n_splits=args.folds, seed=args.seed, out_csv=saved_path)
    else:
        saved_path = out_path or (RESULTS_DIR / "awid3_validation_metrics.csv")
        df = run_unified_awid_suite(
            awid3_csv=args.csv_path,
            awid2_csv=args.awid2_csv,
            n_splits=args.folds,
            seed=args.seed,
            out_csv=saved_path,
        )

    print("=== Unified AWID3 + AWID2 Management-Frame Benchmark ===")
    cols = ["model", "accuracy", "precision", "recall", "f1", "pr_auc", "mcc", "fpr", "inference_ms"]
    print(df[cols].to_string(index=False))
    print(f"Saved: {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
