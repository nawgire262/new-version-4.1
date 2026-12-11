"""
validate_awid3.py
=================
Isolated validation pipeline for real Evil Twin / Rogue AP / Normal captures
such as AWID3 exports or field lab PCAP-to-CSV captures.

Maps raw capture schemas cleanly onto SentinelShield's feature contract
(`FEATURES` and Multi-Parameter `Group A-D`) via `dataset_prep.map_awid3_frame`,
runs leakage-safe 5-Fold Stratified CV (K-Means SMOTE strictly inside training
folds; Isolation Forest & BS-iForest fit strictly on un-SMOTEd Legit rows),
and exports a separate Real-Capture Benchmark Table to `results/awid3_validation_metrics.csv`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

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
        work["temporal_rssi_drift"] = np.clip(np.sqrt(np.maximum(work["Signal_Var"].to_numpy(dtype=float), 0.1)) * 0.7, 0.2, 25.0)
    work["bfs_target_ap"] = work["bfs"].astype(int)
    work["attack_type"] = work["attack_label"]
    analyzer = AdvancedThreatAnalyzer()
    ab._enrich_group_features(work, analyzer)
    return work


def evaluate_awid3_dataframe(
    raw_df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    out_csv: Path | None = None,
) -> pd.DataFrame:
    """Evaluate SentinelShield baselines and stacked ensembles on an isolated AWID3/real dataset."""
    mapped = map_awid3_frame(raw_df)
    if mapped.empty or mapped["Label"].nunique() < 2:
        raise ValueError("Real-capture dataset must contain both Normal/Legit and Evil_Twin/Rogue_AP rows.")

    work = _prepare_real_capture_features(mapped)
    y_all = (work["Label"] == "Fake").to_numpy(dtype=int)
    min_class = int(min((y_all == 0).sum(), (y_all == 1).sum()))
    splits = max(2, min(n_splits, min_class))
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)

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

    for fold_idx, (tr_idx, te_idx) in enumerate(cv.split(work, y_all)):
        tr_raw = work.iloc[tr_idx].reset_index(drop=True)
        te_raw = work.iloc[te_idx].reset_index(drop=True)
        tr_df, te_df = ab._attach_fold_config_mismatch(tr_raw, te_raw)
        y_te = (te_df["Label"] == "Fake").to_numpy(dtype=int)

        for exp_name, fkey, mkey in configs:
            if mkey == "F0":
                preds, probs = ab._fit_and_predict_f0(tr_df, te_df)
            else:
                cols = core5_cols if fkey == "Core5" else ab.FEATURE_CONFIGS[fkey]
                preds, probs, _ = ab._fit_and_predict_variant(
                    tr_df, te_df, cols, mkey, seed=seed + fold_idx
                )
            fold_store[exp_name].append(ab.compute_metrics(y_te, preds, probs))

    rows = [
        ab.summarize_fold_metrics("Real_Capture_AWID3_Benchmark", name, fold_store[name])
        for name, _, _ in configs
    ]
    out_df = pd.DataFrame(rows)
    out_df["dataset_rows"] = int(len(work))
    out_df["legit_rows"] = int((y_all == 0).sum())
    out_df["fake_rows"] = int((y_all == 1).sum())

    target_csv = out_csv or (RESULTS_DIR / "awid3_validation_metrics.csv")
    target_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(target_csv, index=False)
    return out_df


def evaluate_awid3_file(csv_path: str | Path, n_splits: int = 5, seed: int = 42, out_csv: Path | None = None) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"AWID3/real-capture CSV not found: {path}")
    raw_df = pd.read_csv(path, on_bad_lines="skip")
    return evaluate_awid3_dataframe(raw_df, n_splits=n_splits, seed=seed, out_csv=out_csv)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate SentinelShield on real AWID3 or lab capture CSVs.")
    parser.add_argument("csv_path", help="Path to AWID3/real-capture CSV file (Normal, Evil_Twin, Rogue_AP).")
    parser.add_argument("--folds", type=int, default=5, help="Number of stratified CV folds (default: 5).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args(argv)

    df = evaluate_awid3_file(args.csv_path, n_splits=args.folds, seed=args.seed)
    print("=== Real-Capture / AWID3 Validation Benchmark ===")
    print(df[["configuration", "accuracy_fmt", "precision_fmt", "recall_fmt", "f1_fmt", "roc_auc_fmt", "fpr_fmt"]].to_string(index=False))
    print(f"Saved: {RESULTS_DIR / 'awid3_validation_metrics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
