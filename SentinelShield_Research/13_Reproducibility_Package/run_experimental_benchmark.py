"""
run_experimental_benchmark.py
=============================
Reproducible offline evaluation suite for SentinelShield_Research (Phases 3, 4, 5).

Reproduces and audits the 230-row semi-synthetic benchmark (140 presumed Legit:
82 single-AP, 58 multi-AP; 90 generated Fake: all multi-AP; 80 unique SSIDs)
across 10 SSID-grouped 5-fold partitions (split seeds 42..51), strictly keeping
all preprocessing, K-Means-inspired oversampling, scaling, Legit-only Isolation
Forest fitting, threshold selection, and stacking meta-learners inside each
training fold.

Outputs:
  - 05_Model_Evaluation/predictions.csv
  - 05_Model_Evaluation/sensitivity.csv
  - 05_Model_Evaluation/model_comparison_7way.csv
  - 05_Model_Evaluation/threshold_calibration_validation_fpr5.csv
  - 05_Model_Evaluation/SentinelShield_Model_Comparison.xlsx
  - 06_Multi_AP_Analysis/feature_ablation_single_vs_multi_ap.csv
  - 06_Multi_AP_Analysis/subgroup_confusion_matrices.csv
  - 06_Multi_AP_Analysis/feature_importance_and_bias.csv
  - 06_Multi_AP_Analysis/case_mix_crossover.csv
  - 07_Statistical_Analysis/paired_statistical_tests.csv
  - 07_Statistical_Analysis/environment_and_seed_manifest.json
"""
from __future__ import annotations

import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# Resolve repository root cleanly without mutating production code
RESEARCH_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = RESEARCH_DIR.parent
REPO_DIR = WORKSPACE_ROOT / "SentinelShield-WiFi-Threat-Detection"
sys.path.insert(0, str(REPO_DIR))

import ablation_study as ab
from adaptive_thresholds import AdaptiveThresholdEngine
from evidence_fusion import EvidenceFusion
from threat_analyzer import AdvancedThreatAnalyzer

SPLIT_SEEDS = list(range(42, 52))  # Seeds 42..51 (10 SSID-grouped partitions)

F1_COLS = ["rssi"]
F3_COLS = ["rssi", "channel_num", "security_enc"]
F4C_COLS = ["rssi", "channel_num", "security_enc", "ap_count"]
F4V_COLS = ["rssi", "channel_num", "security_enc", "signal_var"]
F5_COLS = ["rssi", "channel_num", "security_enc", "ap_count", "signal_var"]
F21_COLS = list(ab.FEATURE_CONFIGS["F5"])


def _compute_all_metrics(y_true: np.ndarray, probs: np.ndarray, preds: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    total = tn + fp + fn + tp
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    roc = float("nan")
    pr = float("nan")
    if len(np.unique(y_true)) == 2 and len(np.unique(probs)) > 1:
        roc = float(roc_auc_score(y_true, probs))
        pr = float(average_precision_score(y_true, probs))
    elif len(np.unique(y_true)) == 2:
        roc = 0.5
        pr = float(np.mean(y_true))
    return {
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "errors": int(fp + fn),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "fpr": fpr,
        "fnr": fnr,
        "f1": f1,
        "roc_auc": roc,
        "pr_auc": pr,
    }


def _fit_rf(tr_df: pd.DataFrame, cols: list[str], seed: int):
    X_tr = tr_df[cols].to_numpy(dtype=float)
    y_tr = (tr_df["Label"] == "Fake").to_numpy(dtype=int)
    X_bal, y_bal, _ = ab.apply_kmeans_smote(X_tr, y_tr, random_state=seed)
    scaler = StandardScaler().fit(X_bal)
    clf = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=seed, n_jobs=1)
    clf.fit(scaler.transform(X_bal), y_bal)

    def _pred(te_df: pd.DataFrame):
        t0 = time.perf_counter()
        probs = clf.predict_proba(scaler.transform(te_df[cols].to_numpy(dtype=float)))[:, 1]
        dt = ((time.perf_counter() - t0) * 1000.0) / max(1, len(te_df))
        return (probs >= 0.5).astype(int), probs, dt

    return _pred, clf, scaler


def _fit_knn(tr_df: pd.DataFrame, cols: list[str], seed: int):
    X_tr = tr_df[cols].to_numpy(dtype=float)
    y_tr = (tr_df["Label"] == "Fake").to_numpy(dtype=int)
    X_bal, y_bal, _ = ab.apply_kmeans_smote(X_tr, y_tr, random_state=seed)
    scaler = StandardScaler().fit(X_bal)
    clf = KNeighborsClassifier(n_neighbors=min(5, len(X_bal)))
    clf.fit(scaler.transform(X_bal), y_bal)

    def _pred(te_df: pd.DataFrame):
        t0 = time.perf_counter()
        probs = clf.predict_proba(scaler.transform(te_df[cols].to_numpy(dtype=float)))[:, 1]
        dt = ((time.perf_counter() - t0) * 1000.0) / max(1, len(te_df))
        return (probs >= 0.5).astype(int), probs, dt

    return _pred


def _fit_if(tr_df: pd.DataFrame, cols: list[str], seed: int):
    X_tr = tr_df[cols].to_numpy(dtype=float)
    y_tr = (tr_df["Label"] == "Fake").to_numpy(dtype=int)
    scaler = StandardScaler().fit(X_tr)
    X_legit = scaler.transform(X_tr[y_tr == 0])
    iso = IsolationForest(n_estimators=150, contamination="auto", random_state=seed, n_jobs=1)
    iso.fit(X_legit)

    def _pred(te_df: pd.DataFrame):
        t0 = time.perf_counter()
        Xt = scaler.transform(te_df[cols].to_numpy(dtype=float))
        dec = iso.decision_function(Xt)
        probs = 1.0 / (1.0 + np.exp(dec * 4.0))
        preds = (dec < 0.0).astype(int)
        dt = ((time.perf_counter() - t0) * 1000.0) / max(1, len(te_df))
        return preds, probs, dt

    return _pred


def _fit_rf_knn(tr_df: pd.DataFrame, cols: list[str], seed: int):
    X_tr = tr_df[cols].to_numpy(dtype=float)
    y_tr = (tr_df["Label"] == "Fake").to_numpy(dtype=int)
    X_bal, y_bal, _ = ab.apply_kmeans_smote(X_tr, y_tr, random_state=seed)
    scaler = StandardScaler().fit(X_bal)
    X_sc = scaler.transform(X_bal)
    rf = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=seed, n_jobs=1).fit(X_sc, y_bal)
    knn = KNeighborsClassifier(n_neighbors=min(5, len(X_sc))).fit(X_sc, y_bal)

    def _pred(te_df: pd.DataFrame):
        t0 = time.perf_counter()
        Xt = scaler.transform(te_df[cols].to_numpy(dtype=float))
        probs = 0.5 * rf.predict_proba(Xt)[:, 1] + 0.5 * knn.predict_proba(Xt)[:, 1]
        dt = ((time.perf_counter() - t0) * 1000.0) / max(1, len(te_df))
        return (probs >= 0.5).astype(int), probs, dt

    return _pred


def _fit_stack(tr_df: pd.DataFrame, cols: list[str], seed: int):
    X_raw = tr_df[cols].to_numpy(dtype=float)
    y_raw = (tr_df["Label"] == "Fake").to_numpy(dtype=int)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_rf = np.zeros(len(X_raw), dtype=float)
    oof_knn = np.zeros(len(X_raw), dtype=float)
    oof_iso = np.zeros(len(X_raw), dtype=float)

    for tr_i, va_i in inner.split(X_raw, y_raw):
        X_in_bal, y_in_bal, _ = ab.apply_kmeans_smote(X_raw[tr_i], y_raw[tr_i], random_state=seed)
        sc_in = StandardScaler().fit(X_in_bal)
        rf_in = RandomForestClassifier(n_estimators=80, max_depth=10, random_state=seed, n_jobs=1).fit(sc_in.transform(X_in_bal), y_in_bal)
        knn_in = KNeighborsClassifier(n_neighbors=min(5, len(X_in_bal))).fit(sc_in.transform(X_in_bal), y_in_bal)
        sc_raw_in = StandardScaler().fit(X_raw[tr_i])
        leg_in = X_raw[tr_i][y_raw[tr_i] == 0]
        iso_in = IsolationForest(n_estimators=80, contamination="auto", random_state=seed, n_jobs=1).fit(sc_raw_in.transform(leg_in))

        Xv_bal_sc = sc_in.transform(X_raw[va_i])
        oof_rf[va_i] = rf_in.predict_proba(Xv_bal_sc)[:, 1]
        oof_knn[va_i] = knn_in.predict_proba(Xv_bal_sc)[:, 1]
        oof_iso[va_i] = -iso_in.decision_function(sc_raw_in.transform(X_raw[va_i]))

    meta_sc = StandardScaler().fit(np.column_stack([oof_rf, oof_knn, oof_iso]))
    meta_lr = LogisticRegression(random_state=seed, max_iter=1000).fit(
        meta_sc.transform(np.column_stack([oof_rf, oof_knn, oof_iso])), y_raw
    )

    X_bal, y_bal, _ = ab.apply_kmeans_smote(X_raw, y_raw, random_state=seed)
    sc_full = StandardScaler().fit(X_bal)
    rf = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=seed, n_jobs=1).fit(sc_full.transform(X_bal), y_bal)
    knn = KNeighborsClassifier(n_neighbors=min(5, len(X_bal))).fit(sc_full.transform(X_bal), y_bal)
    sc_raw = StandardScaler().fit(X_raw)
    iso = IsolationForest(n_estimators=150, contamination="auto", random_state=seed, n_jobs=1).fit(sc_raw.transform(X_raw[y_raw == 0]))

    def _pred(te_df: pd.DataFrame):
        t0 = time.perf_counter()
        Xt = te_df[cols].to_numpy(dtype=float)
        Xt_sc = sc_full.transform(Xt)
        m = np.column_stack([
            rf.predict_proba(Xt_sc)[:, 1],
            knn.predict_proba(Xt_sc)[:, 1],
            -iso.decision_function(sc_raw.transform(Xt)),
        ])
        probs = meta_lr.predict_proba(meta_sc.transform(m))[:, 1]
        dt = ((time.perf_counter() - t0) * 1000.0) / max(1, len(te_df))
        return (probs >= 0.5).astype(int), probs, dt

    return _pred


def _fit_client5_evidence_fusion(tr_df: pd.DataFrame, seed: int):
    """5-input client path proxy: Stack5 probabilities passed to production EvidenceFusion weights."""
    stack_pred = _fit_stack(tr_df, F5_COLS, seed)
    fusion = EvidenceFusion()
    # Learn legitimate per-SSID baseline strictly from training negatives
    leg_tr = tr_df[tr_df["Label"] == "Legit"]
    ssid_baseline: dict[str, dict[str, Any]] = {}
    for ssid, g in leg_tr.groupby("SSID"):
        ssid_baseline[str(ssid)] = {
            "channels": sorted({int(c) for c in g["Channel"].dropna()}),
            "security_history": sorted({str(s).upper() for s in g["Security"].dropna()}),
            "rssi_mean": float(g["RSSI"].mean()),
            "rssi_variance": float(g["Signal_Var"].mean()),
        }

    def _pred(te_df: pd.DataFrame):
        t0 = time.perf_counter()
        _, ml_probs, _ = stack_pred(te_df)
        risk_probs = np.zeros(len(te_df), dtype=float)
        preds = np.zeros(len(te_df), dtype=int)
        for i, (_, row) in enumerate(te_df.reset_index(drop=True).iterrows()):
            ssid = str(row["SSID"])
            base = ssid_baseline.get(ssid)
            obs = {
                "ssid": ssid,
                "bssid": str(row["BSSID"]),
                "channel": int(row["Channel"]),
                "security": str(row["Security"]),
                "rssi_dbm": float(row["RSSI"]),
            }
            temporal = {"temporal_score": min(100.0, float(row["Signal_Var"]) * 2.5), "reasons": []}
            density = {"score": min(100.0, max(0.0, (float(row["AP_Count"]) - 3.0) * 12.0)), "reasons": []}
            res = fusion.score_observation(
                observation=obs,
                baseline=base,
                trusted_ssid_aps=[base] if base else [],
                temporal=temporal,
                density=density,
                ml_score=float(ml_probs[i]) * 100.0,
            )
            r = float(res["risk_score"])
            risk_probs[i] = r / 100.0
            preds[i] = 1 if r >= fusion.bands["medium"] else 0
        dt = ((time.perf_counter() - t0) * 1000.0) / max(1, len(te_df))
        return preds, risk_probs, dt

    return _pred


def _select_threshold_for_fpr(probs_val: np.ndarray, y_val: np.ndarray, target_fpr: float = 0.05) -> tuple[float, float, float]:
    """Select threshold maximizing validation recall subject to empirical FPR <= target_fpr.
    Ties break by lowest FPR, then highest threshold (Section IX-B protocol).
    """
    candidates = np.unique(np.concatenate([[0.0], probs_val, [1.01]]))
    best = None  # (recall, -fpr, threshold)
    best_stats = (0.5, 0.0, 0.0)
    for thr in candidates:
        pr = (probs_val >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pr, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        if fpr <= target_fpr + 1e-12:
            key = (round(rec, 9), round(-fpr, 9), float(thr))
            if best is None or key > best:
                best = key
                best_stats = (float(thr), float(rec), float(fpr))
    return best_stats


def run_benchmark() -> dict[str, Any]:
    df = ab.build_ablation_dataset(seed=42).reset_index(drop=True)
    y_all = (df["Label"] == "Fake").to_numpy(dtype=int)
    analyzer = AdvancedThreatAnalyzer()

    # Exact models covering Phase 3, Phase 4, and Manuscript Tables I-IV
    model_names = [
        "Size_BFS",
        "RF1_Signal",
        "RF3_SigChSec",
        "RF4C_PlusAPCount",
        "RF4V_PlusSigVar",
        "RF5",
        "KNN5",
        "IF5",
        "RF_KNN5",
        "Stack5",
        "Client5_Fusion",
        "RF21",
        "Stack21",
        "Fusion21",
    ]

    pred_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []
    rf5_importances: list[np.ndarray] = []

    for split_seed in SPLIT_SEEDS:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=split_seed)
        splits = list(sgkf.split(df, y_all, df["SSID"]))

        # Track out-of-fold pooled probabilities & predictions per seed
        oof_probs: dict[str, np.ndarray] = {m: np.zeros(len(df), dtype=float) for m in model_names}
        oof_preds: dict[str, np.ndarray] = {m: np.zeros(len(df), dtype=int) for m in model_names}
        latencies: dict[str, list[float]] = {m: [] for m in model_names}

        for fold_idx, (tr_idx, te_idx) in enumerate(splits):
            model_seed = 42 + fold_idx
            tr_raw = df.iloc[tr_idx].reset_index(drop=True)
            te_raw = df.iloc[te_idx].reset_index(drop=True)

            # Assert zero SSID overlap between train and test folds
            assert set(tr_raw["SSID"]).isdisjoint(set(te_raw["SSID"])), f"SSID leakage detected seed={split_seed} fold={fold_idx}"

            tr_df, te_df = ab._attach_fold_config_mismatch(tr_raw, te_raw)

            # Fit & predict all models strictly on training fold -> held-out fold
            # 0. Size_BFS
            t0 = time.perf_counter()
            p_size, pr_size = ab._fit_and_predict_f0(tr_df, te_df)
            dt_size = ((time.perf_counter() - t0) * 1000.0) / max(1, len(te_df))
            oof_preds["Size_BFS"][te_idx], oof_probs["Size_BFS"][te_idx] = p_size, pr_size
            latencies["Size_BFS"].append(dt_size)

            # Ablation RF variants (identical learner RF 150 trees, identical folds)
            for name, cols in [
                ("RF1_Signal", F1_COLS),
                ("RF3_SigChSec", F3_COLS),
                ("RF4C_PlusAPCount", F4C_COLS),
                ("RF4V_PlusSigVar", F4V_COLS),
                ("RF5", F5_COLS),
                ("RF21", F21_COLS),
            ]:
                fn, clf_fit, _ = _fit_rf(tr_df, cols, model_seed)
                preds, probs, dt = fn(te_df)
                oof_preds[name][te_idx], oof_probs[name][te_idx] = preds, probs
                latencies[name].append(dt)
                if name == "RF5":
                    rf5_importances.append(clf_fit.feature_importances_)

            # Other 5-feature Phase 4 learners
            for name, fn in [
                ("KNN5", _fit_knn(tr_df, F5_COLS, model_seed)),
                ("IF5", _fit_if(tr_df, F5_COLS, model_seed)),
                ("RF_KNN5", _fit_rf_knn(tr_df, F5_COLS, model_seed)),
                ("Stack5", _fit_stack(tr_df, F5_COLS, model_seed)),
                ("Client5_Fusion", _fit_client5_evidence_fusion(tr_df, model_seed)),
                ("Stack21", _fit_stack(tr_df, F21_COLS, model_seed)),
            ]:
                preds, probs, dt = fn(te_df)
                oof_preds[name][te_idx], oof_probs[name][te_idx] = preds, probs
                latencies[name].append(dt)

            # Fusion21 (21-attribute complete offline decision system)
            f21_pred = ab._fit_variant(tr_df, F21_COLS, "M6", seed=model_seed)
            t0 = time.perf_counter()
            preds21, probs21, _ = f21_pred(te_df)
            dt21 = ((time.perf_counter() - t0) * 1000.0) / max(1, len(te_df))
            oof_preds["Fusion21"][te_idx], oof_probs["Fusion21"][te_idx] = preds21, probs21
            latencies["Fusion21"].append(dt21)

            # Phase 5: Validation threshold selection <= 5% FPR (fit ONLY inside outer train fold via 3-fold inner SSID split)
            if split_seed == 42:
                y_tr_fold = (tr_df["Label"] == "Fake").to_numpy(dtype=int)
                inner_sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=model_seed)
                oof_val_rf1 = np.zeros(len(tr_df), dtype=float)
                oof_val_rf5 = np.zeros(len(tr_df), dtype=float)
                oof_val_st5 = np.zeros(len(tr_df), dtype=float)
                for itr, iva in inner_sgkf.split(tr_df, y_tr_fold, tr_df["SSID"]):
                    itr_raw = tr_df.iloc[itr].reset_index(drop=True)
                    iva_raw = tr_df.iloc[iva].reset_index(drop=True)
                    itr_d, iva_d = ab._attach_fold_config_mismatch(itr_raw, iva_raw)
                    p1, _, _ = _fit_rf(itr_d, F1_COLS, model_seed)
                    _, oof_val_rf1[iva], _ = p1(iva_d)
                    p5, _, _ = _fit_rf(itr_d, F5_COLS, model_seed)
                    _, oof_val_rf5[iva], _ = p5(iva_d)
                    pst = _fit_stack(itr_d, F5_COLS, model_seed)
                    _, oof_val_st5[iva], _ = pst(iva_d)

                for cname, vprobs in [("RF1_Signal", oof_val_rf1), ("RF5", oof_val_rf5), ("Stack5", oof_val_st5)]:
                    thr, vrec, vfpr = _select_threshold_for_fpr(vprobs, y_tr_fold, target_fpr=0.05)
                    tprobs = oof_probs[cname][te_idx]
                    tpreds = (tprobs >= thr).astype(int)
                    m_te = _compute_all_metrics(y_all[te_idx], tprobs, tpreds)
                    cal_rows.append({
                        "seed": split_seed,
                        "fold": fold_idx,
                        "model": cname,
                        "target_val_fpr": 0.05,
                        "frozen_threshold": round(thr, 6),
                        "val_recall_at_target": round(vrec, 4),
                        "val_fpr_actual": round(vfpr, 4),
                        "test_recall_at_frozen": round(m_te["recall"], 4),
                        "test_fpr_at_frozen": round(m_te["fpr"], 4),
                        "test_fp_count": m_te["fp"],
                        "test_neg_count": m_te["tn"] + m_te["fp"],
                    })

        # Store predictions and sensitivity stats for this partition
        is_multi = (df["AP_Count"].to_numpy(dtype=int) >= 2)
        neg_mask = (y_all == 0)
        single_neg_mask = neg_mask & (~is_multi)
        multi_neg_mask = neg_mask & is_multi

        for m in model_names:
            pr = oof_preds[m]
            pb = oof_probs[m]
            met = _compute_all_metrics(y_all, pb, pr)
            single_fpr = float(np.mean(pr[single_neg_mask]))
            multi_fpr = float(np.mean(pr[multi_neg_mask]))
            sens_rows.append({
                "split_seed": split_seed,
                "model": m,
                **met,
                "single_ap_neg_fp": int(pr[single_neg_mask].sum()),
                "single_ap_neg_n": int(single_neg_mask.sum()),
                "single_ap_fpr": single_fpr,
                "multi_ap_neg_fp": int(pr[multi_neg_mask].sum()),
                "multi_ap_neg_n": int(multi_neg_mask.sum()),
                "multi_ap_fpr": multi_fpr,
                "mean_latency_ms_per_row": float(np.mean(latencies[m])),
            })
            # Save per-row predictions cleanly
            for idx_row in range(len(df)):
                pred_rows.append({
                    "split_seed": split_seed,
                    "row_id": idx_row,
                    "SSID": str(df.iloc[idx_row]["SSID"]),
                    "BSSID": str(df.iloc[idx_row]["BSSID"]),
                    "AP_Count": int(df.iloc[idx_row]["AP_Count"]),
                    "is_multi_ap": int(is_multi[idx_row]),
                    "y_true": int(y_all[idx_row]),
                    "model": m,
                    "prob": round(float(pb[idx_row]), 6),
                    "pred": int(pr[idx_row]),
                })

    pred_df = pd.DataFrame(pred_rows)
    sens_df = pd.DataFrame(sens_rows)

    # 10-split summary table
    summary_rows: list[dict[str, Any]] = []
    for m in model_names:
        sub = sens_df[sens_df["model"] == m]
        summary_rows.append({
            "model": m,
            "partitions": len(sub),
            "errors_mean": round(float(sub["errors"].mean()), 2),
            "errors_min": int(sub["errors"].min()),
            "errors_max": int(sub["errors"].max()),
            "accuracy_mean": round(float(sub["accuracy"].mean()) * 100.0, 2),
            "precision_mean": round(float(sub["precision"].mean()) * 100.0, 2),
            "recall_mean": round(float(sub["recall"].mean()) * 100.0, 2),
            "f1_mean": round(float(sub["f1"].mean()) * 100.0, 2),
            "specificity_mean": round(float(sub["specificity"].mean()) * 100.0, 2),
            "overall_fpr_mean": round(float(sub["fpr"].mean()) * 100.0, 2),
            "fnr_mean": round(float(sub["fnr"].mean()) * 100.0, 2),
            "single_ap_fpr_mean": round(float(sub["single_ap_fpr"].mean()) * 100.0, 2),
            "multi_ap_fpr_mean": round(float(sub["multi_ap_fpr"].mean()) * 100.0, 2),
            "roc_auc_mean": round(float(sub["roc_auc"].mean()), 4),
            "pr_auc_mean": round(float(sub["pr_auc"].mean()), 4),
            "mean_latency_ms": round(float(sub["mean_latency_ms_per_row"].mean()), 4),
        })
    summary_df = pd.DataFrame(summary_rows)

    # Save 05_Model_Evaluation files
    ev_dir = RESEARCH_DIR / "05_Model_Evaluation"
    ev_dir.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(ev_dir / "predictions.csv", index=False)
    sens_df.to_csv(ev_dir / "sensitivity.csv", index=False)
    summary_df.to_csv(ev_dir / "sensitivity_summary_10splits.csv", index=False)

    seven_models = ["RF1_Signal", "RF5", "KNN5", "IF5", "RF_KNN5", "Stack5", "Client5_Fusion", "Fusion21"]
    summary_df[summary_df["model"].isin(seven_models)].to_csv(ev_dir / "model_comparison_7way.csv", index=False)

    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(ev_dir / "threshold_calibration_validation_fpr5.csv", index=False)

    # Phase 3: 06_Multi_AP_Analysis outputs
    map_dir = RESEARCH_DIR / "06_Multi_AP_Analysis"
    map_dir.mkdir(parents=True, exist_ok=True)
    ablation_models = ["RF1_Signal", "RF3_SigChSec", "RF4C_PlusAPCount", "RF4V_PlusSigVar", "RF5", "Stack5", "Client5_Fusion", "Fusion21"]
    summary_df[summary_df["model"].isin(ablation_models)].to_csv(map_dir / "feature_ablation_single_vs_multi_ap.csv", index=False)

    # Subgroup confusion matrices on seed 42 and 10-split average
    cm_rows = []
    for m in model_names:
        sub42 = pred_df[(pred_df["split_seed"] == 42) & (pred_df["model"] == m)]
        for sg_name, mask in [
            ("Overall", np.ones(len(sub42), dtype=bool)),
            ("Single_AP_Negatives_Only", (sub42["is_multi_ap"].to_numpy() == 0)),
            ("Multi_AP_Subgroup", (sub42["is_multi_ap"].to_numpy() == 1)),
        ]:
            part = sub42[mask]
            yt = part["y_true"].to_numpy()
            yp = part["pred"].to_numpy()
            tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            cm_rows.append({
                "split_seed": 42,
                "model": m,
                "subgroup": sg_name,
                "n_rows": len(part),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "fpr_pct": round(float(fp / (fp + tn) * 100.0) if (fp + tn) else 0.0, 2),
                "recall_pct": round(float(tp / (tp + fn) * 100.0) if (tp + fn) else float("nan"), 2),
            })
    pd.DataFrame(cm_rows).to_csv(map_dir / "subgroup_confusion_matrices.csv", index=False)

    # Feature importance & dataset structural bias audit
    mean_imp = np.mean(rf5_importances, axis=0)
    std_imp = np.std(rf5_importances, axis=0, ddof=1)
    bias_rows = []
    for col, mu, sd in zip(F5_COLS, mean_imp, std_imp):
        leg_vals = df.loc[df["Label"] == "Legit", col].to_numpy(dtype=float)
        fak_vals = df.loc[df["Label"] == "Fake", col].to_numpy(dtype=float)
        ks_stat, ks_p = stats.ks_2samp(leg_vals, fak_vals)
        bias_rows.append({
            "feature": col,
            "rf5_gini_importance_mean": round(float(mu), 4),
            "rf5_gini_importance_std": round(float(sd), 4),
            "legit_mean": round(float(np.mean(leg_vals)), 3),
            "legit_median": round(float(np.median(leg_vals)), 3),
            "fake_mean": round(float(np.mean(fak_vals)), 3),
            "fake_median": round(float(np.median(fak_vals)), 3),
            "ks_statistic_legit_vs_fake": round(float(ks_stat), 4),
            "ks_pvalue": float(ks_p),
        })
    pd.DataFrame(bias_rows).to_csv(map_dir / "feature_importance_and_bias.csv", index=False)

    # Case-mix reweighting F(q) = (1 - q)*f1 + q*f2 across all 10 seeds (RF1 vs RF5 vs Stack5)
    mix_rows = []
    rf1_sens = sens_df[sens_df["model"] == "RF1_Signal"].set_index("split_seed")
    rf5_sens = sens_df[sens_df["model"] == "RF5"].set_index("split_seed")
    st5_sens = sens_df[sens_df["model"] == "Stack5"].set_index("split_seed")
    for q in [0.0, 0.25, 58.0 / 140.0, 0.50, 0.75, 1.0]:
        rf1_fq = (1 - q) * rf1_sens["single_ap_fpr"] + q * rf1_sens["multi_ap_fpr"]
        rf5_fq = (1 - q) * rf5_sens["single_ap_fpr"] + q * rf5_sens["multi_ap_fpr"]
        st5_fq = (1 - q) * st5_sens["single_ap_fpr"] + q * st5_sens["multi_ap_fpr"]
        mix_rows.append({
            "multi_ap_share_q_pct": round(q * 100.0, 2),
            "rf1_fpr_seed42_pct": round(float(rf1_fq.loc[42]) * 100.0, 2),
            "rf5_fpr_seed42_pct": round(float(rf5_fq.loc[42]) * 100.0, 2),
            "stack5_fpr_seed42_pct": round(float(st5_fq.loc[42]) * 100.0, 2),
            "rf1_fpr_10split_mean_pct": round(float(rf1_fq.mean()) * 100.0, 2),
            "rf5_fpr_10split_mean_pct": round(float(rf5_fq.mean()) * 100.0, 2),
            "rf5_worse_than_rf1_splits": int((rf5_fq > rf1_fq).sum()),
        })
    pd.DataFrame(mix_rows).to_csv(map_dir / "case_mix_crossover.csv", index=False)

    # Phase 5: 07_Statistical_Analysis
    stat_dir = RESEARCH_DIR / "07_Statistical_Analysis"
    stat_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    unique_ssids = np.array(sorted(df["SSID"].unique()))
    ssid_to_idx = {s: df.index[df["SSID"] == s].to_numpy() for s in unique_ssids}

    stat_rows = []
    pairs = [
        ("RF5", "RF1_Signal", "Primary 5-feature RF vs Signal-only RF1"),
        ("Stack5", "RF5", "Stacked Ensemble vs RF5 on identical 5 inputs"),
        ("RF5", "RF3_SigChSec", "Adding AP_Count+SigVar vs Channel+Security only"),
        ("RF4C_PlusAPCount", "RF3_SigChSec", "Adding AP_Count alone to RF3"),
        ("RF4V_PlusSigVar", "RF3_SigChSec", "Adding Signal_Var alone to RF3"),
        ("Client5_Fusion", "RF5", "Production Client5 EvidenceFusion vs RF5"),
        ("Fusion21", "RF5", "Offline 21-attr Fusion21 vs 5-feature RF5"),
    ]
    sub42_pivot = pred_df[pred_df["split_seed"] == 42].pivot(index="row_id", columns="model", values="pred")
    for mod_b, mod_a, desc in pairs:
        s_b = sens_df[sens_df["model"] == mod_b].set_index("split_seed")
        s_a = sens_df[sens_df["model"] == mod_a].set_index("split_seed")
        diff_rec = (s_b["recall"] - s_a["recall"]) * 100.0
        diff_err = s_b["errors"] - s_a["errors"]
        diff_map_fpr = (s_b["multi_ap_fpr"] - s_a["multi_ap_fpr"]) * 100.0

        # Paired McNemar on seed 42 reference split
        p_b = sub42_pivot[mod_b].to_numpy()
        p_a = sub42_pivot[mod_a].to_numpy()
        corr_b = (p_b == y_all)
        corr_a = (p_a == y_all)
        n10 = int((corr_b & ~corr_a).sum())
        n01 = int((~corr_b & corr_a).sum())
        if (n10 + n01) > 0:
            mcn_p = float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue)
        else:
            mcn_p = 1.0

        # 10,000 paired cluster-bootstrap resamples by SSID on seed=42 held-out predictions
        boot_rec_diff = np.zeros(10000, dtype=float)
        boot_fpr_diff = np.zeros(10000, dtype=float)
        for b_i in range(10000):
            chosen_ssids = rng.choice(unique_ssids, size=len(unique_ssids), replace=True)
            idx_boot = np.concatenate([ssid_to_idx[s] for s in chosen_ssids])
            yt_b = y_all[idx_boot]
            pb_b = p_b[idx_boot]
            pa_b = p_a[idx_boot]
            pos_m = yt_b == 1
            neg_m = yt_b == 0
            rec_diff_val = (pb_b[pos_m].mean() - pa_b[pos_m].mean()) * 100.0 if pos_m.any() else 0.0
            fpr_diff_val = (pb_b[neg_m].mean() - pa_b[neg_m].mean()) * 100.0 if neg_m.any() else 0.0
            boot_rec_diff[b_i] = rec_diff_val
            boot_fpr_diff[b_i] = fpr_diff_val

        stat_rows.append({
            "comparison": desc,
            "model_b": mod_b,
            "model_a": mod_a,
            "ten_split_recall_diff_pp": round(float(diff_rec.mean()), 2),
            "ten_split_error_diff_mean": round(float(diff_err.mean()), 2),
            "ten_split_multi_ap_fpr_diff_pp": round(float(diff_map_fpr.mean()), 2),
            "splits_b_fewer_errors": int((diff_err < 0).sum()),
            "splits_tied": int((diff_err == 0).sum()),
            "splits_b_more_errors": int((diff_err > 0).sum()),
            "seed42_mcnemar_b_only_right": n10,
            "seed42_mcnemar_a_only_right": n01,
            "seed42_mcnemar_exact_p": round(mcn_p, 6),
            "seed42_boot10k_rec_diff_ci95_lo": round(float(np.percentile(boot_rec_diff, 2.5)), 2),
            "seed42_boot10k_rec_diff_ci95_hi": round(float(np.percentile(boot_rec_diff, 97.5)), 2),
            "seed42_boot10k_fpr_diff_ci95_lo": round(float(np.percentile(boot_fpr_diff, 2.5)), 2),
            "seed42_boot10k_fpr_diff_ci95_hi": round(float(np.percentile(boot_fpr_diff, 97.5)), 2),
            "independence_caveat": "10 partitions resample the same 230 rows; cluster-bootstrap p/CI reflects SSID resampling on seed 42 only, not 10 independent datasets.",
        })
    pd.DataFrame(stat_rows).to_csv(stat_dir / "paired_statistical_tests.csv", index=False)

    # Save Excel comparison workbook
    wb_path = ev_dir / "SentinelShield_Model_Comparison.xlsx"
    with pd.ExcelWriter(wb_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="10Split_Summary", index=False)
        summary_df[summary_df["model"].isin(seven_models)].to_excel(writer, sheet_name="Phase4_7Model_Compare", index=False)
        summary_df[summary_df["model"].isin(ablation_models)].to_excel(writer, sheet_name="Phase3_Feature_Ablation", index=False)
        pd.DataFrame(cm_rows).to_excel(writer, sheet_name="Subgroup_Confusions_S42", index=False)
        pd.DataFrame(bias_rows).to_excel(writer, sheet_name="Feature_Importance_Bias", index=False)
        pd.DataFrame(mix_rows).to_excel(writer, sheet_name="CaseMix_Crossover", index=False)
        pd.DataFrame(stat_rows).to_excel(writer, sheet_name="Statistical_Tests", index=False)
        cal_df.to_excel(writer, sheet_name="FPR5_Validation_Calib", index=False)

    # Record runtime environment manifest
    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, text=True).strip()
        git_branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_DIR, text=True).strip()
    except Exception:
        git_rev, git_branch = "unknown", "unknown"

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "git_branch": git_branch,
        "git_commit": git_rev,
        "dataset_seed": 42,
        "split_seeds": SPLIT_SEEDS,
        "n_rows": len(df),
        "n_legit": int((y_all == 0).sum()),
        "n_fake": int((y_all == 1).sum()),
        "n_unique_ssids": int(len(unique_ssids)),
        "single_ap_negatives": int((df["AP_Count"].eq(1) & (df["Label"] == "Legit")).sum()),
        "multi_ap_negatives": int((df["AP_Count"].ge(2) & (df["Label"] == "Legit")).sum()),
        "multi_ap_positives": int((df["AP_Count"].ge(2) & (df["Label"] == "Fake")).sum()),
    }
    (stat_dir / "environment_and_seed_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=== Phase 3-5 Reproducible Offline Benchmark Complete ===")
    print(summary_df[["model", "errors_mean", "accuracy_mean", "recall_mean", "f1_mean", "overall_fpr_mean", "multi_ap_fpr_mean", "single_ap_fpr_mean"]].to_string(index=False))
    return manifest


if __name__ == "__main__":
    run_benchmark()
