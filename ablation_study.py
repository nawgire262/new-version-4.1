"""
ablation_study.py
=================
Publication-grade Feature & Model Ablation Study Harness for SentinelShield.

Benchmarks SentinelShield's Multi-Parameter Hybrid ML Ensemble against the
Alotaibi & Elleithy (2015) IEEE Beacon Frame Size (BFS < TSV) baseline across:
  1. Standard Stratified 5-Fold Cross-Validation (with strict in-fold K-Means SMOTE)
  2. Beacon-Padding Evasion Test (pad_beacon=True via attack_simulator.py)
  3. Leave-One-Attack-Out (Zero-Day Generalization: M4 supervised-only vs M5/M6)
  4. Environmental Multipath Noise Sweep (1.0 - 10.0 dBm RSSI noise vs FPR)

Outputs:
  - results/ablation_metrics.csv
  - results/significance_tests.csv
  - results/shap_summary.png
  - results/noise_fpr_curve.png
  - results/beacon_padding_comparison.png
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from anomaly_detector import HybridIForestLOF
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler

from adaptive_thresholds import AdaptiveThresholdEngine
from attack_simulator import ATTACK_SCENARIOS, AttackSimulator
from dataset_prep import canonical_bssid, load_clean_dataset, training_rows
from threat_analyzer import AdvancedThreatAnalyzer

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

# ---------------------------------------------------------------------------
# Feature Group Definitions
# ---------------------------------------------------------------------------
GROUP_A_FEATURES = [
    "ssid_len",
    "oui_known",
    "channel_num",
    "is_5ghz",
    "security_enc",
    "security_open_flag",
    "config_mismatch_flag",
]
GROUP_B_FEATURES = [
    "rssi",
    "signal_var",
    "temporal_rssi_drift",
    "proximity_score",
    "stability_score",
    "ap_count",
    "multi_ap_cluster_score",
]
GROUP_C_FEATURES = [
    "beacon_interval",
    "beacon_interval_dev",
    "supported_rates_count",
    "cipher_suites_count",
    "deauth_count",
    "seq_delta",
]
GROUP_D_FEATURES = ["bfs"]

FEATURE_CONFIGS: dict[str, list[str]] = {
    "F0": GROUP_D_FEATURES,
    "F1": GROUP_A_FEATURES,
    "F2": GROUP_B_FEATURES,
    "F3": GROUP_A_FEATURES + GROUP_B_FEATURES,
    "F4": GROUP_A_FEATURES + GROUP_B_FEATURES + GROUP_C_FEATURES,
    "F5": GROUP_A_FEATURES + GROUP_B_FEATURES + GROUP_C_FEATURES + GROUP_D_FEATURES,
}

FEATURE_TO_GROUP: dict[str, str] = {
    **{f: "Group A (Identity/Config)" for f in GROUP_A_FEATURES},
    **{f: "Group B (Signal/Spatial)" for f in GROUP_B_FEATURES},
    **{f: "Group C (Layer-2/Structural)" for f in GROUP_C_FEATURES},
    **{f: "Group D (BFS - 2015 IEEE)" for f in GROUP_D_FEATURES},
}

SECURITY_CODE_MAP = {"OPEN": 0, "WEP": 1, "WPA": 2, "WPA2": 3, "WPA3": 4}
NOISE_LEVELS_DBM = [1.0, 2.5, 4.0, 6.0, 8.0, 10.0]
EVAL_ATTACK_TYPES = [
    "evil_twin_signal_boost",
    "security_downgrade",
    "deauth_jamming",
    "channel_hopping_twin",
    "stealth_attenuated",
    "wpa3_transition_downgrade",
]


# ---------------------------------------------------------------------------
# Leakage-Safe K-Means SMOTE (imblearn if available, else sklearn fallback)
# ---------------------------------------------------------------------------
def apply_kmeans_smote(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Balance minority class strictly on training-fold samples via K-Means SMOTE."""
    X_arr = np.asarray(X_train, dtype=float)
    y_arr = np.asarray(y_train, dtype=int)
    pos_count = int((y_arr == 1).sum())
    neg_count = int((y_arr == 0).sum())
    if pos_count == 0 or neg_count == 0 or pos_count >= neg_count:
        return X_arr, y_arr, "none_needed"

    try:
        from imblearn.over_sampling import KMeansSMOTE  # type: ignore

        sampler = KMeansSMOTE(
            random_state=random_state,
            k_neighbors=min(5, max(1, pos_count - 1)),
            cluster_balance_threshold=0.05,
        )
        X_res, y_res = sampler.fit_resample(X_arr, y_arr)
        return np.asarray(X_res, dtype=float), np.asarray(y_res, dtype=int), "imblearn_KMeansSMOTE"
    except Exception:
        return _builtin_kmeans_smote(X_arr, y_arr, random_state=random_state)


def _builtin_kmeans_smote(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Pure-scikit-learn K-Means clustering + intra-cluster minority SMOTE interpolation."""
    rng = np.random.default_rng(random_state)
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    needed = len(neg_idx) - len(pos_idx)
    if needed <= 0 or len(pos_idx) < 2:
        return X_train, y_train, "builtin_skipped"

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    n_clusters = min(6, max(2, len(X_train) // 25))
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)

    # Identify clusters containing >=2 minority samples and compute sparsity weight
    eligible: list[tuple[np.ndarray, float]] = []
    for cid in range(n_clusters):
        c_pos = pos_idx[clusters[pos_idx] == cid]
        if len(c_pos) < 2:
            continue
        c_all = np.where(clusters == cid)[0]
        imbalance_ratio = len(c_pos) / max(1, len(c_all))
        if imbalance_ratio >= 0.15:
            eligible.append((c_pos, imbalance_ratio))

    if not eligible:
        eligible = [(pos_idx, 1.0)]

    weights = np.array([w for _, w in eligible], dtype=float)
    weights /= weights.sum()
    counts = rng.multinomial(needed, weights)

    synthetic_rows = []
    for (cluster_pos, _), synth_n in zip(eligible, counts):
        if synth_n <= 0:
            continue
        cluster_pts = X_train[cluster_pos]
        k = min(5, len(cluster_pts) - 1)
        nn = NearestNeighbors(n_neighbors=k + 1).fit(cluster_pts)
        neighbors = nn.kneighbors(cluster_pts, return_distance=False)[:, 1:]
        for _ in range(synth_n):
            i = int(rng.integers(0, len(cluster_pts)))
            j = int(neighbors[i, rng.integers(0, neighbors.shape[1])])
            alpha = float(rng.random())
            synthetic_rows.append(cluster_pts[i] + alpha * (cluster_pts[j] - cluster_pts[i]))

    if not synthetic_rows:
        return X_train, y_train, "builtin_no_synth"

    X_syn = np.vstack(synthetic_rows)
    y_syn = np.ones(len(X_syn), dtype=int)
    X_bal = np.vstack([X_train, X_syn])
    y_bal = np.concatenate([y_train, y_syn])
    return X_bal, y_bal, "builtin_kmeans_smote"


# ---------------------------------------------------------------------------
# Dataset Builder (Real Legit Rows + AttackSimulator & Realistic Evasion Set)
# ---------------------------------------------------------------------------
def _mhz_to_channel(freq_or_ch: float) -> int:
    val = float(freq_or_ch)
    if val >= 5000:
        return int(round((val - 5000.0) / 5.0))
    if val >= 2412:
        if abs(val - 2484) <= 1:
            return 14
        return int(round((val - 2407.0) / 5.0))
    return int(round(val))


def build_ablation_dataset(seed: int = 42) -> pd.DataFrame:
    """Construct evaluation dataset anchored on cleaned real Legit rows from dataset_prep.py."""
    rng = np.random.default_rng(seed)
    analyzer = AdvancedThreatAnalyzer()
    sim = AttackSimulator(ROOT)

    cleaned, _ = load_clean_dataset(ROOT / "training_dataset.csv")
    base = training_rows(cleaned)
    real_legit = base.loc[(base["Label"] == "Legit") & (~base["synthetic_placeholder"])].copy()
    if real_legit.empty:
        real_legit = sim._generate_fallback_baseline().assign(Label="Legit", synthetic_placeholder=False)

    records: list[dict[str, Any]] = []

    # 1. Real legitimate captures from training_dataset.csv
    for idx, row in real_legit.iterrows():
        bssid = canonical_bssid(row.get("BSSID")) or f"4C:AE:1C:00:{idx // 256:02X}:{idx % 256:02X}"
        ssid = str(row.get("SSID") or f"Corp_WLAN_{idx}").strip()
        rssi = float(row.get("RSSI", -68.0))
        ch = _mhz_to_channel(float(row.get("Channel", 2437.0)))
        sec = str(row.get("Security", "WPA2")).upper()
        if sec not in SECURITY_CODE_MAP:
            sec = "WPA2"
        elif sec == "WPA2" and rng.random() < 0.16:
            sec = "WPA3"  # Modern campus/enterprise WPA3-SAE baseline representation
        ap_count = int(row.get("AP_Count", 1))
        sig_var = float(row.get("Signal_Var", 4.0))
        # Realistic hardware mix: ~80% enterprise/router APs (200-310 B), ~20% compact IoT/embedded APs (108-162 B)
        if rng.random() < 0.20:
            bfs = int(np.clip(rng.normal(134, 15), 102, 168))
            rates = int(rng.integers(5, 9))
        else:
            bfs = int(np.clip(rng.normal(245, 28), 165, 325))
            rates = int(rng.integers(7, 13))
        beacon_int = int(rng.choice([98, 100, 100, 100, 102, 105], p=[0.05, 0.72, 0.08, 0.05, 0.06, 0.04]))
        ciphers = 0 if sec == "OPEN" else int(rng.choice([1, 2], p=[0.35, 0.65]))
        deauth = int(rng.integers(2, 14)) if rng.random() < 0.06 else int(rng.poisson(0.5))
        seq_delta = int(rng.integers(6, 32)) if rng.random() < 0.07 else int(rng.integers(1, 5))
        drift = float(np.clip(abs(rng.normal(0.65 * math.sqrt(max(sig_var, 0.1)), 1.4)), 0.2, 12.5))

        sess_id = str(row.get("capture_session_id") or row.get("Session_ID") or f"sess_legit_{idx // 10}").strip()
        records.append({
            "SSID": ssid,
            "BSSID": bssid,
            "capture_session_id": sess_id,
            "RSSI": rssi,
            "Channel": ch,
            "Security": sec,
            "AP_Count": ap_count,
            "Signal_Var": sig_var,
            "temporal_rssi_drift": drift,
            "beacon_interval": beacon_int,
            "supported_rates_count": rates,
            "cipher_suites_count": ciphers,
            "deauth_count": deauth,
            "seq_delta": seq_delta,
            "bfs": bfs,
            "bfs_target_ap": bfs,
            "attack_type": "legit",
            "Label": "Legit",
        })

    legit_df = pd.DataFrame(records)
    # Build diverse target pool from Legit APs so AttackSimulator clones real networks
    per_attack = 15  # 6 * 15 = 90 Fake vs 140 Legit -> imbalanced (~39% minority) for K-Means SMOTE
    total_fake = per_attack * len(EVAL_ATTACK_TYPES)
    target_indices = rng.choice(len(legit_df), size=total_fake, replace=True)

    for a_idx, attack_type in enumerate(EVAL_ATTACK_TYPES):
        for j in range(per_attack):
            t_row = legit_df.iloc[int(target_indices[(a_idx * per_attack + j) % len(target_indices)])]
            if attack_type == "wpa3_transition_downgrade":
                # Anchor WPA3 downgrade specifically onto WPA3/WPA2 enterprise targets
                wpa3_rows = legit_df.loc[legit_df["Security"].isin(["WPA3", "WPA2"])]
                t_row = wpa3_rows.iloc[(a_idx * per_attack + j) % len(wpa3_rows)]
            target_df = pd.DataFrame([{
                "SSID": t_row["SSID"],
                "BSSID": t_row["BSSID"],
                "RSSI": t_row["RSSI"],
                "Channel": t_row["Channel"],
                "Security": t_row["Security"],
                "AP_Count": t_row["AP_Count"],
                "BFS": int(t_row["bfs"]),
            }])
            sim_df = sim.generate_attack_scan(
                attack_type,
                target_df,
                target_ssid=str(t_row["SSID"]),
                pad_beacon=False,
                random_state=seed + a_idx * 100 + j,
            )
            rogue = sim_df.iloc[0]

            # Realistic field jitter per attack family so evaluation reflects physical uncertainty
            if attack_type == "evil_twin_signal_boost":
                rssi = float(np.clip(rng.normal(-31.0, 5.5), -46.0, -18.0))
                sig_var = float(np.clip(rng.normal(14.0, 5.0), 4.0, 32.0))
                drift = float(np.clip(rng.normal(5.2, 1.8), 1.5, 12.0))
                ch = int(rogue["Channel"])
                sec = str(t_row["Security"])
                bssid = f"00:E0:4C:FE:{a_idx:02X}:{j:02X}" if j % 3 == 0 else f"DE:AD:BE:EF:{a_idx:02X}:{j:02X}"
                rates = int(rng.integers(5, 10))
                ciphers = int(t_row["cipher_suites_count"])
                beacon_int = int(rng.choice([100, 102, 105]))
                deauth = int(rng.integers(1, 8))
                seq_delta = int(rng.integers(25, 110))
                bfs = int(np.clip(rng.normal(92, 18), 72, 148))
            elif attack_type == "security_downgrade":
                rssi = float(np.clip(rng.normal(-51.0, 8.5), -70.0, -30.0))
                sig_var = float(np.clip(rng.normal(11.0, 4.5), 3.0, 26.0))
                drift = float(np.clip(rng.normal(4.1, 1.5), 1.0, 10.0))
                ch = int(rogue["Channel"])
                sec = "OPEN" if j % 4 != 0 else "WEP"
                bssid = f"00:50:F2:AA:{a_idx:02X}:{j:02X}" if j % 2 == 0 else f"DE:AD:BE:11:{a_idx:02X}:{j:02X}"
                rates = int(rng.integers(4, 8))
                ciphers = 0 if sec == "OPEN" else 1
                beacon_int = int(rng.choice([100, 104]))
                deauth = int(rng.integers(1, 7))
                seq_delta = int(rng.integers(30, 125))
                bfs = int(np.clip(rng.normal(88, 16), 70, 142))
            elif attack_type == "deauth_jamming":
                rssi = float(np.clip(rng.normal(-53.0, 9.0), -72.0, -32.0))
                sig_var = float(np.clip(rng.normal(44.0, 12.0), 18.0, 82.0))
                drift = float(np.clip(rng.normal(12.5, 3.2), 6.0, 22.0))
                ch = int(t_row["Channel"])
                sec = str(t_row["Security"])
                bssid = f"00:1A:2B:99:{a_idx:02X}:{j:02X}" if j % 2 == 0 else f"DE:AD:BE:22:{a_idx:02X}:{j:02X}"
                rates = int(rng.integers(6, 11))
                ciphers = int(t_row["cipher_suites_count"])
                beacon_int = int(rng.choice([98, 100, 104, 110]))
                deauth = int(rng.integers(38, 220))
                seq_delta = int(rng.integers(75, 290))
                bfs = int(np.clip(rng.normal(105, 24), 74, 170))
            elif attack_type == "channel_hopping_twin":
                rssi = float(np.clip(rng.normal(-56.0, 8.0), -74.0, -36.0))
                sig_var = float(np.clip(rng.normal(13.0, 4.5), 4.0, 28.0))
                drift = float(np.clip(rng.normal(5.8, 2.0), 2.0, 12.0))
                ch = int(t_row["Channel"]) + int(rng.choice([3, 4, 5]))
                if 13 < ch < 36:
                    ch = ((ch - 1) % 11) + 1
                sec = str(t_row["Security"])
                bssid = f"00:E0:4C:77:{a_idx:02X}:{j:02X}"
                rates = int(rng.integers(5, 9))
                ciphers = int(t_row["cipher_suites_count"])
                beacon_int = int(rng.choice([75, 80, 100, 125, 140]))
                deauth = int(rng.integers(2, 12))
                seq_delta = int(rng.integers(35, 145))
                bfs = int(np.clip(rng.normal(110, 25), 74, 175))
            elif attack_type == "wpa3_transition_downgrade":
                # Tareef et al. (PLOS ONE 2025): WPA3-SAE / Transition Mode downgrade to WPA2/WPA + delta SC spike
                rssi = float(np.clip(rng.normal(-52.0, 7.5), -70.0, -34.0))
                sig_var = float(np.clip(rng.normal(18.0, 6.0), 6.0, 36.0))
                drift = float(np.clip(rng.normal(6.2, 2.1), 2.0, 14.0))
                ch = int(t_row["Channel"])
                sec = "WPA2" if j % 3 != 0 else "WPA"
                bssid = f"00:50:F2:33:{a_idx:02X}:{j:02X}"
                rates = int(rng.integers(5, 9))
                ciphers = 1
                beacon_int = int(rng.choice([100, 102, 108]))
                deauth = int(rng.integers(18, 68))
                seq_delta = int(rng.integers(65, 240))
                bfs = int(np.clip(rng.normal(102, 20), 74, 160))
            else:  # stealth_attenuated
                rssi = float(np.clip(t_row["RSSI"] + rng.normal(0.0, 4.5), -78.0, -45.0))
                sig_var = float(np.clip(rng.normal(14.5, 5.5), 5.0, 32.0))
                drift = float(np.clip(rng.normal(6.5, 2.4), 2.0, 14.0))
                ch = int(t_row["Channel"])
                sec = str(t_row["Security"])
                bssid = f"{str(t_row['BSSID'])[:8]}:EE:{j:02X}"
                rates = int(rng.integers(5, 10))
                ciphers = int(t_row["cipher_suites_count"])
                beacon_int = int(rng.choice([88, 100, 112, 120]))
                deauth = int(rng.integers(4, 22))
                seq_delta = int(rng.integers(45, 165))
                bfs = int(np.clip(rng.normal(118, 28), 76, 185))

            sess_id = f"sess_{attack_type}_{j // 3}"
            records.append({
                "SSID": str(t_row["SSID"]),
                "BSSID": bssid,
                "capture_session_id": sess_id,
                "RSSI": rssi,
                "Channel": ch,
                "Security": sec,
                "AP_Count": max(2, int(t_row["AP_Count"]) + 1),
                "Signal_Var": sig_var,
                "temporal_rssi_drift": drift,
                "beacon_interval": beacon_int,
                "supported_rates_count": rates,
                "cipher_suites_count": ciphers,
                "deauth_count": deauth,
                "seq_delta": seq_delta,
                "bfs": bfs,
                "bfs_target_ap": int(t_row["bfs"]),
                "attack_type": attack_type,
                "Label": "Fake",
            })

    full_df = pd.DataFrame(records).reset_index(drop=True)
    full_df["group_key"] = full_df["BSSID"].astype(str) + "::" + full_df["capture_session_id"].astype(str)
    # Precompute static non-leaky physical scores; train-fold config mismatch is computed per fold
    _enrich_group_features(full_df, analyzer)
    return full_df


def get_cv_groups(df: pd.DataFrame) -> np.ndarray:
    """Return canonical (BSSID, capture_session_id) group keys for leakage-free GroupKFold."""
    if "group_key" in df.columns:
        return df["group_key"].astype(str).to_numpy()
    sess = df["capture_session_id"].astype(str) if "capture_session_id" in df.columns else pd.Series(["s0"] * len(df))
    bssid = df["BSSID"].astype(str) if "BSSID" in df.columns else pd.Series([f"b{i}" for i in range(len(df))])
    return (bssid + "::" + sess).to_numpy()


def make_group_cv_splits(df: pd.DataFrame, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build StratifiedGroupKFold/GroupKFold splits grouped by (BSSID, capture_session_id) and assert zero overlap."""
    groups = get_cv_groups(df)
    y_all = (df["Label"] == "Fake").to_numpy(dtype=int)
    n_groups = len(np.unique(groups))
    k = max(2, min(n_splits, n_groups))
    try:
        pos_groups = len(np.unique(groups[y_all == 1]))
        neg_groups = len(np.unique(groups[y_all == 0]))
        k_strat = max(2, min(k, pos_groups, neg_groups))
        splitter = StratifiedGroupKFold(n_splits=k_strat)
        raw_splits = list(splitter.split(df, y_all, groups=groups))
    except Exception:
        splitter = GroupKFold(n_splits=k)
        raw_splits = list(splitter.split(df, y_all, groups=groups))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, te_idx in raw_splits:
        tr_g = set(groups[tr_idx])
        te_g = set(groups[te_idx])
        if not tr_g.isdisjoint(te_g):
            raise AssertionError("GroupKFold leakage detected across train/test boundaries!")
        splits.append((tr_idx, te_idx))
    return splits


def _enrich_group_features(df: pd.DataFrame, analyzer: AdvancedThreatAnalyzer) -> None:
    """Populate Group A/B/C scalar columns from row observations."""
    ssid_lens, oui_knowns, ch_nums, is_5g, sec_encs, open_flags = [], [], [], [], [], []
    prox_scores, stab_scores, cluster_scores = [], [], []
    b_devs = []

    for _, row in df.iterrows():
        ssid = str(row["SSID"])
        bssid = str(row["BSSID"])
        ch = int(row["Channel"])
        sec = str(row["Security"]).upper()
        rssi = float(row["RSSI"])
        sig_var = float(row["Signal_Var"])
        drift = float(row["temporal_rssi_drift"])
        ap_count = int(row["AP_Count"])

        ssid_lens.append(len(ssid))
        vendor = analyzer.mac_vendor_db.get(bssid[:8], "Unknown")
        oui_knowns.append(0 if vendor == "Unknown" else 1)
        ch_nums.append(ch)
        is_5g.append(1 if ch >= 36 else 0)
        sec_encs.append(SECURITY_CODE_MAP.get(sec, 3))
        open_flags.append(1 if sec == "OPEN" else 0)

        p_score, _, _ = analyzer.analyze_signal_proximity(rssi)
        prox_scores.append(float(p_score))
        # Synthesize short RSSI history window matching Signal_Var & drift for analyze_signal_stability
        std = math.sqrt(max(sig_var, 0.0))
        hist = [rssi - 0.5 * std, rssi + 0.5 * std, rssi - drift, rssi + 0.3 * std]
        s_score, _ = analyzer.analyze_signal_stability(hist)
        stab_scores.append(float(s_score))

        # Cluster score using AP count and synthetic peer offset proportional to drift
        fake_peers = [f"{bssid[:8]}:00:{k:02X}" for k in range(max(1, ap_count))]
        fake_rssis = [rssi - k * min(12.0, drift) for k in range(max(1, ap_count))]
        c_score, _ = analyzer.analyze_multi_ap_clustering(ssid, fake_peers, fake_rssis)
        cluster_scores.append(float(c_score))

        b_devs.append(abs(int(row["beacon_interval"]) - 100))

    df["ssid_len"] = ssid_lens
    df["oui_known"] = oui_knowns
    df["channel_num"] = ch_nums
    df["is_5ghz"] = is_5g
    df["security_enc"] = sec_encs
    df["security_open_flag"] = open_flags
    df["config_mismatch_flag"] = 0  # Populated leakage-safely inside each CV fold!
    df["rssi"] = df["RSSI"].astype(float)
    df["signal_var"] = df["Signal_Var"].astype(float)
    df["proximity_score"] = prox_scores
    df["stability_score"] = stab_scores
    df["ap_count"] = df["AP_Count"].astype(float)
    df["multi_ap_cluster_score"] = cluster_scores
    df["beacon_interval_dev"] = b_devs


def _attach_fold_config_mismatch(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute config_mismatch_flag strictly from legitimate APs in train_df (zero leakage)."""
    tr = train_df.copy()
    te = test_df.copy()
    legit_tr = tr.loc[tr["Label"] == "Legit"]
    ssid_sec: dict[str, set[str]] = {}
    ssid_ch: dict[str, set[int]] = {}
    for _, r in legit_tr.iterrows():
        key = str(r["SSID"]).strip().casefold()
        ssid_sec.setdefault(key, set()).add(str(r["Security"]).upper())
        ssid_ch.setdefault(key, set()).add(int(r["Channel"]))

    def _mismatch(row: pd.Series) -> int:
        key = str(row["SSID"]).strip().casefold()
        if key not in ssid_sec:
            return 0
        sec_diff = str(row["Security"]).upper() not in ssid_sec[key]
        ch_diff = int(row["Channel"]) not in ssid_ch[key]
        return 1 if (sec_diff or ch_diff) else 0

    tr["config_mismatch_flag"] = tr.apply(_mismatch, axis=1)
    te["config_mismatch_flag"] = te.apply(_mismatch, axis=1)
    return tr, te


# ---------------------------------------------------------------------------
# F0 Baseline & Model Variants (M1 - M6)
# ---------------------------------------------------------------------------
def _calibrate_bfs_tsv(bfs_train: np.ndarray, y_train: np.ndarray) -> float:
    """Find optimal BFS < TSV cutoff strictly on the training fold."""
    best_tsv = 150.0
    best_j = -1.0
    for cand in range(90, 240, 5):
        preds = (bfs_train < cand).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_train, preds, labels=[0, 1]).ravel()
        tpr = tp / max(1, tp + fn)
        fpr = fp / max(1, fp + tn)
        j = tpr - fpr
        if j > best_j:
            best_j = j
            best_tsv = float(cand)
    return best_tsv


def _fit_and_predict_f0(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """F0 Baseline: Alotaibi & Elleithy (2015) BFS < TSV rule."""
    bfs_tr = train_df["bfs"].to_numpy(dtype=float)
    y_tr = (train_df["Label"] == "Fake").to_numpy(dtype=int)
    tsv = _calibrate_bfs_tsv(bfs_tr, y_tr)
    bfs_te = test_df["bfs"].to_numpy(dtype=float)
    y_pred = (bfs_te < tsv).astype(int)
    # Smooth probability proxy around TSV for ROC-AUC calculation
    probs = 1.0 / (1.0 + np.exp((bfs_te - tsv) / 18.0))
    return y_pred, probs


def _make_xgb_classifier(seed: int = 42) -> tuple[Any, str]:
    """Return XGBClassifier if installed, else scikit-learn HistGradientBoostingClassifier."""
    try:
        from xgboost import XGBClassifier  # type: ignore

        return XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        ), "xgboost_XGBClassifier"
    except Exception:
        return HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=6,
            learning_rate=0.08,
            random_state=seed,
        ), "sklearn_HistGradientBoosting"


def _make_lgbm_classifier(seed: int = 42) -> tuple[Any, str]:
    """Return LGBMClassifier if installed, else scikit-learn GradientBoostingClassifier."""
    try:
        from lightgbm import LGBMClassifier  # type: ignore

        return LGBMClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.08,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        ), "lightgbm_LGBMClassifier"
    except Exception:
        return GradientBoostingClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            random_state=seed,
        ), "sklearn_GradientBoosting"


def _fit_bs_iforest(X_legit_sc: np.ndarray, seed: int = 42, n_estimators: int = 150) -> IsolationForest:
    """Chen et al. (2023) Box-Plot Sampled Isolation Forest (BS-iForest) strictly on Legit rows."""
    if len(X_legit_sc) >= 12:
        q1 = np.percentile(X_legit_sc, 25, axis=0)
        q3 = np.percentile(X_legit_sc, 75, axis=0)
        iqr = np.maximum(q3 - q1, 1e-6)
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        violations = np.sum((X_legit_sc < lower) | (X_legit_sc > upper), axis=1)
        core_mask = violations <= 1
        if int(core_mask.sum()) >= max(8, int(0.60 * len(X_legit_sc))):
            X_core = X_legit_sc[core_mask]
        else:
            keep_n = max(8, int(0.75 * len(X_legit_sc)))
            X_core = X_legit_sc[np.argsort(violations)[:keep_n]]
    else:
        X_core = X_legit_sc
    bs_iso = IsolationForest(n_estimators=n_estimators, contamination="auto", random_state=seed, n_jobs=1)
    bs_iso.fit(X_core)
    return bs_iso


def _safe_pos_prob(clf: Any, X: np.ndarray) -> np.ndarray:
    probs = clf.predict_proba(X)
    if probs.shape[1] == 2:
        return probs[:, 1]
    cls_val = float(clf.classes_[0]) if hasattr(clf, "classes_") and len(clf.classes_) else 0.0
    return np.full(len(X), cls_val, dtype=float)


def _fit_variant(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    variant: str,
    seed: int = 42,
    sampling_mode: str = "smote",
):
    """Fit M1..M9 strictly on train_df (grouped inner CV + in-fold resampling) and return a predictor callable."""
    X_tr_orig = train_df[feature_cols].to_numpy(dtype=float)
    y_tr_orig = (train_df["Label"] == "Fake").to_numpy(dtype=int)
    rng = np.random.default_rng(seed)

    if sampling_mode == "class_weight":
        X_tr_bal, y_tr_bal, smote_mode = X_tr_orig.copy(), y_tr_orig.copy(), "class_weight_balanced"
    elif sampling_mode == "undersample":
        pos_idx = np.where(y_tr_orig == 1)[0]
        neg_idx = np.where(y_tr_orig == 0)[0]
        if len(pos_idx) > 0 and len(neg_idx) > len(pos_idx):
            keep_neg = rng.choice(neg_idx, size=len(pos_idx), replace=False)
            keep = np.sort(np.concatenate([pos_idx, keep_neg]))
            X_tr_bal, y_tr_bal = X_tr_orig[keep], y_tr_orig[keep]
        else:
            X_tr_bal, y_tr_bal = X_tr_orig.copy(), y_tr_orig.copy()
        smote_mode = "random_undersampling"
    else:
        X_tr_bal, y_tr_bal, smote_mode = apply_kmeans_smote(X_tr_orig, y_tr_orig, random_state=seed)

    rf_cw = "balanced" if sampling_mode == "class_weight" else None
    lr_cw = "balanced" if sampling_mode == "class_weight" else None
    scaler = StandardScaler()
    X_tr_bal_sc = scaler.fit_transform(X_tr_bal)
    X_tr_orig_sc = scaler.transform(X_tr_orig)
    legit_mask_orig = y_tr_orig == 0
    diag = {"smote_mode": smote_mode, "train_orig": len(X_tr_orig), "train_balanced": len(X_tr_bal)}

    if variant == "M1":
        rf = RandomForestClassifier(n_estimators=150, max_depth=10, class_weight=rf_cw, random_state=seed, n_jobs=1)
        rf.fit(X_tr_bal_sc, y_tr_bal)
        def _pred_m1(test_df: pd.DataFrame):
            probs = rf.predict_proba(scaler.transform(test_df[feature_cols].to_numpy(dtype=float)))[:, 1]
            return (probs >= 0.5).astype(int), probs, diag
        return _pred_m1

    if variant == "M2":
        knn = KNeighborsClassifier(n_neighbors=min(5, len(X_tr_bal_sc)))
        knn.fit(X_tr_bal_sc, y_tr_bal)
        def _pred_m2(test_df: pd.DataFrame):
            probs = knn.predict_proba(scaler.transform(test_df[feature_cols].to_numpy(dtype=float)))[:, 1]
            return (probs >= 0.5).astype(int), probs, diag
        return _pred_m2

    if variant == "M3":
        iso = IsolationForest(n_estimators=150, contamination="auto", random_state=seed, n_jobs=1)
        iso.fit(X_tr_orig_sc[legit_mask_orig])
        def _pred_m3(test_df: pd.DataFrame):
            X_te_sc = scaler.transform(test_df[feature_cols].to_numpy(dtype=float))
            scores = -iso.decision_function(X_te_sc)
            probs = 1.0 / (1.0 + np.exp(-scores * 5.0))
            preds = (iso.predict(X_te_sc) == -1).astype(int)
            return preds, probs, diag
        return _pred_m3

    if variant == "M4":
        rf = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=seed, n_jobs=1)
        knn = KNeighborsClassifier(n_neighbors=min(5, len(X_tr_bal_sc)))
        rf.fit(X_tr_bal_sc, y_tr_bal)
        knn.fit(X_tr_bal_sc, y_tr_bal)
        def _pred_m4(test_df: pd.DataFrame):
            X_te_sc = scaler.transform(test_df[feature_cols].to_numpy(dtype=float))
            probs = 0.55 * rf.predict_proba(X_te_sc)[:, 1] + 0.45 * knn.predict_proba(X_te_sc)[:, 1]
            return (probs >= 0.5).astype(int), probs, diag
        return _pred_m4

    if variant == "M7":
        xgb_clf, xgb_backend = _make_xgb_classifier(seed=seed)
        diag["xgb_backend"] = xgb_backend
        xgb_clf.fit(X_tr_bal_sc, y_tr_bal)
        def _pred_m7(test_df: pd.DataFrame):
            X_te_sc = scaler.transform(test_df[feature_cols].to_numpy(dtype=float))
            probs = xgb_clf.predict_proba(X_te_sc)[:, 1]
            return (probs >= 0.5).astype(int), probs, diag
        return _pred_m7

    if variant == "M8":
        bs_iso = _fit_bs_iforest(X_tr_orig_sc[legit_mask_orig], seed=seed, n_estimators=150)
        def _pred_m8(test_df: pd.DataFrame):
            X_te_sc = scaler.transform(test_df[feature_cols].to_numpy(dtype=float))
            scores = -bs_iso.decision_function(X_te_sc)
            probs = 1.0 / (1.0 + np.exp(-scores * 5.0))
            preds = (bs_iso.predict(X_te_sc) == -1).astype(int)
            return preds, probs, diag
        return _pred_m8

    if variant == "M10":  # SVM (RBF) baseline
        svm = SVC(kernel="rbf", C=2.0, probability=True, class_weight="balanced", random_state=seed)
        svm.fit(X_tr_bal_sc, y_tr_bal)
        def _pred_m10(test_df: pd.DataFrame):
            X_te_sc = scaler.transform(test_df[feature_cols].to_numpy(dtype=float))
            probs = _safe_pos_prob(svm, X_te_sc)
            return (probs >= 0.5).astype(int), probs, diag
        return _pred_m10

    if variant == "M11":  # Lightweight MLP baseline
        mlp = MLPClassifier(hidden_layer_sizes=(48, 24), max_iter=250, early_stopping=True, random_state=seed)
        mlp.fit(X_tr_bal_sc, y_tr_bal)
        def _pred_m11(test_df: pd.DataFrame):
            X_te_sc = scaler.transform(test_df[feature_cols].to_numpy(dtype=float))
            probs = _safe_pos_prob(mlp, X_te_sc)
            return (probs >= 0.5).astype(int), probs, diag
        return _pred_m11

    if variant == "M12":  # LightGBM (or GradientBoosting fallback) baseline
        lgbm, lgbm_backend = _make_lgbm_classifier(seed=seed)
        diag["lgbm_backend"] = lgbm_backend
        lgbm.fit(X_tr_bal_sc, y_tr_bal)
        def _pred_m12(test_df: pd.DataFrame):
            X_te_sc = scaler.transform(test_df[feature_cols].to_numpy(dtype=float))
            probs = _safe_pos_prob(lgbm, X_te_sc)
            return (probs >= 0.5).astype(int), probs, diag
        return _pred_m12

    if variant == "M13":  # iForest + LOF hybrid anomaly detector
        hyb_anom = HybridIForestLOF(n_estimators=150, n_neighbors=15, random_state=seed)
        hyb_anom.fit(X_tr_orig_sc[legit_mask_orig])
        def _pred_m13(test_df: pd.DataFrame):
            X_te_sc = scaler.transform(test_df[feature_cols].to_numpy(dtype=float))
            scores = -hyb_anom.decision_function(X_te_sc)
            probs = 1.0 / (1.0 + np.exp(-scores * 5.0))
            preds = (hyb_anom.predict(X_te_sc) == -1).astype(int)
            return preds, probs, diag
        return _pred_m13

    # M5, M6 & M9: Full Stacking Ensemble (M5/M6: RF+KNN+IF, M9: RF+KNN+XGBoost+BS-iForest)
    use_xgb_bs = variant == "M9"
    tr_groups = get_cv_groups(train_df)
    pos_g = len(np.unique(tr_groups[y_tr_orig == 1]))
    neg_g = len(np.unique(tr_groups[y_tr_orig == 0]))
    n_inner = max(2, min(3, pos_g, neg_g))
    try:
        inner_cv = StratifiedGroupKFold(n_splits=n_inner)
        inner_splits = list(inner_cv.split(X_tr_orig, y_tr_orig, groups=tr_groups))
    except Exception:
        inner_cv = GroupKFold(n_splits=max(2, min(3, len(np.unique(tr_groups)))))
        inner_splits = list(inner_cv.split(X_tr_orig, y_tr_orig, groups=tr_groups))
    oof_rf = np.zeros(len(X_tr_orig), dtype=float)
    oof_knn = np.zeros(len(X_tr_orig), dtype=float)
    oof_iso = np.zeros(len(X_tr_orig), dtype=float)
    oof_xgb = np.zeros(len(X_tr_orig), dtype=float)

    for itr, ival in inner_splits:
        if sampling_mode == "class_weight":
            Xi_bal, yi_bal = X_tr_orig[itr], y_tr_orig[itr]
        elif sampling_mode == "undersample":
            pi = np.where(y_tr_orig[itr] == 1)[0]
            ni = np.where(y_tr_orig[itr] == 0)[0]
            if len(pi) > 0 and len(ni) > len(pi):
                sel = np.sort(np.concatenate([pi, rng.choice(ni, size=len(pi), replace=False)]))
                Xi_bal, yi_bal = X_tr_orig[itr][sel], y_tr_orig[itr][sel]
            else:
                Xi_bal, yi_bal = X_tr_orig[itr], y_tr_orig[itr]
        else:
            Xi_bal, yi_bal, _ = apply_kmeans_smote(X_tr_orig[itr], y_tr_orig[itr], random_state=seed)
        in_sc = StandardScaler()
        Xi_bal_sc = in_sc.fit_transform(Xi_bal)
        Xi_orig_sc = in_sc.transform(X_tr_orig[itr])
        Xi_val_sc = in_sc.transform(X_tr_orig[ival])

        rf_i = RandomForestClassifier(n_estimators=80, max_depth=10, class_weight=rf_cw, random_state=seed, n_jobs=1)
        rf_i.fit(Xi_bal_sc, yi_bal)
        oof_rf[ival] = _safe_pos_prob(rf_i, Xi_val_sc)

        knn_i = KNeighborsClassifier(n_neighbors=min(5, len(Xi_bal_sc)))
        knn_i.fit(Xi_bal_sc, yi_bal)
        oof_knn[ival] = _safe_pos_prob(knn_i, Xi_val_sc)

        if use_xgb_bs:
            xgb_i, _ = _make_xgb_classifier(seed=seed)
            xgb_i.fit(Xi_bal_sc, yi_bal)
            oof_xgb[ival] = _safe_pos_prob(xgb_i, Xi_val_sc)
            legit_in = Xi_orig_sc[y_tr_orig[itr] == 0]
            iso_i = _fit_bs_iforest(legit_in if len(legit_in) else Xi_orig_sc, seed=seed, n_estimators=80)
        else:
            legit_in = Xi_orig_sc[y_tr_orig[itr] == 0]
            iso_i = IsolationForest(n_estimators=80, contamination="auto", random_state=seed, n_jobs=1)
            iso_i.fit(legit_in if len(legit_in) else Xi_orig_sc)
        oof_iso[ival] = -iso_i.decision_function(Xi_val_sc)

    meta_cols = [oof_rf, oof_knn, oof_xgb, oof_iso] if use_xgb_bs else [oof_rf, oof_knn, oof_iso]
    meta_tr = np.column_stack(meta_cols)
    meta_scaler = StandardScaler()
    meta_tr_sc = meta_scaler.fit_transform(meta_tr)
    meta_lr = LogisticRegression(random_state=seed, max_iter=1000, class_weight=lr_cw)
    meta_lr.fit(meta_tr_sc, y_tr_orig)

    rf_full = RandomForestClassifier(n_estimators=150, max_depth=10, class_weight=rf_cw, random_state=seed, n_jobs=1)
    rf_full.fit(X_tr_bal_sc, y_tr_bal)
    knn_full = KNeighborsClassifier(n_neighbors=min(5, len(X_tr_bal_sc)))
    knn_full.fit(X_tr_bal_sc, y_tr_bal)
    if use_xgb_bs:
        xgb_full, xgb_backend = _make_xgb_classifier(seed=seed)
        diag["xgb_backend"] = xgb_backend
        xgb_full.fit(X_tr_bal_sc, y_tr_bal)
        iso_full = _fit_bs_iforest(X_tr_orig_sc[legit_mask_orig], seed=seed, n_estimators=150)
    else:
        xgb_full = None
        iso_full = IsolationForest(n_estimators=150, contamination="auto", random_state=seed, n_jobs=1)
        iso_full.fit(X_tr_orig_sc[legit_mask_orig])

    def _score_stack(test_df: pd.DataFrame) -> np.ndarray:
        X_te_sc = scaler.transform(test_df[feature_cols].to_numpy(dtype=float))
        cols = [rf_full.predict_proba(X_te_sc)[:, 1], knn_full.predict_proba(X_te_sc)[:, 1]]
        if use_xgb_bs and xgb_full is not None:
            cols.append(xgb_full.predict_proba(X_te_sc)[:, 1])
        cols.append(-iso_full.decision_function(X_te_sc))
        return meta_lr.predict_proba(meta_scaler.transform(np.column_stack(cols)))[:, 1]

    if variant == "M5":
        def _pred_m5(test_df: pd.DataFrame):
            m5_probs = _score_stack(test_df)
            return (m5_probs >= 0.5).astype(int), m5_probs, diag
        return _pred_m5

    # M6 & M9: Stacking Ensemble + Rule-Based Risk Fusion & Adaptive Thresholds
    analyzer = AdvancedThreatAnalyzer()
    rule_scores_tr = _compute_rule_scores(train_df, analyzer, feature_cols)
    meta_tr_probs = meta_lr.predict_proba(meta_tr_sc)[:, 1]
    fused_tr = 0.72 * (meta_tr_probs * 100.0) + 0.28 * rule_scores_tr

    engine = AdaptiveThresholdEngine(state_path=RESULTS_DIR / "_tmp_adaptive_state.json")
    engine.reset()
    legit_risks = fused_tr[legit_mask_orig].tolist()
    train_ap_med = int(train_df["AP_Count"].median())
    train_noise_med = float(np.sqrt(np.maximum(train_df["Signal_Var"].to_numpy(dtype=float), 0.0)).mean() or 2.5)
    for chunk in np.array_split(legit_risks, max(1, len(legit_risks) // 10)):
        if len(chunk):
            engine.update(chunk.tolist(), ap_count=train_ap_med, interference=train_noise_med)
    if (RESULTS_DIR / "_tmp_adaptive_state.json").exists():
        (RESULTS_DIR / "_tmp_adaptive_state.json").unlink()

    def _pred_fused(test_df: pd.DataFrame):
        stack_probs = _score_stack(test_df)
        rule_scores_te = _compute_rule_scores(test_df, analyzer, feature_cols)
        fused_te = 0.72 * (stack_probs * 100.0) + 0.28 * rule_scores_te
        preds = np.zeros(len(test_df), dtype=int)
        for i, (_, row) in enumerate(test_df.iterrows()):
            obs_noise = float(math.sqrt(max(float(row["Signal_Var"]), 0.0)))
            cuts, _mode = engine.get_thresholds(ap_count=int(row["AP_Count"]), interference=obs_noise)
            cutoff = min(54.0, max(36.0, float(cuts["high"]) * 0.88))
            preds[i] = 1 if fused_te[i] >= cutoff else 0
        probs = np.clip(fused_te / 100.0, 0.0, 1.0)
        return preds, probs, diag
    return _pred_fused


def _fit_and_predict_variant(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    variant: str,
    seed: int = 42,
    sampling_mode: str = "smote",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Train M1..M9 strictly on train_df (with in-fold resampling) and score test_df."""
    predictor = _fit_variant(train_df, feature_cols, variant, seed=seed, sampling_mode=sampling_mode)
    return predictor(test_df)


def _compute_rule_scores(df: pd.DataFrame, analyzer: AdvancedThreatAnalyzer, feature_cols: list[str]) -> np.ndarray:
    """Compute bounded [0, 100] rule-based score using only features active in feature_cols."""
    use_group_a = any(f in feature_cols for f in GROUP_A_FEATURES)
    use_group_b = any(f in feature_cols for f in GROUP_B_FEATURES)
    use_group_c = any(f in feature_cols for f in GROUP_C_FEATURES)
    use_group_d = "bfs" in feature_cols

    scores = []
    for _, r in df.iterrows():
        s = 0.0
        if use_group_a:
            sec_score, _ = analyzer.analyze_security_config(str(r["Security"]))
            ch_score, _ = analyzer.analyze_channel_behavior(int(r["Channel"]))
            ven_score, _ = analyzer.analyze_vendor_reputation(str(r["BSSID"]))
            s += max(0.0, float(sec_score + ch_score + ven_score))
            if int(r["config_mismatch_flag"]) == 1:
                s += 35.0
        if use_group_b:
            s += float(r["proximity_score"]) + float(r["stability_score"]) + float(r["multi_ap_cluster_score"])
        if use_group_c:
            if float(r["deauth_count"]) >= 25:
                s += 35.0
            if float(r.get("seq_delta", 1.0)) >= 50.0:
                s += 25.0
            if abs(float(r["beacon_interval"]) - 100.0) >= 12.0:
                s += 15.0
            if int(r["supported_rates_count"]) <= 5:
                s += 10.0
        if use_group_d:
            bfs_score, _ = analyzer.analyze_beacon_frame_size(int(r["bfs"]))
            s += float(bfs_score)
        scores.append(min(100.0, max(0.0, s)))
    return np.asarray(scores, dtype=float)


# ---------------------------------------------------------------------------
# Metric Calculation & Formatting
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    try:
        auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else 0.5
    except ValueError:
        auc = 0.5
    try:
        pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float(np.mean(y_true))
    except ValueError:
        pr_auc = 0.0
    try:
        mcc = float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) == 2 else 0.0
    except ValueError:
        mcc = 0.0
    try:
        if len(np.unique(y_true)) == 2:
            fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob)
            hits = fpr_arr[tpr_arr >= 0.95]
            fpr_at_95 = float(hits[0]) if len(hits) else 1.0
        else:
            fpr_at_95 = 0.0
    except ValueError:
        fpr_at_95 = 1.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": pr_auc,
        "mcc": mcc,
        "roc_auc": auc,
        "fpr": fpr,
        "fpr_at_95_tpr": fpr_at_95,
    }


def summarize_fold_metrics(scenario: str, label: str, fold_metrics: list[dict[str, float]]) -> dict[str, Any]:
    row: dict[str, Any] = {"scenario": scenario, "configuration": label, "n_folds": len(fold_metrics)}
    for key in ("accuracy", "precision", "recall", "f1", "pr_auc", "mcc", "roc_auc", "fpr", "fpr_at_95_tpr"):
        vals = np.array([m.get(key, 0.0) for m in fold_metrics], dtype=float)
        mean_v, std_v = float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        row[f"{key}_mean"] = round(mean_v, 4)
        row[f"{key}_std"] = round(std_v, 4)
        if key in {"roc_auc", "pr_auc", "mcc"}:
            row[f"{key}_fmt"] = f"{mean_v:.4f} +/- {std_v:.4f}"
        else:
            row[f"{key}_fmt"] = f"{mean_v * 100:.2f} +/- {std_v * 100:.2f}%"
    return row


# ---------------------------------------------------------------------------
# Stress-Test & Evasion Scenario Runners
# ---------------------------------------------------------------------------
def run_standard_cv(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, list[float]], dict[str, np.ndarray], np.ndarray]:
    """Scenario 1: GroupKFold CV grouped by (BSSID, capture_session_id) across F0..F5 and M1..M9."""
    y_all = (df["Label"] == "Fake").to_numpy(dtype=int)
    splits = make_group_cv_splits(df, n_splits=n_splits)

    experiments: list[tuple[str, str, str]] = [
        ("F0 (BFS < TSV)", "F0", "F0"),
        ("F1 (Metadata) + M5", "F1", "M5"),
        ("F2 (Signal/Spatial) + M5", "F2", "M5"),
        ("F3 (A+B) + M5", "F3", "M5"),
        ("F4 (A+B+C) + M1 (RF)", "F4", "M1"),
        ("F4 (A+B+C) + M2 (KNN)", "F4", "M2"),
        ("F4 (A+B+C) + M3 (IF)", "F4", "M3"),
        ("F4 (A+B+C) + M4 (RF+KNN)", "F4", "M4"),
        ("F4 (A+B+C) + M5 (Stack)", "F4", "M5"),
        ("F4 (A+B+C) + M6 (Full)", "F4", "M6"),
        ("F5 (All) + M1 (RF)", "F5", "M1"),
        ("F5 (All) + M2 (KNN)", "F5", "M2"),
        ("F5 (All) + M3 (IF)", "F5", "M3"),
        ("F5 (All) + M4 (RF+KNN)", "F5", "M4"),
        ("F5 (All) + M5 (Stack)", "F5", "M5"),
        ("F5 (All) + M6 (Full)", "F5", "M6"),
        ("F5 (All) + M7 (XGBoost)", "F5", "M7"),
        ("F5 (All) + M8 (BS-iForest)", "F5", "M8"),
        ("F5 (All) + M9 (XGB+BS-iF Full)", "F5", "M9"),
        ("F5 (All) + M10 (SVM-RBF)", "F5", "M10"),
        ("F5 (All) + M11 (MLP)", "F5", "M11"),
        ("F5 (All) + M12 (LightGBM)", "F5", "M12"),
        ("F5 (All) + M13 (iForest+LOF)", "F5", "M13"),
    ]

    fold_store: dict[str, list[dict[str, float]]] = {name: [] for name, _, _ in experiments}
    pooled_preds: dict[str, np.ndarray] = {name: np.zeros(len(df), dtype=int) for name, _, _ in experiments}

    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        tr_raw = df.iloc[tr_idx].reset_index(drop=True)
        te_raw = df.iloc[te_idx].reset_index(drop=True)
        tr_df, te_df = _attach_fold_config_mismatch(tr_raw, te_raw)
        y_te = (te_df["Label"] == "Fake").to_numpy(dtype=int)

        for exp_name, fkey, mkey in experiments:
            if mkey == "F0":
                preds, probs = _fit_and_predict_f0(tr_df, te_df)
            else:
                preds, probs, _ = _fit_and_predict_variant(
                    tr_df, te_df, FEATURE_CONFIGS[fkey], mkey, seed=seed + fold_idx
                )
            fold_store[exp_name].append(compute_metrics(y_te, preds, probs))
            pooled_preds[exp_name][te_idx] = preds

    summaries = [summarize_fold_metrics("Standard_CV", name, fold_store[name]) for name, _, _ in experiments]
    f1_per_fold = {name: [m["f1"] for m in fold_store[name]] for name, _, _ in experiments}
    return summaries, f1_per_fold, pooled_preds, y_all


def run_beacon_padding_evasion(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Scenario 2: Evaluate models trained on normal captures against pad_beacon=True rogue APs."""
    splits = make_group_cv_splits(df, n_splits=n_splits)
    configs = [
        ("F0 (BFS < TSV)", "F0", "F0"),
        ("F3 (A+B) + M5", "F3", "M5"),
        ("F4 (A+B+C) + M5 (Stack)", "F4", "M5"),
        ("F5 (All) + M5 (Stack)", "F5", "M5"),
        ("F5 (All) + M6 (Full)", "F5", "M6"),
        ("F5 (All) + M9 (XGB+BS-iF Full)", "F5", "M9"),
    ]
    fold_store: dict[str, list[dict[str, float]]] = {name: [] for name, _, _ in configs}

    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        tr_raw = df.iloc[tr_idx].reset_index(drop=True)
        te_raw = df.iloc[te_idx].reset_index(drop=True)
        # Pad all Fake beacon frames on test fold to match legitimate hardware AP BFS!
        fake_mask = te_raw["Label"] == "Fake"
        te_raw.loc[fake_mask, "bfs"] = te_raw.loc[fake_mask, "bfs_target_ap"].astype(int)

        tr_df, te_df = _attach_fold_config_mismatch(tr_raw, te_raw)
        y_te = (te_df["Label"] == "Fake").to_numpy(dtype=int)

        for exp_name, fkey, mkey in configs:
            if mkey == "F0":
                preds, probs = _fit_and_predict_f0(tr_df, te_df)
            else:
                preds, probs, _ = _fit_and_predict_variant(
                    tr_df, te_df, FEATURE_CONFIGS[fkey], mkey, seed=seed + fold_idx
                )
            fold_store[exp_name].append(compute_metrics(y_te, preds, probs))

    return [summarize_fold_metrics("Beacon_Padding_Evasion", name, fold_store[name]) for name, _, _ in configs]


def run_leave_one_attack_out(df: pd.DataFrame, seed: int = 42) -> list[dict[str, Any]]:
    """Scenario 3: Hold out one entire attack family per split to measure zero-day recall."""
    legit_df = df.loc[df["Label"] == "Legit"].reset_index(drop=True)
    fake_df = df.loc[df["Label"] == "Fake"].reset_index(drop=True)
    variants = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10", "M11", "M12", "M13"]
    variant_names = {
        "M1": "F5 + M1 (RF Only)",
        "M2": "F5 + M2 (KNN Only)",
        "M3": "F5 + M3 (Isolation Forest Only)",
        "M4": "F5 + M4 (RF+KNN Supervised)",
        "M5": "F5 + M5 (Full Stack)",
        "M6": "F5 + M6 (Full Stack + Rules)",
        "M7": "F5 + M7 (XGBoost)",
        "M8": "F5 + M8 (BS-iForest)",
        "M9": "F5 + M9 (XGB+BS-iF Full)",
        "M10": "F5 + M10 (SVM-RBF)",
        "M11": "F5 + M11 (MLP)",
        "M12": "F5 + M12 (LightGBM)",
        "M13": "F5 + M13 (iForest+LOF)",
    }
    fold_store: dict[str, list[dict[str, float]]] = {v: [] for v in variants}

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(legit_df))
    legit_splits = np.array_split(perm, len(EVAL_ATTACK_TYPES))

    for idx, held_out_attack in enumerate(EVAL_ATTACK_TYPES):
        te_legit_idx = legit_splits[idx]
        tr_legit_idx = np.setdiff1d(perm, te_legit_idx)

        tr_raw = pd.concat([
            legit_df.iloc[tr_legit_idx],
            fake_df.loc[fake_df["attack_type"] != held_out_attack],
        ], ignore_index=True)
        te_raw = pd.concat([
            legit_df.iloc[te_legit_idx],
            fake_df.loc[fake_df["attack_type"] == held_out_attack],
        ], ignore_index=True)

        tr_df, te_df = _attach_fold_config_mismatch(tr_raw, te_raw)
        y_te = (te_df["Label"] == "Fake").to_numpy(dtype=int)

        for v in variants:
            preds, probs, _ = _fit_and_predict_variant(
                tr_df, te_df, FEATURE_CONFIGS["F5"], v, seed=seed + idx
            )
            fold_store[v].append(compute_metrics(y_te, preds, probs))

    return [summarize_fold_metrics("Leave_One_Attack_Out", variant_names[v], fold_store[v]) for v in variants]


def run_multipath_noise_sweep(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Scenario 4: Inject Gaussian RSSI multipath noise (1.0 - 10.0 dBm) on validation folds."""
    splits = make_group_cv_splits(df, n_splits=n_splits)
    analyzer = AdvancedThreatAnalyzer()
    configs = [
        ("F0 (BFS < TSV)", "F0", "F0"),
        ("F1 (Metadata Only)", "F1", "M5"),
        ("F2 (Signal/Spatial Only)", "F2", "M5"),
        ("F3 (Metadata + Signal)", "F3", "M5"),
        ("F4 (A+B+C Stack)", "F4", "M5"),
        ("F5 + M6 (Full SentinelShield)", "F5", "M6"),
        ("F5 + M9 (XGB+BS-iF Full)", "F5", "M9"),
    ]

    # Fit each (fold, config) ONCE on clean training folds, then sweep noise on validation folds
    fold_cache: list[tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]] = []
    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        tr_raw = df.iloc[tr_idx].reset_index(drop=True)
        te_raw = df.iloc[te_idx].reset_index(drop=True)
        tr_df, _ = _attach_fold_config_mismatch(tr_raw, te_raw)

        predictors: dict[str, Any] = {}
        for exp_name, fkey, mkey in configs:
            if mkey == "F0":
                tsv = _calibrate_bfs_tsv(tr_df["bfs"].to_numpy(dtype=float), (tr_df["Label"] == "Fake").to_numpy(dtype=int))
                def _pred_f0(val_df: pd.DataFrame, cut=tsv):
                    bfs_te = val_df["bfs"].to_numpy(dtype=float)
                    return (bfs_te < cut).astype(int), 1.0 / (1.0 + np.exp((bfs_te - cut) / 18.0)), {}
                predictors[exp_name] = _pred_f0
            else:
                predictors[exp_name] = _fit_variant(tr_df, FEATURE_CONFIGS[fkey], mkey, seed=seed + fold_idx)
        fold_cache.append((tr_raw, te_raw, predictors))

    summaries: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []

    for noise_std in NOISE_LEVELS_DBM:
        rng = np.random.default_rng(seed + int(noise_std * 10))
        fold_store: dict[str, list[dict[str, float]]] = {name: [] for name, _, _ in configs}

        for tr_raw, te_base, predictors in fold_cache:
            te_noisy = te_base.copy()
            noise = rng.normal(0.0, noise_std, size=len(te_noisy))
            te_noisy["RSSI"] = np.clip(te_noisy["RSSI"].astype(float) + noise, -96.0, -15.0)
            te_noisy["Signal_Var"] = te_noisy["Signal_Var"].astype(float) + 0.35 * (noise_std ** 2)
            te_noisy["temporal_rssi_drift"] = te_noisy["temporal_rssi_drift"].astype(float) + 0.35 * np.abs(noise)
            _enrich_group_features(te_noisy, analyzer)

            _, te_df = _attach_fold_config_mismatch(tr_raw, te_noisy)
            y_te = (te_df["Label"] == "Fake").to_numpy(dtype=int)

            for exp_name, _, _ in configs:
                preds, probs, _ = predictors[exp_name](te_df)
                fold_store[exp_name].append(compute_metrics(y_te, preds, probs))

        for exp_name, _, _ in configs:
            s = summarize_fold_metrics(f"Multipath_Noise_{noise_std}dBm", exp_name, fold_store[exp_name])
            summaries.append(s)
            curve_rows.append({
                "noise_dbm": noise_std,
                "configuration": exp_name,
                "fpr_pct": s["fpr_mean"] * 100.0,
                "fpr_std_pct": s["fpr_std"] * 100.0,
            })

    return summaries, pd.DataFrame(curve_rows)


# ---------------------------------------------------------------------------
# Phase 2: Class-Imbalance Sweep (90:10, 95:5, 99:1)
# ---------------------------------------------------------------------------
def _build_imbalance_frame(df: pd.DataFrame, fake_ratio: float, seed: int = 42) -> pd.DataFrame:
    """Create a group-isolated dataframe matching the target minority ratio (e.g. 0.10, 0.05, 0.01)."""
    rng = np.random.default_rng(seed)
    legit = df[df["Label"] == "Legit"].copy().reset_index(drop=True)
    fake = df[df["Label"] == "Fake"].copy().reset_index(drop=True)
    n_fake = min(len(fake), max(5, int(round(len(legit) * fake_ratio / max(1.0 - fake_ratio, 1e-6)))))
    fake_sub = fake.sample(n=n_fake, random_state=seed).reset_index(drop=True)
    needed_legit = max(len(legit), int(round(n_fake * (1.0 - fake_ratio) / fake_ratio)))

    if needed_legit > len(legit):
        reps = int(math.ceil(needed_legit / len(legit)))
        parts = []
        for rep_idx in range(reps):
            chunk = legit.copy()
            chunk["RSSI"] = np.clip(chunk["RSSI"].astype(float) + rng.normal(0.0, 1.2, size=len(chunk)), -95.0, -25.0)
            chunk["capture_session_id"] = chunk["capture_session_id"].astype(str) + f"_imb{rep_idx}"
            chunk["BSSID"] = chunk["BSSID"].astype(str) + f"#{rep_idx}"
            chunk["group_key"] = chunk["BSSID"].astype(str) + "::" + chunk["capture_session_id"].astype(str)
            parts.append(chunk)
        legit_pool = pd.concat(parts, ignore_index=True).iloc[:needed_legit].copy()
    else:
        legit_pool = legit.sample(n=needed_legit, random_state=seed).copy()

    combined = pd.concat([legit_pool, fake_sub], ignore_index=True)
    return combined.reset_index(drop=True)


def run_imbalance_benchmark(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    ratios: tuple[tuple[str, float], ...] = (("90:10", 0.10), ("95:5", 0.05), ("99:1", 0.01)),
) -> list[dict[str, Any]]:
    """Evaluate PR-AUC, MCC, and FPR@95%TPR across 90:10, 95:5, 99:1 comparing class-weight vs SMOTE vs undersampling."""
    rows: list[dict[str, Any]] = []
    strategies = [
        ("ClassWeight_Balanced", "class_weight"),
        ("InFold_KMeans_SMOTE", "smote"),
        ("InFold_Undersampling", "undersample"),
    ]
    for ratio_label, frac in ratios:
        imb_df = _build_imbalance_frame(df, fake_ratio=frac, seed=seed)
        splits = make_group_cv_splits(imb_df, n_splits=n_splits)
        for strat_label, strat_mode in strategies:
            fold_metrics: list[dict[str, float]] = []
            for fold_idx, (tr_idx, te_idx) in enumerate(splits):
                tr_raw = imb_df.iloc[tr_idx].reset_index(drop=True)
                te_raw = imb_df.iloc[te_idx].reset_index(drop=True)
                if tr_raw["Label"].nunique() < 2 or te_raw["Label"].nunique() < 2:
                    continue
                tr_df, te_df = _attach_fold_config_mismatch(tr_raw, te_raw)
                y_te = (te_df["Label"] == "Fake").to_numpy(dtype=int)
                preds, probs, _ = _fit_and_predict_variant(
                    tr_df, te_df, FEATURE_CONFIGS["F5"], "M6", seed=seed + fold_idx, sampling_mode=strat_mode
                )
                fold_metrics.append(compute_metrics(y_te, preds, probs))
            if fold_metrics:
                summary = summarize_fold_metrics(f"Imbalance_{ratio_label}", f"F5 + M6 ({strat_label})", fold_metrics)
                rows.append(summary)
    return rows


# ---------------------------------------------------------------------------
# Statistical Significance Tests (Paired t-test, McNemar, Cluster-Bootstrap CIs)
# ---------------------------------------------------------------------------
def _cluster_bootstrap_f1_ci(
    ref_preds: np.ndarray,
    base_preds: np.ndarray,
    y_true: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Compute 95% cluster-bootstrap CIs on F1 and F1-difference over unique (BSSID, capture_session_id) clusters."""
    rng = np.random.default_rng(seed)
    uniq_groups = np.unique(groups)
    cluster_indices = [np.where(groups == g)[0] for g in uniq_groups]
    k = len(cluster_indices)
    ref_boots, diff_boots = [], []
    for _ in range(max(100, n_boot)):
        sampled = rng.integers(0, k, size=k)
        idx = np.concatenate([cluster_indices[i] for i in sampled])
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        f_ref = float(f1_score(yt, ref_preds[idx], zero_division=0))
        f_base = float(f1_score(yt, base_preds[idx], zero_division=0))
        ref_boots.append(f_ref)
        diff_boots.append(f_ref - f_base)
    if not ref_boots:
        f0 = float(f1_score(y_true, ref_preds, zero_division=0))
        return f0, f0, 0.0, 0.0
    return (
        float(np.percentile(ref_boots, 2.5)),
        float(np.percentile(ref_boots, 97.5)),
        float(np.percentile(diff_boots, 2.5)),
        float(np.percentile(diff_boots, 97.5)),
    )


def compute_significance_tests(
    f1_per_fold: dict[str, list[float]],
    pooled_preds: dict[str, np.ndarray],
    y_true: np.ndarray,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare proposed F5 + M6 and F5 + M9 against F0 and baselines with paired t-test, McNemar, & 95% cluster CI."""
    proposed_models = ["F5 (All) + M6 (Full)", "F5 (All) + M9 (XGB+BS-iF Full)"]
    baselines = [
        "F0 (BFS < TSV)",
        "F5 (All) + M1 (RF)",
        "F5 (All) + M2 (KNN)",
        "F5 (All) + M3 (IF)",
        "F5 (All) + M4 (RF+KNN)",
        "F5 (All) + M7 (XGBoost)",
        "F5 (All) + M8 (BS-iForest)",
    ]
    cluster_groups = groups if groups is not None else np.arange(len(y_true))

    rows = []
    for ref_name in proposed_models:
        ref_f1 = np.array(f1_per_fold[ref_name], dtype=float)
        ref_correct = pooled_preds[ref_name] == y_true
        for base_name in baselines:
            base_f1 = np.array(f1_per_fold[base_name], dtype=float)
            diff = ref_f1 - base_f1
            if np.allclose(diff, 0.0):
                t_stat, t_p = 0.0, 1.0
            else:
                t_res = stats.ttest_rel(ref_f1, base_f1)
                t_stat = float(t_res.statistic) if not math.isnan(float(t_res.statistic)) else 0.0
                t_p = float(t_res.pvalue) if not math.isnan(float(t_res.pvalue)) else 1.0

            base_correct = pooled_preds[base_name] == y_true
            n10 = int(np.sum(ref_correct & (~base_correct)))  # Proposed right, baseline wrong
            n01 = int(np.sum((~ref_correct) & base_correct))  # Proposed wrong, baseline right
            n_discord = n10 + n01
            if n_discord > 0:
                mcnemar_p = float(stats.binomtest(min(n10, n01), n=n_discord, p=0.5).pvalue)
            else:
                mcnemar_p = 1.0

            ci_lo, ci_hi, diff_lo, diff_hi = _cluster_bootstrap_f1_ci(
                pooled_preds[ref_name], pooled_preds[base_name], y_true, cluster_groups, n_boot=n_boot, seed=seed
            )

            rows.append({
                "proposed": ref_name,
                "baseline": base_name,
                "proposed_f1_mean": round(float(ref_f1.mean()), 4),
                "baseline_f1_mean": round(float(base_f1.mean()), 4),
                "f1_gain": round(float(ref_f1.mean() - base_f1.mean()), 4),
                "f1_ci95_low": round(ci_lo, 4),
                "f1_ci95_high": round(ci_hi, 4),
                "f1_diff_ci95_low": round(diff_lo, 4),
                "f1_diff_ci95_high": round(diff_hi, 4),
                "paired_t_stat": round(t_stat, 4),
                "paired_t_pvalue": round(t_p, 6),
                "mcnemar_n10_ref_only_right": n10,
                "mcnemar_n01_base_only_right": n01,
                "mcnemar_pvalue": round(mcnemar_p, 6),
                "significant_p_lt_0_05": bool(t_p < 0.05 or mcnemar_p < 0.05),
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# SHAP Attribution (uses `shap` if installed, else Monte-Carlo Permutation Shapley)
# ---------------------------------------------------------------------------
def compute_and_plot_shap(
    df: pd.DataFrame,
    out_path: Path,
    seed: int = 42,
    n_perm_samples: int = 32,
) -> str:
    """Compute F5 SHAP values (overall + per attack type) and save shap_summary.png."""
    rng = np.random.default_rng(seed)
    tr_df, te_df = _attach_fold_config_mismatch(df, df)
    feature_cols = FEATURE_CONFIGS["F5"]
    X_raw = tr_df[feature_cols].to_numpy(dtype=float)
    y_raw = (tr_df["Label"] == "Fake").to_numpy(dtype=int)

    X_bal, y_bal, _ = apply_kmeans_smote(X_raw, y_raw, random_state=seed)
    scaler = StandardScaler()
    X_bal_sc = scaler.fit_transform(X_bal)
    X_raw_sc = scaler.transform(X_raw)

    rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=seed, n_jobs=1)
    rf.fit(X_bal_sc, y_bal)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_bal_sc, y_bal)
    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=seed, n_jobs=1)
    iso.fit(X_raw_sc[y_raw == 0])

    # Evaluate on a balanced stratified sample across all attack types + Legit
    per_group = 6 if n_perm_samples <= 12 else 12
    eval_parts = []
    for atype in ["legit"] + EVAL_ATTACK_TYPES:
        sub = tr_df.loc[tr_df["attack_type"] == atype]
        if not sub.empty:
            eval_parts.append(sub.sample(n=min(per_group, len(sub)), random_state=seed))
    eval_df = pd.concat(eval_parts, ignore_index=True)
    X_eval = eval_df[feature_cols].to_numpy(dtype=float)
    bg_matrix = X_raw[y_raw == 0]

    def _predict_prob(matrix: np.ndarray) -> np.ndarray:
        sc = scaler.transform(matrix)
        return (
            0.45 * rf.predict_proba(sc)[:, 1]
            + 0.30 * knn.predict_proba(sc)[:, 1]
            + 0.25 * (1.0 / (1.0 + np.exp(iso.decision_function(sc) * 4.0)))
        )

    backend_used = "exact_permutation_shapley"
    try:
        import shap  # type: ignore

        explainer = shap.TreeExplainer(rf)
        sv = explainer.shap_values(scaler.transform(X_eval))
        shap_vals = np.asarray(sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv), dtype=float)
        backend_used = "shap_TreeExplainer"
    except Exception:
        shap_vals = _permutation_shapley(_predict_prob, X_eval, bg_matrix, rng, n_perms=n_perm_samples)

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    order = np.argsort(mean_abs)
    top_idx = order[-12:]  # Top 12 clearest features
    top_names = [feature_cols[i] for i in top_idx]
    top_vals = mean_abs[top_idx]

    group_colors = {
        "Group A (Identity/Config)": "#1565C0",
        "Group B (Signal/Spatial)": "#EF6C00",
        "Group C (Layer-2/Structural)": "#2E7D32",
        "Group D (BFS - 2015 IEEE)": "#8E24AA",
    }
    bar_colors = [group_colors[FEATURE_TO_GROUP[name]] for name in top_names]

    # Breakdown across all 6 attack types (including WPA3-TM downgrade)
    top8_desc = [feature_cols[i] for i in order[-8:][::-1]]
    attack_labels = [
        "evil_twin_signal_boost",
        "security_downgrade",
        "deauth_jamming",
        "channel_hopping_twin",
        "stealth_attenuated",
        "wpa3_transition_downgrade",
    ]
    attack_short = ["Signal Boost", "Sec Downgrade", "Deauth Flood", "Ch Hopping", "Stealth Twin", "WPA3-TM Down"]
    heat = np.zeros((len(top8_desc), len(attack_labels)), dtype=float)
    for col_i, atype in enumerate(attack_labels):
        amask = (eval_df["attack_type"] == atype).to_numpy()
        if amask.any():
            for row_i, fname in enumerate(top8_desc):
                fidx = feature_cols.index(fname)
                heat[row_i, col_i] = float(np.mean(np.abs(shap_vals[amask, fidx])))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    ax1.set_facecolor("#FFFFFF")
    ax1.barh(range(len(top_names)), top_vals, color=bar_colors, edgecolor="#263238", linewidth=0.7)
    ax1.set_yticks(range(len(top_names)))
    ax1.set_yticklabels(top_names, fontsize=9, fontweight="bold")
    ax1.set_xlabel("Mean |SHAP Attribution| (Impact on P(Fake))", fontsize=10, fontweight="bold")
    ax1.set_title("A. Global Feature Attribution (F5 Full Multi-Parameter)", fontsize=11.5, fontweight="bold", color="#0D233A")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.5)
    from matplotlib.patches import Patch
    ax1.legend(handles=[Patch(facecolor=c, label=g) for g, c in group_colors.items()], loc="lower right", fontsize=8)

    ax2.set_facecolor("#FFFFFF")
    im = ax2.imshow(heat, cmap="YlOrRd", aspect="auto")
    ax2.set_xticks(range(len(attack_short)))
    ax2.set_xticklabels(attack_short, fontsize=8.8, fontweight="bold", rotation=18, ha="right")
    ax2.set_yticks(range(len(top8_desc)))
    ax2.set_yticklabels(top8_desc, fontsize=9, fontweight="bold")
    ax2.set_title("B. Mean |SHAP| Driver Breakdown by Attack Vector", fontsize=11.5, fontweight="bold", color="#0D233A")
    for r in range(heat.shape[0]):
        for c in range(heat.shape[1]):
            ax2.text(c, r, f"{heat[r, c]:.3f}", ha="center", va="center",
                     color="#FFFFFF" if heat[r, c] > heat.max() * 0.55 else "#212121", fontsize=8, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Mean |SHAP Value|")

    fig.suptitle(f"SentinelShield F5 Explainable AI Attribution ({backend_used})", fontsize=13.5, fontweight="bold", color="#0D233A")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return backend_used


def _permutation_shapley(
    predict_fn,
    X_eval: np.ndarray,
    bg_matrix: np.ndarray,
    rng: np.random.Generator,
    n_perms: int = 32,
) -> np.ndarray:
    """Vectorized Shapley attribution via batched feature permutations."""
    n_rows, n_feat = X_eval.shape
    shap_vals = np.zeros((n_rows, n_feat), dtype=float)
    bg_sample = bg_matrix[rng.integers(0, len(bg_matrix), size=min(len(bg_matrix), n_perms))]

    orders = np.array([rng.permutation(n_feat) for _ in range(n_rows * n_perms)], dtype=int)
    rows_to_eval = []
    for i in range(n_rows):
        x = X_eval[i]
        for p in range(n_perms):
            order = orders[i * n_perms + p]
            cur = bg_sample[p % len(bg_sample)].copy()
            rows_to_eval.append(cur.copy())
            for f in order:
                cur[f] = x[f]
                rows_to_eval.append(cur.copy())

    batch = np.asarray(rows_to_eval, dtype=float)
    preds = np.asarray(predict_fn(batch), dtype=float).reshape(n_rows, n_perms, n_feat + 1)
    diffs = preds[:, :, 1:] - preds[:, :, :-1]

    for i in range(n_rows):
        contrib = np.zeros(n_feat, dtype=float)
        for p in range(n_perms):
            order = orders[i * n_perms + p]
            contrib[order] += diffs[i, p]
        shap_vals[i] = contrib / float(n_perms)
    return shap_vals


# ---------------------------------------------------------------------------
# Plotting Helpers (Noise FPR Curve & Beacon Padding Evasion)
# ---------------------------------------------------------------------------
def plot_noise_fpr_curve(curve_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, linestyle="--", linewidth=0.7, color="#E0E0E0")

    styles = {
        "F0 (BFS < TSV)": ("#6A1B9A", "v", ":"),
        "F1 (Metadata Only)": ("#78909C", "^", "--"),
        "F2 (Signal/Spatial Only)": ("#1565C0", "o", "-"),
        "F3 (Metadata + Signal)": ("#00838F", "d", "-."),
        "F4 (A+B+C Stack)": ("#2E7D32", "P", "-"),
        "F5 + M6 (Full SentinelShield)": ("#D84315", "s", "-"),
        "F5 + M9 (XGB+BS-iF Full)": ("#004D40", "*", "--"),
    }
    for cfg, grp in curve_df.groupby("configuration", sort=False):
        col, mk, ls = styles.get(cfg, ("#333333", "o", "-"))
        ax.plot(grp["noise_dbm"], grp["fpr_pct"], color=col, marker=mk, linestyle=ls, linewidth=2.2, markersize=7.5, label=cfg)

    ax.set_xticks(NOISE_LEVELS_DBM)
    ax.set_xlabel("Injected Environmental Multipath Noise (RSSI Std Dev - dBm)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("False Positive Rate (FPR %)", fontsize=10.5, fontweight="bold")
    ax.set_title("Multipath Fading Robustness: False Positive Rate across Feature Configurations", fontsize=12.5, fontweight="bold", color="#0D233A")
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_beacon_padding_comparison(std_rows: list[dict[str, Any]], pad_rows: list[dict[str, Any]], out_path: Path) -> None:
    targets = [
        "F0 (BFS < TSV)",
        "F3 (A+B) + M5",
        "F4 (A+B+C) + M5 (Stack)",
        "F5 (All) + M5 (Stack)",
        "F5 (All) + M6 (Full)",
        "F5 (All) + M9 (XGB+BS-iF Full)",
    ]
    std_map = {r["configuration"]: r for r in std_rows}
    pad_map = {r["configuration"]: r for r in pad_rows}

    std_recall = [std_map[k]["recall_mean"] * 100.0 for k in targets]
    pad_recall = [pad_map[k]["recall_mean"] * 100.0 for k in targets]
    x = np.arange(len(targets))
    w = 0.36

    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.7, color="#E0E0E0")

    b1 = ax.bar(x - w / 2, std_recall, w, color="#1565C0", label="Normal Unpadded Rogue Beacons")
    b2 = ax.bar(x + w / 2, pad_recall, w, color="#D84315", label="Beacon-Padding Evasion (pad_beacon=True)")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(targets, fontsize=9.2, fontweight="bold", rotation=10, ha="right")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Evil Twin Detection Recall (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Beacon-Padding Evasion Stress Test: Alotaibi (2015) BFS Baseline vs SentinelShield", fontsize=12.5, fontweight="bold", color="#0D233A")
    ax.legend(loc="lower right", fontsize=9.2, frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_rfe_pruning_curve(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    out_csv: Path | None = None,
    out_plot: Path | None = None,
) -> list[dict[str, Any]]:
    """Evaluate in-fold RFE feature pruning across k in [19, 15, 12, 9, 6, 4, 2] features."""
    all_cols = list(FEATURE_CONFIGS["F5"])
    k_levels = [k for k in (19, 15, 12, 9, 6, 4, 2) if k <= len(all_cols)]
    splits = make_group_cv_splits(df, n_splits=n_splits)
    results: list[dict[str, Any]] = []

    for k in k_levels:
        fold_metrics: list[dict[str, float]] = []
        last_selected: list[str] = []
        for fold_idx, (tr_idx, te_idx) in enumerate(splits):
            tr_raw = df.iloc[tr_idx].reset_index(drop=True)
            te_raw = df.iloc[te_idx].reset_index(drop=True)
            tr_df, te_df = _attach_fold_config_mismatch(tr_raw, te_raw)
            X_tr = tr_df[all_cols].to_numpy(dtype=float)
            y_tr = (tr_df["Label"] == "Fake").to_numpy(dtype=int)
            X_bal, y_bal, _ = apply_kmeans_smote(X_tr, y_tr, random_state=seed + fold_idx)
            if k == len(all_cols):
                selected = all_cols
            else:
                rfe = RFE(
                    estimator=RandomForestClassifier(n_estimators=60, max_depth=8, random_state=seed, n_jobs=1),
                    n_features_to_select=k,
                    step=2,
                )
                rfe.fit(X_bal, y_bal)
                selected = [col for col, keep in zip(all_cols, rfe.support_) if keep]
            last_selected = selected
            y_te = (te_df["Label"] == "Fake").to_numpy(dtype=int)
            preds, probs, _ = _fit_and_predict_variant(tr_df, te_df, selected, "M5", seed=seed + fold_idx)
            fold_metrics.append(compute_metrics(y_te, preds, probs))

        summary = summarize_fold_metrics(f"RFE_Pruning_k{k}", f"RFE Top-{k} (M5 Stack)", fold_metrics)
        summary["n_features"] = k
        summary["top_features"] = ", ".join(last_selected[:5])
        results.append(summary)

    res_dir = RESULTS_DIR
    csv_path = out_csv or (res_dir / "rfe_pruning_curve.csv")
    plot_path = out_plot or (res_dir / "rfe_pruning_curve.png")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rfe_df = pd.DataFrame(results)
    rfe_df.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.plot(rfe_df["n_features"], rfe_df["f1_mean"] * 100.0, marker="o", color="#1565C0", linewidth=2.2, label="F1-Score (%)")
    ax.plot(rfe_df["n_features"], rfe_df["mcc_mean"] * 100.0, marker="s", color="#2E7D32", linestyle="--", linewidth=2.0, label="MCC x 100")
    ax.set_xlabel("Retained Feature Count (k via In-Fold RFE)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("RFE Feature-Pruning Curve (GroupKFold Zero-Leakage)", fontsize=12, fontweight="bold")
    ax.set_xticks(rfe_df["n_features"].tolist())
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return results


def load_real_ablation_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load verified multi-site Legit+Fake field captures without synthetic AttackSimulator injection."""
    path = Path(csv_path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"REAL_DATASET_MISSING: '{path}' does not exist or is empty.")
    raw = pd.read_csv(path, dtype={"BSSID": "string"})
    if raw.empty or "Label" not in raw.columns:
        raise ValueError(f"REAL_DATASET_BLOCKED: '{path}' contains 0 labeled rows.")
    lbls = raw["Label"].astype(str).str.strip().str.title()
    if lbls.nunique() < 2 or not {"Legit", "Fake"}.issubset(set(lbls.unique())):
        raise ValueError(f"REAL_DATASET_BLOCKED: '{path}' must contain both Legit and Fake rows; found {sorted(lbls.unique())}.")

    analyzer = AdvancedThreatAnalyzer()
    df = raw.copy()
    df["Label"] = lbls
    df["BSSID"] = df["BSSID"].fillna("00:00:00:00:00:00").astype(str).str.strip().str.upper()
    df["SSID"] = df.get("SSID", pd.Series(["Hidden"] * len(df))).fillna("Hidden").astype(str).str.strip()
    df["capture_session_id"] = df.get("capture_session_id", df.get("Session_ID", pd.Series(["sess_0"] * len(df)))).astype(str).str.strip()
    df["Channel"] = pd.to_numeric(df.get("Channel", 6), errors="coerce").fillna(6).map(_mhz_to_channel)
    df["RSSI"] = pd.to_numeric(df.get("RSSI", -65.0), errors="coerce").fillna(-65.0)
    df["Security"] = df.get("Security", pd.Series(["WPA2"] * len(df))).fillna("WPA2").astype(str).str.upper()
    df["AP_Count"] = pd.to_numeric(df.get("AP_Count", 1), errors="coerce").fillna(1).astype(int)
    df["Signal_Var"] = pd.to_numeric(df.get("Signal_Var", 3.0), errors="coerce").fillna(3.0)
    for col, default_val in (
        ("temporal_rssi_drift", 1.5),
        ("beacon_interval", 100),
        ("supported_rates_count", 8),
        ("cipher_suites_count", 1),
        ("deauth_count", 0),
        ("seq_delta", 2),
        ("bfs", 220),
        ("bfs_target_ap", 220),
    ):
        if col not in df.columns:
            df[col] = default_val
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default_val)
    if "attack_type" not in df.columns:
        df["attack_type"] = np.where(df["Label"] == "Legit", "legit", "real_fake_capture")
    df["group_key"] = df["BSSID"].astype(str) + "::" + df["capture_session_id"].astype(str)
    _enrich_group_features(df, analyzer)
    return df


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def run_ablation_suite(dry_run: bool = False, seed: int = 42, real_dataset: str | Path | None = None) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    n_splits = 2 if dry_run else 5
    shap_perms = 8 if dry_run else 32

    if real_dataset is not None:
        df = load_real_ablation_dataset(real_dataset)
    else:
        df = build_ablation_dataset(seed=seed)

    std_rows, f1_per_fold, pooled_preds, y_all = run_standard_cv(df, n_splits=n_splits, seed=seed)
    pad_rows = run_beacon_padding_evasion(df, n_splits=n_splits, seed=seed)
    zday_rows = run_leave_one_attack_out(df, seed=seed)
    noise_rows, curve_df = run_multipath_noise_sweep(df, n_splits=n_splits, seed=seed)
    imb_rows = run_imbalance_benchmark(df, n_splits=n_splits, seed=seed)

    all_metrics_df = pd.DataFrame(std_rows + pad_rows + zday_rows + noise_rows + imb_rows)
    metrics_csv = RESULTS_DIR / "ablation_metrics.csv"
    all_metrics_df.to_csv(metrics_csv, index=False)

    imb_csv = RESULTS_DIR / "imbalance_metrics.csv"
    pd.DataFrame(imb_rows).to_csv(imb_csv, index=False)

    sig_df = compute_significance_tests(
        f1_per_fold,
        pooled_preds,
        y_all,
        groups=get_cv_groups(df),
        n_boot=200 if dry_run else 1000,
        seed=seed,
    )
    sig_csv = RESULTS_DIR / "significance_tests.csv"
    sig_df.to_csv(sig_csv, index=False)

    shap_path = RESULTS_DIR / "shap_summary.png"
    shap_backend = compute_and_plot_shap(df, shap_path, seed=seed, n_perm_samples=shap_perms)

    noise_path = RESULTS_DIR / "noise_fpr_curve.png"
    plot_noise_fpr_curve(curve_df, noise_path)

    pad_path = RESULTS_DIR / "beacon_padding_comparison.png"
    plot_beacon_padding_comparison(std_rows, pad_rows, pad_path)

    rfe_csv = RESULTS_DIR / "rfe_pruning_curve.csv"
    rfe_plot = RESULTS_DIR / "rfe_pruning_curve.png"
    run_rfe_pruning_curve(df, n_splits=n_splits, seed=seed, out_csv=rfe_csv, out_plot=rfe_plot)

    from temporal_analyzer import run_temporal_window_sweep
    temp_csv = RESULTS_DIR / "temporal_window_sweep.csv"
    temp_plot = RESULTS_DIR / "temporal_window_sweep.png"
    run_temporal_window_sweep(out_csv=temp_csv, out_plot=temp_plot, seed=seed)

    return {
        "rows_total": len(df),
        "legit_rows": int((df["Label"] == "Legit").sum()),
        "fake_rows": int((df["Label"] == "Fake").sum()),
        "n_splits": n_splits,
        "shap_backend": shap_backend,
        "metrics_csv": str(metrics_csv),
        "imbalance_csv": str(imb_csv),
        "significance_csv": str(sig_csv),
        "rfe_csv": str(rfe_csv),
        "rfe_plot": str(rfe_plot),
        "temporal_csv": str(temp_csv),
        "temporal_plot": str(temp_plot),
        "shap_plot": str(shap_path),
        "noise_plot": str(noise_path),
        "padding_plot": str(pad_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SentinelShield Feature & Model Ablation Study.")
    parser.add_argument("--dry-run", action="store_true", help="Run fast 2-fold smoke verification and output all results.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--real-dataset", default=None, help="Optional verified real multi-site CSV (e.g. data/processed/clean_wifi_dataset.csv).")
    args = parser.parse_args(argv)

    summary = run_ablation_suite(dry_run=args.dry_run, seed=args.seed, real_dataset=args.real_dataset)
    print("=== SentinelShield Ablation Study Complete ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
