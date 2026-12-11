"""Model-level explanations for the saved Wi-Fi ensemble.

Occlusion replaces one live feature with the legitimate-training median and
records how P(Fake) changes. Permutation importance is a training-row
diagnostic of which inputs the saved model uses. Neither number is a
detection rate.
"""

from __future__ import annotations

import itertools
from pathlib import Path
import time

import numpy as np

BASE_FEATURES = ["RSSI", "Channel", "Security_enc", "AP_Count", "Signal_Var"]
FEATURE_LABELS = {
    "RSSI": "RSSI",
    "Channel": "Channel (MHz)",
    "Security_enc": "Security",
    "AP_Count": "AP count",
    "Signal_Var": "Signal variance",
}


def local_occlusion(score_fn, row, baseline, feature_names=None) -> list[dict]:
    """Signed change in P(Fake) when each feature is replaced by `baseline`.

    `score_fn` accepts a 2-D array and returns one probability per row.
    """
    names = list(feature_names or BASE_FEATURES)
    observed = np.asarray(row, dtype=float).reshape(-1)
    anchor = np.asarray(baseline, dtype=float).reshape(-1)
    if observed.shape != anchor.shape or observed.size != len(names):
        raise ValueError("row, baseline, and feature names must have the same length")
    matrix = [observed]
    for index in range(len(names)):
        ablated = observed.copy()
        ablated[index] = anchor[index]
        matrix.append(ablated)
    scores = np.asarray(score_fn(np.vstack(matrix)), dtype=float).reshape(-1)
    original = float(scores[0])
    effects = []
    for index, name in enumerate(names):
        delta = original - float(scores[index + 1])
        effects.append({
            "feature": name,
            "label": FEATURE_LABELS.get(name, name),
            "delta": round(delta, 6),
            "delta_points": round(delta * 100.0, 2),
        })
    return effects


def explanation_payload(effects: list[dict], method: str = "occlusion") -> dict:
    ranked = sorted(effects, key=lambda item: abs(item["delta"]), reverse=True)
    top = ranked[0] if ranked else None
    if top is None or abs(top["delta"]) < 0.005:
        summary = "No model input moves P(Fake) by more than half a point from the legitimate baseline."
    else:
        direction = "raises" if top["delta"] > 0 else "lowers"
        summary = (
            f"{top['label']} {direction} P(Fake) by {abs(top['delta_points']):.1f} points "
            "compared with the legitimate baseline."
        )
    return {
        "method": method,
        "summary": summary,
        "effects": effects,
        "is_detection_accuracy": False,
    }


def permutation_importance(score_fn, rows, labels, feature_names=None, n_repeats: int = 5, seed: int = 42) -> list[dict] | None:
    """Mean drop in training-row ROC-AUC when each column is shuffled.

    This describes the fitted model. It is not a held-out detection score.
    """
    from sklearn.metrics import roc_auc_score

    names = list(feature_names or BASE_FEATURES)
    matrix = np.asarray(rows, dtype=float)
    target = np.asarray(labels, dtype=int).reshape(-1)
    if matrix.ndim != 2 or matrix.shape[1] != len(names) or len(np.unique(target)) < 2:
        return None
    baseline = float(roc_auc_score(target, np.asarray(score_fn(matrix), dtype=float).reshape(-1)))
    generator = np.random.default_rng(seed)
    ranked = []
    for index, name in enumerate(names):
        drops = []
        for _ in range(n_repeats):
            shuffled = matrix.copy()
            generator.shuffle(shuffled[:, index])
            scored = float(roc_auc_score(target, np.asarray(score_fn(shuffled), dtype=float).reshape(-1)))
            drops.append(baseline - scored)
        ranked.append({
            "feature": name,
            "label": FEATURE_LABELS.get(name, name),
            "importance": round(float(np.mean(drops)), 6),
        })
    ranked.sort(key=lambda item: item["importance"], reverse=True)
    return ranked


def exact_permutation_shapley_values(
    score_fn,
    row: np.ndarray,
    baseline: np.ndarray,
    max_exact_features: int = 5,
    n_perms: int = 48,
    seed: int = 42,
) -> np.ndarray:
    """Compute exact Shapley values (all d! permutations when d <= 5; Monte Carlo otherwise)."""
    x = np.asarray(row, dtype=float).reshape(-1)
    b = np.asarray(baseline, dtype=float).reshape(-1)
    d = x.size
    if d <= max_exact_features:
        orders = list(itertools.permutations(range(d)))
    else:
        rng = np.random.default_rng(seed)
        orders = [tuple(rng.permutation(d).tolist()) for _ in range(n_perms)]

    batch = []
    for order in orders:
        cur = b.copy()
        batch.append(cur.copy())
        for idx in order:
            cur[idx] = x[idx]
            batch.append(cur.copy())

    preds = np.asarray(score_fn(np.vstack(batch)), dtype=float).reshape(len(orders), d + 1)
    diffs = preds[:, 1:] - preds[:, :-1]
    phi = np.zeros(d, dtype=float)
    for o_idx, order in enumerate(orders):
        for step_idx, feat_idx in enumerate(order):
            phi[feat_idx] += diffs[o_idx, step_idx]
    return phi / float(len(orders))


def audit_occlusion_vs_treeshap(
    rf_model=None,
    score_fn=None,
    X_eval: np.ndarray | None = None,
    baseline: np.ndarray | None = None,
    feature_names=None,
    out_csv: str | Path | None = None,
    seed: int = 42,
) -> dict:
    """Audit live local_occlusion against TreeExplainer (or exact_permutation_shapley fallback).

    Computes Spearman rank correlation, Top-3 agreement, Top-5 agreement, and latency (< 2s check)
    and exports summary metrics to results/xai_correlation_audit.csv.
    """
    from scipy.stats import spearmanr
    import pandas as pd

    root = Path(__file__).resolve().parent
    names = list(feature_names or BASE_FEATURES)

    if rf_model is None or score_fn is None or baseline is None:
        from ensemble_contract import score_features
        from ml_evidence import ExistingModelEvidence

        ev = ExistingModelEvidence(model_dir=root)
        if not ev.available or ev.baseline is None:
            raise RuntimeError("Saved ExistingModelEvidence artifacts unavailable for XAI audit")
        rf_model = ev.rf
        baseline = np.asarray(ev.baseline, dtype=float).reshape(-1)
        fake_cls = int(ev.label_encoder.transform(["Fake"])[0])
        scaler = ev.feature_scaler

        def _rf_or_stack(mat: np.ndarray) -> np.ndarray:
            return score_features(
                ev.rf, ev.knn, ev.isolation, ev.meta,
                ev.feature_scaler, ev.meta_scaler, fake_cls, mat,
            )["meta_fake"]

        score_fn = _rf_or_stack
    else:
        scaler = None
        fake_cls = 1

    if X_eval is None:
        rng = np.random.default_rng(seed)
        X_eval = np.column_stack([
            rng.uniform(-82.0, -32.0, size=30),
            rng.choice([2412.0, 2437.0, 2462.0, 5180.0], size=30),
            rng.integers(0, 4, size=30),
            rng.integers(1, 14, size=30),
            rng.uniform(0.5, 28.0, size=30),
        ])

    X_eval = np.asarray(X_eval, dtype=float)
    anchor = np.asarray(baseline, dtype=float).reshape(-1)

    backend_used = "exact_permutation_shapley"
    treeshap_matrix = None
    t_shap0 = time.perf_counter()
    try:
        import shap  # type: ignore

        X_for_rf = scaler.transform(X_eval) if scaler is not None else X_eval
        explainer = shap.TreeExplainer(rf_model)
        sv = explainer.shap_values(X_for_rf)
        arr = np.asarray(sv[fake_cls] if isinstance(sv, list) else (sv[:, :, fake_cls] if getattr(sv, "ndim", 2) == 3 else sv), dtype=float)
        treeshap_matrix = arr
        backend_used = "shap_TreeExplainer"
    except Exception:
        treeshap_matrix = np.vstack([
            exact_permutation_shapley_values(score_fn, X_eval[i], anchor, seed=seed + i)
            for i in range(len(X_eval))
        ])
        backend_used = "exact_permutation_shapley"
    shap_total_ms = (time.perf_counter() - t_shap0) * 1000.0

    t_occ0 = time.perf_counter()
    occ_matrix = np.vstack([
        np.array([e["delta"] for e in local_occlusion(score_fn, X_eval[i], anchor, names)], dtype=float)
        for i in range(len(X_eval))
    ])
    occ_total_ms = (time.perf_counter() - t_occ0) * 1000.0

    spearman_vals: list[float] = []
    top3_agrees: list[float] = []
    top5_agrees: list[float] = []
    for i in range(len(X_eval)):
        a_occ = np.abs(occ_matrix[i])
        a_shp = np.abs(treeshap_matrix[i])
        rho, _ = spearmanr(a_occ, a_shp)
        if np.isfinite(rho):
            spearman_vals.append(float(rho))
        k3 = min(3, len(names))
        k5 = min(5, len(names))
        occ_top3 = set(np.argsort(a_occ)[-k3:].tolist())
        shp_top3 = set(np.argsort(a_shp)[-k3:].tolist())
        top3_agrees.append(len(occ_top3 & shp_top3) / float(k3))

        occ_top5 = set(np.argsort(a_occ)[-k5:].tolist())
        shp_top5 = set(np.argsort(a_shp)[-k5:].tolist())
        top5_agrees.append(len(occ_top5 & shp_top5) / float(k5))

    summary = {
        "n_samples": int(len(X_eval)),
        "n_features": int(len(names)),
        "shap_backend": backend_used,
        "spearman_rank_corr_mean": round(float(np.mean(spearman_vals)) if spearman_vals else 0.0, 4),
        "spearman_rank_corr_std": round(float(np.std(spearman_vals)) if len(spearman_vals) > 1 else 0.0, 4),
        "top3_agreement": round(float(np.mean(top3_agrees)), 4),
        "top5_agreement": round(float(np.mean(top5_agrees)), 4),
        "occlusion_mean_ms": round(occ_total_ms / max(1, len(X_eval)), 4),
        "shap_mean_ms": round(shap_total_ms / max(1, len(X_eval)), 4),
        "shap_total_ms": round(shap_total_ms, 2),
        "treeshap_verified_lt_2s": bool(backend_used == "shap_TreeExplainer" and shap_total_ms < 2000.0),
    }

    target_csv = Path(out_csv) if out_csv else (root / "results" / "xai_correlation_audit.csv")
    target_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).to_csv(target_csv, index=False)
    summary["output_csv"] = str(target_csv)
    return summary
