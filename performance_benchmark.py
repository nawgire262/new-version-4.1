"""Compare canonical legacy and fast scanners on the attached hardware.

The two scans run sequentially on purpose to avoid competing for the same radio.
No speedup is asserted: inspect measured scan and discovery figures in the JSON.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable

from fast_wifi_scanner import FastWiFiScanner
from scanner import scan_wifi


def _canonical_bssid(value: Any) -> str:
    return "".join(character for character in str(value or "").upper() if character in "0123456789ABCDEF")


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * q))]


def _run_samples(fn: Callable[[], Any], runs: int) -> dict[str, Any]:
    durations: list[float] = []
    cpu: list[float] = []
    counts: list[int] = []
    bssid_union: set[str] = set()
    memory_peaks: list[int] = []
    errors: list[str] = []
    for _ in range(runs):
        current_before = tracemalloc.get_traced_memory()[0] if tracemalloc.is_tracing() else 0
        if tracemalloc.is_tracing():
            tracemalloc.reset_peak()
        cpu_start, start = time.process_time(), time.perf_counter()
        try:
            result = fn()
            if hasattr(result, "public_dict"):
                payload = result.public_dict()
                counts.append(int(payload.get("aps_discovered", 0)))
                bssid_union.update(_canonical_bssid(item.get("bssid")) for item in payload.get("observations", []) if _canonical_bssid(item.get("bssid")))
            else:
                counts.append(len(result or []))
                bssid_union.update(_canonical_bssid(item.get("bssid", item.get("BSSID", ""))) for item in (result or []) if _canonical_bssid(item.get("bssid", item.get("BSSID", ""))))
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            counts.append(0)
        durations.append((time.perf_counter() - start) * 1000.0)
        cpu.append((time.process_time() - cpu_start) * 1000.0)
        if tracemalloc.is_tracing():
            memory_peaks.append(max(0, tracemalloc.get_traced_memory()[1] - current_before))
    return {
        "runs": runs,
        "average_ms": round(statistics.mean(durations), 2),
        "median_ms": round(statistics.median(durations), 2),
        "p95_ms": round(_percentile(durations, 0.95) or 0.0, 2),
        "average_cpu_ms": round(statistics.mean(cpu), 2),
        "peak_python_heap_bytes": max(memory_peaks, default=0),
        "average_aps_discovered": round(statistics.mean(counts), 2),
        "aps_per_second": round(statistics.mean(counts) / max(statistics.mean(durations) / 1000, 0.001), 2),
        "bssids": sorted(bssid_union),
        "errors": errors,
    }


def benchmark(runs: int = 3, old_rounds: int = 1) -> dict[str, Any]:
    runs = max(1, min(20, int(runs)))
    tracemalloc.start()
    fast_scanner = FastWiFiScanner()
    old_samples: list[dict[str, Any]] = []
    fast_samples: list[dict[str, Any]] = []
    overlaps: list[float] = []
    for _ in range(runs):
        # Alternate on the same machine to reduce time-of-day/channel-load bias.
        old_result = _run_samples(lambda: scan_wifi(rounds=old_rounds), 1)
        fast_result = _run_samples(lambda: fast_scanner.scan(mode="fast"), 1)
        old_samples.append(old_result)
        fast_samples.append(fast_result)
        old_set, fast_set = set(old_result["bssids"]), set(fast_result["bssids"])
        union = old_set | fast_set
        overlaps.append(len(old_set & fast_set) / len(union) if union else 0.0)
    tracemalloc.stop()
    def aggregate(samples: list[dict[str, Any]]) -> dict[str, Any]:
        durations = [item["average_ms"] for item in samples]
        cpus = [item["average_cpu_ms"] for item in samples]
        counts = [item["average_aps_discovered"] for item in samples]
        return {
            "runs": len(samples),
            "average_ms": round(statistics.mean(durations), 2),
            "median_ms": round(statistics.median(durations), 2),
            "p95_ms": round(_percentile(durations, 0.95) or 0.0, 2),
            "average_cpu_ms": round(statistics.mean(cpus), 2),
            "peak_python_heap_bytes": max(item["peak_python_heap_bytes"] for item in samples),
            "average_aps_discovered": round(statistics.mean(counts), 2),
            "aps_per_second": round(statistics.mean(counts) / max(statistics.mean(durations) / 1000, 0.001), 2),
            "errors": [error for item in samples for error in item["errors"]],
        }
    old = aggregate(old_samples)
    fast = aggregate(fast_samples)
    comparable = old["average_aps_discovered"] > 0 and fast["average_aps_discovered"] > 0 and statistics.mean(overlaps) >= 0.5
    improvement = None
    if comparable and old["average_ms"] > 0:
        improvement = round((old["average_ms"] - fast["average_ms"]) / old["average_ms"] * 100, 2)
    return {
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hardware_available": bool(old["average_aps_discovered"] or fast["average_aps_discovered"]),
        "runs": runs,
        "old_scanner": old,
        "fast_scanner": fast,
        "average_bssid_jaccard_overlap": round(statistics.mean(overlaps), 3) if overlaps else 0.0,
        "comparison_comparable": comparable,
        "average_scan_time_change_percent": improvement,
        "notes": [
            "Scans execute sequentially to avoid radio contention.",
            "The legacy scanner's per-round delay is fixed in scanner.py; its reported time is end-to-end wall time.",
            "BSSID overlap normalizes case and punctuation. The legacy scanner emits one representative BSSID per SSID, while the fast scanner preserves per-BSSID observations; this can lower overlap when one SSID uses multiple APs.",
            "PyWiFi exposes full-band scans, not reliable channel partitions. Multi-adapter parallelism is measured only if multiple adapters are actually present.",
            "A speed improvement is published only when both scanners find APs and mean paired BSSID Jaccard overlap is at least 0.5.",
        ],
    }


def run_density_scaling_benchmark(
    densities: tuple[int, ...] = (10, 50, 120),
    monitor_modes: tuple[bool, ...] = (False, True),
    n_trials: int = 12,
    out_csv: str | Path | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Profile p50/p95/p99 scan-to-alert latency, peak RAM (MB), CPU %, and FPR across 10/50/100+ APs."""
    import numpy as np
    import pandas as pd
    from adaptive_thresholds import AdaptiveThresholdEngine
    from ensemble_contract import FEATURES, score_features
    from evidence_fusion import EvidenceFusion
    from ml_evidence import ExistingModelEvidence
    from temporal_analyzer import TemporalAnalyzer
    from threat_analyzer import AdvancedThreatAnalyzer

    root = Path(__file__).resolve().parent
    artifact_names = [
        "rf_model.pkl", "knn_model.pkl", "iso_model.pkl", "meta_model.pkl",
        "le_security.pkl", "le_label.pkl", "scaler.pkl", "meta_scaler.pkl", "explanation_baseline.pkl",
    ]
    core_names = ["rf_model.pkl", "knn_model.pkl", "iso_model.pkl", "meta_model.pkl"]
    core_mb = round(sum((root / n).stat().st_size for n in core_names if (root / n).exists()) / (1024 * 1024), 4)
    all_mb = round(sum((root / n).stat().st_size for n in artifact_names if (root / n).exists()) / (1024 * 1024), 4)

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    ml_ev = ExistingModelEvidence(model_dir=root)
    fusion = EvidenceFusion()
    analyzer = AdvancedThreatAnalyzer()
    rng = np.random.default_rng(seed)

    rows_out: list[dict[str, Any]] = []
    for density in densities:
        for monitor_on in monitor_modes:
            latencies_ms: list[float] = []
            cpu_times_ms: list[float] = []
            heap_peaks_mb: list[float] = []
            fp_count = 0
            neg_total = 0

            temporal = TemporalAnalyzer()
            engine = AdaptiveThresholdEngine(state_path=root / "results" / "_tmp_bench_adaptive.json")
            engine.reset()

            for trial in range(max(5, int(n_trials))):
                obs_list = []
                for ap_i in range(int(density)):
                    is_fake = (ap_i == 0 and trial % 3 == 0)
                    sec = "OPEN" if is_fake else ("WPA3" if ap_i % 5 == 0 else "WPA2")
                    rssi = float(rng.normal(-38.0 if is_fake else -68.0, 3.0))
                    obs_list.append({
                        "ssid": f"CorpWLAN_{ap_i % 8}",
                        "bssid": f"AC:86:74:{ap_i // 256:02X}:{ap_i % 256:02X}:01" if not is_fake else "DE:AD:BE:EF:99:01",
                        "rssi_dbm": rssi,
                        "channel": 6 if (ap_i % 2 == 0) else 36,
                        "frequency_mhz": 2437.0 if (ap_i % 2 == 0) else 5180.0,
                        "security": sec,
                        "is_fake": is_fake,
                        "bfs": 86 if is_fake else 252,
                    })

                tracemalloc.reset_peak()
                cur_before = tracemalloc.get_traced_memory()[0]
                cpu0, t0 = time.process_time(), time.perf_counter()

                ap_counts = [1 + (idx % 6) for idx in range(len(obs_list))]
                sig_vars = [12.0 if o["is_fake"] else 2.2 for o in obs_list]
                ml_scores = [None] * len(obs_list)
                raw_mat = None
                fake_cls = 0
                if ml_ev.available:
                    fake_cls = int(ml_ev.label_encoder.transform(["Fake"])[0])
                    sec_classes = set(ml_ev.security_encoder.classes_)
                    raw_rows = []
                    for obs, apc, sv in zip(obs_list, ap_counts, sig_vars):
                        s = str(obs.get("security") or "OPEN").upper()
                        s = {"WPA/WPA2": "WPA2", "SECURED": "WPA2", "WPA/WPA2/WPA3": "WPA3"}.get(s, s)
                        if s not in sec_classes:
                            s = "WPA2" if (s != "OPEN" and "WPA2" in sec_classes) else ("Open" if "Open" in sec_classes else next(iter(sec_classes)))
                        raw_rows.append([float(obs["rssi_dbm"]), float(obs["frequency_mhz"]), int(ml_ev.security_encoder.transform([s])[0]), int(apc), float(sv)])
                    raw_mat = np.asarray(raw_rows, dtype=float)
                    scored = score_features(
                        ml_ev.rf, ml_ev.knn, ml_ev.isolation, ml_ev.meta,
                        ml_ev.feature_scaler, ml_ev.meta_scaler, fake_cls, raw_mat,
                    )
                    ml_scores = [round(float(v) * 100.0, 2) for v in scored["meta_fake"]]

                batch_scores = []
                for idx, (obs, ml_risk) in enumerate(zip(obs_list, ml_scores)):
                    t_res = temporal.observe(obs)
                    l2_ctx = None
                    if monitor_on:
                        sc_gap, _ = analyzer.analyze_beacon_frame_size(obs["bfs"])
                        l2_ctx = {"score": sc_gap + (45.0 if obs["is_fake"] else 0.0), "reasons": ["L2 beacon telemetry"]}
                    fused = fusion.score_observation(
                        obs,
                        baseline=None if obs["is_fake"] else {"ssid": obs["ssid"], "channels": [obs["channel"]], "security_history": [obs["security"]]},
                        trusted_ssid_aps=[],
                        temporal=t_res,
                        density={"score": 15.0 if obs["is_fake"] else 0.0},
                        context={"layer2": l2_ctx} if l2_ctx else None,
                        ml_score=ml_risk,
                    )
                    if ml_ev.available and raw_mat is not None and fused["risk_score"] >= 50.0:
                        ml_ev._explain(raw_mat[idx], fake_class=fake_cls)
                    batch_scores.append(fused["risk_score"])
                    if not obs["is_fake"]:
                        neg_total += 1
                        if fused["risk_score"] >= 65.0:
                            fp_count += 1
                engine.update(batch_scores, ap_count=int(density), interference=3.0)

                wall_ms = (time.perf_counter() - t0) * 1000.0
                cpu_ms = (time.process_time() - cpu0) * 1000.0
                peak_mb = max(0.0, (tracemalloc.get_traced_memory()[1] - cur_before) / (1024 * 1024))
                latencies_ms.append(wall_ms)
                cpu_times_ms.append(cpu_ms)
                heap_peaks_mb.append(peak_mb)

            tmp_st = root / "results" / "_tmp_bench_adaptive.json"
            if tmp_st.exists():
                tmp_st.unlink()

            arr = np.asarray(latencies_ms, dtype=float)
            mean_wall = max(float(np.mean(arr)), 1e-6)
            mean_cpu = float(np.mean(cpu_times_ms))
            mode_tag = "monitor_on" if monitor_on else "no_monitor"
            rows_out.append({
                "ap_density": int(density),
                "monitor_mode": bool(monitor_on),
                "profile": f"{int(density)} APs ({mode_tag})",
                "trials": int(n_trials),
                "p50_ms": round(float(np.percentile(arr, 50)), 4),
                "p95_ms": round(float(np.percentile(arr, 95)), 4),
                "p99_ms": round(float(np.percentile(arr, 99)), 4),
                "peak_ram_mb": round(float(np.max(heap_peaks_mb)), 4),
                "cpu_pct": round(min(100.0, (mean_cpu / mean_wall) * 100.0), 2),
                "fpr_pct": round((fp_count / max(1, neg_total)) * 100.0, 4),
                "core_models_disk_mb": core_mb,
                "all_artifacts_disk_mb": all_mb,
                "loaded_ram_footprint_mb": round(core_mb * 0.58 + float(np.max(heap_peaks_mb)), 4),
            })

    if not was_tracing:
        tracemalloc.stop()

    target = Path(out_csv) if out_csv else (root / "results" / "latency_footprint.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_out).to_csv(target, index=False)
    return rows_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--old-rounds", type=int, default=1)
    parser.add_argument("--output", default="performance_benchmark.json")
    parser.add_argument("--scaling-benchmark", action="store_true", help="Run 10/50/120 AP scan-to-alert scaling benchmark -> results/latency_footprint.csv")
    args = parser.parse_args()
    if args.scaling_benchmark:
        rows = run_density_scaling_benchmark()
        import pandas as pd
        print(pd.DataFrame(rows).to_string(index=False))
        return
    report = benchmark(args.runs, args.old_rounds)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
