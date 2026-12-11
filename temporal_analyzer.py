"""Bounded rolling temporal RSSI analysis with configurable thresholds."""
from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from runtime_config import load_runtime_config


def _parse_timestamp(value: Any) -> datetime:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except (ValueError, TypeError):
        return datetime.now(timezone.utc)


class TemporalAnalyzer:
    """Keep bounded per-BSSID RSSI history and report explainable statistics."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_runtime_config()
        opts = self.config["temporal_analysis"]
        self.history_limit = int(opts["history_limit"])
        self.minimum_samples = int(opts["minimum_samples"])
        self.jump_threshold = float(opts["rssi_jump_threshold_db"])
        self.std_threshold = float(opts["rssi_std_threshold_db"])
        self._history: dict[str, deque[tuple[datetime, float]]] = defaultdict(
            lambda: deque(maxlen=self.history_limit)
        )

    def seed(self, bssid: str, history: Iterable[dict[str, Any]]) -> None:
        key = str(bssid or "").upper()
        if not key:
            return
        q = self._history[key]
        for item in history:
            try:
                value = float(item.get("rssi_dbm", item.get("rssi")))
                if -127 <= value <= 0:
                    q.append((_parse_timestamp(item.get("timestamp")), value))
            except (TypeError, ValueError, AttributeError):
                continue

    def observe(self, observation: dict[str, Any]) -> dict[str, Any]:
        return self._evaluate(observation, append=True)

    def preview(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Analyze a measurement without changing history; useful before verification scans."""
        return self._evaluate(observation, append=False)

    def _evaluate(self, observation: dict[str, Any], append: bool) -> dict[str, Any]:
        bssid = str(observation.get("bssid") or "").upper()
        value = observation.get("rssi_dbm")
        if not bssid or value is None:
            return self._empty("RSSI observation unavailable")
        try:
            rssi = float(value)
        except (TypeError, ValueError):
            return self._empty("RSSI observation invalid")
        if not -127 <= rssi <= 0:
            return self._empty("RSSI outside dBm range")

        history = self._history[bssid]
        timestamp = _parse_timestamp(observation.get("timestamp"))
        previous = history[-1][1] if history else None
        prior = list(history)
        samples = prior + [(timestamp, rssi)]
        if append:
            history.append((timestamp, rssi))
            samples = list(history)
        values = [sample for _, sample in samples]
        count = len(values)
        mean = sum(values) / count
        variance = sum((sample - mean) ** 2 for sample in values) / count
        std = variance ** 0.5
        delta = abs(rssi - previous) if previous is not None else 0.0
        short_count = max(2, count // 4)
        short = values[-short_count:]
        long_range = max(values) - min(values) if count > 1 else 0.0
        short_range = max(short) - min(short) if len(short) > 1 else 0.0
        elapsed = max(1.0, (samples[-1][0] - samples[0][0]).total_seconds()) if count > 1 else 1.0
        frequency = count * 3600.0 / elapsed

        reasons: list[str] = []
        score = 0.0
        if count >= self.minimum_samples:
            if std > self.std_threshold:
                score += min(50.0, ((std - self.std_threshold) / self.std_threshold) * 50.0)
                reasons.append(f"RSSI standard deviation {std:.1f} dB exceeds configured {self.std_threshold:.1f} dB")
            if delta > self.jump_threshold:
                score += min(50.0, ((delta - self.jump_threshold) / self.jump_threshold) * 50.0)
                reasons.append(f"RSSI changed by {delta:.1f} dB; configured jump limit is {self.jump_threshold:.1f} dB")
        else:
            reasons.append(f"Insufficient temporal samples ({count}/{self.minimum_samples})")

        return {
            "bssid": bssid,
            "sample_count": count,
            "rssi_mean": round(mean, 2),
            "rssi_variance": round(variance, 2),
            "rssi_stddev": round(std, 2),
            "rssi_delta": round(delta, 2),
            "short_term_range": round(short_range, 2),
            "long_term_range": round(long_range, 2),
            "observation_frequency_per_hour": round(frequency, 3),
            "temporal_score": round(min(100.0, score), 2),
            "reasons": reasons,
        }

    @staticmethod
    def _empty(reason: str) -> dict[str, Any]:
        return {
            "sample_count": 0, "rssi_mean": None, "rssi_variance": None,
            "rssi_stddev": None, "rssi_delta": None, "short_term_range": None,
            "long_term_range": None, "observation_frequency_per_hour": 0.0,
            "temporal_score": 0.0, "reasons": [reason],
        }


def evaluate_consecutive_window_alarm(
    samples: list[tuple[float, float]],
    window_seconds: float,
    min_consecutive_windows: int = 2,
    std_threshold: float = 6.5,
    jump_threshold: float = 10.0,
) -> tuple[bool, float | None]:
    """Evaluate rolling temporal windows and fire only after w consecutive anomalous windows."""
    if not samples:
        return False, None
    t0 = samples[0][0]
    t_end = samples[-1][0]
    step = max(2.5, float(window_seconds) / 2.0)
    consec = 0
    t_cur = t0 + float(window_seconds)
    prev_val = samples[0][1]
    while t_cur <= t_end + 1e-6:
        win_vals = [v for t, v in samples if (t_cur - float(window_seconds)) <= t <= t_cur]
        if len(win_vals) >= 2:
            mean_v = sum(win_vals) / len(win_vals)
            std_v = (sum((x - mean_v) ** 2 for x in win_vals) / len(win_vals)) ** 0.5
            max_jump = max(abs(win_vals[i] - win_vals[i - 1]) for i in range(1, len(win_vals)))
            is_anom = (std_v > std_threshold) or (max_jump > jump_threshold) or (abs(win_vals[-1] - prev_val) > jump_threshold)
            prev_val = win_vals[-1]
            consec = (consec + 1) if is_anom else 0
            if consec >= int(min_consecutive_windows):
                return True, round(t_cur - t0, 2)
        t_cur += step
    return False, None


def run_temporal_window_sweep(
    out_csv: str | Path | None = None,
    out_plot: str | Path | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sweep window sizes (5s, 15s, 30s, 60s) and consecutive-window counts w in {1, 2, 3}."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    # Build 60 Legit stationary/multipath-transient APs + 60 Evil Twin temporal drift/attack APs over 120s
    tracks: list[tuple[int, list[tuple[float, float]]]] = []
    times = np.arange(0.0, 122.0, 2.5)
    for idx in range(60):
        base_rssi = float(rng.uniform(-72.0, -54.0))
        vals = base_rssi + rng.normal(0.0, 2.2, size=len(times))
        # Inject brief single-sample indoor multipath transient (~11 dB) on 25% of Legit APs
        if idx % 4 == 0:
            spike_i = int(rng.integers(6, len(times) - 6))
            vals[spike_i] -= float(rng.uniform(10.5, 13.5))
        tracks.append((0, [(float(t), float(v)) for t, v in zip(times, vals)]))

    for idx in range(60):
        base_rssi = float(rng.uniform(-62.0, -40.0))
        vals = base_rssi + rng.normal(0.0, 3.0, size=len(times))
        # Attack begins around t=15-30s with persistent instability/jumps
        atk_start = int(rng.integers(5, 12))
        for k in range(atk_start, len(times)):
            vals[k] += float(rng.choice([-1, 1]) * rng.uniform(8.5, 15.0))
        tracks.append((1, [(float(t), float(v)) for t, v in zip(times, vals)]))

    results: list[dict[str, Any]] = []
    for win_s in (5, 15, 30, 60):
        for w in (1, 2, 3):
            tp = fp = fn = tn = 0
            detect_times: list[float] = []
            for label, samples in tracks:
                flagged, t_det = evaluate_consecutive_window_alarm(
                    samples, window_seconds=float(win_s), min_consecutive_windows=w
                )
                if label == 1:
                    if flagged:
                        tp += 1
                        if t_det is not None:
                            detect_times.append(t_det)
                    else:
                        fn += 1
                else:
                    if flagged:
                        fp += 1
                    else:
                        tn += 1
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
            fpr = fp / (fp + tn) if (fp + tn) else 0.0
            results.append({
                "window_seconds": win_s,
                "consecutive_w": w,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "fpr": round(fpr, 4),
                "mttd_seconds": round(float(np.mean(detect_times)) if detect_times else 0.0, 2),
            })

    root = Path(__file__).resolve().parent / "results"
    csv_path = Path(out_csv) if out_csv else (root / "temporal_window_sweep.csv")
    plot_path = Path(out_plot) if out_plot else (root / "temporal_window_sweep.png")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_res = pd.DataFrame(results)
    df_res.to_csv(csv_path, index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    colors = {1: "#C62828", 2: "#1565C0", 3: "#2E7D32"}
    markers = {1: "o", 2: "s", 3: "^"}
    for w in (1, 2, 3):
        sub = df_res[df_res["consecutive_w"] == w]
        ax1.plot(sub["window_seconds"], sub["fpr"] * 100.0, marker=markers[w], color=colors[w], linewidth=2.1, label=f"Consecutive w={w}")
        ax2.plot(sub["window_seconds"], sub["f1"] * 100.0, marker=markers[w], color=colors[w], linewidth=2.1, label=f"Consecutive w={w}")

    ax1.set_title("A. Indoor Multipath FPR vs Temporal Window", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Window Size (seconds)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("False Positive Rate (%)", fontsize=10, fontweight="bold")
    ax1.set_xticks([5, 15, 30, 60])
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=8.5)

    ax2.set_title("B. Temporal Detection F1 vs Window Size", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Window Size (seconds)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("F1-Score (%)", fontsize=10, fontweight="bold")
    ax2.set_xticks([5, 15, 30, 60])
    ax2.set_ylim(50, 102)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(plot_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return results
