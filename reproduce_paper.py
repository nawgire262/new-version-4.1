"""Single pinned-seed reproducibility CLI entrypoint for SentinelShield (Phases 1-5).

Executes the local paper pipeline cleanly and emits `results/artifact_sha256_manifest.json`
containing SHA-256 hashes of all generated artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_step(cmd: list[str], allow_blocked_codes: tuple[int, ...] = ()) -> tuple[int, str]:
    cp = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    out = (cp.stdout or "") + ("\n" + cp.stderr if cp.stderr else "")
    if cp.returncode != 0 and cp.returncode not in allow_blocked_codes:
        raise RuntimeError(f"Command failed ({cp.returncode}): {' '.join(cmd)}\n{out}")
    return cp.returncode, out.strip()


def reproduce_all(seed: int = 42, dry_run: bool = False, skip_ablation: bool = False) -> dict:
    py = sys.executable
    steps_log: list[dict] = []

    # 1. Phase 1: Clean & Session-Disjoint Split (fails closed cleanly if human captures missing)
    rc_clean, _ = _run_step([py, "clean_research_dataset.py"])
    steps_log.append({"step": "clean_research_dataset.py", "exit_code": rc_clean})

    rc_split, split_out = _run_step([py, "split_research_dataset.py"], allow_blocked_codes=(1,))
    steps_log.append({
        "step": "split_research_dataset.py",
        "exit_code": rc_split,
        "status": "PASS" if rc_split == 0 else "BLOCKED_ON_HUMAN_CAPTURE",
    })

    rc_eval, _ = _run_step([py, "evaluation.py"], allow_blocked_codes=(2,))
    steps_log.append({
        "step": "evaluation.py",
        "exit_code": rc_eval,
        "status": "PASS" if rc_eval == 0 else "METRICS_WITHHELD",
    })

    # 2. Phase 2 & 3: Ablation, Imbalance, Baselines, RFE, Temporal Sweep
    if not skip_ablation:
        ab_cmd = [py, "ablation_study.py", "--seed", str(seed)]
        if dry_run:
            ab_cmd.append("--dry-run")
        rc_ab, _ = _run_step(ab_cmd)
        steps_log.append({"step": " ".join(ab_cmd[1:]), "exit_code": rc_ab})

    # 3. Phase 2: AWID3 + AWID2 Management-Frame Validation
    rc_awid, _ = _run_step([py, "validate_awid3.py", "--benchmark-all", "--seed", str(seed)])
    steps_log.append({"step": "validate_awid3.py --benchmark-all", "exit_code": rc_awid})

    # 4. Phase 4: Occlusion vs TreeSHAP Correlation Audit & 10/50/120 AP Scaling Benchmark
    rc_xai, _ = _run_step([py, "-c", f"from xai_explain import audit_occlusion_vs_treeshap; audit_occlusion_vs_treeshap(seed={int(seed)})"])
    steps_log.append({"step": "xai_explain.audit_occlusion_vs_treeshap", "exit_code": rc_xai})

    rc_perf, _ = _run_step([py, "performance_benchmark.py", "--scaling-benchmark"])
    steps_log.append({"step": "performance_benchmark.py --scaling-benchmark", "exit_code": rc_perf})

    # 5. Regenerate plots, Excel workbook & LaTeX tables directly from verified CSVs
    rc_assets, _ = _run_step([py, "generate_research_report_assets.py"])
    steps_log.append({"step": "generate_research_report_assets.py", "exit_code": rc_assets})

    # 6. Emit SHA-256 artifact manifest
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, dict] = {}
    scan_roots = [RESULTS_DIR, ROOT / "data" / "processed", ROOT / "data" / "reports"]
    for base in scan_roots:
        if not base.exists():
            continue
        for f in sorted(base.rglob("*")):
            if f.is_file() and f.name != "artifact_sha256_manifest.json" and not f.name.startswith("_tmp_"):
                rel = str(f.relative_to(ROOT)).replace("\\", "/")
                hashes[rel] = {"sha256": _sha256(f), "bytes": int(f.stat().st_size)}

    manifest = {
        "seed": int(seed),
        "dry_run": bool(dry_run),
        "steps": steps_log,
        "artifact_count": len(hashes),
        "artifacts": hashes,
    }
    manifest_path = RESULTS_DIR / "artifact_sha256_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce SentinelShield publication artifacts with pinned seed.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Pass --dry-run to ablation_study.py for fast verification.")
    parser.add_argument("--skip-ablation", action="store_true", help="Reuse existing ablation CSVs and run downstream steps.")
    args = parser.parse_args(argv)

    manifest = reproduce_all(seed=args.seed, dry_run=args.dry_run, skip_ablation=args.skip_ablation)
    print(json.dumps({"seed": manifest["seed"], "artifact_count": manifest["artifact_count"], "steps": manifest["steps"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
