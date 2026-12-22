"""
SentinelShield Session-Grouped Experimental Splitter (Phase 2 Deliverable)
------------------------------------------------------------------------
Creates leakage-free, session-disjoint train / validation / test folds for the
verified 60-pair (120-window) main dataset, keeping:
- Pilot sessions (study_phase == 'pilot') strictly excluded
- Paired Legitimate + Imitation windows of any session_id in the same split
- Repeated BSSIDs merged into connected components with session_id so neither
  hardware MACs nor paired sessions straddle train/validation/test boundaries
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def build_connected_groups(df: pd.DataFrame) -> pd.Series:
    """Assign each row a group ID spanning connected (session_id, bssid) pairs."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for _, row in df.iterrows():
        s_node = f"S::{row['session_id']}"
        b_node = f"B::{str(row['bssid']).upper()}"
        parent.setdefault(s_node, s_node)
        parent.setdefault(b_node, b_node)
        union(s_node, b_node)

    return df["session_id"].apply(lambda s: find(f"S::{s}"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Create leakage-free session-disjoint splits for SentinelShield.")
    parser.add_argument("csv_path", type=Path, help="Validated experimental dataset CSV")
    parser.add_argument("--out-dir", type=Path, default=Path("."), help="Directory to save split assignments CSV")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of outer StratifiedGroupKFold splits")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    if not args.csv_path.exists():
        print(json.dumps({"status": "FAIL", "reason": f"Missing file: {args.csv_path}"}))
        return 1

    df = pd.read_csv(args.csv_path, dtype=str, keep_default_na=False)
    main_df = df[(df["study_phase"] == "main") & (df["exclusion_status"] == "Accepted")].copy()
    if len(main_df) < args.n_splits * 2 or main_df["session_id"].nunique() < args.n_splits:
        print(
            json.dumps(
                {
                    "status": "AWAITING_EXPERIMENTAL_DATA",
                    "accepted_main_rows": int(len(main_df)),
                    "unique_main_sessions": int(main_df["session_id"].nunique()) if not main_df.empty else 0,
                    "required_min_sessions": args.n_splits,
                },
                indent=2,
            )
        )
        return 1

    main_df["target"] = (main_df["window_role"] == "Imitation").astype(int)
    main_df["group_component"] = build_connected_groups(main_df)

    if main_df["group_component"].nunique() < args.n_splits:
        print(json.dumps({"status": "FAIL", "reason": "Insufficient independent connected (session, BSSID) groups"}))
        return 1

    cv = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    main_df["outer_fold"] = -1
    for fold_idx, (tr_idx, te_idx) in enumerate(cv.split(main_df, main_df["target"], groups=main_df["group_component"])):
        main_df.iloc[te_idx, main_df.columns.get_loc("outer_fold")] = fold_idx
        tr_sessions = set(main_df.iloc[tr_idx]["session_id"])
        te_sessions = set(main_df.iloc[te_idx]["session_id"])
        tr_bssids = set(main_df.iloc[tr_idx]["bssid"].str.upper())
        te_bssids = set(main_df.iloc[te_idx]["bssid"].str.upper())
        assert tr_sessions.isdisjoint(te_sessions), "Session leakage detected!"
        assert tr_bssids.isdisjoint(te_bssids), "BSSID leakage detected!"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "main_session_disjoint_folds.csv"
    main_df.to_csv(out_csv, index=False)
    print(json.dumps({"status": "PASS", "out_csv": str(out_csv), "rows": int(len(main_df))}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
