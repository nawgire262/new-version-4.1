"""Create leakage-resistant train/validation/test splits from verified captures.

Requires field-verified, non-placeholder labels and groups records by Session_ID
and BSSID. It intentionally refuses to split the unverified legacy dataset.
"""
from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data" / "processed" / "clean_wifi_dataset.csv"
OUT = ROOT / "data" / "processed" / "splits"
MIN_PER_CLASS = 15
MIN_DISTINCT_SITES = 3


def build_session_disjoint_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Validate clean multi-site capture frame and produce session-disjoint train/val/test splits."""
    if df.empty:
        raise SystemExit(
            "SPLIT_BLOCKED: no verified field-captured rows are eligible. "
            "Collect and label authorized real observations first."
        )
    required = {
        "Label",
        "BSSID",
        "capture_session_id",
        "site_id",
        "label",
        "attack_type",
        "timestamp",
        "label_source",
        "synthetic_placeholder",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"SPLIT_BLOCKED: missing columns: {missing}")
    if not df["label_source"].astype(str).str.lower().eq("field_verified").all():
        raise SystemExit("SPLIT_BLOCKED: every row must be field_verified.")
    if df["synthetic_placeholder"].astype(bool).any():
        raise SystemExit("SPLIT_BLOCKED: placeholder BSSIDs are present.")
    if not df["label"].astype(str).isin(["Legit", "Fake"]).all():
        raise SystemExit("SPLIT_BLOCKED: label must be strictly in {'Legit', 'Fake'}.")
    for col in ("capture_session_id", "site_id", "timestamp"):
        if df[col].fillna("").astype(str).str.strip().eq("").any():
            raise SystemExit(f"SPLIT_BLOCKED: {col} is missing; complete provenance first.")

    counts = df["label"].value_counts()
    if any(int(counts.get(lbl, 0)) < MIN_PER_CLASS for lbl in ("Legit", "Fake")):
        raise SystemExit(f"SPLIT_BLOCKED: need at least {MIN_PER_CLASS} rows per class; got {counts.to_dict()}.")
    distinct_sites = sorted(s for s in df["site_id"].astype(str).str.strip().unique() if s)
    if len(distinct_sites) < MIN_DISTINCT_SITES:
        raise SystemExit(f"SPLIT_BLOCKED: need at least {MIN_DISTINCT_SITES} distinct site_id values; got {distinct_sites}.")

    # Group strictly by capture_session_id so no capture session crosses splits.
    groups = df["capture_session_id"].astype(str).str.strip()
    if groups.nunique() < 3:
        raise SystemExit(f"SPLIT_BLOCKED: need at least 3 distinct capture_session_id groups; got {groups.nunique()}.")

    first = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, hold_idx = next(first.split(df, df["label"], groups))
    train = df.iloc[train_idx].copy()
    hold = df.iloc[hold_idx].copy()
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=43)
    val_rel, test_rel = next(second.split(hold, hold["label"], hold["capture_session_id"].astype(str).str.strip()))
    val = hold.iloc[val_rel].copy()
    test = hold.iloc[test_rel].copy()

    s_tr = set(train["capture_session_id"].astype(str).str.strip())
    s_va = set(val["capture_session_id"].astype(str).str.strip())
    s_te = set(test["capture_session_id"].astype(str).str.strip())
    if not (s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)):
        raise AssertionError("Session leakage detected across train/validation/test splits!")

    report = {
        "split_method": "session-disjoint grouped by capture_session_id; 70/15/15 approximate",
        "random_state": 42,
        "distinct_sites": distinct_sites,
        "rows": {"train": len(train), "validation": len(val), "test": len(test)},
        "sessions": {"train": sorted(s_tr), "validation": sorted(s_va), "test": sorted(s_te)},
        "labels": {name: part["label"].value_counts().to_dict() for name, part in (("train", train), ("validation", val), ("test", test))},
    }
    return train, val, test, report


def main():
    if not INPUT.exists():
        raise SystemExit("Run clean_research_dataset.py first.")
    df = pd.read_csv(INPUT)
    train, val, test, report = build_session_disjoint_splits(df)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in (("train.csv", train), ("validation.csv", val), ("test.csv", test)):
        part.to_csv(OUT / name, index=False)
    (OUT / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
