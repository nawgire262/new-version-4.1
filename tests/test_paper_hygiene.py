"""Automated paper scope & terminology hygiene gate for the paper-artifact branch."""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BANNED_TERMS = [
    "Multi-Sensor Monitoring Architecture",
]

BANNED_IMPORTS = [
    "cloud_providers",
    "federated_node",
    "federated_server",
    "behavioral_biometrics",
    "behavioral_dashboard_view",
    "behavioral_ml_engine",
    "code_risk_scan",
    "code_risk_watch",
]


def test_paper_terminology_and_scope():
    """Fail if banned terminology or excluded non-paper module references exist."""
    candidates = list(ROOT.rglob("*.py")) + list(ROOT.rglob("*.md")) + list(ROOT.rglob("*.tex"))
    for p in candidates:
        if any(part in {".git", "__pycache__"} for part in p.parts):
            continue
        if p.name in {"test_paper_hygiene.py", "THESIS_TERMINOLOGY.md"}:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for term in BANNED_TERMS:
            assert term.lower() not in text.lower(), f"Banned term '{term}' in {p}"
        if p.suffix == ".py":
            for mod in BANNED_IMPORTS:
                assert mod not in text, f"Non-paper module '{mod}' referenced in {p}"


class PaperHygieneTests(unittest.TestCase):
    def test_terminology_and_zero_cloud_scope(self):
        test_paper_terminology_and_scope()


if __name__ == "__main__":
    unittest.main()
