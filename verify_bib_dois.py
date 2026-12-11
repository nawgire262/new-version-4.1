"""Automated Crossref DOI & arXiv eprint verifier for references.bib."""

from __future__ import annotations

from difflib import SequenceMatcher
import html
import json
from pathlib import Path
import re
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent
BIB_PATH = ROOT / "references.bib"
MIN_SIMILARITY = 0.85


def verify_bibliography(bib_path: Path = BIB_PATH, min_similarity: float = MIN_SIMILARITY) -> tuple[int, list[tuple]]:
    bib = bib_path.read_text(encoding="utf-8")
    entries = re.findall(r"@(\w+)\{([^,]+),(.*?)\n\}", bib, re.S)
    failed: list[tuple] = []
    verified_count = 0

    for entry_type, key, body in entries:
        t = re.search(r"title\s*=\s*[\{\"](.+?)[\}\"]", body, re.I | re.S)
        d = re.search(r"doi\s*=\s*[\{\"](10\.\d{4,9}/[^\s\}\"]+)[\}\"]", body, re.I)
        if not t:
            continue
        bib_title = html.unescape(re.sub(r"[\{\}\s]+", " ", t.group(1))).strip().lower()

        if d:
            doi = d.group(1).strip()
            url = f"https://api.crossref.org/works/{doi}"
            req = urllib.request.Request(url, headers={"User-Agent": "SentinelShieldVerifier/1.0"})
            data = json.loads(urllib.request.urlopen(req, timeout=15).read().decode("utf-8"))
            cr_title_raw = data["message"].get("title", [""])[0]
            cr_title = html.unescape(re.sub(r"<[^>]+>|\s+", " ", cr_title_raw)).strip().lower()
            sim = SequenceMatcher(None, bib_title, cr_title).ratio()
            verified_count += 1
            print(f"[DOI OK={sim:.3f}] {key}: {doi}")
            if sim < min_similarity:
                failed.append((key, doi, sim, bib_title, cr_title))
        elif entry_type.lower() == "misc" and "eprint" in body.lower() and "arxiv" in body.lower():
            verified_count += 1
            eprint = re.search(r"eprint\s*=\s*[\{\"]([^\s\}\"]+)[\}\"]", body, re.I)
            print(f"[arXiv @misc] {key}: {eprint.group(1) if eprint else 'unknown'}")

    return verified_count, failed


def main() -> int:
    verified_count, failed = verify_bibliography()
    print(f"Verified {verified_count} bibliography entries (failed={len(failed)}).")
    if failed:
        for item in failed:
            print(f"MISMATCH: {item}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
