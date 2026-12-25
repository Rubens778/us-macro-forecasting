"""Download the raw files once, one at a time, and record or check SHA-256 sums.

    python -m rtdata.download            download what is missing, check everything
    python -m rtdata.download --check    check local files only, no network
    python -m rtdata.download --accept   record the sums of files that are new or changed

The publishers update most files every month. A later download can therefore have
a different checksum although nothing is wrong. The script then stops and says so;
use --accept only if you want to move to the newer files on purpose.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .sources import MANIFEST, RAW_DIR, SOURCES

PAUSE_SECONDS = 2.0
USER_AGENT = "Mozilla/5.0 (research data download script)"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}


def check(names: list[str] | None = None) -> list[str]:
    """Return a list of problems. Empty means every file is present and unchanged."""
    manifest, problems = read_manifest(), []
    for s in SOURCES:
        if names and s.name not in names:
            continue
        path = RAW_DIR / s.filename
        if not path.exists():
            problems.append(f"{s.filename}: missing, run python -m rtdata.download")
        elif s.name not in manifest:
            problems.append(f"{s.filename}: no recorded checksum")
        elif sha256(path) != manifest[s.name]["sha256"]:
            problems.append(f"{s.filename}: checksum differs from data/manifest.json")
    return problems


def fetch(url: str, target: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        body = response.read()
    if target.suffix == ".xlsx" and not body.startswith(b"PK"):
        raise RuntimeError(f"{url} did not return an Excel file")
    if target.suffix in {".csv", ".txt", ".json"} and body.lstrip()[:1] == b"<":
        raise RuntimeError(f"{url} returned a web page instead of data")
    part = target.with_suffix(target.suffix + ".part")
    part.write_bytes(body)
    part.replace(target)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--accept", action="store_true")
    args = ap.parse_args(argv)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest()
    if not args.check:
        for s in SOURCES:
            path = RAW_DIR / s.filename
            if path.exists():
                continue
            print(f"downloading {s.filename}", flush=True)
            fetch(s.url, path)
            if s.name not in manifest or args.accept:
                manifest[s.name] = {
                    "file": s.filename, "url": s.url, "provider": s.provider,
                    "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                    "bytes": path.stat().st_size, "sha256": sha256(path)}
                MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            time.sleep(PAUSE_SECONDS)
    problems = check()
    for p in problems:
        print("PROBLEM", p)
    print(f"{len(SOURCES) - len(problems)} of {len(SOURCES)} files match data/manifest.json")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
