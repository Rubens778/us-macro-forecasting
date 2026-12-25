"""Forecasts of all models at all forecast dates. Each finished date is saved, so an interrupted run continues."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "forecast_cache"              # not in git
CODE = ["src/forecasting/models.py", "src/rtdata/vintages.py", "src/rtdata/transforms.py", "src/rtdata/config.py",
        "src/rtdata/build.py", "src/rtdata/actuals.py", "src/rtdata/raw.py"]
_data = None


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fingerprint() -> dict[str, str]:
    """Checksums of the code that makes the forecasts, and of the built data."""
    return {p: file_hash(ROOT / p) for p in [*CODE, "data/built/content_hashes.json"]}


def key(kind: str) -> str:
    return hashlib.sha256(json.dumps([kind, fingerprint()], sort_keys=True).encode()).hexdigest()[:16]


def _open(opener) -> None:
    global _data
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    _data = opener()


def _one_date(v: str) -> tuple[str, dict]:
    from rtdata.config import HORIZONS

    from .models import forecast
    snapshot = _data.snapshot(v)
    return v, {str(h): forecast(snapshot, h) for h in HORIZONS}


def run(kind: str, opener, dates: list[str], workers: int = 1) -> dict[str, dict]:
    """opener() returns the data object; it is called once in every process. kind names the cache."""
    folder = CACHE / f"{kind}_{key(kind)}"
    folder.mkdir(parents=True, exist_ok=True)
    done = {v: json.loads((folder / f"{v}.json").read_text()) for v in dates if (folder / f"{v}.json").exists()}
    todo = [v for v in dates if v not in done]
    print(f"{kind}: {len(done)} dates from the cache, {len(todo)} to do", flush=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")       # inherited by the new processes
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_open, initargs=(opener,)) as pool:
        for i, job in enumerate(as_completed([pool.submit(_one_date, v) for v in todo]), 1):
            v, result = job.result()
            part = folder / f"{v}.json"
            part.with_suffix(".tmp").write_text(json.dumps(result))
            part.with_suffix(".tmp").replace(part)
            done[v] = result
            if i % 25 == 0 or i == len(todo):
                print(f"  {i} of {len(todo)}", flush=True)
    return {v: done[v] for v in dates}


def write_forecasts(path: Path, forecasts: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["forecast_date", "horizon", "model", "forecast"])
        for v, by_h in forecasts.items():
            for h, by_model in by_h.items():
                w.writerows([v, h, m, f"{x:.6f}"] for m, x in by_model.items())
