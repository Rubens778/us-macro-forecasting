import re
import subprocess
from pathlib import Path

import pytest

from rtdata.download import check
from rtdata.sources import RAW_DIR, SOURCES, H15

ROOT = Path(__file__).resolve().parents[1]
TEXT = {".py", ".md", ".txt", ".json", ".csv", ".toml", ".yml", ".yaml", ".cfg", ".ini", ".ipynb", ""}


def shareable_files():
    """Tracked files plus new files that git would add."""
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    return [ROOT / f for f in out if f and (ROOT / f).exists()]


def test_checksums():
    if not RAW_DIR.exists():
        pytest.skip("raw files not present")
    assert check() == []


def test_a_changed_file_is_noticed(monkeypatch, tmp_path):
    from rtdata import download
    s = SOURCES[0]
    (tmp_path / s.filename).write_bytes(b"changed")
    monkeypatch.setattr(download, "RAW_DIR", tmp_path)
    assert "checksum differs" in download.check([s.name])[0]


def test_no_api_key_in_shareable_files():
    """No 32-character hexadecimal token except the two public H.15 package numbers."""
    allowed = {m for s in SOURCES for m in re.findall(r"series=([0-9a-f]{32})", s.url)}
    assert len(allowed) == 2 and H15.startswith("https://www.federalreserve.gov/")
    for f in shareable_files():
        if f.suffix.lower() in TEXT:
            text = f.read_text(encoding="utf-8", errors="replace")
            found = set(re.findall(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])", text)) - allowed
            assert not found, f"possible key in {f.relative_to(ROOT)}"   # never print the token


def test_no_fred_file_or_client_in_shareable_files():
    names = {"macro_data.csv", "monthly_dataset.csv", "model_dataset_monthly.csv", "model_dataset_selected.csv",
             "data_collection.py"}
    for f in shareable_files():
        assert f.name not in names, f
        if f.suffix == ".py" and f != Path(__file__).resolve():
            text = f.read_text(encoding="utf-8")
            assert "fredapi" not in text and "stlouisfed.org" not in text, f


def test_only_documentation_is_shareable_in_data():
    inside = {f.relative_to(ROOT / "data").as_posix() for f in shareable_files() if (ROOT / "data") in f.parents}
    assert all(x in {"README.md", "manifest.json", "nber_recessions.csv"} or x.startswith("description/")
               for x in inside), inside


def test_production_release_dates_fall_inside_the_vintage_month(data):
    from rtdata.raw import read_g17_release_dates
    from rtdata.sources import raw_path
    if not raw_path("g17_dates").exists():
        pytest.skip("raw files not present")
    released = set(read_g17_release_dates()["release_month"])
    assert [str(v) for v in data.forecast_dates() if v not in released] == []
