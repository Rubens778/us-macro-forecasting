"""One command: download what is missing, check every checksum, rebuild, describe.

    python scripts/build_dataset.py             about 4 minutes, one thread, below 1 GB of memory
    python scripts/build_dataset.py --offline   the same without any network access
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rtdata import build, describe, download  # noqa: E402

if __name__ == "__main__":
    if download.main(["--check"] if "--offline" in sys.argv else []) or build.main():
        sys.exit(1)
    describe.main()
