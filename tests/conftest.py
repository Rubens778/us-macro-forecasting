import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]


@pytest.fixture(scope="session")
def data():
    from rtdata.build import DEV_DIR
    if not (DEV_DIR / "ipt.parquet").exists():
        pytest.skip("dataset not built: run python scripts/build_dataset.py")
    from rtdata.vintages import RealTimeData
    return RealTimeData()
