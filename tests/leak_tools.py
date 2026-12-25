"""Shared by the leakage test and by scripts/check_test_inputs.py."""
import numpy as np
import pandas as pd

from rtdata.vintages import SINGLE, RealTimeData


def corrupt_after(data, v, rng):
    """A copy of the data in which EVERY number published after the end of month v is
    replaced by noise: whole later vintages, and later months of unrevised series."""
    vintages = {}
    for name, t in data.vintages.items():
        a = t.to_numpy(copy=True)
        k = t.columns.searchsorted(v, side="right")
        a[:, k:] = rng.uniform(1, 1000, a[:, k:].shape)
        vintages[name] = pd.DataFrame(a, index=t.index, columns=t.columns)
    single = {}
    for name, delay in SINGLE.items():
        t = data.single[name].copy()
        late = t.index > v - delay
        t.loc[late] = rng.uniform(-100, 100, (late.sum(), t.shape[1]))
        single[name] = t
    return RealTimeData(vintages, single, data.last)


def same_features(a, b):
    return (a.T == b.T and a.last_month == b.last_month and a.X.columns.equals(b.X.columns)
            and np.array_equal(a.X.to_numpy(), b.X.to_numpy(), equal_nan=True)
            and np.array_equal(a.ip.to_numpy(), b.ip.to_numpy()))
