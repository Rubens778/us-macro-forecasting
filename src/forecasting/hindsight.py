"""The price of hindsight: the same forecasts, but every number comes from the newest file.

Many published exercises use today's revised data and only cut them at the forecast date. Here the forecast dates, the last month of every
series and the first month of every series stay as in real time. Only the values change. This is NOT a real-time forecast.
"""
from __future__ import annotations

from rtdata.locked import open_test_inputs
from rtdata.vintages import RealTimeData


class Hindsight(RealTimeData):
    def _known(self, name, v):
        got = super()._known(name, v)
        if got is None:
            return None
        old, label = got
        new = self.vintages[name].iloc[:, -1]
        new = new.loc[new.first_valid_index():]
        return new.loc[(new.index >= old.index[0]) & (new.index <= old.index[-1])], label


def open_hindsight() -> Hindsight:
    data = open_test_inputs(this_is_the_final_test=True)
    return Hindsight(data.vintages, data.single, data.last)
