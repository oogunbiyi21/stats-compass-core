"""Closures: runs of days with no sales, left out as missing days rather than read as zeros.

Read as zeros, a closure drags down what's expected after it and widens every
range through the past errors around it: on UCI Online Retail II the
Christmas closure made most January windows read as a real change, and a store
that stopped trading read "expected" from its fourth week of £0. As missing
days they're filled from the days either side for a fit, a baseline skips
them, and missing days at the end of a history are trimmed, so a store that
has stopped is judged against its trading level.

A run counts only in a store that sells on most days (the median day isn't
zero), never where it touches the window being judged (``keep``), and not
when the series has a real gap longer than the limit: that says it's
insufficient, as before. And only when a run that long is unlikely by chance:
a store with no sales on a third of its days has runs of three by chance about
every month, which aren't closures. Over the days with data, a run of k days
is taken when days × share^k, the number of such runs chance would give, is
under ``chance``, and never under ``min_days``. Daily input only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np
import pandas as pd

from stats_compass_core.series._common import _longest_run

# The shortest run of days with no sales that can be a closure.
CLOSURE_MIN_DAYS = 3
# A run counts if chance would give fewer than this many as long over the series.
CLOSURE_CHANCE = 0.05


@dataclass(frozen=True)
class Closures:
    """A daily series with its closures as missing days, and the runs found.

    ``values`` is the series as given when there are none; otherwise on every
    day from its first to its last value, each run NaN. ``max_gap_days`` is
    the gap limit to pass to ``decompose`` or ``its_lift`` with it, raised to
    the longest closure so the fit fills it rather than refusing it.
    ``min_days`` is the shortest run that counted in this store.
    """

    values: pd.Series
    runs: list[tuple[date, date]]
    max_gap_days: int
    min_days: int

    def missing(self, other: pd.Series) -> pd.Series:
        """Another of the store's daily series with the same days missing.

        A closure is a property of the store's days, not of one series: found
        on orders, say, it's applied to revenue, customers and the rest.
        """
        out = other.astype(float)
        days = pd.DatetimeIndex(out.index).normalize()
        closed = np.zeros(len(out), dtype=bool)
        for first, last in self.runs:
            closed |= (days >= pd.Timestamp(first)) & (days <= pd.Timestamp(last))
        return out.mask(closed)


def closures(
    values: pd.Series,
    *,
    keep: Sequence[date] | None = None,
    min_days: int = CLOSURE_MIN_DAYS,
    max_gap_days: int = 7,
    chance: float = CLOSURE_CHANCE,
) -> Closures:
    """Runs of days with no sales, as missing days; see the module notes.

    Args:
        values: Daily values with a DatetimeIndex; NaN means no data.
        keep: The first and last day of a window being judged (a promotion):
            a run touching it is what happened in it, not a closure.
        min_days: The shortest run that can be a closure.
        max_gap_days: The gap limit the caller would otherwise use.
        chance: How many runs as long chance may give over the series.

    Raises:
        ValueError: if the values are weekly (one weekday only).
    """
    if not isinstance(values, pd.Series) or not isinstance(values.index, pd.DatetimeIndex):
        raise TypeError("values must be a pandas Series with a DatetimeIndex")
    if len(values) > 2 and values.index.dayofweek.nunique() == 1:
        raise ValueError("closures are found in daily values; these are one row a week")
    none = Closures(values=values, runs=[], max_gap_days=max_gap_days, min_days=min_days)
    present = values.dropna()
    if present.empty or float(present.median()) <= 0:
        return none
    full = values.reindex(pd.date_range(present.index.min(), present.index.max(), freq="D"))
    if _longest_run(full.isna()) > max_gap_days:
        return none
    zero = full.eq(0).to_numpy()
    days = int(full.notna().sum())
    share = float(zero.sum()) / days
    shortest = min_days
    if 0 < share < 1 and chance < days:
        shortest = max(min_days, math.floor(math.log(chance / days) / math.log(share)) + 1)
    start, end = (pd.Timestamp(keep[0]), pd.Timestamp(keep[1])) if keep is not None else (None, None)
    runs = []
    i = 0
    while i < len(full):
        if not zero[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(full) and zero[j + 1]:
            j += 1
        a, b = full.index[i], full.index[j]
        if j - i + 1 >= shortest and (start is None or b < start or a > end):
            runs.append((a.date(), b.date()))
        i = j + 1
    if not runs:
        return Closures(values=values, runs=[], max_gap_days=max_gap_days, min_days=shortest)
    for a, b in runs:
        full.loc[pd.Timestamp(a) : pd.Timestamp(b)] = float("nan")
    return Closures(
        values=full, runs=runs, max_gap_days=max(max_gap_days, _longest_run(full.isna())), min_days=shortest
    )
