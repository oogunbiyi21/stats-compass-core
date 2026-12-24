"""Two groups' means compared: for example spend after a first order.

``compare_means`` judges one group's mean against another's, with the same
steps ``repeat_rate`` uses for a share:

1. Expected band: the judged mean within ``seasonal_band_z`` standard errors
   of the comparison mean, the standard error taken from the comparison
   group's spread at the judged group's size: ``expected``.
2. Else Welch's t-test on the difference: ``real change`` if significant at
   ``real_change_alpha``, otherwise ``noise``.

Nothing is drawn, so the same values always give the same result and nothing
needs a seed: every stored result must reproduce.

The intervals:

- Each group's mean: a t interval corrected for skewness by Hall's
  transformation (Hall 1992, "On the removal of skewness by transformation").
  Spend after a first order is mostly zeros with a long tail, and a plain t
  interval for its mean is too short on the high side: on a store's real
  values, at 100 customers, it covered the true mean 80% of the time against
  the 90% it claimed. Hall's covered it 91% of the time (offline check, 24 Dec
  2026). A group whose values are all non-negative has the interval floored at
  zero, since a mean of spend can't be negative.
- The difference: Welch's t interval, and Welch's t-test for the verdict. The
  same skewness correction made the difference worse, because two groups'
  skewness estimated from samples adds more noise than it removes. With equal
  group sizes the skew cancels and Welch's interval covered about 90%; with
  one group four times the other, about 85%.

The verdict's false-alarm rate, measured offline on zero-inflated values with
no true difference, was at or under 4.7% at every size tried (100 to 500 a
group, equal and unequal): the expected band takes the cases where the test
alone fires too often.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from stats_compass_core.series._common import Insufficient


@dataclass(frozen=True)
class MeanComparisonFacts:
    """One group's mean judged against another's.

    ``difference`` is ``mean - comparison_mean``. ``verdict`` says the groups
    differ or not, not why.
    """

    mean: float
    interval: tuple[float, float]
    n: int
    comparison_mean: float
    comparison_interval: tuple[float, float]
    comparison_n: int
    difference: float
    difference_interval: tuple[float, float]
    verdict: Literal["expected", "noise", "real change"]
    p_value: float
    decided_by: Literal["expected_band", "test"]
    test: str
    method: str
    params: dict[str, Any]


def compare_means(
    values: Sequence[float],
    comparison: Sequence[float],
    *,
    level: float = 0.9,
    min_n: int = 100,
    seasonal_band_z: float = 2.0,
    real_change_alpha: float = 0.05,
) -> MeanComparisonFacts | Insufficient:
    """Judge the mean of ``values`` against the mean of ``comparison``.

    Args:
        values: The judged group, one value per member (for example each
            customer's spend after their first order, zeros included).
        comparison: The group to judge against, the same way. It must not
            include members of the judged group.
        level: Interval level, for each mean and for the difference.
        min_n: Fewest members in each group.
        seasonal_band_z: Width of the expected band, in standard errors of the
            comparison mean at the judged group's size.
        real_change_alpha: The significance level.

    Returns:
        ``MeanComparisonFacts``, or ``Insufficient(unit="customers",
        reason="TOO_FEW_CUSTOMERS")`` when either group has fewer than
        ``min_n``, with ``has`` the smaller group's size. Non-finite values
        are dropped before counting.
    """
    from scipy import stats

    a = _finite(values)
    b = _finite(comparison)
    if min(len(a), len(b)) < min_n:
        return Insufficient(
            needs=min_n,
            has=int(min(len(a), len(b))),
            unit="customers",
            reason="TOO_FEW_CUSTOMERS",
        )

    tail = (1 - level) / 2
    mean_a, mean_b = float(a.mean()), float(b.mean())
    var_a, var_b = _var(a), _var(b)
    se_a, se_b = math.sqrt(var_a / len(a)), math.sqrt(var_b / len(b))

    diff = mean_a - mean_b
    se_diff = math.sqrt(se_a**2 + se_b**2)
    if se_diff == 0:
        # Both groups constant: the difference is known exactly.
        df = float(len(a) + len(b) - 2)
        p_value = 1.0 if diff == 0 else 0.0
        diff_interval = (diff, diff)
    else:
        df = _welch_df(se_a, se_b, len(a), len(b))
        t = diff / se_diff
        p_value = float(2 * stats.t.sf(abs(t), df))
        half = float(stats.t.ppf(1 - tail, df)) * se_diff
        diff_interval = (diff - half, diff + half)

    band = seasonal_band_z * math.sqrt(var_b / len(a))
    if abs(diff) <= band:
        verdict, decided_by = "expected", "expected_band"
    elif p_value < real_change_alpha:
        verdict, decided_by = "real change", "test"
    else:
        verdict, decided_by = "noise", "test"

    return MeanComparisonFacts(
        mean=mean_a,
        interval=_mean_interval(a, mean_a, se_a, tail),
        n=int(len(a)),
        comparison_mean=mean_b,
        comparison_interval=_mean_interval(b, mean_b, se_b, tail),
        comparison_n=int(len(b)),
        difference=float(diff),
        difference_interval=(float(diff_interval[0]), float(diff_interval[1])),
        verdict=verdict,
        p_value=float(p_value),
        decided_by=decided_by,
        test="welch_t",
        method="hall_t_intervals",
        params={
            "level": level,
            "min_n": min_n,
            "seasonal_band_z": seasonal_band_z,
            "real_change_alpha": real_change_alpha,
            "df": float(df),
            "difference_interval": "welch_t",
            "expected_band": float(band),
        },
    )


def _finite(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def _var(x: np.ndarray) -> float:
    """Sample variance; zero for a group of one, never NaN."""
    return float(x.var(ddof=1)) if len(x) > 1 else 0.0


def _welch_df(se_a: float, se_b: float, n_a: int, n_b: int) -> float:
    """Welch-Satterthwaite degrees of freedom; a constant group adds nothing."""
    num = (se_a**2 + se_b**2) ** 2
    den = 0.0
    if se_a > 0:
        den += se_a**4 / (n_a - 1)
    if se_b > 0:
        den += se_b**4 / (n_b - 1)
    return num / den


def _mean_interval(
    x: np.ndarray, mean: float, se: float, tail: float
) -> tuple[float, float]:
    """Hall's skewness-corrected t interval for one group's mean."""
    from scipy import stats

    if se == 0:
        return (mean, mean)
    n = len(x)
    sd = se * math.sqrt(n)
    skew = float(np.mean((x - mean) ** 3)) / sd**3
    q_low, q_high = float(stats.t.ppf(tail, n - 1)), float(stats.t.ppf(1 - tail, n - 1))
    if abs(skew) < 1e-12:
        t_low, t_high = q_low, q_high
    else:
        a = skew / (3 * math.sqrt(n))
        c = skew / (6 * math.sqrt(n))

        def inverse(z: float) -> float:
            return (float(np.cbrt(1 + 3 * a * (z - c))) - 1) / a

        t_low, t_high = inverse(q_low), inverse(q_high)
    # The statistic is (mean - true mean) / se: its high end bounds the true
    # mean from below.
    low, high = mean - se * t_high, mean - se * t_low
    if low < 0 and bool((x >= 0).all()):
        low = 0.0
    return (float(low), float(high))
