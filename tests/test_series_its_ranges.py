"""its_lift's ranges on the percentage basis (0.1.47), as options.

The verdict and the percentage range rank the past errors as percentages of
what was expected. ``ranges="percent"`` gives the ranges the sales layer has
shown since 0.1.45: the percentage range as the test inverted, which widens
with the lift, and the amount range as the test's percentage half-width of
the expected total. ``series_band="percent"`` gives each day of the chart a
band that is a share of that day's expected value, not one raw amount for
every day. The defaults are today's, exactly.
"""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from stats_compass_core.series import its_lift  # noqa: E402

DEMO = Path(__file__).parent / "fixtures" / "series-demo-daily.csv"
SUMMER40 = (date(2026, 5, 14), date(2026, 6, 3))
# Hosted's call.
OPTIONS = dict(
    kind="money", method="fourier", periods=(7, 365), noise_band="none", post_days=21,
    baseline_lookback_days=84, level=0.9, seasonal_band_z=2.0, noise_band_z=2.5,
    real_change_alpha=0.05, series_days_before=28, series_days_after=21,
)


def _revenue() -> pd.Series:
    return pd.read_csv(DEMO, parse_dates=["date"]).set_index("date")["net_revenue"].astype(float)


def _null(seed: int, days: int = 742, sigma: float = 0.55) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-09-16", periods=days, freq="D")
    return pd.Series([rng.lognormal(np.log(2800), sigma, c).sum() for c in rng.poisson(30, days)], index=idx)


class TestPercentRanges:
    def test_raw_is_the_default(self):
        assert its_lift(_revenue(), SUMMER40, **OPTIONS) == its_lift(
            _revenue(), SUMMER40, ranges="raw", series_band="raw", **OPTIONS
        )

    def test_the_percentage_range_is_the_test_inverted(self):
        raw = its_lift(_revenue(), SUMMER40, **OPTIONS)
        pct = its_lift(_revenue(), SUMMER40, ranges="percent", **OPTIONS)
        e, q = raw.estimate_pct / 100, (raw.interval_pct[1] - raw.interval_pct[0]) / 200
        assert pct.interval_pct == pytest.approx((100 * (e - q) / (1 + q), 100 * (e + q) / (1 - q)), rel=1e-12)
        # Wider above than below: a lift L multiplies the window's error by 1 + L.
        assert pct.interval_pct[1] - pct.estimate_pct > pct.estimate_pct - pct.interval_pct[0]

    def test_the_amount_range_is_the_half_width_of_what_was_expected(self):
        raw = its_lift(_revenue(), SUMMER40, **OPTIONS)
        pct = its_lift(_revenue(), SUMMER40, ranges="percent", **OPTIONS)
        expected = raw.counterfactual_total
        assert pct.interval_abs == pytest.approx(
            (expected * raw.interval_pct[0] / 100, expected * raw.interval_pct[1] / 100), rel=1e-12
        )
        assert pct.params["interval_basis"] == "pct_error_quantile"

    def test_nothing_else_moves(self):
        raw = its_lift(_revenue(), SUMMER40, **OPTIONS)
        pct = its_lift(_revenue(), SUMMER40, ranges="percent", **OPTIONS)
        for field in ("estimate_abs", "estimate_pct", "observed_total", "counterfactual_total", "verdict",
                      "decided_by", "p_value", "n_reference", "expected_range_pct", "series"):
            assert getattr(pct, field) == getattr(raw, field), field
        assert {k: v for k, v in pct.params.items() if k != "interval_basis"} == {
            k: v for k, v in raw.params.items() if k != "interval_basis"
        }

    @pytest.mark.parametrize("seed", range(6))
    def test_it_excludes_zero_exactly_when_the_test_does(self, seed):
        series = _null(seed)
        window = (date(2026, 6, 1), date(2026, 6, 7))
        series.loc["2026-06-01":"2026-06-07"] *= 1 + 0.15 * seed
        facts = its_lift(series, window, kind="money", method="fourier", ranges="percent")
        low, high = facts.interval_pct
        assert (low > 0 or (high is not None and high < 0)) == (facts.p_value < 1 - facts.params["level"])

    def test_unbounded_above_when_the_past_errors_reach_100_percent(self):
        # A store whose days swing wildly: a 3-day window's error reaches past 100%.
        rng = np.random.default_rng(5)
        idx = pd.date_range("2024-09-16", periods=742, freq="D")
        series = pd.Series(rng.lognormal(np.log(1000), 1.3, 742), index=idx)
        series.loc["2026-09-10":"2026-09-12"] *= 3
        window = (date(2026, 9, 10), date(2026, 9, 12))
        raw = its_lift(series, window, kind="money", method="fourier")
        pct = its_lift(series, window, kind="money", method="fourier", ranges="percent")
        assert (raw.interval_pct[1] - raw.interval_pct[0]) / 2 >= 100
        assert pct.interval_pct[1] is None
        assert pct.interval_pct[0] == pytest.approx(
            100 * (raw.estimate_pct / 100 - 1.38) / 2.38, abs=1.0
        )

    def test_no_percentage_leaves_the_amount_range_raw(self):
        # A series below zero (net of refunds, say): no percentage of what was expected.
        index = pd.date_range("2024-09-16", periods=742, freq="D")
        series = pd.Series(np.random.default_rng(2).normal(-500, 50, len(index)), index=index)
        window = (date(2026, 6, 1), date(2026, 6, 7))
        raw = its_lift(series, window, kind="money", method="fourier")
        pct = its_lift(series, window, kind="money", method="fourier", ranges="percent")
        assert raw.estimate_pct is None
        assert pct.interval_abs == raw.interval_abs and pct.interval_pct is None
        assert pct.params["interval_basis"] == "abs_error_quantile"

    def test_an_unknown_option_is_refused(self):
        with pytest.raises(ValueError, match="ranges"):
            its_lift(_revenue(), SUMMER40, ranges="pct", **OPTIONS)
        with pytest.raises(ValueError, match="series_band"):
            its_lift(_revenue(), SUMMER40, series_band="pct", **OPTIONS)


class TestPercentDailyBand:
    def test_each_days_band_is_a_share_of_its_expected_value(self):
        facts = its_lift(_revenue(), SUMMER40, series_band="percent", **OPTIONS)
        half = facts.params["series_band_half_width_pct"] / 100
        assert 0 < half < 1
        for day in facts.series:
            assert day.high - day.expected == pytest.approx(half * abs(day.expected), rel=1e-9)
            assert day.expected - day.low == pytest.approx(half * abs(day.expected), rel=1e-9)
        assert facts.params["series_band_basis"] == "single_day_pct_error_quantile"
        assert facts.params["series_band_half_width"] is None

    def test_the_lines_and_the_lift_are_unchanged(self):
        raw = its_lift(_revenue(), SUMMER40, **OPTIONS)
        pct = its_lift(_revenue(), SUMMER40, series_band="percent", **OPTIONS)
        assert [(d.date, d.actual, d.expected, d.in_window) for d in pct.series] == [
            (d.date, d.actual, d.expected, d.in_window) for d in raw.series
        ]
        assert (pct.estimate_abs, pct.interval_abs, pct.verdict) == (raw.estimate_abs, raw.interval_abs, raw.verdict)

    def test_the_band_covers_about_its_level_of_ordinary_days(self):
        # Days before the promotion, with no promotion in them: about 90% inside.
        facts = its_lift(_revenue(), SUMMER40, series_band="percent", **OPTIONS)
        before = [d for d in facts.series if not d.in_window and d.date < SUMMER40[0]]
        inside = np.mean([d.low <= d.actual <= d.high for d in before])
        assert 0.75 <= inside <= 1.0
