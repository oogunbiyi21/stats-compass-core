"""A store that stops trading: weeks of £0, and runs of days with no sales.

Judged as hosted judges a week, a store that stopped selling read real change,
then noise, then "expected" from its fourth week of £0 (0.1.46): the zeros
dragged the expected level down after them, widened the past errors the test
ranks against, and the expected band, centred on that level and never clipped,
reached below zero to take the £0 in.

Two fixes, each tested here. ``closures`` leaves a run of zero days out of
the history as missing days, so the store is judged against its trading
level: every week of £0 is a real change. And ``verdict`` floors its bands at
zero for a figure that can't go below it: a band whose lower edge had to be
cut off can't vouch for a figure on the floor, so the test decides there.
"""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from stats_compass_core.series import Insufficient, closures, decompose, verdict  # noqa: E402

DEMO = Path(__file__).parent / "fixtures" / "series-demo-daily.csv"
# Hosted's calibration, and SUMMER40 with its tail kept out of the history.
CAL = {"seasonal_band_z": 2.0, "noise_band_z": 2.5, "real_change_alpha": 0.05}
SUMMER40 = (date(2026, 5, 14), date(2026, 6, 24))
STOP = pd.Timestamp("2026-09-21")  # a Monday: from here, every day is £0
WEEKS = 8


def _demo(column: str) -> pd.Series:
    return pd.read_csv(DEMO, parse_dates=["date"]).set_index("date")[column].astype(float)


def _stopped(column: str) -> pd.Series:
    """The demo store to the day before STOP, then WEEKS weeks with no sales."""
    trading = _demo(column).loc[: STOP - pd.Timedelta(days=1)]
    return pd.concat([trading, pd.Series(0.0, index=pd.date_range(STOP, periods=7 * WEEKS, freq="D"))])


def _weeks(series: pd.Series, kind: str, with_closures: bool) -> list:
    """Each week of £0 judged against the days before it, as hosted judges a week."""
    out = []
    for k in range(WEEKS):
        start = STOP + pd.Timedelta(days=7 * k)
        history = series[series.index < start]
        week = series[(series.index >= start) & (series.index < start + pd.Timedelta(days=7))]
        options = {}
        if with_closures:
            closed = closures(history)
            history, options = closed.values, {"max_gap_days": closed.max_gap_days}
        dec = decompose(history, method="fourier", periods=(7, 365), exclude=[SUMMER40], **options)
        assert not isinstance(dec, Insufficient)
        out.append(verdict(dec, week, kind=kind, **CAL))
    return out


def _sells_daily(days: int = 730, seed: int = 1, rate: float = 30.0) -> pd.Series:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-11-01", periods=days, freq="D")
    return pd.Series(rng.poisson(rate, days).astype(float), index=index)


class TestAStoreThatStopsTrading:
    @pytest.mark.parametrize("column, kind", [("net_revenue", "money"), ("order_count", "count")])
    def test_with_the_run_as_a_closure_every_week_of_zero_is_a_real_change(self, column, kind):
        facts = _weeks(_stopped(column), kind, with_closures=True)
        assert [f.verdict for f in facts] == ["real change"] * WEEKS
        # Judged against the store's trading level, not one the zeros dragged down.
        assert min(f.expected for f in facts) > 0.5 * facts[0].expected

    @pytest.mark.parametrize("column, kind", [("net_revenue", "money"), ("order_count", "count")])
    def test_without_closures_a_week_of_zero_is_never_expected(self, column, kind):
        facts = _weeks(_stopped(column), kind, with_closures=False)
        assert "expected" not in [f.verdict for f in facts]
        assert facts[0].verdict == "real change"

    def test_a_band_that_reached_below_zero_is_reported_from_zero(self):
        facts = _weeks(_stopped("net_revenue"), "money", with_closures=False)
        floored = [f for f in facts if f.params.get("band_floor") == 0.0]
        assert floored, "the zeros drag at least one week's band below zero"
        for f in floored:
            assert f.expected_range[0] >= 0 and f.noise_range[0] >= 0
            assert f.decided_by == "test"  # a £0 on the floor: the bands can't vouch for it

    def test_a_week_whose_bands_stay_above_zero_records_no_floor(self):
        history = _demo("net_revenue").loc[: STOP - pd.Timedelta(days=1)]
        dec = decompose(history, method="fourier", periods=(7, 365))
        facts = verdict(dec, _demo("net_revenue").loc[STOP : STOP + pd.Timedelta(days=6)], kind="money", **CAL)
        assert facts.expected_range[0] > 0
        assert "band_floor" not in facts.params


class TestTheFloor:
    def test_money_that_has_been_below_zero_is_not_floored(self):
        # A store whose refunds outrun its sales on some days: its figure can go below zero.
        rng = np.random.default_rng(4)
        index = pd.date_range("2024-11-01", periods=730, freq="D")
        series = pd.Series(rng.normal(20.0, 60.0, len(index)), index=index)
        dec = decompose(series.iloc[:-7], method="fourier", periods=(7, 365))
        facts = verdict(dec, series.iloc[-7:] * 0, kind="money", **CAL)
        assert facts.expected_range[0] < 0
        assert "band_floor" not in facts.params

    def test_a_quiet_week_in_a_small_store_is_not_made_a_real_change(self):
        # A store expecting one or two orders a week, whose band reaches below zero:
        # a week with none is common there, and the test says so.
        series = _sells_daily(rate=0.2)
        dec = decompose(series.iloc[:-7], method="fourier", periods=(7, 365))
        facts = verdict(dec, series.iloc[-7:] * 0, kind="count", **CAL)
        assert facts.params.get("band_floor") == 0.0
        assert facts.verdict != "real change"


class TestClosures:
    def test_a_run_of_days_with_no_sales_becomes_missing(self):
        series = _sells_daily()
        series.loc["2025-12-24":"2026-01-03"] = 0.0
        closed = closures(series)
        assert closed.runs == [(date(2025, 12, 24), date(2026, 1, 3))]
        assert closed.values.loc["2025-12-24":"2026-01-03"].isna().all()
        assert closed.values.drop(pd.date_range("2025-12-24", "2026-01-03")).equals(series.drop(pd.date_range("2025-12-24", "2026-01-03")))
        assert closed.max_gap_days == 11  # passed on, so the fit fills the closure rather than refusing it

    def test_three_days_is_enough_in_a_store_that_always_sells(self):
        series = _sells_daily()
        series.loc["2026-03-03":"2026-03-05"] = 0.0
        closed = closures(series)
        assert closed.min_days == 3 and closed.runs == [(date(2026, 3, 3), date(2026, 3, 5))]

    def test_a_run_that_touches_the_window_kept_is_not_a_closure(self):
        series = _sells_daily()
        series.loc["2026-03-03":"2026-03-06"] = 0.0
        assert closures(series, keep=(date(2026, 3, 2), date(2026, 3, 8))).runs == []
        assert closures(series, keep=(date(2026, 3, 6), date(2026, 3, 8))).runs == []

    def test_the_series_is_returned_as_given_when_there_are_none(self):
        series = _sells_daily()
        closed = closures(series)
        assert closed.runs == [] and closed.values is series and closed.max_gap_days == 7

    def test_not_in_a_store_whose_usual_day_has_no_sales(self):
        series = _sells_daily(rate=0.5)  # no sales on about 60% of days
        assert series.median() == 0
        assert closures(series).runs == []

    def test_a_real_gap_longer_than_the_limit_is_left_to_refuse(self):
        series = _sells_daily()
        series.loc["2026-03-03":"2026-03-05"] = 0.0
        series = series.drop(pd.date_range("2025-06-01", "2025-06-20"))
        assert closures(series).runs == []

    def test_quiet_days_in_a_small_store_are_not_closures(self):
        # About one order a day: no sales on 37% of days, so runs of three or more come
        # by chance about every month (0.1.45 took 22 of them a store as closures).
        found = [closures(_sells_daily(seed=seed, rate=1.0)).runs for seed in range(20)]
        assert sum(len(runs) for runs in found) <= 1

    def test_a_real_closure_in_a_small_store_still_counts(self):
        series = _sells_daily(seed=3, rate=1.0)
        series.loc["2025-12-20":"2026-01-09"] = 0.0
        closed = closures(series)
        assert closed.min_days > 3
        assert (date(2025, 12, 20), date(2026, 1, 9)) in closed.runs

    def test_the_trailing_run_of_a_store_that_stopped(self):
        series = _stopped("order_count")
        closed = closures(series)
        assert closed.runs[-1] == (STOP.date(), (STOP + pd.Timedelta(days=7 * WEEKS - 1)).date())

    def test_missing_applies_the_same_runs_to_another_series(self):
        orders = _sells_daily()
        orders.loc["2025-12-24":"2026-01-03"] = 0.0
        revenue = orders * 25.0
        masked = closures(orders).missing(revenue)
        assert masked.loc["2025-12-24":"2026-01-03"].isna().all()
        assert masked.notna().sum() == len(revenue) - 11

    def test_daily_only(self):
        weekly = pd.Series(1.0, index=pd.date_range("2025-01-05", periods=60, freq="W-SUN"))
        with pytest.raises(ValueError, match="daily"):
            closures(weekly)

    def test_the_week_after_reopening_is_judged_against_trading_days(self):
        # Closed two weeks, then trading again: the week after reopening is compared with
        # the store's trading level, not one the closed fortnight pulled down.
        series = _demo("net_revenue").loc[: date(2026, 9, 27)].copy()
        series.loc["2026-08-31":"2026-09-13"] = 0.0
        history, week = series.loc[:"2026-09-20"], series.loc["2026-09-21":"2026-09-27"]
        closed = closures(history)
        dec = decompose(closed.values, method="fourier", periods=(7, 365), exclude=[SUMMER40],
                        max_gap_days=closed.max_gap_days)
        zeros = decompose(history, method="fourier", periods=(7, 365), exclude=[SUMMER40])
        assert verdict(dec, week, kind="money", **CAL).expected > verdict(zeros, week, kind="money", **CAL).expected
        assert timedelta(days=13) == closed.runs[0][1] - closed.runs[0][0]


class TestTheSalesVerdict:
    """The sales layer's verdict (the sales_verdict tool) on the same store: closures in its history too."""

    def test_every_week_of_zero_is_a_real_change(self):
        from stats_compass_core.state import DataFrameState
        from stats_compass_core.workflows.sales import SalesVerdictInput, sales_verdict

        frame = _stopped("net_revenue").rename("sales").rename_axis("date").reset_index()
        state = DataFrameState()
        state.set_dataframe(frame, name="s", operation="upload")
        verdicts, notes = [], []
        for k in range(WEEKS):
            start = (STOP + pd.Timedelta(days=7 * k)).date()
            row = sales_verdict(state, SalesVerdictInput(
                dataframe_name="s", date_column="date", value_column="sales",
                period_start=start, period_end=start + timedelta(days=6),
            )).rows[0]
            verdicts.append(row.verdict)
            notes += row.warnings
        assert verdicts == ["real change"] * WEEKS
        assert any(n.startswith("Runs of days with no sales were taken as closures") for n in notes)
