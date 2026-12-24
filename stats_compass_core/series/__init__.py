"""Statistics on daily series: series in, statistics out.

Plain functions, not registered tools. Calibration values and sufficiency
floors are arguments with defaults; nothing draws at random, so the same input
always gives the same output; a shortage of data is returned as
``Insufficient``, never raised. Results are structured
facts; wording them for a reader is the caller's job.

statsmodels is imported only when a function needs it (install the
``timeseries`` extra), and so is scipy: the sale calculator measures a
promotion in the browser without it.
"""

from stats_compass_core.series._common import Insufficient
from stats_compass_core.series.closures import Closures, closures
from stats_compass_core.series.customers import (
    GapFacts,
    RepeatRateFacts,
    median_gap,
    repeat_rate,
)
from stats_compass_core.series.decompose import (
    Decomposition,
    WeeklyComponents,
    decompose,
)
from stats_compass_core.series.forecast import (
    ForecastFacts,
    ForecastMonth,
    ForecastPoint,
    ForecastWindow,
    forecast,
)
from stats_compass_core.series.its import CounterfactualDay, LiftFacts, its_lift
from stats_compass_core.series.means import MeanComparisonFacts, compare_means
from stats_compass_core.series.runs import RunFacts, detect_run
from stats_compass_core.series.seasonality import (
    MonthEffect,
    MonthEffects,
    month_effects,
)
from stats_compass_core.series.verdict import VerdictFacts, verdict

__all__ = [
    "Closures",
    "CounterfactualDay",
    "Decomposition",
    "ForecastFacts",
    "ForecastMonth",
    "ForecastPoint",
    "ForecastWindow",
    "GapFacts",
    "Insufficient",
    "LiftFacts",
    "MeanComparisonFacts",
    "MonthEffect",
    "MonthEffects",
    "RepeatRateFacts",
    "RunFacts",
    "VerdictFacts",
    "WeeklyComponents",
    "closures",
    "compare_means",
    "decompose",
    "detect_run",
    "forecast",
    "its_lift",
    "median_gap",
    "month_effects",
    "repeat_rate",
    "verdict",
]
