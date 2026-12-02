"""The sale calculator's path runs without scipy (0.1.47).

statscompass.io's calculator runs core in the visitor's browser (Pyodide),
where scipy was half of what it downloaded (16 of 32 MB) for one normal
quantile. Core imports scipy only where a statistic needs it, so importing
core and measuring a promotion never loads it.
"""

import subprocess
import sys
import textwrap

SCRIPT = textwrap.dedent(
    """
    import sys

    class NoScipy:
        def find_spec(self, name, path=None, target=None):
            if name == "scipy" or name.startswith("scipy."):
                raise ImportError(f"{name} is not installed here")

    sys.meta_path.insert(0, NoScipy())

    import numpy as np
    import pandas as pd

    from stats_compass_core.sales import wording
    from stats_compass_core.sales.schema import to_numbers
    from stats_compass_core.state import DataFrameState
    from stats_compass_core.workflows.sales import PromotionLiftInput, promotion_lift

    rng = np.random.default_rng(1)
    day = pd.date_range("2025-01-01", periods=600, freq="D")
    sales = np.asarray(1000 * (1 + 0.15 * np.sin(2 * np.pi * day.dayofweek / 7))) * rng.lognormal(0, 0.12, len(day))
    sales[(day >= "2026-06-01") & (day <= "2026-06-07")] *= 1.5
    state = DataFrameState()
    state.set_dataframe(pd.DataFrame({"Day": day, "Net sales": sales}), name="sales", operation="upload")
    lift = promotion_lift(state, PromotionLiftInput(
        dataframe_name="sales", date_column="Day", value_column="Net sales", currency="£",
        include_series=True, windows=[{"name": "Sale", "start": "2026-06-01", "end": "2026-06-07"}],
    ))
    row = lift.rows[0]
    assert row.verdict == "real change", row.summary
    assert row.interval_pct is not None and row.series
    assert not any(m == "scipy" or m.startswith("scipy.") for m in sys.modules)
    print("ok")
    """
)


def test_measuring_a_promotion_never_loads_scipy():
    done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.strip() == "ok"
