"""compare_means: one group's mean judged against another's, nothing drawn."""

import numpy as np
import pytest

from stats_compass_core.series import Insufficient, MeanComparisonFacts, compare_means


def _spend(
    n: int, seed: int, zero_share: float = 0.9, scale: float = 3500.0
) -> list[float]:
    """Spend after a first order: mostly zeros, a long tail (minor units)."""
    rng = np.random.default_rng(seed)
    bought = rng.random(n) >= zero_share
    return np.where(bought, rng.lognormal(np.log(scale), 0.8, n), 0.0).round().tolist()


class TestCompareMeans:
    def test_means_difference_and_sizes(self):
        facts = compare_means([0, 0, 10, 30] * 50, [0, 0, 0, 20] * 50)
        assert isinstance(facts, MeanComparisonFacts)
        assert facts.mean == pytest.approx(10.0)
        assert facts.comparison_mean == pytest.approx(5.0)
        assert facts.difference == pytest.approx(5.0)
        assert (facts.n, facts.comparison_n) == (200, 200)
        lo, hi = facts.difference_interval
        assert lo < 5.0 < hi
        assert facts.test == "welch_t" and facts.method == "hall_t_intervals"

    def test_pinned_result(self):
        """Exact numbers, so a change to the method shows up here."""
        facts = compare_means(_spend(300, 1), _spend(400, 2), level=0.9)
        assert facts.mean == pytest.approx(546.27, rel=1e-12)
        assert facts.comparison_mean == pytest.approx(388.0875, rel=1e-12)
        assert facts.p_value == pytest.approx(0.2991520253712417, rel=1e-9)
        pinned = {
            "interval": (361.478757319444, 823.7571922818402),
            "comparison_interval": (280.94292949940575, 543.6610830905017),
            "difference_interval": (-92.6271998482573, 408.9921998482573),
        }
        for name, want in pinned.items():
            assert getattr(facts, name) == pytest.approx(want, rel=1e-9), name
        assert facts == compare_means(_spend(300, 1), _spend(400, 2), level=0.9)
        assert facts.verdict == "expected"

    def test_no_seed_argument(self):
        with pytest.raises(TypeError):
            compare_means([1.0] * 100, [1.0] * 100, seed=1)  # type: ignore[call-arg]

    def test_too_few_in_either_group(self):
        small = compare_means([1.0] * 40, [1.0] * 500)
        assert isinstance(small, Insufficient)
        assert (small.needs, small.has, small.unit, small.reason) == (
            100,
            40,
            "customers",
            "TOO_FEW_CUSTOMERS",
        )
        other = compare_means([1.0] * 500, [1.0] * 70)
        assert isinstance(other, Insufficient) and other.has == 70

    def test_non_finite_values_are_dropped_before_counting(self):
        result = compare_means([1.0] * 99 + [float("nan")], [1.0] * 100)
        assert isinstance(result, Insufficient) and result.has == 99

    def test_all_zeros_on_both_sides_is_expected_not_nan(self):
        facts = compare_means([0.0] * 150, [0.0] * 120)
        assert facts.verdict == "expected"
        assert facts.p_value == 1.0
        assert facts.interval == (0.0, 0.0) and facts.comparison_interval == (0.0, 0.0)
        assert facts.difference_interval == (0.0, 0.0)

    def test_all_zeros_against_a_spread(self):
        facts = compare_means([0.0] * 150, _spend(400, 3, zero_share=0.5))
        assert np.isfinite(facts.p_value)
        assert facts.interval == (0.0, 0.0)
        assert facts.verdict == "real change"

    def test_two_constant_groups_that_differ(self):
        facts = compare_means([5.0] * 100, [3.0] * 100)
        assert facts.p_value == 0.0
        assert facts.verdict == "real change"
        assert facts.difference_interval == (2.0, 2.0)

    def test_interval_of_non_negative_values_never_goes_below_zero(self):
        for i in range(50):
            a = _spend(100, 300 + i, zero_share=0.97)
            facts = compare_means(a, a)
            assert facts.interval[0] >= 0.0
        a, b = _spend(100, 1, zero_share=0.97), _spend(100, 2, zero_share=0.97)
        facts = compare_means(a, b)
        # The difference is not floored.
        assert facts.difference_interval[0] < 0 < facts.difference_interval[1]

    def test_a_clear_difference_is_a_real_change(self):
        a, b = _spend(500, 4, zero_share=0.7), _spend(500, 5, zero_share=0.9)
        facts = compare_means(a, b)
        assert facts.verdict == "real change"
        assert facts.decided_by == "test"
        assert facts.p_value < 0.001
        assert facts.difference > 0

    def test_inside_the_band_is_expected_before_any_test(self):
        facts = compare_means(_spend(400, 6), _spend(400, 6))
        assert facts.verdict == "expected" and facts.decided_by == "expected_band"

    def test_difference_interval_covers_the_truth_at_about_the_level(self):
        covered = 0
        trials = 300
        for i in range(trials):
            a = _spend(300, 1000 + i, zero_share=0.8)
            b = _spend(300, 5000 + i, zero_share=0.8)
            facts = compare_means(a, b, level=0.9)
            covered += facts.difference_interval[0] <= 0 <= facts.difference_interval[1]
        assert 0.85 <= covered / trials <= 0.95, covered / trials

    def test_each_mean_interval_covers_the_truth_on_skewed_values(self):
        """Hall's correction: a plain t interval covered about 80% here."""
        truth = 0.1 * 3500.0 * np.exp(0.8**2 / 2)  # 10% buy, lognormal(log 3500, 0.8)
        covered = 0
        trials = 400
        for i in range(trials):
            a, b = _spend(100, 9000 + i), _spend(100, 20000 + i)
            facts = compare_means(a, b, level=0.9)
            covered += facts.interval[0] <= truth <= facts.interval[1]
        assert 0.85 <= covered / trials <= 0.95, covered / trials

    def test_the_skewed_interval_reaches_further_above_the_mean(self):
        facts = compare_means(_spend(200, 11), _spend(200, 12))
        low, high = facts.interval
        assert high - facts.mean > facts.mean - low
