"""The arc time against current of examples/alloybot/schedule.py."""
import numpy as np

from alloybot import schedule as S


def test_a_case_that_does_not_melt_counts_as_longer_than_any_time():
    times = np.array([8.0, np.inf, 6.0, 7.0])
    assert S.quantile(times, 0.5) == 7.0 and S.quantile(times, 0.9) == np.inf
    assert np.isnan(S.quantile(np.array([8.0, np.nan, 6.0, 7.0]), 0.5))  # a case that was not solved


def test_a_quantile_among_the_last_cases_that_melt_is_not_determined():
    times = np.arange(1.0, 101.0)
    assert S.quantile(times, 0.9) == 90.0  # all melt
    times[95:] = np.inf
    assert S.quantile(times, 0.9) == 90.0 and np.isnan(S.quantile(times, 0.93)) and np.isnan(S.quantile(times, 0.95))
    assert S.quantile(times, 0.96) == np.inf
    assert S.quantile(times, 0.92) == 92.0  # 95 melt, three beyond the rank of 92 and two beyond that of 93
    times = np.arange(1.0, 257.0)
    times[239:] = np.inf
    assert S.quantile(times, 0.9) == 231.0  # 239 of 256 melt, 238 are too few
    times[238] = np.inf
    assert np.isnan(S.quantile(times, 0.9))


def test_more_current_puts_more_heat_in_and_melts_no_later_under_both_heat_fits():
    out = S.sweep(currents=(80.0, 155.0), n=16)
    for law, ((heat_low, power_low, t_low), (heat_high, power_high, t_high)) in out.items():
        assert heat_high > heat_low and power_high > power_low, law
        assert np.all(t_high <= t_low) and np.isfinite(t_high).sum() >= 8, law
    assert out["older"][1][0] > out["newer"][1][0]  # heat per ampere rises with current in one fit and falls in the other
