"""The arc time against current of examples/alloybot/schedule.py."""
import numpy as np

from alloybot import schedule as S


def test_a_case_that_does_not_melt_counts_as_longer_than_any_time():
    times = np.array([8.0, np.inf, 6.0, 7.0])
    assert S.quantile(times, 0.5) == 7.0 and S.quantile(times, 0.75) == 8.0 and S.quantile(times, 0.9) == np.inf


def test_more_current_puts_more_heat_in_and_melts_no_later_under_both_heat_fits():
    out = S.sweep(currents=(80.0, 155.0), n=16)
    for law, ((heat_low, power_low, t_low), (heat_high, power_high, t_high)) in out.items():
        assert heat_high > heat_low and power_high > power_low, law
        assert np.all(t_high <= t_low) and np.isfinite(t_high).sum() >= 8, law
    assert out["older"][1][0] > out["newer"][1][0]  # heat per ampere rises with current in one fit and falls in the other
