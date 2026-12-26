"""The step search of the gradient check in examples/alloybot/studies.py."""
import math

import pytest
from alloybot.studies import enough_steps


def test_steps_are_added_until_the_ratio_is_at_most_one():
    asked = []

    def ratio(steps):
        asked.append(steps)
        return 1000 / steps

    steps, r = enough_steps(ratio, 250)
    assert (steps, r) == (1100, 1000 / 1100) and asked == [250, 1100]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 0.0, -1.0])
def test_a_ratio_that_is_no_positive_number_is_an_error(bad):
    with pytest.raises(FloatingPointError):
        enough_steps(lambda steps: bad, 100)
    with pytest.raises(FloatingPointError):  # also after a first trial above 1
        enough_steps(lambda steps: 2.0 if steps == 100 else bad, 100)


def test_a_ratio_that_does_not_fall_ends_the_search():
    with pytest.raises(RuntimeError):
        enough_steps(lambda steps: 1.5, 100)
    seen = iter([1.5, 1.5, 1.5, 0.9])
    assert enough_steps(lambda steps: next(seen), 100)[1] == 0.9
