import numpy as np
import pytest

from shoplearn.training import Learner, Settings
from tests.helpers import reference_q


@pytest.mark.parametrize(
    "settings",
    [
        Settings(fee=0, seed=0),
        Settings(fee=200, seed=7, alpha=0.9, half_life=float("inf"), epsilon=1.0),
        Settings(fee=50, seed=3, alpha=1.0, half_life=2.5, epsilon=0.0),
    ],
)
def test_table_equals_the_course_loop(settings):
    learner = Learner.new(settings)
    learner.train(550)
    expected = reference_q(
        settings.fee, 550, settings.seed, settings.alpha, settings.half_life, settings.epsilon
    )
    np.testing.assert_array_equal(learner.q, expected)
    assert learner.days_trained == 550
    assert learner.visits.sum() == 550
