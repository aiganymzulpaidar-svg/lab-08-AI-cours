"""The reference table: what the supplied ``run_q_learning`` builds."""

import numpy as np

from lab08_core import ShopParams, run_q_learning
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update


def reference_q(fee: int, days: int, seed: int, alpha=0.5, half_life=50.0, epsilon=0.2):
    seen: list[np.ndarray] = []

    def spy(q, *args):
        seen.append(q)  # the harness never returns its table, so keep a reference to it
        q_update(q, *args)

    run_q_learning(
        ShopParams(order_fixed_cost=fee),
        GAMMA,
        days,
        seed,
        epsilon_greedy,
        spy,
        alpha,
        half_life,
        epsilon,
    )
    return seen[-1]
