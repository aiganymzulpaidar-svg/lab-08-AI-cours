"""How good a saved policy is."""

import hashlib
from typing import Any

import numpy as np

from lab08_core import greedy_policy, run_value_iteration, score_policy
from shoplearn import GAMMA
from shoplearn.learners import bellman_backup
from shoplearn.training import Learner


def q_digest(q: np.ndarray) -> str:
    """SHA-256 of the table as little-endian doubles in row order."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluate(learner: Learner) -> dict[str, Any]:
    """The report of the ``evaluate`` command."""
    params = learner.env.params
    policy = greedy_policy(learner.q, learner.mask)
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": learner.days_trained,
        "fee": learner.settings.fee,
        "seed": learner.settings.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(order) for order in policy.probs.argmax(axis=1)],
        "q_sha256": q_digest(learner.q),
    }
