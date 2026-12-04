"""The three functions written in Lab 07: one planning backup, one choice, one update."""

import numpy as np


def bellman_backup(
    p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray, v: np.ndarray, gamma: float
) -> np.ndarray:
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2].

    ``p_next`` has axes (action, state, next state); the result has axes (state, action).
    ``mask`` is part of the required signature: the caller ignores illegal entries itself.
    """
    expected_next = np.einsum("ast,t->sa", p_next, v)
    return reward + gamma * expected_next


def epsilon_greedy(
    q: np.ndarray, state: int, epsilon: float, mask: np.ndarray, rng: np.random.Generator
) -> int:
    """With probability ``epsilon`` a random legal order, otherwise the best legal order."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])  # a tie goes to the smaller order


def q_update(
    q: np.ndarray,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    alpha: float,
    gamma: float,
    mask: np.ndarray,
) -> None:
    """Move q[state, action] one Q-learning step towards its target, in place."""
    best_next = np.max(q[next_state][mask[next_state]])
    target = reward + gamma * best_next  # the shop never terminates, so always bootstrap
    q[state, action] += alpha * (target - q[state, action])
