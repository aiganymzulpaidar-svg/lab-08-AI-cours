"""Q-learning that can stop after any day and continue later.

This is the loop of ``lab08_core.run_q_learning`` with its local variables gathered into a
``Learner``, so that they can be written to a file between two days.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update


@dataclass(frozen=True)
class Settings:
    """What is fixed for the whole life of a learner."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2


@dataclass
class Learner:
    """Everything the next day of training depends on."""

    settings: Settings
    q: np.ndarray
    visits: np.ndarray
    env: InventoryEnv
    agent_rng: np.random.Generator
    days_trained: int = 0

    @property
    def mask(self) -> np.ndarray:
        return legal_mask(self.env.params)

    @classmethod
    def new(cls, settings: Settings) -> "Learner":
        """A learner that has not lived a day yet, seeded as ``run_q_learning`` seeds it."""
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        env = InventoryEnv(ShopParams(order_fixed_cost=settings.fee))
        env.reset(seed=env_seed)
        mask = legal_mask(env.params)
        q = np.where(mask, 0.0, -np.inf)
        visits = np.zeros(mask.shape, dtype=np.int64)
        return cls(settings, q, visits, env, np.random.default_rng(agent_seed))

    def train(self, days: int) -> None:
        """Live ``days`` more days in the shop, updating the table after each one."""
        settings, mask = self.settings, self.mask
        state: int = self.env.get_state()["stock"]
        for _ in range(days):
            action = epsilon_greedy(self.q, state, settings.epsilon, mask, self.agent_rng)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = settings.alpha / (1.0 + self.visits[state, action] / settings.half_life)
            self.visits[state, action] += 1
            q_update(self.q, state, action, reward, next_state, step, GAMMA, mask)
            state = next_state
            if terminated or truncated:
                state, _ = self.env.reset()  # no seed: the demand stream continues
            self.days_trained += 1

    def random_state(self) -> dict[str, Mapping[str, Any]]:
        """The shop (with its demand generator) and the exploration generator."""
        return {"env": self.env.get_state(), "agent_rng": self.agent_rng.bit_generator.state}
