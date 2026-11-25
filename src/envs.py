from collections import deque

import gymnasium as gym
import numpy as np
from stable_baselines3.common.monitor import Monitor


class DropVelocity(gym.ObservationWrapper):
    """Keep only Pendulum's cosine and sine observation components."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        observation_space = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=observation_space.low[:2],
            high=observation_space.high[:2],
            dtype=observation_space.dtype,
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return observation[:2]


class StackObs(gym.Wrapper):
    """Concatenate the most recent k observations into one observation."""

    def __init__(self, env: gym.Env, k: int):
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        super().__init__(env)
        self.k = k
        observation_space = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.concatenate([observation_space.low] * k, axis=-1),
            high=np.concatenate([observation_space.high] * k, axis=-1),
            dtype=observation_space.dtype,
        )
        self._frames: deque[np.ndarray] | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        observation, info = self.env.reset(seed=seed, options=options)
        self._frames = deque(
            (observation.copy() for _ in range(self.k)),
            maxlen=self.k,
        )
        return self._stacked_observation(), info

    def step(self, action):
        if self._frames is None:
            raise RuntimeError("reset must be called before step")
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._frames.append(observation.copy())
        return self._stacked_observation(), reward, terminated, truncated, info

    def _stacked_observation(self) -> np.ndarray:
        return np.concatenate(tuple(self._frames), axis=-1)


def make_env(variant: str, monitor_path: str | None = None, k: int = 2) -> gym.Env:
    """Create a monitored Pendulum-v1 environment with the requested observation.

    full  : [cos θ, sin θ, θ̇]
    novel : [cos θ, sin θ]                      (velocity removed)
    stack : last k × [cos θ, sin θ]             (velocity removed, history restored)
    """
    if variant not in {"full", "novel", "stack"}:
        raise ValueError(f"Unknown environment variant: {variant!r}")

    env = Monitor(gym.make("Pendulum-v1"), filename=monitor_path)

    if variant == "full":
        return env
    env = DropVelocity(env)
    if variant == "novel":
        return env
    return StackObs(env, k)
