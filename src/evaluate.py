import csv
from pathlib import Path
from statistics import mean, pstdev
from typing import Callable

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC

from envs import make_env


VARIANTS = ("full", "novel", "stack")
SEEDS = (0, 1, 2)
EPISODE_SEEDS = range(1000, 1020)
FIELDS = ("policy", "seed", "mean", "std")


def evaluate_episodes(
    env: gym.Env,
    action_for_observation: Callable[[np.ndarray], np.ndarray],
) -> list[float]:
    returns = []
    for seed in EPISODE_SEEDS:
        observation, _ = env.reset(seed=seed)
        episode_return = 0.0
        terminated = False
        truncated = False
        while not terminated and not truncated:
            action = action_for_observation(observation)
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_return += reward
        returns.append(episode_return)
    return returns


def result_row(policy: str, seed: int | str, returns: list[float]) -> dict[str, str]:
    return {
        "policy": policy,
        "seed": str(seed),
        "mean": f"{mean(returns):.1f}",
        "std": f"{pstdev(returns):.1f}",
    }


def main() -> None:
    rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            model = SAC.load(f"models/{variant}_seed{seed}", device="cpu")
            env = make_env(variant)
            try:
                returns = evaluate_episodes(
                    env,
                    lambda observation: model.predict(
                        observation,
                        deterministic=True,
                    )[0],
                )
            finally:
                env.close()
            rows.append(result_row(variant, seed, returns))

    env = make_env("full")
    env.action_space.seed(0)  
    try:
        returns = evaluate_episodes(
            env,
            lambda _: env.action_space.sample(),
        )
    finally:
        env.close()
    rows.append(result_row("random", "-", returns))

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    with (results_dir / "eval_table.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    markdown_lines = [
        "| policy | seed | mean | std |",
        "| --- | ---: | ---: | ---: |",
    ]
    markdown_lines.extend(
        f"| {row['policy']} | {row['seed']} | {row['mean']} | {row['std']} |"
        for row in rows
    )
    (results_dir / "eval_table.md").write_text(
        "\n".join(markdown_lines) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()