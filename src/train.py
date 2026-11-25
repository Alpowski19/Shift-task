import argparse
import os

from stable_baselines3 import SAC

from envs import make_env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("full", "novel", "stack"))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()

    env = make_env(
        args.variant,
        monitor_path=f"logs/{args.variant}_seed{args.seed}",
    )
    try:
        model = SAC("MlpPolicy", env, seed=args.seed, device="cpu")
        model.learn(total_timesteps=int(os.environ.get("STEPS", 50_000)))
        model.save(f"models/{args.variant}_seed{args.seed}")
    finally:
        env.close()


if __name__ == "__main__":
    main()