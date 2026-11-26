# SAC on Pendulum-v1 (Team SHIFT onboarding task)

This repo trains a SAC agent on Gymnasium's Pendulum-v1 in three versions: with the full observation, with the angular velocity removed, and with the velocity removed but recovered by stacking observations. It then compares them with a random policy.

## How to run it

Python 3.12.10, Gymnasium 1.0.0, Stable-Baselines3 2.4.0 (all pinned in `requirements.txt`).

    py -3.12 -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python run_all.py

On Mac or Linux, activate with `source .venv/bin/activate` instead. `run_all.py` does everything: training, evaluation, the results tables, the plot and the timings.

## What the script does

It trains SAC for 50,000 steps on CPU with default hyperparameters, for 3 seeds (0, 1, 2) and 3 versions of the observation:

- `full`: [cos θ, sin θ, θ̇], the normal observation
- `novel`: [cos θ, sin θ], with θ̇ removed
- `stack`: θ̇ removed, then the last 2 observations stacked together (4 numbers)

Each trained agent is then evaluated with deterministic actions on 20 episodes that start from reset seeds 1000 to 1019. A random policy runs on the same 20 episodes. The evaluation seeds are never used for training.

## Results

| policy | seed | mean | std |
| --- | ---: | ---: | ---: |
| full | 0 | -149.4 | 79.3 |
| full | 1 | -150.9 | 79.4 |
| full | 2 | -150.6 | 79.5 |
| novel | 0 | -1290.4 | 183.9 |
| novel | 1 | -1101.4 | 324.4 |
| novel | 2 | -1087.4 | 437.8 |
| stack | 0 | -149.7 | 80.4 |
| stack | 1 | -148.7 | 80.0 |
| stack | 2 | -149.0 | 80.4 |
| random | - | -1247.3 | 262.7 |

The target was a mean above -250 for every `full` seed, and all three are well above it.

![Learning curves](results/learning_curves.png)

A few notes on reading these:

- Mean and std are over the 20 evaluation episodes, not across seeds.
- Every agent is evaluated on the same 20 start states. That is why the three `full` seeds have almost the same mean: they all converged to a similar controller and face the same starting positions.
- The plot uses the returns logged during training (10-episode moving average, mean ± std over the 3 seeds). I did not evaluate during training, so the evaluation seeds stayed unseen.
- I did not change any SAC hyperparameters.
- `novel` is roughly at the level of the random policy. With only 20 episodes and stds of 180 to 440, I would not read anything into the differences among them.

My explanation of what happened in the velocity experiment is in `REPORT.md`.

## How long it takes

Measured on my machine ([CPU, RAM]):

| step | minutes |
|---|---|
| train full seed 0 | 8.2 |
| train full seed 1 | 8.3 |
| train full seed 2 | 7.9 |
| train novel seed 0 | 8.5 |
| train novel seed 1 | 7.2 |
| train novel seed 2 | 7.2 |
| train stack seed 0 | 7.3 |
| train stack seed 1 | 7.2 |
| train stack seed 2 | 7.3 |
| evaluate | 0.2 |
| plot | 0.0 |
| **total** | **69.3** |

So one training run takes about 7 to 8.5 minutes, and the whole pipeline about 70 minutes.

## Time spent

About 6 hours in total, including setup, writing and checking the code, the 70-minute training run, and the written answers.

## Coding agent

I used GitHub Copilot in VS Code (Agent mode, manual permissions). The instructions file is `.github/copilot-instructions.md`, the log of my interactions is in `AGENT_LOG.md`, and my answers to the Part 2 questions are in `REPORT.md`.

## If I had one more day

- Run more seeds and report mean ± std across seeds, not only across episodes.
- Compare stacking 2 frames with 4 frames.
- Run a small hyperparameter sweep to see if the stacked agent can learn faster.