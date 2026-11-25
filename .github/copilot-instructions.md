# Project: SAC on Pendulum-v1 (Team SHIFT onboarding task)

## Commands
- Setup: `py -3.12 -m venv .venv`, activate it, then `pip install -r requirements.txt`
- Run everything: `python run_all.py`
- Single run: `python src/train.py <full|novel|stack> <seed>`

## Rules
- Pin versions (Python 3.12, Gymnasium 1.x, SB3 2.x). Do not upgrade dependencies without asking.
- Evaluation uses reset seeds 1000-1019 and deterministic actions. Never train or tune on these seeds.
- Do not change SAC hyperparameters. Only change what the agent observes (src/envs.py).
- Never invent numbers (constants, results). Cite a source or mark as TODO.
- Never commit secrets, API keys, `.env` or model files. Ask before any git push.

## Layout
src/envs.py (wrappers), train.py, evaluate.py, plot.py. Outputs go to results/ and logs/.