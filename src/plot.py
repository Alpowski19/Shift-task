import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

grid = np.arange(2_000, 50_001, 500)
plt.figure(figsize=(8, 5))

for variant, label in [("full", "SAC (full obs)"),
                       ("novel", "SAC (no velocity)"),
                       ("stack", "SAC (no velocity + stacked obs)")]:
    curves = []
    for f in sorted(glob.glob(f"logs/{variant}_seed*.monitor.csv")):
        d = pd.read_csv(f, skiprows=1)              # first line is a JSON header
        steps = d["l"].cumsum().values
        smooth = d["r"].rolling(10, min_periods=1).mean().values
        curves.append(np.interp(grid, steps, smooth))
    curves = np.array(curves)
    m, s = curves.mean(0), curves.std(0)
    plt.plot(grid, m, label=label)
    plt.fill_between(grid, m - s, m + s, alpha=0.2)

plt.xlabel("Training steps")
plt.ylabel("Episode return (10-episode moving avg)")
plt.title("SAC on Pendulum-v1 (mean ± std over 3 seeds)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/learning_curves.png", dpi=150)