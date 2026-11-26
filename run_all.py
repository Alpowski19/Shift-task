import os
import subprocess
import sys
import time

for d in ("logs", "models", "results"):
    os.makedirs(d, exist_ok=True)

timings = []


def run(label, *args):
    start = time.time()
    subprocess.run([sys.executable, *args], check=True)
    minutes = (time.time() - start) / 60
    timings.append((label, round(minutes, 1)))
    print(f"{label}: {minutes:.1f} min")


for variant in ("full", "novel", "stack"):
    for seed in (0, 1, 2):
        run(f"train {variant} seed {seed}", "src/train.py", variant, str(seed))
run("evaluate", "src/evaluate.py")
run("plot", "src/plot.py")

with open("results/timings.md", "w") as f:
    f.write("| step | minutes |\n|---|---|\n")
    for label, m in timings:
        f.write(f"| {label} | {m} |\n")
    f.write(f"| **total** | **{round(sum(m for _, m in timings), 1)}** |\n")