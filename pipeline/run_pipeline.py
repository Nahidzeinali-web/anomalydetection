"""Runs everything:  python run_pipeline.py      (about 5 minutes on a recent Mac; finished steps are skipped)

data.py -> arm.py -> model.py -> localize.py, drift.py -> evaluate.py -> results/ -> results notebook
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from data import CACHE, HERE, RESULTS, load
from arm import identify
from model import FOLDS

RUNS = [(f"{name}_seed{s}", share, s) for name, share in (("full", 1.0), ("small", 0.125)) for s in range(3)]


def call(*args):
    done = subprocess.run([sys.executable, "-W", "ignore", *map(str, args)], cwd=HERE, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{args} failed:\n{done.stderr[-2000:]}")
    print(done.stdout.strip(), flush=True)


if __name__ == "__main__":
    print("1. Loading data"); load()
    print("2. Recovering the arm's geometry:", [round(1000 * x, 1) for x in identify()["lengths"]], "mm")
    print("3-5. Training and scoring")
    for run, share, seed in RUNS:
        if (RESULTS / f"alarms_{run}.json").exists():
            print(run, "already done"); continue
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(lambda f: call("model.py", run, share, seed, f), [f for f in range(FOLDS) if not (CACHE / f"{run}_fold{f}.npy").exists()]))
        call("evaluate.py", run, share, seed)
        for f in range(FOLDS):
            (CACHE / f"{run}_fold{f}.npy").unlink()       # large intermediate files made by step 3
    print("Finished. Open 'Results.ipynb'.")
