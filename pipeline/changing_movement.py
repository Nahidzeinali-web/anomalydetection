"""Step 11: can a better torque predictor save the method when the movement changes from cycle to cycle?

    python changing_movement.py        (needs the Mitsubishi recordings, see other_robots.py; a few minutes)

In operations 3000 and 3100 every cycle is a new movement and only 20 healthy cycles are available for training. Five
predictors are compared by their error on healthy TRAINING cycles they have not seen. The best one is then tested on the
faulty cycles, once. No faulty cycle and no healthy test cycle plays a part in the choice.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from data import RESULTS
from model import FOLDS, LAGS, fit_network
from other_robots import OPERATIONS, mitsubishi, overview, score, tables

CHANGING = ["3000", "3100"]
CANDIDATES = {"network": "Network, own operation (as before)", "linear": "Physics-shaped linear model, own operation", "linear_network": "Linear model + network, own operation",
              "pooled_network": "Network, all 10 operations", "pooled_linear": "Physics-shaped linear model, all 10 operations"}
RIDGE = 1e-3


def physics_shapes(q, v, a):
    """Terms found in the equations of a robot arm: gravity, inertia, turning forces and friction. No arm dimensions needed."""
    q, v, a = (x.astype(float) for x in (q, v, a)); s, c = np.sin, np.cos; up = [q[:, 1], q[:, 1] + q[:, 2], q[:, 1] - q[:, 2]]
    pose = [np.ones(len(q)), c(q[:, 2]), s(q[:, 2])] + [g(x) for x in up for g in (s, c)]
    wrist = [g(x) * h(q[:, 4]) for x in up for g in (s, c) for h in (s, c)] + [g(x) * s(q[:, 4]) * h(q[:, 3]) for x in up for g in (s, c) for h in (s, c)]
    inertia = [a[:, j] * p for j in range(6) for p in pose]
    turning = [v[:, i] * v[:, j] * p for i in range(3) for j in range(i, 3) for p in pose]
    friction = [f(v[:, j]) for j in range(6) for f in (lambda x: np.tanh(x / 0.02), lambda x: np.tanh(x / 0.2), lambda x: x, np.abs)]
    return np.stack(pose + wrist + inertia + turning + friction, 1)


def fit_linear(X, y, rows):
    m, s = X[rows].mean(0), X[rows].std(0) + 1e-9; Z = (X - m) / s; mean, spread = y[rows].mean(0), y[rows].std(0); A = Z[rows]
    return (Z @ np.linalg.solve(A.T @ A + RIDGE * len(A) * np.eye(A.shape[1]), A.T @ ((y[rows] - mean) / spread)) * spread + mean).astype("float32")


def predict(candidate, operation, seed):
    """The predictions of 5 models, each trained without one fifth of this operation's training cycles."""
    own, rate = {}, None; names = OPERATIONS if candidate.startswith("pooled") else [operation]; parts, cyc, train, start = [], [], [], 0
    for name in names:
        signals, row_cycle, cycles, rate = mitsubishi(name)
        if name == operation: mine = slice(sum(len(p["q"]) for p in parts), sum(len(p["q"]) for p in parts) + len(row_cycle)); first = start; own = cycles
        parts.append(signals); cyc.append(row_cycle + start); train += list(np.flatnonzero(cycles["train"]) + start); start += len(cycles)
    x = {k: np.concatenate([p[k] for p in parts]) for k in ("q", "v", "a", "torque")}; cyc = np.concatenate(cyc); lags = [round(lag * rate / 100) for lag in LAGS]
    used = np.random.default_rng(1000 + seed).permutation(np.flatnonzero(own["train"])); part = np.arange(len(used)) % FOLDS; folds = []
    if "linear" in candidate: X = physics_shapes(x["q"], x["v"], x["a"])
    motion = np.concatenate([x[k] for k in "qva"], 1)
    for f in range(FOLDS):
        rows = np.isin(cyc, np.setdiff1d(train, used[part == f] + first)); guess = fit_linear(X, x["torque"], rows) if "linear" in candidate else 0
        if "network" in candidate: guess = guess + fit_network(motion, x["torque"] - guess, cyc, rows, 100 * seed + f, lags)[0]
        folds.append(guess[mine])
    return folds, used, part


def healthy_error(args):
    """Unexplained torque on healthy training cycles the model has not seen, in % of the torque's own spread."""
    candidate, operation = args; folds, used, part = predict(candidate, operation, 0); signals, row_cycle, _, _ = mitsubishi(operation)
    miss = [(signals["torque"] - folds[f])[np.isin(row_cycle, used[part == f])] for f in range(FOLDS)]
    return candidate, operation, (100 * np.concatenate(miss).std(0) / signals["torque"][np.isin(row_cycle, used)].std(0)).tolist()


def test(args):
    candidate, operation, seed = args; t = score("Mitsubishi", operation, seed, predict(candidate, operation, seed)[0])
    t.to_csv(RESULTS / f"changing_Mitsubishi_{operation}_seed{seed}.csv", index=False)


if __name__ == "__main__":
    file = RESULTS / "changing_choice.json"
    with ProcessPoolExecutor(4) as pool:
        if not file.exists():
            out = list(pool.map(healthy_error, [(c, o) for c in CANDIDATES for o in CHANGING]))
            errors = {c: float(np.mean([e for k, _, e in out if k == c])) for c in CANDIDATES}
            file.write_text(json.dumps(dict(errors=errors, per_joint={f"{c} {o}": e for c, o, e in out}, chosen=min(errors, key=errors.get)), indent=1))
        choice = json.loads(file.read_text()); print("unexplained torque on unseen healthy cycles, %:", choice["errors"], "-> chosen:", choice["chosen"], flush=True)
        if "--choose" in sys.argv: sys.exit()
        list(pool.map(test, [(choice["chosen"], o, s) for s in range(3) for o in OPERATIONS if not (RESULTS / f"changing_Mitsubishi_{o}_seed{s}.csv").exists()]))
    print(tables("changing_*_seed*.csv")[1].round(1).to_string(index=False)); print(overview("changing_*_seed*.csv").round(1).to_string())
