"""Step 8: does the method still work on other robots?
python get_other_robots.py    downloads the recordings (once)
python other_robots.py        trains and scores (about 20 minutes)

  * UR5 (Zafar and Qin 2026, Zenodo 24983460): friction added at the elbow (joint 3), or a weight added at the gripper
    (nearest joint: 6)
  * Mitsubishi RV-7FM (Giacomuzzo et al. 2026, Zenodo 20817531): joint 3 slowly loses its lubricant

The rules were fixed before the results were seen, with the two exceptions below. All constants of the method are those
chosen on voraus-AD. Only what the robots force on us differs: no torque sensors (6 motor signals instead of 12), measured
instead of commanded motion, heavier weights on the UR5, and no weight explanation for the Mitsubishi, whose dimensions we
do not have. Each robot has one or two true joints, so a method that always says "joint 3" would look good. That is why
the joints named on healthy cycles are saved too.

Two changes were made after seeing the first UR5 results:
  * Motor constants. They were first estimated from healthy data, which gave impossible values (negative). The published
    ones are used now. This moved added weight in task T4 from 0% to 98% correct; friction in T4 went from 99% to 100%.
  * A fairness check. In UR5 tasks T1 to T3 the faulty recordings use another arm posture than the healthy ones, so a high
    score there may only mean "different movement". Such recordings are marked fair = False.
"""
import io
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, savgol_filter
from sklearn.metrics import roc_auc_score
from data import CACHE, HERE, RESULTS
from localize import KINDS, MASSES, largest_error, name_joint, summarise, usual_errors, versions
from model import FOLDS, LAGS, fit_network

FOLDER = HERE / "other_robots"
UR5_LENGTHS = (-0.425, -0.39225, 0.10915, 0.09465)     # published dimensions, in metres
UR5_GAIN = 1 / (np.array([0.13] * 3 + [0.14] * 3) * 100)  # amperes per Nm: manufacturer's torque constants (Kufieta 2014, p. 48), 100:1 gears
UR5_TASKS = {"T1": "pick and place", "T2": "assembly", "T3": "palletizing", "T4": "bin picking"}
OPERATIONS = ["1050", "1051", "1052", "1053", "1100", "1101", "1102", "1103", "3000", "3100"]


def ur5(task):
    """The first two thirds of the healthy cycles are for training, the rest are the healthy test cycles."""
    import h5py
    listed = pd.read_csv(FOLDER / "ur5" / "cycles.csv"); listed = listed[(listed["task"] == task) & (listed["condition"] != "A5")]
    parts, rows = {k: [] for k in ("q", "v", "a", "torque")}, []; row_cycle = []
    for path, g in listed.groupby("relative_h5_path", sort=False):
        with h5py.File(FOLDER / "ur5" / path.split("/")[-1], "r") as f:
            label = f["cycle_number"][:].ravel(); q, v, i = (f[k][:] for k in ("actual_q", "actual_qd", "actual_current"))
        a = savgol_filter(v, 11, 2, deriv=1, delta=0.008, axis=0); numbers = g["source_cycle_number"].tolist()
        for n in numbers:
            r = np.flatnonzero(label == n); row_cycle.append(np.full(len(r), len(rows)))
            for k, x in zip(parts, (q, v, a, i)): parts[k].append(x[r])
            kind = g["condition"].iloc[0]; healthy = "healthy" in path.lower()
            rows.append(dict(recording=g["analysis_run_id"].iloc[0], healthy=healthy, train=healthy and numbers.index(n) < len(numbers) * 2 // 3,
                             fault="" if healthy else {"A2": "Added weight", "A3": "Friction"}[kind], true_joint=0 if healthy else {"A2": 6, "A3": 3}[kind]))
    return {k: np.concatenate(x).astype("float32") for k, x in parts.items()}, np.concatenate(row_cycle), pd.DataFrame(rows), 125.0


def mitsubishi(operation):
    """The recordings of one operation; reading the text files is slow, so the result is kept in the cache."""
    file = CACHE / f"mitsubishi_{operation}.npz"
    if not file.exists():
        signals, row_cycle, cycles, rate = read_mitsubishi(operation); np.savez(file, row_cycle=row_cycle, rate=rate, cycles=cycles.to_csv(index=False), **signals)
    with np.load(file) as z:
        return {k: z[k] for k in ("q", "v", "a", "torque")}, z["row_cycle"], pd.read_csv(io.StringIO(str(z["cycles"])), keep_default_na=False, dtype={"recording": str}), float(z["rate"])


def read_mitsubishi(operation):
    """The authors' split: cycles 1-20 training, 21-70 healthy, last 50 faulty. Motion filtered as in their script."""
    dt = 0.003555; b, a_ = butter(3, 20 * 2 * dt); parts, rows, row_cycle = {k: [] for k in ("q", "v", "a", "torque")}, [], []
    files = sorted((FOLDER / "mitsubishi").glob(operation + "_*.csv")); order = [int(f.name.split("_")[1]) for f in files]
    chosen = [i for i, n in enumerate(order) if n < 70 or n > max(order) - 50]; files, order = [files[i] for i in chosen], [order[i] for i in chosen]
    data = [np.genfromtxt(f, delimiter=",") for f in files]; usual = np.median([len(x) for x in data])
    for number, x in zip(order, data):
        if x.ndim < 2 or len(x) < 0.7 * usual: continue                  # incomplete recording
        q = filtfilt(b, a_, x[:, :6], axis=0); v = np.gradient(q, dt, axis=0); a = np.gradient(v, dt, axis=0)
        ok = np.arange(len(x))[25:-25]; ok = ok[np.abs(a[ok]).max(1) < 200][::3]     # drop glitches, 281 -> 94 samples per second
        row_cycle.append(np.full(len(ok), len(rows)))
        for k, y in zip(parts, (q, v, a, x[:, 18:24])): parts[k].append(y[ok])
        rows.append(dict(recording=operation, healthy=number < 70, train=number < 20, fault="" if number < 70 else "Lubricant loss", true_joint=0 if number < 70 else 3))
    return {k: np.concatenate(x).astype("float32") for k, x in parts.items()}, np.concatenate(row_cycle), pd.DataFrame(rows), 1 / dt / 3


def score(robot, name, seed=0, folds=None):
    """Tests one recording. folds: torque predictions of the 5 networks, if they were made elsewhere (changing_movement.py)."""
    signals, row_cycle, cycles, rate = {"UR5": ur5, "Mitsubishi": mitsubishi}[robot](name); signals["motor"] = signals["torque"]
    used = np.random.default_rng(1000 + seed).permutation(np.flatnonzero(cycles["train"])); part = np.arange(len(used)) % FOLDS
    x = np.concatenate([signals[k] for k in "qva"], 1); lags = [round(lag * rate / 100) for lag in LAGS]
    file = CACHE / f"other_{robot}_{name}_seed{seed}.npy"
    saved = folds is None
    if saved: folds = np.load(file) if file.exists() else [fit_network(x, signals["torque"], row_cycle, np.isin(row_cycle, used[part != f]), 100 * seed + f, lags)[0] for f in range(FOLDS)]
    if saved: np.save(file, np.array(folds))
    pred = np.mean(folds, 0)
    for f in range(FOLDS):
        r = np.isin(row_cycle, used[part == f]); pred[r] = folds[f][r]
    known = dict(lengths=UR5_LENGTHS, sign=np.ones(6), gain=UR5_GAIN, masses=MASSES + (1.6, 3.2)) if robot == "UR5" else dict(lengths=None, sign=np.ones(6), gain=np.ones(6))
    f = summarise(signals, row_cycle, len(cycles), pred, used, np.arange(len(cycles)), **known)
    z, simple = largest_error(f); test = np.flatnonzero(~cycles["train"]); s = versions(f, test)["physics"]
    t = cycles.iloc[test].drop(columns="train").reset_index(drop=True)
    # a fair test needs the same movement: how much of each cycle lies outside the joint angles seen in training?
    r = np.isin(row_cycle, used); q = signals["q"]; outside = ((q < q[r].min(0) - 0.02) | (q > q[r].max(0) + 0.02)).any(1)
    outside = np.bincount(row_cycle, outside) / np.bincount(row_cycle)
    t = t.assign(robot=robot, name=name, seed=seed, cycle=test, largest_error=simple[test], physics=name_joint(s), kind=[KINDS[i] for i in s.max(2).argmax(1)], error_growth=z.mean(1)[test], outside=outside[test])
    held = signals["torque"][np.isin(row_cycle, used)]; miss = (signals["torque"] - pred)[np.isin(row_cycle, used)]
    print(robot, name, "| unexplained torque on unseen healthy cycles, %:", (100 * miss.std(0) / held.std(0)).round(1).tolist(), "| drift", round(usual_errors(f)[2], 1), flush=True)
    return t


def job(args):
    robot, name, seed = args; t = score(robot, name, seed)
    t.to_csv(RESULTS / f"other_{robot}_{name}_seed{seed}.csv", index=False)


def tables(files="other_*_seed*.csv"):
    """One row per recording: detection (AUROC), and how often each rule names the true joint."""
    t = pd.concat([pd.read_csv(f, dtype={"name": str, "recording": str}, keep_default_na=False) for f in sorted(RESULTS.glob(files))], ignore_index=True)
    rows = []
    for (robot, name), g in t.groupby(["robot", "name"]):
        ok = g[g["healthy"]]
        for (fault, rec), b in g[~g["healthy"]].groupby(["fault", "recording"]):
            area = lambda s: roc_auc_score(np.r_[np.zeros((ok["seed"] == s).sum()), np.ones((b["seed"] == s).sum())], np.r_[ok["error_growth"][ok["seed"] == s], b["error_growth"][b["seed"] == s]])
            rows.append(dict(robot=robot, task=name, fault=fault, recording=rec, cycles=b["cycle"].nunique(), outside=100 * b["outside"].mean(), outside_healthy=100 * ok["outside"].mean(), fair=b["outside"].mean() <= 0.05, true_joint=b["true_joint"].iloc[0],
                             auroc=100 * np.mean([area(s) for s in g["seed"].unique()]),
                             **{m: 100 * (b[m] == b["true_joint"]).mean() for m in ("largest_error", "physics")},
                             **{m + "_healthy": 100 * (ok[m] == b["true_joint"].iloc[0]).mean() for m in ("largest_error", "physics")},
                             physics_says=b["physics"].mode()[0], rule_says=b["largest_error"].mode()[0]))
    return t, pd.DataFrame(rows)


def overview(files="other_*_seed*.csv"):
    """Fair tests only, every recording counting equally. In %."""
    r = tables(files)[1]; r = r[r["fair"]].copy(); varying = r["task"].isin(["3000", "3100"])
    r["test"] = np.where(r["robot"] == "UR5", "UR5: " + r["fault"].str.lower(), np.where(varying, "Mitsubishi: joint wear, changing movement", "Mitsubishi: joint wear, fixed movement"))
    g = r.groupby("test"); out = g[["largest_error", "physics", "largest_error_healthy", "physics_healthy", "auroc", "cycles"]].mean()
    out["cycles"] = g["cycles"].sum(); out["recordings"] = g.size(); out["true_joint"] = g["true_joint"].first(); return out


if __name__ == "__main__":
    wanted = sys.argv[1:]
    jobs = [(robot, k, seed) for seed in range(3) for robot, names in (("UR5", UR5_TASKS), ("Mitsubishi", OPERATIONS)) for k in names]
    jobs = [j for j in jobs if (not wanted or j[1] in wanted) and not (RESULTS / f"other_{j[0]}_{j[1]}_seed{j[2]}.csv").exists()]
    with ProcessPoolExecutor(3) as pool: list(pool.map(job, jobs))
    print(tables()[1].round(1).to_string(index=False)); print(overview().round(1).to_string())
