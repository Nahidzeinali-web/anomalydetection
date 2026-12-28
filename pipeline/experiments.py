"""Step 10: the thesis experiments on voraus-AD.   python experiments.py     (about 5 minutes; finished parts are skipped)

  baselines  : other ways to name the joint, all learned from the same healthy cycles, plus one that sees labelled faults
  ablations  : the method with one part changed at a time
  best case  : weights of known size are added on paper to real healthy cycles. Shows which joints can be told apart at all
  end to end : alarm first, then the joint
The rules were written down before the results were seen. Nothing is selected here: every variant is reported.
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import localize
from arm import identify
from data import CACHE, HERE, NORMAL, RESULTS, load
from drift import alarm_per_cycle
from localize import explain, fingerprints, largest_error, name_joint, summarise, versions
from model import FOLDS, predictions
from summary import VERSIONS

SHARES = {"small": 0.125, "quarter": 0.25, "half": 0.5, "full": 1.0}


def known_cycles():
    signals, row_cycle, cycles = load(); known = np.flatnonzero(cycles["true_joint"].notna())
    t = cycles.loc[known, ["category", "setting", "true_joint", "grams"]].astype({"true_joint": int}).reset_index(drop=True); t.insert(0, "cycle", known)
    return signals, row_cycle, cycles, known, t


def grown_most(per_signal, used):
    """The largest-error rule for any score with one column per signal (6 or 12 columns)."""
    z = (per_signal - per_signal[used].mean(0)) / per_signal[used].std(0); return z.reshape(len(z), -1, 6).max(1).argmax(1) + 1


# ---------------------------------------------------------------- baselines
def simple_models():
    """Three baselines without a neural network. They have no random part except PCA's folds."""
    signals, row_cycle, cycles, known, t = known_cycles(); used = np.flatnonzero(cycles["train"]); n = len(cycles)
    y = np.c_[signals["sensor"], signals["motor"]].astype(float); rows = np.isin(row_cycle, used); count = np.bincount(row_cycle)
    mean = lambda x: np.stack([np.bincount(row_cycle, c, minlength=n) for c in x.T], 1) / count[:, None]
    # 1. no model: distance to the average healthy cycle, moment by moment
    when = np.arange(len(y)) - np.r_[0, np.cumsum(count)[:-1]][row_cycle]; when = np.minimum(when, count[used].min() - 1)
    seen = np.bincount(when[rows], minlength=when.max() + 1)
    average = np.stack([np.bincount(when[rows], c, minlength=len(seen)) for c in y[rows].T], 1) / seen[:, None]
    t["no_model"] = grown_most(mean(np.abs(y - average[when])), used)[known]
    # 2. the controller's own torque model, with gain and friction fitted on healthy cycles
    fit = np.empty_like(y)
    for c in range(12):
        j = c % 6; X = np.c_[signals["model"][:, j], np.tanh(signals["v"][:, j] / 0.02), signals["v"][:, j], signals["a"][:, j], np.ones(len(y))].astype(float)
        fit[:, c] = X @ np.linalg.lstsq(X[rows], y[rows, c], rcond=None)[0]
    t["controller_model"] = grown_most(mean(np.abs(y - fit)), used)[known]
    # 3. PCA: what the main patterns of healthy cycles cannot reproduce, per signal (each cycle = 12 signals x 100 moments)
    bins = np.minimum(when * 100 // len(seen), 99); cell = row_cycle * 100 + bins; size = np.bincount(cell, minlength=n * 100).clip(1)
    x = np.stack([np.bincount(cell, c, minlength=n * 100) / size for c in y.T], 1).reshape(n, 100, 12)
    part = np.full(n, -1); part[np.random.default_rng(1000).permutation(used)] = np.arange(len(used)) % FOLDS; left = np.zeros((n, 12)); votes = np.zeros(n)
    for f in range(FOLDS):
        ok = np.isin(part, [k for k in range(FOLDS) if k != f]); flat = x.reshape(n, -1); m, s = flat[ok].mean(0), flat[ok].std(0) + 1e-3 * flat[ok].std(); w = (flat - m) / s
        _, val, vec = np.linalg.svd(w[ok], full_matrices=False); k = np.searchsorted(np.cumsum(val ** 2) / (val ** 2).sum(), 0.95) + 1
        rest = ((w - w @ vec[:k].T @ vec[:k]) ** 2).reshape(n, 100, 12).mean(1); score = (part == -1) | (part == f); left[score] += rest[score]; votes[score] += 1
    t["pca"] = grown_most(left / votes[:, None], used)[known]
    t.to_csv(RESULTS / "baselines.csv", index=False)


def with_labels(f, t, seed):
    """Reference only: a random forest that is SHOWN faults. Every fault setting is predicted by a forest that saw all others."""
    offset = f["E"][:, np.r_[0, np.cumsum(f["sizes"])[:-1]]]; X = np.c_[np.log(f["mae"]), offset, f["ripple"]][t["cycle"]]; out = np.zeros(len(t), int)
    for s in t["setting"].unique():
        test = (t["setting"] == s).to_numpy(); out[test] = RandomForestClassifier(300, random_state=seed, n_jobs=3).fit(X[~test], t["true_joint"][~test]).predict(X[test])
    return out


# ---------------------------------------------------------------- one run: ablations, best case, joint scores
def ablations(name, seed):
    share, run = SHARES[name], f"{name}_seed{seed}"; signals, row_cycle, cycles, known, t = known_cycles()
    f = fingerprints(run, share, seed); full = versions(f, known); t.insert(0, "seed", seed); t.insert(0, "size", name)
    t["largest_error"] = largest_error(f)[1][known]
    for v in VERSIONS: t[v] = name_joint(full[v])
    if name == "full":
        alarm, *_ = alarm_per_cycle(run, share, seed); t["alarm"] = alarm[known]
        joint = {v: np.logaddexp.reduce(full[v], 1) for v in VERSIONS}
        np.savez_compressed(RESULTS / f"joint_scores_{run}.npz", cycle=known, **joint)
        pd.DataFrame({"cycle": np.arange(len(cycles)), "category": cycles["category"], "setting": cycles["setting"], "alarm": alarm}).to_csv(RESULTS / f"alarm_cycles_{run}.csv", index=False)
        t["with_labels"] = with_labels(f, t, seed)
        t["no_geometry"] = name_joint(versions(dict(f, lengths=None), known)["physics"])
        t["no_ripple"] = t["loose"]
        plain = localize.usual_errors
        localize.usual_errors = lambda g: (plain(g)[0], np.diag(np.diag(plain(g)[1])), plain(g)[2])
        t["no_covariance"] = name_joint(versions(f, known)["physics"]); localize.usual_errors = plain
        recent = np.flatnonzero(cycles["setting"] == 73)                                  # healthy cycles recorded after training
        t["recent_healthy"] = name_joint(versions(dict(f, used=np.r_[f["used"], recent]), known)["physics"])
        pred, used = predictions(run, share, seed); every = np.r_[used, np.flatnonzero(~cycles["train"])]; L = np.array(identify()["lengths"])
        both = dict(signals, torque=np.c_[signals["sensor"], signals["motor"]])
        for label, k in (("arm_20_longer", 1.2), ("arm_20_shorter", 0.8)):
            t[label] = name_joint(versions(summarise(both, row_cycle, len(cycles), pred, used, every, (k * L).tolist()), known)["physics"])
        g = summarise(dict(signals, torque=signals["motor"]), row_cycle, len(cycles), pred[:, 6:], used, every, L.tolist())
        t["motor_signals_only"] = name_joint(versions(g, known)["physics"]); t["motor_signals_only_rule"] = largest_error(g)[1][known]
        best_case(f, cycles, seed)
    t.to_csv(RESULTS / f"ablation_{run}.csv", index=False); print(run, "done", flush=True)


def best_case(f, cycles, seed, per=60):
    """Add the calculated effect of a weight to healthy cycles and ask for the joint. The physics is then right by construction,
    so what goes wrong is due to the robot's normal variation ("same period") plus sensor drift ("later")."""
    rng = np.random.default_rng(500 + seed); a2, a3, d4, d5 = f["lengths"]; end = {1: (0, 0, 0), 2: (a2, 0, 0), 3: (a3, 0, 0), 4: (0, 0, d4), 5: (0, 0, d5)}; rows = []
    setting = cycles["setting"].to_numpy(); groups = {"same period": np.sort(f["used"]), "later": np.flatnonzero(np.isin(setting, [74, 75, 76]))}
    for when, pool in groups.items():
        for grams in (115, 231, 500):
            for k in range(6):
                pick = rng.choice(pool, per); E = f["E"].copy(); hit = []
                for c in pick:                                                           # one at a time: a cycle may be drawn twice
                    link = k if k == 0 or rng.random() < 0.5 else k - 1; centre = np.zeros(3) if link == k else np.array(end[k])
                    x = np.r_[1.0, centre + rng.normal(0, localize.SPREAD, 3)]; E[c] = f["E"][c] + grams / 1000 * f["weight"][c, link] @ x
                    hit.append(int(name_joint(explain(dict(f, E=E), [c])[0])[0])); E[c] = f["E"][c]
                rows += [dict(seed=seed, when=when, grams=grams, true_joint=k + 1, named=h) for h in hit]
    pd.DataFrame(rows).to_csv(RESULTS / f"best_case_seed{seed}.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ablations(sys.argv[1], int(sys.argv[2])) if sys.argv[1] != "simple" else simple_models(); sys.exit()
    call = lambda *a: subprocess.run([sys.executable, "-W", "ignore", *map(str, a)], cwd=HERE, check=True)
    folds = [("model.py", f"{n}_seed{s}", SHARES[n], s, f) for n in SHARES for s in range(3) if not (RESULTS / f"ablation_{n}_seed{s}.csv").exists() for f in range(FOLDS) if not (CACHE / f"{n}_seed{s}_fold{f}.npy").exists()]
    with ThreadPoolExecutor(4) as pool: list(pool.map(lambda a: call(*a), folds))
    jobs = [("experiments.py", "simple")] * (not (RESULTS / "baselines.csv").exists()) + [("experiments.py", n, s) for n in SHARES for s in range(3) if not (RESULTS / f"ablation_{n}_seed{s}.csv").exists()]
    with ThreadPoolExecutor(4) as pool: list(pool.map(lambda a: call(*a), jobs))
