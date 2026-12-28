"""Step 5: an alarm that ignores slow sensor drift, the main cause of false alarms.

The torque sensors' zero creeps over time (mostly joint 4) and differs between recording sessions. So we split each
cycle's error in two:
  * shape  : the error left after removing each signal's average error in that cycle. Slow drift does not touch it.
  * offset : that average error itself. It only raises an alarm when it is far larger than normal drift.

Everything was chosen on the training cycles, the first later group of healthy cycles (setting 73) and half of the
faults ("development"). The healthy cycles recorded between the faults (settings 74-76) and the other half of the
faults ("final") were scored once, after the rule was fixed.

Tried and rejected: resetting the zero with the last 20 healthy cycles. It looked excellent on development data, but
the faulty cycles come from other sessions with another zero, so it partly detected the session, not the fault.
"""
import numpy as np
from sklearn.metrics import roc_auc_score
from data import FAULTS, NORMAL, load
from model import predictions

OFFSET_LIMIT = 10     # in training standard deviations: about twice the largest healthy drift seen in development (5.1)


def fault_halves(cycles):
    rng = np.random.default_rng(11); dev = []
    for _, g in cycles[cycles["category"] != NORMAL].groupby("setting"):
        i = rng.permutation(g.index.to_numpy()); dev += list(i[:(len(i) + rng.integers(2)) // 2])
    dev = np.sort(dev); return dev, np.setdiff1d(np.flatnonzero(cycles["category"] != NORMAL), dev)


def compare(run, share, seed):
    """Old and new alarm on the development and final groups."""
    signals, row_cycle, cycles = load(); pred, used = predictions(run, share, seed)
    error = np.c_[signals["sensor"], signals["motor"]].astype(float) - pred
    count = np.bincount(row_cycle); start = np.r_[0, np.cumsum(count)[:-1]]
    mean = lambda x: np.add.reduceat(x, start) / count[:, None]
    growth = lambda m: ((m - m[used].mean(0)) / m[used].std(0))
    offset = mean(error); shape = growth(mean(np.abs(error - offset[row_cycle]))).mean(1); before = growth(mean(np.abs(error))).mean(1)
    limit = lambda s: np.quantile(s[used], 0.99)       # 99% of normal training cycles stay below it
    alarms = {"old": before > limit(before), "new": (shape > limit(shape)) | (np.abs(growth(offset)).max(1) > OFFSET_LIMIT)}
    cat, setting = cycles["category"].to_numpy(), cycles["setting"].to_numpy(); dev, final = fault_halves(cycles); out = {}
    for half, healthy, faulty in (("development", np.flatnonzero(setting == 73), dev), ("final", np.flatnonzero(np.isin(setting, [74, 75, 76])), final)):
        for name, s in (("old", before), ("new", shape)):
            by = {FAULTS[c]: faulty[cat[faulty] == c] for c in FAULTS}
            out[f"{half}_{name}"] = dict(
                healthy_cycles=len(healthy), false_alarms=float(alarms[name][healthy].mean()),
                caught={k: float(alarms[name][i].mean()) for k, i in by.items()},
                auroc={k: float(roc_auc_score(np.r_[np.zeros(len(healthy)), np.ones(len(i))], np.r_[s[healthy], s[i]])) for k, i in by.items()})
    sd = offset[used].std(0)[3]                        # for the drift chart: joint 4 torque sensor, healthy cycles
    healthy = np.flatnonzero(cat == NORMAL)
    out["joint4_offset"] = [[int(c), int(setting[c]), round(float((offset[c, 3] - offset[used, 3].mean()) / sd), 3)] for c in healthy]
    return out
