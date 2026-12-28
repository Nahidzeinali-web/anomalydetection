"""Step 3: a temporal network predicts joint torque from the commanded motion. Trained on normal cycles only.

Cross-fitting: the training cycles are cut into 5 parts and 5 networks are trained, each leaving one part out.
Every training cycle is then scored by the network that never saw it, which gives honest "usual error" levels.
Test cycles are scored by the average of the 5 networks.
Usage: python model.py <run name> <share of training cycles> <seed> <fold>
"""
import sys
import numpy as np
import torch
from data import CACHE, load

FOLDS, STEPS, BATCH = 5, 2500, 4096
LAGS = [-16, -8, -4, -2, 0, 2, 4, 8, 16]                # hundredths of a second before/after each moment


def chosen_cycles(cycles, share, seed):
    train = np.flatnonzero(cycles["train"])
    pick = np.random.default_rng(1000 + seed).permutation(train)[:round(len(train) * share)]
    return pick, np.arange(len(pick)) % FOLDS            # shuffled cycles and the fold each belongs to


def fit_network(x, y, row_cycle, rows, seed, lags=LAGS):
    """Train on the chosen rows; return the prediction for every row. x: commanded motion, y: torques."""
    torch.manual_seed(seed); torch.set_num_threads(3)
    x = torch.tensor((x - x[rows].mean(0)) / (x[rows].std(0) + 1e-6)); my, sy = y[rows].mean(0), y[rows].std(0)
    y = torch.tensor((y - my) / sy)
    n = np.arange(len(x)); first = np.searchsorted(row_cycle, row_cycle, "left"); last = np.searchsorted(row_cycle, row_cycle, "right") - 1
    index = torch.tensor(np.stack([np.clip(n + lag, first, last) for lag in lags], 1))
    nn = torch.nn
    net = nn.Sequential(nn.Linear(x.shape[1] * len(lags), 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, y.shape[1]))
    opt = torch.optim.Adam(net.parameters(), 2e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    usable = torch.tensor(np.flatnonzero(rows))
    for _ in range(STEPS):
        i = usable[torch.randint(len(usable), (BATCH,))]
        loss = (net(x[index[i]].flatten(1)) - y[i]).abs().mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        pred = torch.cat([net(x[index[i:i + 200000]].flatten(1)) for i in range(0, len(x), 200000)]).numpy() * sy + my
    return pred.astype("float32"), loss.item()


def train_fold(run, share, seed, fold):
    signals, row_cycle, cycles = load()
    pick, part = chosen_cycles(cycles, share, seed)
    x = np.concatenate([signals["q"], signals["v"], signals["a"]], 1); y = np.concatenate([signals["sensor"], signals["motor"]], 1)
    pred, loss = fit_network(x, y, row_cycle, np.isin(row_cycle, pick[part != fold]), 100 * seed + fold)
    np.save(CACHE / f"{run}_fold{fold}.npy", pred)
    print(run, "fold", fold, "final loss", round(loss, 4), flush=True)


def predictions(run, share, seed):
    """Predicted torque for every row (6 sensor + 6 motor columns), and the training cycles that were used."""
    _, row_cycle, cycles = load(); pick, part = chosen_cycles(cycles, share, seed)
    folds = [np.load(CACHE / f"{run}_fold{f}.npy") for f in range(FOLDS)]
    out = np.mean(folds, 0)
    for f in range(FOLDS):
        rows = np.isin(row_cycle, pick[part == f]); out[rows] = folds[f][rows]
    return out, pick


if __name__ == "__main__":
    train_fold(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
