"""Preliminary test for the thesis proposal.

A small network learns, from normal cycles only, to predict joint torque from the
commanded motion. Its errors are then used to detect faults and to name the joint.
Run:  pip install pandas pyarrow torch scikit-learn
      python preliminary_test.py [seed]
Exploratory result: the scoring rule was chosen while looking at the test data.
"""
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

FILE = "voraus-ad-dataset-100hz.parquet"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
torch.manual_seed(seed)
rng = np.random.default_rng(seed)
JOINTS = range(1, 7)
INPUTS = [f"target_{k}_{j}" for k in ("position", "velocity", "acceleration") for j in JOINTS]
TARGETS = [f"{k}_{j}" for k in ("torque_sensor_a", "motor_torque") for j in JOINTS]

data = pd.read_parquet(FILE, columns=["sample", "category", "setting"] + INPUTS + TARGETS)
cycles = data.groupby("sample")[["category", "setting"]].first()
category = cycles["category"].to_numpy()          # 12 = normal
cycle_of_row = data["sample"].to_numpy()

# Official split: setting 72 (948 normal cycles) for training, everything else for testing
official_train = cycles.index[cycles["setting"] == 72].to_numpy()
is_test = ~np.isin(cycles.index, official_train)
shuffled = rng.permutation(official_train)
n_cal = len(shuffled) // 5                         # held-out normal cycles: "how big are usual errors?"
calibration, train = shuffled[:n_cal], shuffled[n_cal:]

x, y = data[INPUTS].to_numpy("float32"), data[TARGETS].to_numpy("float32")
rows = np.isin(cycle_of_row, train)
x = torch.tensor((x - x[rows].mean(0)) / (x[rows].std(0) + 1e-6))
y = torch.tensor((y - y[rows].mean(0)) / y[rows].std(0))

# Each prediction sees the commanded motion shortly before and after the moment
LAGS = [-16, -8, -4, -2, 0, 2, 4, 8, 16]
first = np.searchsorted(cycle_of_row, cycle_of_row, "left")
last = np.searchsorted(cycle_of_row, cycle_of_row, "right") - 1
index = torch.tensor(np.stack([np.clip(np.arange(len(x)) + lag, first, last) for lag in LAGS], 1))

nn = torch.nn
net = nn.Sequential(nn.Linear(18 * len(LAGS), 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                    nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 12))
STEPS = 2500
optimizer = torch.optim.Adam(net.parameters(), 2e-3)
schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS)
train_rows = torch.tensor(np.flatnonzero(rows))
for _ in range(STEPS):
    i = train_rows[torch.randint(len(train_rows), (4096,))]
    loss = (net(x[index[i]].flatten(1)) - y[i]).abs().mean()
    optimizer.zero_grad(); loss.backward(); optimizer.step(); schedule.step()

with torch.no_grad():
    error = torch.cat([(net(x[index[i:i + 200000]].flatten(1)) - y[i:i + 200000]).abs()
                       for i in range(0, len(x), 200000)]).numpy()

# Average error per cycle, compared with the usual error in held-out normal cycles
error = pd.DataFrame(error).groupby(cycle_of_row).mean().to_numpy()
z = (error - error[calibration].mean(0)) / error[calibration].std(0)

aucs = []
for fault in range(12):
    use = is_test & np.isin(category, [fault, 12])
    aucs.append(roc_auc_score(category[use] == fault, z[use].mean(1)))
print(f"Training cycles: {len(official_train)}   test cycles: {is_test.sum()}   seed: {seed}")
print(f"Detection, mean AUROC over 12 faults: {100 * np.mean(aucs):.1f}%")

# True joint for each fault setting, from the official voraus-AD code
friction = [1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6]
weight = [j for j in JOINTS for _ in range(3)]
true_joint = {**dict(enumerate(friction + weight)), 62: 1, 63: 1, 64: 2, 65: 3, 66: 4, 67: 5, 68: 6}
joint = cycles["setting"].map(true_joint).to_numpy()
named = np.maximum(z[:, :6], z[:, 6:]).argmax(1) + 1
for code, name in ((0, "Friction"), (1, "Added weight"), (10, "Motor commutation")):
    use = category == code
    print(f"Correct joint, {name:<18} {100 * (named[use] == joint[use]).mean():.0f}%  (random guess: 17%)")
