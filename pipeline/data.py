"""Step 1: load the dataset once and keep only what the pipeline needs."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FILE = HERE.parent / "voraus-ad-dataset-100hz.parquet"
CACHE, RESULTS = HERE / "cache", HERE / "results"
CACHE.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)

FAULTS = {0: "Friction", 1: "Added weight", 2: "Collision: foam", 3: "Collision: cable", 4: "Collision: carton",
          5: "Missed can", 6: "Lost can", 7: "Can weight", 8: "Entangled cable", 9: "Wrong grip position",
          10: "Motor commutation", 11: "Wobbling platform"}
NORMAL, TRAIN_SETTING = 12, 72   # setting 72 = the official 948 training cycles
WITH_JOINT = [0, 1, 10]          # fault types where the true joint is known

# True joint per setting, from the "Variant" list in the official voraus-AD code
TRUE_JOINT = {**dict(enumerate([1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6] + [j for j in range(1, 7) for _ in range(3)])),
              62: 1, 63: 1, 64: 2, 65: 3, 66: 4, 67: 5, 68: 6}
WEIGHT_GRAMS = dict(zip(range(14, 32), [115, 231, 500, 500, 231, 115, 115, 231, 500, 500, 231, 115, 115, 231, 500, 500, 231, 115]))

GROUPS = {"q": "target_position", "v": "target_velocity", "a": "target_acceleration",
          "model": "computed_torque", "sensor": "torque_sensor_a", "motor": "motor_torque"}


def load():
    """Returns (signals: dict of rows x 6 arrays, row_cycle: cycle number of each row, cycles: one row per cycle)."""
    file = CACHE / "signals.npz"
    if not file.exists():
        columns = [f"{name}_{j}" for name in GROUPS.values() for j in range(1, 7)]
        df = pd.read_parquet(FILE, columns=["sample", "category", "setting"] + columns)
        assert (np.diff(df["sample"].to_numpy()) >= 0).all(), "cycles must be stored one after the other"
        meta = df.groupby("sample")[["category", "setting"]].first()
        np.savez(file, cycle=df["sample"].to_numpy(), category=meta["category"], setting=meta["setting"],
                 **{k: df[[f"{n}_{j}" for j in range(1, 7)]].to_numpy("float32") for k, n in GROUPS.items()})
    with np.load(file) as z:
        signals = {k: z[k] for k in GROUPS}
        row_cycle = z["cycle"]
        cycles = pd.DataFrame({"category": z["category"], "setting": z["setting"]})
    cycles["train"] = cycles["setting"] == TRAIN_SETTING
    cycles["true_joint"] = cycles["setting"].map(TRUE_JOINT)
    cycles["grams"] = cycles["setting"].map(WEIGHT_GRAMS)
    assert cycles["train"].sum() == 948 and (~cycles["train"]).sum() == 1174, "unexpected split"
    return signals, row_cycle, cycles
