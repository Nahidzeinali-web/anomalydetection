"""Step 10b: the classic collision rule, as another way to name the joint.   python collision_rule.py     (under a minute)

A force on link i can only load joints 1 to i, so the LAST joint that reacts marks the place (Haddadin et al., 2017, eq. 58).
A joint's reaction is the same number the simple rule uses: how much its prediction error grew compared with healthy cycles.
If no joint passes the limit, the joint that grew most is named.
Reference only, added after seeing the first result: the weights sit just before their joint, so the rule names one joint too low.
"told_weight" is told which cycles have a weight and names the next joint for them.
"""
import numpy as np
import pandas as pd
from data import RESULTS, load
from localize import STRIDE
from model import predictions
from summary import held_out

LIMITS = (2, 3, 4, 5, 7, 10, 15, 20, 30, 50)            # in standard deviations of healthy cycles
TUNED = [f"{part}_{k}" for part in ("both", "sensor") for k in LIMITS]


def growth(seed):
    """Growth of the mean absolute error, cycles x 12 signals, and the training cycles."""
    signals, row_cycle, cycles = load(); pred, used = predictions(f"full_seed{seed}", 1.0, seed); keep = np.arange(len(row_cycle)) % STRIDE == 0; c = row_cycle[keep]
    error = np.abs(np.c_[signals["sensor"], signals["motor"]][keep].astype(float) - pred[keep].astype(float))
    mae = np.stack([np.bincount(c, x, minlength=len(cycles)) for x in error.T], 1) / np.bincount(c, minlength=len(cycles))[:, None]
    return (mae - mae[used].mean(0)) / mae[used].std(0), used


def last_joint(z, limit):
    """z: cycles x 6. The highest joint above its limit, else the largest."""
    over = z > limit; return np.where(over.any(1), 6 - over[:, ::-1].argmax(1), z.argmax(1) + 1)


if __name__ == "__main__":
    out = []
    for seed in range(3):
        t = pd.read_csv(RESULTS / f"ablation_full_seed{seed}.csv")[["seed", "cycle", "category", "setting", "true_joint", "largest_error"]]; z, used = growth(seed); both = z.reshape(len(z), 2, 6).max(1); known = t["cycle"].to_numpy()
        assert (both[known].argmax(1) + 1 == t["largest_error"]).all(), "not the same numbers as the simple rule"
        t["last_joint"] = last_joint(both, np.quantile(both[used], 0.99, axis=0))[known]
        for k in LIMITS: t[f"both_{k}"] = last_joint(both, k)[known]; t[f"sensor_{k}"] = last_joint(z[:, :6], k)[known]
        out.append(t)
    t, chosen = held_out(t=pd.concat(out), versions=TUNED, name="last_joint_tuned"); weight = t["category"] == 1
    moved = pd.DataFrame({f"told_{c}": np.where(weight, (t[c] + 1).clip(upper=6), t[c]) for c in ["last_joint", *TUNED]}); t = pd.concat([t, moved], axis=1)
    t, told = held_out(t=t, versions=[f"told_{c}" for c in TUNED], name="told_weight"); t.to_csv(RESULTS / "collision_rule.csv", index=False)
    score = lambda c: [round(100 * float(x), 1) for x in [(t[c] == t["true_joint"]).mean(), *(t[c] == t["true_joint"]).groupby(t["category"]).mean()]]
    print("all, friction, weight, motor"); [print(c, score(c)) for c in ["last_joint", "last_joint_tuned", *TUNED, "told_last_joint", "told_weight", *(f"told_{c}" for c in TUNED)]]; print("chosen:", chosen, told)
    w = t[t["category"] == 1]; print(pd.crosstab(w["true_joint"], w["last_joint_tuned"]))
