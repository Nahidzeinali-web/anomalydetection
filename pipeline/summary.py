"""Step 7: combine all runs into a few tables, with 95% confidence intervals."""
import json
import numpy as np
import pandas as pd
from data import FAULTS, RESULTS, WITH_JOINT

METHODS = {"largest_error": "Largest-error rule", "first": "Physics, first version", "physics": "Physics, new version"}
VERSIONS = ["first", "ripple", "loose_wide", "loose_wide_ripple", "loose", "physics"]


def joints():
    return pd.concat([pd.read_csv(f) for f in sorted(RESULTS.glob("joints_*.csv"))], ignore_index=True)


def detection():
    return [json.loads(f.read_text()) for f in sorted(RESULTS.glob("detection_*.json"))]


def alarms(share=1.0):
    """False alarms and faults caught (average over 12 fault types), old and new alarm, in %."""
    keep = [d["run"] for d in detection() if d["share"] == share]; runs = [json.loads((RESULTS / f"alarms_{r}.json").read_text()) for r in keep]; rows = []
    for half in ("development", "final"):
        for name in ("old", "new"):
            g = [r[f"{half}_{name}"] for r in runs]; avg = lambda k: 100 * np.mean([list(x[k].values()) for x in g])
            rows.append(dict(half=half, alarm=name, healthy=g[0]["healthy_cycles"], false_alarms=100 * np.mean([x["false_alarms"] for x in g]), caught=avg("caught"), auroc=avg("auroc")))
    return pd.DataFrame(rows), runs


def interval(t, column, against=None, draws=4000):
    """Accuracy (or gain against another method) in %, with a 95% interval.
    Whole fault settings are resampled, because repeats of one setting are not independent evidence."""
    hit = (t[column] == t["true_joint"]).astype(float)
    if against: hit = hit - (t[against] == t["true_joint"])
    g = hit.groupby(t["setting"]).agg(["sum", "count"]).to_numpy(); kind = t.groupby("setting")["category"].first().to_numpy()
    rng = np.random.default_rng(0); total = np.zeros((draws, 2))
    for c in np.unique(kind):                              # keep the number of settings per fault type fixed
        i = np.flatnonzero(kind == c); total += g[rng.choice(i, (draws, len(i)))].sum(1)
    lo, hi = np.quantile(total[:, 0] / total[:, 1], [0.025, 0.975])
    return 100 * hit.mean(), 100 * lo, 100 * hi


def held_out(share=1.0):
    """Fair test: every fault group (fault type + joint, all its settings) is scored by the version that does best on the
    other groups. Returns the cycles with a "held_out" column, and the version chosen for each group."""
    t = joints(); t = t[t["share"] == share].reset_index(drop=True); group = t["category"].astype(str) + "_" + t["true_joint"].astype(str)
    hit = t[VERSIONS].eq(t["true_joint"], axis=0); per = hit.groupby([group, t["setting"]]).mean(); t["held_out"] = 0; chosen = {}
    for g in group.unique():
        chosen[g] = per.drop(g, level=0).mean().idxmax(); t.loc[group == g, "held_out"] = t.loc[group == g, chosen[g]]
    return t, chosen


def accuracy_table(share=1.0):
    t, _ = held_out(share); rows = []
    for name, g in [(FAULTS[c], t[t["category"] == c]) for c in WITH_JOINT] + [("All three", t)]:
        for m, label in {**METHODS, "held_out": "Physics, held-out choice"}.items():
            v, lo, hi = interval(g, m); rows.append(dict(fault=name, method=label, cycles=g["cycle"].nunique(), accuracy=v, low=lo, high=hi))
    return pd.DataFrame(rows)


def with_base_area(t):
    """The same cycles, with joints 1 and 2 counted as one place ("base")."""
    t = t.copy()
    for c in ["true_joint", "held_out", *VERSIONS, "largest_error"]: t[c] = t[c].clip(lower=2)
    return t


if __name__ == "__main__":
    for share in (1.0, 0.125):
        t, chosen = held_out(share); w = t[t["category"] == 1]
        print(f"\n{share:.1%} of training cycles. Version chosen per held-out group:", pd.Series(chosen).value_counts().to_dict())
        print(accuracy_table(share).round(1).to_string(index=False))
        print("per seed:", (t["held_out"] == t["true_joint"]).groupby(t["seed"]).mean().round(3).tolist())
        print("gain over largest-error rule:", np.round(interval(t, "held_out", "largest_error"), 1), " over first version:", np.round(interval(t, "held_out", "first"), 1))
        for name, g in (("weight", w), ("all", t)):
            b = with_base_area(g); print(f"joints 1+2 as one place, {name}: ours", np.round(interval(b, "held_out"), 1), "simple rule", np.round(interval(b, "largest_error"), 1))
        for name, g in (("joints 1-2", w[w["true_joint"] < 3]), ("joints 3-6", w[w["true_joint"] > 2])):
            print("weight,", name, np.round([100 * (g[m] == g["true_joint"]).mean() for m in ("largest_error", "held_out")], 1))
        print(pd.crosstab(w["true_joint"], w["held_out"]))
    print(alarms()[0].round(1).to_string(index=False)); print(alarms(0.125)[0].round(1).to_string(index=False))
    for d in detection(): print(d["run"], d["training_cycles"], "AUROC", round(100 * d["mean_auroc"], 1), "false alarms", round(100 * d["false_alarm_rate"], 1), "healthy cycles blamed on a weight at joint 1..6:", d["healthy_blame"])
