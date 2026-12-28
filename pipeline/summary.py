"""Step 7: combine all runs into a few tables, with 95% confidence intervals."""
import json
import numpy as np
import pandas as pd
from data import FAULTS, RESULTS, WITH_JOINT

METHODS = {"largest_error": "Largest-error rule", "physics_one_side": "Physics, weight after joint only", "physics": "Physics, either side of joint"}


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


def accuracy_table(half="final", share=1.0):
    t = joints(); t = t[(t["half"] == half) & (t["share"] == share)]; rows = []
    for name, g in [(FAULTS[c], t[t["category"] == c]) for c in WITH_JOINT] + [("All three", t)]:
        for m in METHODS:
            v, lo, hi = interval(g, m); rows.append(dict(fault=name, method=METHODS[m], cycles=g["cycle"].nunique(), accuracy=v, low=lo, high=hi))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for half in ("development", "final"):
        for share in (1.0, 0.125):
            print(f"\n{half} half, {share:.1%} of training cycles"); print(accuracy_table(half, share).round(1).to_string(index=False))
    t = joints(); t = t[(t["half"] == "final") & (t["share"] == 1)]
    print("\ngain over largest-error rule, final half:", np.round(interval(t, "physics", "largest_error"), 1), "added weight:", np.round(interval(t[t["category"] == 1], "physics", "largest_error"), 1))
    print("per seed:", (t["physics"] == t["true_joint"]).groupby(t["seed"]).mean().round(3).tolist())
    w = t[t["category"] == 1]; print(pd.crosstab(w["true_joint"], w["physics"])); print((w["physics"] == w["true_joint"]).groupby([w["true_joint"], w["grams"]]).mean().unstack().round(2))
    print(alarms()[0].round(1).to_string(index=False)); print(alarms(0.125)[0].round(1).to_string(index=False))
    for d in detection(): print(d["run"], d["training_cycles"], "AUROC", round(100 * d["mean_auroc"], 1), "false alarms", round(100 * d["false_alarm_rate"], 1), "drift", round(d["drift"], 2))
