"""Added after the other results were seen (exploratory): MVT-Flow as the alarm, the proposed method for the joint.
Both alarms get the same limit: the 99% level of the first later healthy cycles (setting 73). False alarms are counted on
the healthy cycles recorded between the faults (settings 74-76). Needs the network files in cache/ (kept by experiments.py).
python alarm_compare.py      -> results/final_alarm_compare.csv"""
import numpy as np
import pandas as pd
from data import FAULTS, RESULTS, load
from drift import alarm_per_cycle
from final_tables import everything

if __name__ == "__main__":
    t, *_ = everything(); _, _, cycles = load(); cat, setting = cycles["category"].to_numpy(), cycles["setting"].to_numpy(); order = np.r_[np.flatnonzero(cycles["train"]), np.flatnonzero(~cycles["train"])]; rows = []
    for seed in range(3):
        published = np.empty(len(cat)); published[order] = np.load(RESULTS / f"published_seed{177 + seed}.npz")["score"]
        network = alarm_per_cycle(f"full_seed{seed}", 1.0, seed)[1]
        for name, s in (("MVT-Flow", published), ("Network, drift removed", network)):
            alarm = s > np.quantile(s[setting == 73], 0.99); k = t[t["seed"] == seed]; a = alarm[k["cycle"]]; hit = (k["held_out"] == k["true_joint"]).to_numpy()
            rows.append(dict(alarm=name, seed=seed, false_alarms=100 * alarm[np.isin(setting, [74, 75, 76])].mean(), caught_12_types=100 * np.mean([alarm[cat == c].mean() for c in FAULTS]),
                             caught_known_joint=100 * a.mean(), joint_right_after_alarm=100 * hit[a].mean(), both=100 * (a & hit).mean()))
    r = pd.DataFrame(rows); r.to_csv(RESULTS / "final_alarm_compare.csv", index=False); print(r.round(1).to_string()); print(r.groupby("alarm").mean(numeric_only=True).round(1).to_string())
