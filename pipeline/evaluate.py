"""Step 6: score one run. Usage: python evaluate.py <run name> <share of training cycles> <seed>"""
import json
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from data import FAULTS, NORMAL, RESULTS, WITH_JOINT, load
from localize import KINDS, explain, fingerprints, halves, largest_error, name_joint, usual_errors
from drift import compare
from model import predictions

ALARM = 0.99      # alarm limit: the level that 99% of normal training cycles stay below


def evaluate(run, share, seed):
    signals, row_cycle, cycles = load(); cat = cycles["category"].to_numpy(); test = ~cycles["train"].to_numpy()
    f = fingerprints(run, share, seed); z, simple = largest_error(f)

    # Detection: average error growth over the 12 torque signals, as in the preliminary test
    score = z.mean(1); auroc = {}
    for c in FAULTS:
        use = test & np.isin(cat, [c, NORMAL]); auroc[c] = roc_auc_score(cat[use] == c, score[use])
    limit = np.quantile(score[f["used"]], ALARM); alarm = score > limit

    # Localization, on every test cycle whose true joint is known
    known = np.flatnonzero(cycles["true_joint"].notna()); dev, final = halves(cycles)
    both, _ = explain(f, known); one, _ = explain(f, known, both_sides=False)
    table = pd.DataFrame({"cycle": known, "category": cat[known], "setting": cycles["setting"][known].to_numpy(),
                          "true_joint": cycles["true_joint"][known].astype(int).to_numpy(), "grams": cycles["grams"][known].to_numpy(),
                          "half": np.where(np.isin(known, final), "final", "development"), "alarm": alarm[known],
                          "largest_error": simple[known], "physics_one_side": name_joint(one), "physics": name_joint(both),
                          "kind": [KINDS[i] for i in both.max(2).argmax(1)]})
    table.insert(0, "run", run); table.insert(1, "share", share); table.insert(2, "seed", seed)
    table.to_csv(RESULTS / f"joints_{run}.csv", index=False)
    out = dict(run=run, share=share, seed=seed, training_cycles=int(len(f["used"])), drift=usual_errors(f)[2],
               auroc={FAULTS[c]: a for c, a in auroc.items()}, mean_auroc=float(np.mean(list(auroc.values()))),
               false_alarm_rate=float(alarm[test & (cat == NORMAL)].mean()),
               detected={FAULTS[c]: float(alarm[cat == c].mean()) for c in FAULTS})
    (RESULTS / f"detection_{run}.json").write_text(json.dumps(out, indent=1))
    pd.DataFrame({"cycle": np.arange(len(cat)), "category": cat, "test": test, "score": score}).to_csv(RESULTS / f"scores_{run}.csv", index=False)

    (RESULTS / f"alarms_{run}.json").write_text(json.dumps(compare(run, share, seed)))

    if run == "full_seed0":       # a few curves for the notebook: normal, 500 g on joint 5, friction on joint 3
        pred, _ = predictions(run, share, seed); keep = {}
        pick = {"normal": np.flatnonzero(cycles["setting"] == 73)[0], "weight5": dev[cycles["setting"][dev] == 28][0], "friction3": dev[cycles["setting"][dev] == 5][0]}
        for name, c in pick.items():
            r = row_cycle == c; keep[name + "_pred"] = pred[r]; keep[name + "_true"] = np.c_[signals["sensor"], signals["motor"]][r]
        np.savez_compressed(RESULTS / "examples.npz", **keep)
    print(run, "scored", flush=True)


if __name__ == "__main__":
    evaluate(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]))
