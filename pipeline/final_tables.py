"""Step 12: all thesis numbers in one place.   python final_tables.py     (seconds)   -> results/final_*.csv and final.json"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from data import FAULTS, NORMAL, RESULTS, load
from published_detector import joints as published_joints
from summary import VERSIONS, held_out, interval, with_base_area

METHODS = {"with_labels": "Random forest shown labelled faults (reference)", "no_model": "Distance to the average healthy cycle", "controller_model": "Controller's own torque model", "published": "MVT-Flow, published detector",
           "largest_error": "Network, largest error (simple rule)", "pca": "PCA, largest residual", "last_joint": "Last joint that reacts, limit from healthy cycles", "last_joint_tuned": "Last joint that reacts, limit tuned on other faults",
           "told_weight": "Last joint that reacts, told if it is a weight (reference)", "held_out": "Proposed method"}
PARTS = {"physics": "Full method (final version)", "no_geometry": "Without the arm geometry", "no_covariance": "Without correlations between errors", "no_ripple": "Without the motor ripple",
         "arm_20_longer": "Arm lengths 20% too long", "arm_20_shorter": "Arm lengths 20% too short", "recent_healthy": "With later healthy cycles added", "motor_signals_only": "Motor signals only (no torque sensors)"}


def everything():
    """One row per faulty cycle and seed, one column per method."""
    t = pd.concat([pd.read_csv(RESULTS / f"ablation_full_seed{s}.csv") for s in range(3)], ignore_index=True); t, chosen = held_out(t=t)
    t = t.merge(pd.read_csv(RESULTS / "baselines.csv")[["cycle", "no_model", "controller_model", "pca"]], on="cycle"); t = t.merge(pd.read_csv(RESULTS / "collision_rule.csv")[["seed", "cycle", "last_joint", "last_joint_tuned", "told_weight"]], on=["seed", "cycle"], validate="1:1"); _, _, cycles = load(); aurocs = []
    order = np.r_[np.flatnonzero(cycles["train"]), np.flatnonzero(~cycles["train"])]                 # the published loader puts training cycles first
    names = {v: k for k, v in enumerate("AXIS_FRICTION AXIS_WEIGHT COLLISION_FOAM COLLISION_CABLE COLLISION_CARTON MISS_CAN LOSE_CAN CAN_WEIGHT ENTANGLED INVALID_POSITION MOTOR_COMMUTATION WOBBLING_STATION NORMAL_OPERATION".split())}
    for seed, own in enumerate((177, 178, 179)):
        with np.load(RESULTS / f"published_seed{own}.npz") as z:
            assert (np.array([names[c] for c in z["category"]]) == cycles["category"].to_numpy()[order]).all(), "cycle order differs"
            named = pd.Series(published_joints(z["energy"], z["columns"], z["training"]), index=order); score = np.empty(len(order)); score[order] = z["score"]
        t.loc[t["seed"] == seed, "published"] = named[t.loc[t["seed"] == seed, "cycle"]].to_numpy(); ours = pd.read_csv(RESULTS / f"scores_full_seed{seed}.csv")["score"].to_numpy()
        cat, setting = cycles["category"].to_numpy(), cycles["setting"].to_numpy()
        for label, s in (("MVT-Flow", score), ("Network", ours)):
            for group, healthy in (("all healthy test cycles", np.isin(setting, [73, 74, 75, 76])), ("recorded between the faults", np.isin(setting, [74, 75, 76]))):
                a = [roc_auc_score(np.r_[np.zeros(healthy.sum()), np.ones((cat == c).sum())], np.r_[s[healthy], s[cat == c]]) for c in FAULTS]
                aurocs.append(dict(detector=label, seed=seed, healthy=group, auroc=100 * np.mean(a), **{FAULTS[c]: 100 * x for c, x in zip(FAULTS, a)}))
    return t, chosen, pd.DataFrame(aurocs)


def table(t, columns):
    rows = []
    for c, label in columns.items():
        row = {"method": label, **{FAULTS[k]: 100 * (g[c] == g["true_joint"]).mean() for k, g in t.groupby("category")}}
        row["all"], row["low"], row["high"] = interval(t, c); b = with_base_area(t.assign(held_out=t["held_out"], tmp=t[c])); b["tmp"] = b["tmp"].clip(lower=2)
        row["joints 1+2 as one"] = 100 * (b["tmp"] == b["true_joint"]).mean()
        if c not in ("held_out", "physics"): row["gain"], row["gain low"], row["gain high"] = interval(t, "held_out" if "held_out" in columns else "physics", c)
        rows.append(row)
    return pd.DataFrame(rows)


def end_to_end(t, chosen):
    """Uses the joint scores behind the held-out choice, turned into probabilities (equal prior for every joint)."""
    group = (t["category"].astype(str) + "_" + t["true_joint"].astype(str)).map(chosen); P = np.empty((len(t), 6))
    for s in range(3):
        with np.load(RESULTS / f"joint_scores_full_seed{s}.npz") as z:
            for v in VERSIONS:
                i = np.flatnonzero((t["seed"] == s) & (group == v)); P[i] = z[v][np.searchsorted(z["cycle"], t["cycle"].iloc[i])]
    log = P - np.logaddexp.reduce(P, 1)[:, None]; truth = t["true_joint"].to_numpy(); hit = log.argmax(1) + 1 == truth; assert (hit == (t["held_out"] == truth)).all()
    sure = np.exp(log.max(1)); rank = (-log).argsort(1).argsort(1)[np.arange(len(t)), truth - 1]; order = np.argsort(-sure, kind="stable"); out = {}
    out["top"] = [100 * float((rank < k).mean()) for k in (1, 2, 3)]
    out["confidence"] = [dict(at_least=c, share=100 * float((sure >= c).mean()), correct=100 * float(hit[sure >= c].mean())) for c in (0, 0.5, 0.7, 0.9, 0.99)]
    out["bins"] = [dict(low=a, high=b, cycles=int(k.sum()), said=100 * float(sure[k].mean()), correct=100 * float(hit[k].mean())) for a, b in ((0, .5), (.5, .7), (.7, .9), (.9, .99), (.99, 1.01)) for k in [(sure >= a) & (sure < b)] if k.sum()]
    out["coverage"] = [[100 * (i + 1) / len(hit), 100 * float(hit[order][:i + 1].mean())] for i in range(len(hit) // 50, len(hit), len(hit) // 50)]
    alarm = t["alarm"].to_numpy(bool); out["alarm"] = {}
    for name, k in [(FAULTS[c], (t["category"] == c).to_numpy()) for c in (1, 0, 10)] + [("All three", np.ones(len(t), bool))]:
        out["alarm"][name] = dict(alarm=100 * float(alarm[k].mean()), correct_after_alarm=100 * float(hit[k & alarm].mean()), both=100 * float((hit & alarm)[k].mean()), correct_without_alarm=100 * float(hit[k & ~alarm].mean()))
    # the same fault seen in several cycles: add up the evidence of n cycles drawn from one setting and one seed
    rng = np.random.default_rng(0); out["repeats"] = {}
    for n in (1, 2, 3, 5, 10):
        rows = []
        for (_, _), i in t.groupby(["seed", "setting"]).indices.items():
            for _ in range(200): k = rng.choice(i, min(n, len(i)), replace=False); rows.append((log[k].sum(0).argmax() + 1 == truth[i[0]], len(i)))
        r = np.array(rows, float); out["repeats"][n] = 100 * float(np.average(r[:, 0], weights=r[:, 1]))
    settings = t.assign(hit=hit).groupby(["category", "true_joint", "setting"])["hit"].mean(); out["settings"] = dict(number=len(settings), above_90=int((settings >= 0.9).sum()), below_10=int((settings <= 0.1).sum()))
    return out


if __name__ == "__main__":
    t, chosen, aurocs = everything(); out = end_to_end(t, chosen)
    a = table(t, METHODS); a.to_csv(RESULTS / "final_methods.csv", index=False); b = table(t, PARTS); b.to_csv(RESULTS / "final_parts.csv", index=False)
    aurocs.to_csv(RESULTS / "final_detection.csv", index=False); sizes = []
    for name in ("small", "quarter", "half", "full"):
        s = held_out(t=pd.concat([pd.read_csv(RESULTS / f"ablation_{name}_seed{i}.csv") for i in range(3)]))[0]; v = interval(s, "held_out"); r = interval(s, "largest_error")
        sizes.append(dict(cycles={"small": 118, "quarter": 237, "half": 474, "full": 948}[name], method=v[0], low=v[1], high=v[2], rule=r[0], seeds=(100 * (s["held_out"] == s["true_joint"]).groupby(s["seed"]).mean()).round(1).tolist()))
    pd.DataFrame(sizes).to_csv(RESULTS / "final_sizes.csv", index=False)
    best = pd.concat([pd.read_csv(RESULTS / f"best_case_seed{s}.csv") for s in range(3)]); best["correct"] = 100 * (best["named"] == best["true_joint"])
    best.pivot_table(index=["when", "grams"], columns="true_joint", values="correct").to_csv(RESULTS / "final_best_case.csv")
    w = t[t["category"] == 1]; pd.crosstab(w["true_joint"], w["held_out"]).to_csv(RESULTS / "final_weight_confusion.csv"); out["per_seed"] = (100 * (t["held_out"] == t["true_joint"]).groupby(t["seed"]).mean()).tolist(); out["chosen"] = chosen
    b12 = with_base_area(t); out["base"] = dict(all=interval(b12, "held_out"), weight=interval(b12[b12["category"] == 1], "held_out"))
    (RESULTS / "final.json").write_text(json.dumps(out, indent=1, default=float)); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(a.round(1).to_string(index=False)); print(b.round(1).to_string(index=False)); print(pd.DataFrame(sizes).round(1).to_string(index=False))
    print(aurocs.groupby(["healthy", "detector"]).mean(numeric_only=True).round(1).T); print(best.pivot_table(index=["when", "grams"], columns="true_joint", values="correct").round(0)); print(json.dumps({k: v for k, v in out.items() if k != "coverage"}, indent=0, default=float))
