"""Step 13: the figures of the thesis report.   python figures.py     -> results/fig_*.png"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from data import RESULTS
from final_tables import METHODS

BLUE, ORANGE, GREY, INK, SOFT = "#2a78d6", "#eb6834", "#b9b8b2", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK, "axes.axisbelow": True, "savefig.dpi": 220, "savefig.bbox": "tight"})


def example():
    """A 500 g weight on joint 5: the biggest error shows up at another joint."""
    with np.load(RESULTS / "examples.npz") as z: a, b, c, d = (z[k] for k in ("normal_true", "normal_pred", "weight5_true", "weight5_pred"))
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.1), sharey=True)
    for x, j in zip(ax, (3, 4, 5)):
        for true, pred, color, label in ((a, b, GREY, "healthy cycle"), (c, d, ORANGE, "500 g added at joint 5")):
            y = (true - pred)[:, j - 1]; y = np.convolve(y, np.ones(15) / 15, "same"); x.plot(np.arange(len(y)) / 100, y, color=color, lw=1.4, label=label)
        x.set_title(f"Joint {j} torque sensor", fontsize=10); x.set_xlabel("time (s)"); x.grid(axis="y", color="#e8e7e2", lw=0.6)
    ax[0].set_ylabel("measured − predicted (Nm)"); fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.14)); fig.tight_layout(); fig.savefig(RESULTS / "fig_example.png"); plt.close(fig)


def methods():
    t = pd.read_csv(RESULTS / "final_methods.csv").sort_values("all"); fig, ax = plt.subplots(figsize=(6.2, 3.5)); y = np.arange(len(t))
    ax.barh(y, t["all"], 0.6, color=[BLUE if m == METHODS["held_out"] else GREY for m in t["method"]])
    ax.errorbar(t["all"], y, xerr=[t["all"] - t["low"], t["high"] - t["all"]], fmt="none", ecolor=SOFT, elinewidth=1, capsize=2.5)
    for i, (v, h) in enumerate(zip(t["all"], t["high"])): ax.text(h + 1.5, i, f"{v:.0f}%", va="center")
    ax.set_yticks(y, t["method"]); ax.set_xlim(0, 104); ax.set_xlabel("correct joint named, % of 389 faulty cycles"); ax.tick_params(length=0); ax.grid(axis="x", color="#e8e7e2", lw=0.6); fig.savefig(RESULTS / "fig_methods.png"); plt.close(fig)


def confusion():
    t = pd.read_csv(RESULTS / "final_weight_confusion.csv", index_col=0); t.columns = t.columns.astype(int); m = t.reindex(columns=range(1, 7), fill_value=0).to_numpy(float); m = 100 * m / m.sum(1, keepdims=True)
    b = pd.read_csv(RESULTS / "final_best_case.csv"); fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax[0].imshow(m, cmap="Blues", vmin=0, vmax=115)
    for i in range(6):
        for j in range(6):
            if m[i, j] >= 0.5: ax[0].text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", color="white" if m[i, j] > 65 else INK, fontsize=9)
    ax[0].set_xticks(range(6), range(1, 7)); ax[0].set_yticks(range(6), range(1, 7)); ax[0].set_xlabel("joint named"); ax[0].set_ylabel("true joint"); ax[0].set_title("Real weights: named joint, %", fontsize=10); ax[0].tick_params(length=0); [s.set_visible(False) for s in ax[0].spines.values()]
    for when, color, marker in (("same period", BLUE, "o"), ("later", ORANGE, "s")):
        y = b[b["when"] == when][[str(k) for k in range(1, 7)]].mean().to_numpy(); ax[1].plot(range(1, 7), y, color=color, marker=marker, lw=1.6, ms=5, label={"same period": "added to training-period cycles", "later": "added to later healthy cycles"}[when])
    ax[1].set_ylim(0, 105); ax[1].set_xticks(range(1, 7)); ax[1].set_xlabel("joint carrying the weight"); ax[1].set_ylabel("named correctly, %"); ax[1].set_title("Calculated weights: best case", fontsize=10); ax[1].grid(axis="y", color="#e8e7e2", lw=0.6); ax[1].legend(frameon=False, fontsize=8.5, loc="lower right"); fig.tight_layout(); fig.savefig(RESULTS / "fig_weight.png"); plt.close(fig)


def use():
    out = json.loads((RESULTS / "final.json").read_text()); s = pd.read_csv(RESULTS / "final_sizes.csv"); fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5)); c = np.array(out["coverage"])
    ax[0].plot(c[:, 0], c[:, 1], color=BLUE, lw=1.8); ax[0].set_ylim(50, 101); ax[0].set_xlim(0, 101); ax[0].set_xlabel("cycles answered, most certain first (%)"); ax[0].set_ylabel("correct joint named, %"); ax[0].set_title("Answer only when sure", fontsize=10)
    ax[1].fill_between(s["cycles"], s["low"], s["high"], color=BLUE, alpha=0.15, lw=0); ax[1].plot(s["cycles"], s["method"], color=BLUE, marker="o", lw=1.8, ms=5); ax[1].plot(s["cycles"], s["rule"], color="#8a8983", marker="s", lw=1.6, ms=5)
    ax[1].text(948, s["method"].iloc[-1] + 1.5, "proposed", ha="right", va="bottom"); ax[1].text(948, s["rule"].iloc[-1] + 2, "simple rule", ha="right", va="bottom"); ax[1].set_ylim(50, 101); ax[1].set_xlim(0, 1000); ax[1].set_xticks(s["cycles"]); ax[1].set_xlabel("healthy cycles used for training"); ax[1].set_title("How much healthy data is needed", fontsize=10)
    for x in ax: x.grid(axis="y", color="#e8e7e2", lw=0.6)
    fig.tight_layout(); fig.savefig(RESULTS / "fig_use.png"); plt.close(fig)


if __name__ == "__main__":
    example(); methods(); confusion(); use()
