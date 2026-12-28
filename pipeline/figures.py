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


def flowchart():
    """All materials and methods of the report on one page, with the report's step numbers."""
    from matplotlib.patches import FancyBboxPatch, Polygon
    W, H = 6.3, 7.95; fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); LINE = "#5a5953"
    TINT = dict(A=("#f1f0ec", "#8a8983"), B=("#e6f0fb", BLUE), C=("#fdeee6", ORANGE), D=("#e7f4ec", "#2f8f5b"))
    def band(k, top, bottom, text):
        fill, edge = TINT[k]; ax.add_patch(FancyBboxPatch((0.03, bottom), W - 0.06, top - bottom, boxstyle="round,pad=0,rounding_size=0.06", fc=fill, ec="none")); ax.add_patch(plt.Rectangle((0.03, bottom), 0.26, top - bottom, fc=edge, ec="none"))
        ax.text(0.16, (top + bottom) / 2, text, rotation=90, ha="center", va="center", color="white", weight="bold", fontsize=9.5)
    def box(k, x, y, w, h, title, text="", bold=False):                # x, y: top left corner
        ax.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc="white", ec=TINT[k][1], lw=1.6 if bold else 0.9)); n = text.count("\n") + 1 if text else 0
        full = 0.15 + 0.135 * n; top = y - h / 2 + full / 2 - (0.025 if text else 0); ax.text(x + w / 2, top, title, ha="center", va="top", weight="bold", fontsize=9)
        if text: ax.text(x + w / 2, top - 0.155, text, ha="center", va="top", fontsize=8.4, color="#2b2a27", linespacing=1.12)
    def path(*p, dashed=False):
        p = np.array(p, float); ax.plot(p[:-1, 0], p[:-1, 1], color=LINE, lw=1.1, ls="--" if dashed else "-", solid_capstyle="round")
        ax.annotate("", xy=p[-1], xytext=p[-2], arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=9, ls="--" if dashed else "-"))
    note = lambda x, y, t, **k: ax.text(x, y, t, fontsize=8, color=SOFT, style="italic", **{**dict(ha="center", va="center"), **k})

    band("A", 7.92, 6.98, "Materials")
    box("A", 0.42, 7.84, 2.75, 0.78, "voraus-AD (main dataset)", "2,122 cycles, 12 torque signals\n948 healthy cycles for training\n1,174 for testing, 389 with a known joint", True)
    box("A", 3.3, 7.84, 1.18, 0.78, "UR5", "6 motor signals\n23 training cycles\n175 faulty cycles"); box("A", 4.57, 7.84, 1.18, 0.78, "Mitsubishi", "6 motor signals\n200 training cycles\n500 faulty cycles")

    band("B", 6.88, 5.2, "Learn (healthy only)")
    box("B", 0.42, 6.68, 1.7, 0.78, "Step 1. Arm dimensions", "Fit a rigid-body model to the\ncontroller’s own torque;\nresult: four link lengths")
    box("B", 2.3, 6.68, 3.45, 0.62, "Step 2. Network for the healthy torque", "Input: commanded position, velocity, acceleration\nOutput: 12 torques. Five networks, each without 1/5 of the data"); box("B", 2.3, 5.84, 3.45, 0.5, "What errors are normal?", "Mean and spread of the errors on cycles not seen in training")
    path((1.27, 7.06), (1.27, 6.68)); path((1.27, 6.83), (2.75, 6.83), (2.75, 6.68)); path((4.02, 6.06), (4.02, 5.84))

    band("C", 5.1, 1.92, "Diagnose one new cycle")
    box("C", 2.3, 5.0, 3.45, 0.42, "Error = measured torque − predicted torque"); box("C", 1.0, 5.0, 1.1, 0.42, "One test cycle", "measured torques"); path((2.1, 4.79), (2.3, 4.79)); path((4.02, 5.34), (4.02, 5.0))
    ax.add_patch(Polygon([(4.02, 4.45), (5.02, 4.18), (4.02, 3.91), (3.02, 4.18)], closed=True, fc="white", ec=ORANGE, lw=0.9)); ax.text(4.02, 4.18, "Step 8. Alarm:\nerror unusual?", ha="center", va="center", weight="bold", fontsize=8.6, linespacing=1.1)
    path((4.02, 4.58), (4.02, 4.45)); path((5.02, 4.18), (5.24, 4.18)); note(5.12, 4.27, "no"); ax.text(5.27, 4.18, "report\nno fault", fontsize=8.4, va="center", ha="left"); note(4.14, 3.82, "yes")
    path((4.02, 3.91), (4.02, 3.7))
    ax.add_patch(FancyBboxPatch((0.42, 2.64), 5.33, 1.06, boxstyle="round,pad=0,rounding_size=0.05", fc="#fff8f4", ec=ORANGE, lw=0.9)); ax.text(3.08, 3.63, "Step 3. For each of the 6 joints: which errors would this fault cause?", ha="center", va="top", weight="bold", fontsize=9)
    for x, t, u in ((0.52, "Added weight", "loads this joint and\nthose before it"), (2.29, "Friction", "works against the motion,\nat this joint only"), (4.06, "Motor fault", "changes this motor only,\nnot the torque sensors")): box("C", x, 3.41, 1.6, 0.67, t, u)
    path((0.8, 5.9), (0.8, 3.41)); note(0.73, 4.79, "link\nlengths", ha="right"); note(1.95, 4.18, "Steps 4–7, 9 and 10 skip the alarm:\nthe cycle is known to be faulty.")
    path((1.72, 2.64), (1.72, 2.5)); box("C", 0.42, 2.5, 2.6, 0.5, "Compare with the real error", "Likelihood of each joint and fault"); ax.patches[-1].set_zorder(1); path((3.02, 2.25), (3.15, 2.25)); box("C", 3.15, 2.5, 2.6, 0.5, "Name the joint", "The joint with the highest total", True)

    band("D", 1.82, 0.03, "Test")
    cells = [("Step 4", "nine other\nmethods"), ("Step 5", "remove one part\nat a time"), ("Step 6", "why joints 1 and 2\nare confused"), ("Step 7", "less data; when\nto trust it"), ("Step 8", "alarm first,\nthen the joint"), ("Steps 9–10", "other robots, new\nmovements")]
    for i, (t, u) in enumerate(cells): box("D", 0.42 + (i % 3) * 1.8, 1.62 - (i // 3) * 0.6, 1.73, 0.52, t, u)
    ax.text(3.08, 0.27, "Scoring: 3 random seeds. The version of the method is chosen on the other fault groups.\nConfidence intervals are based on the 39 fault settings, not on the 389 cycles.", ha="center", va="center", fontsize=8.4, linespacing=1.15)
    path((4.45, 2.0), (4.45, 1.69))
    ax.plot([3.91, 3.91, 6.08], [7.06, 6.93, 6.93], color=LINE, lw=1.1, ls="--"); ax.plot([5.28, 5.28], [7.06, 6.93], color=LINE, lw=1.1, ls="--"); path((6.08, 6.93), (6.08, 0.76), (5.75, 0.76), dashed=True)
    ax.text(6.17, 3.7, "other robots: steps 2 and 3 again, trained on their own healthy cycles", rotation=90, fontsize=8, color=SOFT, style="italic", ha="center", va="center")
    fig.savefig(RESULTS / "fig_flowchart.png", dpi=300, bbox_inches=None, facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    example(); methods(); confusion(); use(); flowchart()
