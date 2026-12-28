"""The workflow picture in the README, drawn from one real faulty cycle.   python workflow.py   -> results/fig_workflow.png

The cycle is the one already used in the notebook: the first cycle with 500 g added at joint 5 (network seed 0).
Its numbers are saved in results/workflow_example.json, so the picture is redrawn without the dataset.
Delete that file to calculate them again (20 seconds, needs the dataset and the trained networks).
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from data import RESULTS

SAVED = RESULTS / "workflow_example.json"
BLUE, ORANGE, GREY, INK, SOFT = "#2a78d6", "#eb6834", "#b9b8b2", "#0b0b0b", "#52514e"


def example():
    from drift import alarm_per_cycle
    from data import load
    from localize import fingerprints, largest_error, versions
    _, _, cycles = load(); c = int(np.flatnonzero(cycles["setting"] == 28)[0])
    f = fingerprints("full_seed0"); z, simple = largest_error(f); score = versions(f, np.array([c]))["physics"][0].max(0)
    alarm, shape, _, used, _ = alarm_per_cycle("full_seed0", 1.0, 0)
    out = dict(cycle=c, true_joint=int(cycles["true_joint"][c]), grams=float(cycles["grams"][c]), simple_rule=int(simple[c]), method=int(score.argmax()) + 1,
               error_growth=z[c].reshape(-1, 6).max(0).round(2).tolist(), mismatch=(score.max() - score).round(2).tolist(),
               alarm=bool(alarm[c]), alarm_score=round(float(shape[c]), 3), alarm_limit=round(float(np.quantile(shape[used], 0.99)), 3), healthy_scores=shape[used].round(3).tolist())
    SAVED.write_text(json.dumps(out)); return out


def draw(o):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c3c2b7", "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK})
    with np.load(RESULTS / "examples.npz") as z: healthy, expected, faulty, faulty_expected = (z[k][:, 1] for k in ("normal_true", "normal_pred", "weight5_true", "weight5_pred"))
    W, H = 12, 8.1; fig = plt.figure(figsize=(W, H), facecolor="white"); bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")
    bg.text(0.3, 7.74, "How the project finds the faulty joint", fontsize=17, weight="bold", va="center")
    bg.text(0.3, 7.38, "One real example: a 500 g weight was added at joint 5. The computer is not told this.", fontsize=11.5, color=SOFT, va="center")
    cw, ch, gap = 3.56, 3.3, 0.36; cards = []
    titles = [("1  Learn healthy movement", "A network sees 948 healthy cycles and learns\nwhich torque each joint should need."),
              ("2  Compare a new cycle", "Error = measured minus predicted torque.\nWith the weight, it is no longer near zero."),
              ("3  Is something wrong?", "The error is far above the healthy level,\nso the alarm goes off."),
              ("4  The obvious guess is wrong", "The biggest error is at joint 2. But the weight\nis at joint 5, and joint 2 has to carry it."),
              ("5  Ask physics", "For each joint: would a fault there cause\nthese errors? Joint 5 fits best."),
              ("6  Name the joint", "The answer is joint 5, which is correct.\nBelow: the score over 389 faulty cycles.")]
    for i, (title, text) in enumerate(titles):
        x, y = 0.3 + (i % 3) * (cw + gap), 3.75 if i < 3 else 0.15; cards.append((x, y))
        bg.add_patch(FancyBboxPatch((x, y), cw, ch, boxstyle="round,pad=0,rounding_size=0.1", fc="#fbfbf9", ec="#d9d8d1", lw=1))
        bg.text(x + 0.17, y + ch - 0.27, title, fontsize=12.5, weight="bold", va="center"); bg.text(x + 0.17, y + ch - 0.5, text, fontsize=9.8, color=SOFT, va="top", linespacing=1.3)
    arrow = lambda a, b, **k: bg.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15, color=SOFT, lw=1.6, shrinkA=0, shrinkB=0, **k))
    for row in (0, 3):
        for i in (0, 1): x, y = cards[row + i]; arrow((x + cw + 0.04, y + ch / 2), (x + cw + gap - 0.04, y + ch / 2))
    right, left, middle = cards[2][0] + cw / 2, cards[3][0] + cw / 2, 3.6      # from step 3 back to step 4
    bg.plot([right, right, left], [3.71, middle, middle], color=SOFT, lw=1.6); arrow((left, middle), (left, 3.47))

    def panel(i, x0=0.55, y0=0.52, w=2.85, h=1.63): x, y = cards[i]; return fig.add_axes([(x + x0) / W, (y + y0) / H, w / W, h / H], facecolor="none")
    smooth = lambda y: np.convolve(y, np.ones(15) / 15, "valid"); t = lambda y: np.arange(len(y)) / 100
    ax = panel(0); a, b = smooth(healthy), smooth(expected); ax.plot(t(a), a, color=GREY, lw=3.2, label="measured"); ax.plot(t(b), b, color=BLUE, lw=1.3, label="predicted"); ax.set_ylim(a.min() - 3, a.max() + 18); ax.set_ylabel("joint 2 torque (Nm)", labelpad=1)
    bx = panel(1); a, b = smooth(healthy - expected), smooth(faulty - faulty_expected); bx.plot(t(a), a, color=GREY, lw=1.7, label="healthy cycle"); bx.plot(t(b), b, color=ORANGE, lw=1.7, label="500 g added"); bx.axhline(0, color="#c3c2b7", lw=0.8, zorder=0)
    bx.set_ylim(min(a.min(), b.min()) - 0.3, max(a.max(), b.max()) + 1.3); bx.set_ylabel("joint 2 error (Nm)", labelpad=1)
    for x in (ax, bx): x.set_xlabel("time (s)", labelpad=1); x.legend(frameon=False, ncol=2, fontsize=8.8, loc="upper center", handlelength=1.2, columnspacing=1.2, borderaxespad=0)
    ax = panel(2, x0=0.35, w=3.0); ax.hist(o["healthy_scores"], bins=np.arange(-1.2, 3.5, 0.15), color=GREY, rwidth=0.88); top = ax.get_ylim()[1]; ax.set_ylim(0, top * 1.22)
    ax.axvline(o["alarm_limit"], color=SOFT, lw=1.2, ls="--"); ax.text(o["alarm_limit"] + 0.06, top * 1.2, "alarm limit", fontsize=8.8, color=SOFT, va="top"); ax.text(-0.95, top * 1.2, "948 healthy cycles", fontsize=8.8, color=SOFT, va="top")
    ax.plot(o["alarm_score"], top * 0.06, "o", color=ORANGE, ms=9, mec="white", mew=1.2, clip_on=False); ax.text(o["alarm_score"], top * 0.17, "this cycle", ha="center", fontsize=9.5)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("size of the error in one cycle (relative)", labelpad=1)
    joints = [f"joint {k}" for k in range(1, 7)]
    for i, values, best, color, label in ((3, o["error_growth"], o["simple_rule"], ORANGE, "error, times its normal variation"), (4, o["mismatch"], o["method"], BLUE, "mismatch with physics (shorter is better)")):
        ax = panel(i, x0=0.72, w=2.35); ax.barh(range(6), values, 0.62, color=[color if k + 1 == best else GREY for k in range(6)]); ax.set_yticks(range(6), joints); ax.invert_yaxis(); ax.tick_params(length=0); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.set_xlabel(label, labelpad=3)
        ax.set_xlim(0, max(values) * 1.12)
        for k, v in enumerate(values): ax.text(v + max(values) * 0.02, k, ("best match" if k + 1 == best else f"{v:,.0f}") if i == 4 else f"{v:.0f}", va="center", fontsize=9, weight="bold" if k + 1 == best else "normal")
    x, y = cards[5]; bg.text(x + cw / 2, y + 2.05, f"Joint {o['method']}", fontsize=27, weight="bold", color=BLUE, ha="center", va="center")
    ax = panel(5, x0=0.17, y0=0.2, w=3.2, h=1.5); ax.set_xlim(0, 100); ax.set_ylim(1.75, -0.55); ax.axis("off")
    for k, (name, v, color) in enumerate((("This method", 84, BLUE), ("Obvious guess (biggest error)", 57, GREY))):
        ax.barh(k, 100, 0.34, color="#eeede8"); ax.barh(k, v, 0.34, color=color); ax.text(0, k - 0.24, name, fontsize=9.8, va="bottom"); ax.text(100, k - 0.24, f"{v}% correct", fontsize=9.8, weight="bold", ha="right", va="bottom")
    fig.savefig(RESULTS / "fig_workflow.png", dpi=170, facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    draw(json.loads(SAVED.read_text()) if SAVED.exists() else example())
