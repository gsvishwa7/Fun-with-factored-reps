"""Figure and table for belief_match.py: factored or joint belief, per noise level, over training."""

import json
import math
import os

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, INK, MUTED, LIGHT, GRID = "#257de0", "#191919", "#666666", "#b3b3b3", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "text.color": INK, "lines.linewidth": 2, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left"})
S_MIN = 0.05  # position is shown only once the model has at least 5% of the factored signal

R = json.load(open(os.path.join(HERE, "results", "belief_match.json")))
EPS = sorted(R, key=float)
col = lambda rows, k: [r[k] for r in rows]

fig, ax = plt.subplots(2, len(EPS), figsize=(3.1 * len(EPS), 5.6), sharex=True, squeeze=False)
for i, e in enumerate(EPS):
    own, ctl = [r for r in R[e]["own"] if r["step"] >= 50], [r for r in R[e]["ctl"] if r["step"] >= 50]  # step-0 nets are pure noise
    st = col(own, "step")
    a = ax[0, i]
    a.plot(st, col(own, "s"), color=MUTED, lw=1.5, ls="--", label="s: factored signal learned\n(joint belief: b would follow this)")
    a.plot(col(ctl, "step"), col(ctl, "b"), color=LIGHT, lw=1.5, label="b of noise-trained control")
    a.plot(st, col(own, "b"), color=BLUE, label="b: joint correction learned")
    a.axhline(0, color=MUTED, lw=0.8)
    a.set_title(f"ε = {e}")
    if i == 0:
        a.set_ylabel("share of the signal in the model")
    a = ax[1, i]
    keep = [r for r in own if r["s"] > S_MIN]
    a.axhline(1, color=MUTED, lw=0.8, ls="--")
    a.axhline(0, color=MUTED, lw=0.8, ls="--")
    a.text(1.0, 1.0, " joint", transform=a.get_yaxis_transform(), va="center", ha="left", color=MUTED, fontsize=8, clip_on=False)
    a.text(1.0, 0.0, " factored", transform=a.get_yaxis_transform(), va="center", ha="left", color=MUTED, fontsize=8, clip_on=False)
    if keep:
        x, p, se = col(keep, "step"), col(keep, "position"), col(keep, "position_se")
        a.fill_between(x, [v - 2 * s for v, s in zip(p, se)], [v + 2 * s for v, s in zip(p, se)], color=BLUE, alpha=0.2, lw=0)
        a.plot(x, p, color=BLUE)
    else:
        a.text(0.5, 0.5, f"never learned\n(s < {S_MIN} at every step)", transform=a.transAxes, ha="center", va="center", color=MUTED)
    a.set_ylim(-0.25, 1.25)
    a.set_xlabel("training step")
    if i == 0:
        a.set_ylabel("position b / s  (±2 s.e.)")
fig.suptitle("Is the model's belief factored or joint?  Eq. 33 data", x=0.01, ha="left", fontweight="bold")
fig.legend(*ax[0, 0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=3, loc="upper right", bbox_to_anchor=(0.99, 0.995))
fig.tight_layout(rect=(0, 0, 1, 0.97))
path = os.path.join(HERE, "results", "belief_match.png")
fig.savefig(path, dpi=160)
print("wrote", path)

print(f"\n{'eps':>4} {'step':>5} {'s':>14} {'b':>16} {'position b/s':>16} {'ctl s':>8} {'ctl b':>8} {'KL(j|m)':>9} {'KL(f|m)':>9} {'KL(j|f)':>9}")
for e in EPS:
    own, ctl = R[e]["own"], {r["step"]: r for r in R[e]["ctl"]}
    for r in own:
        if r["step"] in (1000, 2000, 3000, 5000, 7000, 9999):
            c = ctl[r["step"]]
            pos = "n/a" if r["s"] <= S_MIN or math.isnan(r["position"]) else f"{r['position']:+.3f}±{r['position_se']:.3f}"
            print(f"{e:>4} {r['step']:>5} {r['s']:+.4f}±{r['s_se']:.4f} {r['b']:+.5f}±{r['b_se']:.5f} {pos:>16} "
                  f"{c['s']:+.4f} {c['b']:+.4f} {r['kl_j_m']:.2e} {r['kl_f_m']:.2e} {r['kl_j_f']:.2e}")
