"""Figure for theory_gap.py."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import analyze as A
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "lines.linewidth": 2, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left"})
R = json.load(open(os.path.join(A.HERE, "results", "theory_gap.json")))
e = sorted((float(k) for k in R), key=float)
g = lambda k: [R[str(x)][k] for x in e]
inside = [x for x in e if 0 < x < 1]
gi = lambda k: [R[str(x)][k] for x in inside]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].plot(e, g("belief_tc"), color=BLUE)
ax[0].set(title="Beliefs: how correlated is the joint?", ylabel="joint vs product of marginals (nats)")
ax[1].plot(inside, gi("out_info"), color=BLUE)
ax[1].plot(inside, gi("out_gap"), color=ORANGE)
ax[1].set_yscale("log"); ax[1].set_ylim(1e-12, 2)
ax[1].annotate("all learnable (joint vs uniform)", (0.02, 0.145), xytext=(8, 2), textcoords="offset points", fontsize=8)
ax[1].annotate("joint vs factored prediction", (0.5, R["0.5"]["out_gap"]), xytext=(-95, -20), textcoords="offset points", fontsize=8)
ax[1].set(title="Next-token predictions", ylabel="KL per token (nats, log scale)")
ax[2].plot(inside, [100 * a / b for a, b in zip(gi("belief_tc"), gi("belief_info"))], color=BLUE)
ax[2].plot(inside, [100 * a / b for a, b in zip(gi("out_gap"), gi("out_info"))], color=ORANGE)
ax[2].annotate("belief: % of all it knows", (0.75, 100 * R["0.75"]["belief_tc"] / R["0.75"]["belief_info"]), xytext=(-165, 4), textcoords="offset points", fontsize=8)
ax[2].annotate("prediction: % of all learnable", (0.75, 100 * R["0.75"]["out_gap"] / R["0.75"]["out_info"]), xytext=(-95, 12), textcoords="offset points", fontsize=8)
ax[2].set(title="Share that only the joint has", ylabel="percent")
for a in ax:
    a.set_xlabel("ε"); a.set_xlim(0, 1)
for a in (ax[0], ax[2]):
    a.set_ylim(0)
ax[0].text(0.35, 0.04, "0 = exactly factored", transform=ax[0].transAxes, fontsize=8, color=MUTED, va="bottom")
fig.tight_layout()
fig.savefig(os.path.join(A.HERE, "results", "theory_gap.png"), dpi=150)
