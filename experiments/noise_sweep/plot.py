"""Figures for the noise sweep (reads results/*.json written by analyze.py)."""

import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = ["0.5", "0.6", "0.7", "0.8", "0.9", "1.0"]
BLUE, ORANGE, INK, MUTED, GRID, SURFACE = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#ffffff"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "lines.linewidth": 2,
})
FLOOR = 1e-9


def load(data):
    out = {}
    for e in EPS:
        p = os.path.join(HERE, "results", f"{data}_eps{e}.json")
        if os.path.exists(p):
            out[e] = json.load(open(p))
    return out


def col(rows, k):
    return np.array([np.nan if r[k] is None else r[k] for r in rows], float)


def steps(rows):
    return np.maximum(col(rows, "step"), 0.7)  # step 0 shown at 0.7 on the log axis


def logx(ax):
    ax.set_xscale("log")
    ax.set_xlim(0.6, 13000)
    ax.set_xticks([0.7, 10, 100, 1000, 10000])
    ax.set_xticklabels(["0", "10", "100", "1K", "10K"])
    ax.minorticks_off()


def end(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", fontsize=7.5, color=MUTED, va="center")


def main():
    eq, rp = load("eq33"), load("repo")
    print("loaded eq33", list(eq), "repo", list(rp))

    # Fig 1: the requested KL comparison, corrected data
    fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.4), sharex=True)
    for ax, e in zip(axs.flat, EPS):
        rows = eq[e]
        s = steps(rows)
        if e == "1.0":
            ax.plot(s, np.maximum(col(rows, "kl_m_j"), FLOOR), color=BLUE, label="KL(model ‖ joint)")
            ax.plot(s, np.maximum(col(rows, "kl_m_f"), FLOOR), color=ORANGE, ls=(0, (4, 2)), label="KL(model ‖ factored)")
            ax.text(0.03, 0.06, "tokens are pure noise: joint = factored,\nKL(factored ‖ joint) = 0", transform=ax.transAxes,
                    fontsize=7.5, color=MUTED)
        else:
            ax.plot(s, col(rows, "kl_m_j"), color=BLUE, label="KL(model ‖ joint)")
            ax.plot(s, col(rows, "kl_m_f"), color=ORANGE, ls=(0, (4, 2)), label="KL(model ‖ factored)")
            ref = float(np.mean(col(rows, "kl_f_j")))
            ax.axhline(ref, color=INK, lw=1.2, ls=":")
            ax.text(0.8, ref * 1.12, f"KL(factored ‖ joint) = {ref:.1e}", fontsize=7.5, color=INK, va="bottom")
        ax.set_yscale("log")
        ax.set_title(f"ε = {e}")
        logx(ax)
    for ax in axs[:, 0]:
        ax.set_ylabel("nats per token")
    for ax in axs[1]:
        ax.set_xlabel("training step")
    h, l = axs[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=INK, lw=1.2, ls=":"))
    l.append("KL(factored ‖ joint), reference")
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Distance from the model's belief state to the factored and joint beliefs (corrected Eq. 33 data)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(os.path.join(HERE, "results", "kl_eq33.png"), dpi=170)
    plt.close(fig)

    # Fig 2: which beliefs the model's predictions are built from (two-direction fit from fit_position.py, corrected data)
    fit = json.load(open(os.path.join(HERE, "results", "position_fit.json")))
    fig, axs = plt.subplots(1, 5, figsize=(14, 3.6), sharey=True)
    for ax, e in zip(axs, EPS[:5]):
        rows = [r for r in fit[e] if r["step"] >= 100]
        s = np.array([r["step"] for r in rows], float)
        for k, c, lab in (("a", BLUE, "a: follows the factored prediction"), ("b", ORANGE, "b: cross-factor correction (joint)")):
            v, se = np.array([r[k] for r in rows]), np.array([r[k + "_se"] for r in rows])
            ax.fill_between(s, v - 1.96 * se, v + 1.96 * se, color=c, alpha=0.2, lw=0)
            ax.plot(s, v, color=c, label=lab)
            end(ax, s[-1], v[-1], f"{v[-1]:.2f}")
        ax.axhline(1, color=INK, lw=1, ls=":")
        ax.axhline(0, color=INK, lw=1, ls=":")
        ax.set_title(f"\u03b5 = {e}")
        logx(ax)
        ax.set_xlim(90, 20000)
        ax.set_xticks([100, 1000, 10000])
        ax.set_xticklabels(["100", "1K", "10K"])
        ax.set_ylim(-0.4, 1.15)
        ax.set_xlabel("training step")
    axs[0].set_ylabel("weight in the model's\nlog-prediction")
    axs[0].text(110, 1.03, "full strength", fontsize=7.5, color=MUTED)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("What the model's predictions are built from (corrected Eq. 33 data): pure factored is a = 1, b = 0; joint is a = b = 1",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(os.path.join(HERE, "results", "position_eq33.png"), dpi=170)
    plt.close(fig)

    # Fig 3: repo data
    fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.4), sharex=True)
    for ax, e in zip(axs.flat, EPS):
        rows = rp[e]
        s = steps(rows)
        ax.plot(s, np.maximum(col(rows, "kl_m_f"), FLOOR), color=ORANGE)
        ax.set_yscale("log")
        ax.set_title(f"ε = {e}")
        logx(ax)
    for ax in axs[:, 0]:
        ax.set_ylabel("KL(model ‖ exact belief), nats")
    for ax in axs[1]:
        ax.set_xlabel("training step")
    fig.suptitle("Repo-as-published data: factored and joint beliefs coincide, so there is one KL (KL(factored ‖ joint) = 0)", x=0.01,
                 ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(HERE, "results", "kl_repo.png"), dpi=170)
    plt.close(fig)

    # Fig 4: N95 for both datasets
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4), sharey=True)
    ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]
    for ax, (name, d) in zip(axs, (("corrected Eq. 33 data", eq), ("repo-as-published data", rp))):
        for c, e in zip(ramp, EPS):
            ax.plot(steps(d[e]), col(d[e], "n95"), color=c, lw=1.8, label=f"ε = {e}")
        ax.axhline(10, color=ORANGE, lw=1.2, ls="--")
        ax.text(0.8, 10.6, "factored prediction (10)", fontsize=8, color=MUTED)
        ax.set_title(name)
        ax.set_xlabel("training step")
        logx(ax)
    axs[0].set_ylabel("dimensions for 95% of variance (N95)")
    axs[1].legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.02, 0.2))
    fig.suptitle("N95 at the last residual stream", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(HERE, "results", "n95.png"), dpi=170)
    plt.close(fig)

    # Table of the final checkpoint and of the checkpoint where the model is closest to its data's exact belief
    print(f"{'data':5} {'eps':4} | {'learnable':>9} {'learned':>8} {'KL(m|j)':>9} {'KL(m|f)':>9} {'KL(f|j)':>9} {'score':>7} {'+-':>5} {'N95':>4} | best step, learned, score")
    for name, d in (("eq33", eq), ("repo", rp)):
        for e in EPS:
            r = d[e][-1]
            best = max(d[e], key=lambda q: -1e9 if q["learned_frac"] is None else q["learned_frac"])
            f = lambda v, p: "   n/a" if v is None else format(v, p)
            print(f"{name:5} {e:4} | {r['learnable']:9.2e} {f(r['learned_frac'], '8.3f')} {r['kl_m_j']:9.2e} {r['kl_m_f']:9.2e} {r['kl_f_j']:9.2e} "
                  f"{f(r['score'], '7.3f')} {f(r['score_se'], '5.3f')} {r['n95']:4d} | {best['step']}, {f(best['learned_frac'], '.3f')}, {f(best['score'], '.3f')}")
    print("uniform-guess loss is ln 432 =", round(math.log(432), 4))


if __name__ == "__main__":
    main()
