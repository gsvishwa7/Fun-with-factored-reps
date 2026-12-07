"""Figures for partition.py (content and storage of beliefs, every checkpoint)."""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analyze as A

# default categorical slots 1-3 (blue, orange, aqua), in fixed order; greys for controls and references
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "axes.titlesize": 10, "axes.titleweight": "bold", "lines.linewidth": 2})
R = json.load(open(os.path.join(A.HERE, "results", "partition.json")))
EPS = ["0.5", "0.6", "0.7", "0.8", "0.9"]
LAYER = "blocks.2.hook_resid_post"


def xs(rows):
    return np.maximum([r["step"] for r in rows], 0.7)


def logx(ax):
    ax.set_xscale("log")
    ax.set_xlim(0.6, 60000)
    ax.set_xticks([0.7, 10, 100, 1000, 10000])
    ax.set_xticklabels(["0", "10", "100", "1K", "10K"])
    ax.minorticks_off()


def label(ax, x, y, text, color, dy=0):
    an = ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", fontsize=7.5, color=INK, va="center", annotation_clip=False)
    an.set_in_layout(False)


def eq33():
    fig, axs = plt.subplots(3, 5, figsize=(16, 9), sharex=True)
    for j, e in enumerate(EPS):
        own, null, ide = R[f"eq33|{e}|own"], R[f"eq33|{e}|null"], R[f"eq33|{e}|ideals"]
        ax = axs[0, j]
        for k, c, name in (("a", BLUE, "a"), ("b", ORANGE, "b")):
            v, se = np.array([r[k] for r in own]), np.array([r[k + "_se"] for r in own])
            x = xs(own)
            keep = x >= 50
            ax.fill_between(x[keep], (v - 1.96 * se)[keep], (v + 1.96 * se)[keep], color=c, alpha=0.2, lw=0)
            ax.plot(x[keep], v[keep], color=c)
            label(ax, x[-1], v[-1], f"{name} {v[-1]:+.2f}", c, 6 if name == "a" else -6)
        ax.axhline(0, color=INK, lw=1, ls=":")
        ax.axhline(1, color=INK, lw=1, ls=":")
        ax.set_ylim(-0.6, 1.3)
        ax.set_title(f"ε = {e}")
        ax = axs[1, j]
        for k, c, name in (("M", BLUE, "M"), ("T", ORANGE, "T"), ("unexpl", MUTED, "rest")):
            v = np.array([r["sites"][LAYER][k] for r in own])
            ax.plot(xs(own), v, color=c, lw=1.2 if k == "unexpl" else 2)
            label(ax, xs(own)[-1], v[-1], name, c)
        ax.axhline(ide["tensor_product"]["T"], color=ORANGE, lw=1, ls=":")
        ax.text(0.8, ide["tensor_product"]["T"], "T if product tensor", fontsize=7, color=MUTED, va="bottom")
        ax.set_ylim(-0.08, 1.08)
        ax = axs[2, j]
        for rows, c, lw, name in ((own, BLUE, 2, "model"), (null, MUTED, 1.2, "noise-trained control")):
            v = np.array([r["sites"][LAYER]["cond_uJ"] for r in rows])
            ax.plot(xs(rows), v, color=c, lw=lw)
            label(ax, xs(rows)[-1], v[-1], "control" if c == MUTED else name, c, -7 if c == MUTED else 7)
        ax.axhline(ide["tensor_joint"]["cond_uJ"], color=INK, lw=1, ls=":")
        ax.text(0.8, ide["tensor_joint"]["cond_uJ"], "if exact-joint tensor", fontsize=7, color=MUTED, va="bottom")
        ax.axhline(0, color=GRID, lw=1)
    for ax in axs.flat:
        logx(ax)
    for j in range(5):
        axs[2, j].set_xlabel("training step")
    axs[0, 0].set_ylabel("output: weight of factored (a)\nand joint correction (b)")
    axs[1, 0].set_ylabel("share of variance\n(layer 3 of 4)")
    axs[2, 0].set_ylabel("variance only the exact joint\nexplains, given current token")
    fig.suptitle("Belief content (row 1, 3) and storage (row 2) through training, Eq. 33 data", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(A.HERE, "results", "partition_eq33.png"), dpi=150)
    plt.close(fig)


def repo():
    fig, axs = plt.subplots(1, 5, figsize=(16, 3.6), sharex=True, sharey=True)
    for ax, e in zip(axs, EPS):
        own, ide = R[f"repo|{e}|own"], R[f"repo|{e}|ideals"]
        for k, c in (("M", BLUE), ("T", ORANGE), ("unexpl", MUTED)):
            v = np.array([r["sites"][LAYER][k] for r in own])
            ax.plot(xs(own), v, color=c, lw=1.2 if k == "unexpl" else 2)
            label(ax, xs(own)[-1], v[-1], {"M": "M", "T": "T", "unexpl": "rest"}[k], c)
        ax.axhline(ide["tensor_product"]["T"], color=ORANGE, lw=1, ls=":")
        ax.text(0.8, ide["tensor_product"]["T"], "T if product tensor", fontsize=7, color=MUTED, va="bottom")
        ax.set_title(f"ε = {e}")
        ax.set_ylim(-0.08, 1.08)
        logx(ax)
        ax.set_xlabel("training step")
    axs[0].set_ylabel("share of variance (layer 3 of 4)")
    fig.suptitle("How the (always product) belief is stored, repo data", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(A.HERE, "results", "partition_repo.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    eq33()
    repo()
