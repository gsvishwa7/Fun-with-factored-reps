"""Is the model's belief state the factored one or the joint one?  (Eq. 33 data, every checkpoint of every run of a sweep)

    python belief_match.py --runs 3Me2Bl/runs/eq33_250k_b5000   # compute -> 3Me2Bl/results/belief_match_eq33_250k_b5000.json
    python belief_match.py --runs 3Me2Bl/runs/eq33_250k_b5000 --plot   # figure (.png next to the .json) and table
    python belief_match.py --process 3Me --selftest             # calibration on synthetic predictors with known answers
    python belief_match.py --runs ... --test                    # 2,000 sequences, first run only, nothing saved

The process (its factors, vocabulary and BOS token) is read from the runs' saved Hydra configs (analyze.Theory.of_runs).

Only the CONTENT of the belief is measured, not how it is stored. The belief is read from the model's next-token
distribution, with no probe: the clean next-token distribution is A b, with A = kron of the per-factor state->subtoken
maps (each of full rank 3, so A is injective on the joint state space: 243 dimensions for 3Me2Bl, 27 for 3Me), and the
Eq. 33 channel p = keep A b + spread (analyze.channel) is invertible for keep != 0. Two beliefs are equal iff their
predictions are equal, so comparing predictions compares belief states.

Why raw KL / cosine cannot decide it: for 3Me2Bl the factored and joint predictions differ by KL ~1e-4 nats at eps=0.5
and ~5e-7 at eps=0.9 (for 3Me about 20 times less), while a trained model is 2e-4 to 8e-4 nats from BOTH, so KL(j||m)
and KL(f||m) agree to 3-4 digits and cos(m, f) ~ cos(m, j) ~ 1. Both are still reported (kl_j_m, kl_f_m, kl_j_f).

Metric. Per context, centred log-probabilities (inner product weighted by the exact joint prediction, i.e. the Fisher
metric) of the model are regressed on
    log p_f                                   the factored prediction (overall strength)
    log p_S, for every set S of 1 or 2 factors  the factored prediction if only the factors in S were known
    D = log p_j - log p_f                     the cross-factor correction that only the joint belief has
The 1- and 2-factor directions absorb product beliefs whose factors are learned to different extents, which
otherwise leak into the D coefficient (by up to -0.4). The outputs per checkpoint:
    s          = <p_m - u, p_f - u> / <p_f - u, p_f - u>   how much of the factored signal the model has (0 none, 1 all)
    b          = coefficient of D                           how much of the joint correction it has
    position   = b / s                                      0 = factored belief, 1 = joint belief
Calibration (--selftest): exact, tempered (faint), mixed-with-uniform, unevenly learned and noisy versions of the
factored prediction give position 0 +- 0.03; the same versions of the joint prediction give 1 +- 0.1.
Control (optional, --control <run>): a network trained on pure noise (with Eq. 33 exactly, eps = (V - 1) / V; at eps = 1
the token is never the clean one, which is informative), evaluated on the same data, is the floor for s and b.
Standard errors: jackknife over chunks of sequences.
"""

import argparse
import itertools
import json
import math
import os

import torch

import analyze as A

DEV = "cuda"
S_MIN = 0.05  # position is shown only once the model has at least 5% of the factored signal


def subsets(n):
    """The partial-knowledge regressors: every set of 1 or 2 of the n factors (15 for 5 factors, 6 for 3)."""
    return [(k,) for k in range(n)] + list(itertools.combinations(range(n), 2))


def subtoken_preds(th, p, eps):
    """Per-factor clean sub-token predictions implied by a noisy prediction p [..., V]."""
    keep, _ = th.channel(eps)
    t = p.reshape(*p.shape[:-1], *th.v)
    nd, n = t.dim(), th.n
    # each factor's observed sub-token marginal is keep * clean + (1 - keep) / V_k
    return [(t.sum([nd - n + j for j in range(n) if j != k]) - (1 - keep) / th.v[k]) / keep for k in range(n)]


def product_pred(th, qs, eps):
    keep, spread = th.channel(eps)
    out = None
    for q in qs:
        out = q if out is None else torch.einsum("...i,...j->...ij", out, q).flatten(-2)
    return keep * out + spread


class Refs:
    """Everything that depends only on the data: regressors, their Gram matrix, and the s denominator."""

    def __init__(self, th, pj, pf, eps):
        qs = subtoken_preds(th, pf, eps)
        cols = [pf.log()]
        for S in subsets(th.n):
            cols.append(product_pred(th, [q if k in S else torch.full_like(q, 1 / th.v[k]) for k, q in enumerate(qs)], eps).log())
        cols.append(pj.log() - pf.log())
        X = torch.stack(cols, -1)
        self.Xw = (X - (pj[..., None] * X).sum(-2, keepdim=True)) * pj[..., None]
        self.XtX = torch.einsum("blvi,blvj->ij", self.Xw, X)
        self.u = 1 / th.NV
        self.pj, self.pf, self.g = pj, pf, pf - self.u
        self.s_den = float((self.g * self.g / pj).sum())
        self.kl_j_f = float((pj * (pj.log() - pf.log())).sum())
        self.n = pj.shape[0] * pj.shape[1]

    def sums(self, pm):
        lm = pm.clamp_min(1e-300).log()
        kl = lambda p: float((p * (p.log() - lm)).sum())
        return dict(XtX=self.XtX, Xty=torch.einsum("blvi,blv->i", self.Xw, lm), s_num=float(((pm - self.u) * self.g / self.pj).sum()),
                    s_den=self.s_den, kl_j_m=kl(self.pj), kl_f_m=kl(self.pf), kl_j_f=self.kl_j_f, n=self.n)


def estimate(chunks):
    """s, b, position and mean KLs, each with a jackknife standard error over chunks."""
    tot = {k: sum(c[k] for c in chunks) for k in chunks[0]}

    def f(t):
        b = float(torch.linalg.solve(t["XtX"], t["Xty"])[-1])
        s = t["s_num"] / t["s_den"]
        return dict(s=s, b=b, position=b / s if abs(s) > 1e-12 else float("nan"), kl_j_m=t["kl_j_m"] / t["n"], kl_f_m=t["kl_f_m"] / t["n"], kl_j_f=t["kl_j_f"] / t["n"])

    full = f(tot)
    n = len(chunks)
    jk = [f({k: tot[k] - c[k] for k in tot}) for c in chunks]
    for k in list(full):
        mean = sum(j[k] for j in jk) / n
        full[k + "_se"] = ((n - 1) / n * sum((j[k] - mean) ** 2 for j in jk)) ** 0.5
    return full


def selftest(th):
    """Synthetic predictors with known answers: factored-like ones must give position ~0, joint-like ones ~1."""
    gen = torch.Generator(device=DEV).manual_seed(5)
    temper = lambda p, t: (p.log() * t).softmax(-1)

    def uneven(p, eps, t):  # product belief, factor k learned to fraction t[k]
        return product_pred(th, [(1 - t[k]) / th.v[k] + t[k] * q for k, q in enumerate(subtoken_preds(th, p, eps))], eps)

    t1 = [1] * (th.n - 2) + [.3, .3]  # the last two factors learned less: (1,1,1,.3,.3) for 3Me2Bl, (1,.3,.3) for 3Me
    t2 = [.9, .5, .2, .7, .05][:th.n]
    fmt = lambda t: "(" + ",".join(f"{v:g}" for v in t) + ")"
    print(f"process {th.name}: {th.n} factors, {th.NV} tokens, {len(subsets(th.n))} partial-knowledge regressors")
    for eps in (0.5, 0.7, 0.9):
        x = th.sample("eq33", 4000, 7, eps, gen)
        pj, pf = th.references("eq33", x, eps)
        u = torch.full_like(pj, 1 / th.NV)
        err = lambda p: (p.log() + 0.01 * torch.randn(p.shape, generator=gen, device=DEV, dtype=p.dtype)).softmax(-1)
        cands = {}
        for name, p in (("factored", pf), ("joint", pj)):
            cands.update({name: p, f"{name} tempered 0.05": temper(p, .05), f"{name} tempered 0.3": temper(p, .3),
                          f"{name} 0.3 mixed with uniform": .3 * p + .7 * u, f"{name} tempered 0.3 + error": err(temper(p, .3))})
        cands.update({f"factored uneven {fmt(t1)}": uneven(pf, eps, t1), f"factored uneven {fmt(t2)}": uneven(pf, eps, t2),
                      "factored uneven, tempered 0.4": temper(uneven(pf, eps, t1), .4), "uniform": u})
        print(f"eps={eps}")
        for name, pm in cands.items():
            r = estimate([Refs(th, a, b, eps).sums(c) for c, a, b in zip(pm.split(500), pj.split(500), pf.split(500))])
            print(f"   {name:36s} s={r['s']:+.3f}  b={r['b']:+.4f}  position={r['position']:+.3f}+-{r['position_se']:.3f}")


def run_eps(th, model, eps, run, control, n, ch):
    """s, b and position at every checkpoint of run (and of the control run, if any), on n fresh sequences at eps."""
    sds = {}
    for which, r in (("own", run), ("ctl", control)):
        for s in A.checkpoint_steps(r) if r else []:
            sds[(which, s)] = torch.load(os.path.join(r, "checkpoints", str(s), "model.pt"), map_location=DEV, weights_only=True)
    acc = {k: [] for k in sds}
    gen = torch.Generator(device=DEV).manual_seed(777)
    for c0 in range(0, n, ch):
        x = th.sample("eq33", ch, 7, eps, gen)
        refs = Refs(th, *th.references("eq33", x, eps), eps)
        inp = torch.cat([torch.full((ch, 1), th.NV, device=DEV), x], 1)  # BOS = token NV
        with torch.no_grad():
            for k, sd in sds.items():
                model.load_state_dict(sd)
                p = model(inp)[:, 1:].double().softmax(-1)[..., :th.NV]
                acc[k].append(refs.sums(p / p.sum(-1, keepdim=True)))
        del refs
        print(f"  eps={eps} sequences {c0 + ch}/{n}", flush=True)
    res = {"own": [], "ctl": []}
    for (which, s), chunks in sorted(acc.items()):
        res[which].append(dict(step=s, **estimate(chunks)))
    return res


def table(R):
    print(f"\n{'eps':>4} {'step':>6} {'s':>14} {'b':>16} {'position b/s':>16} {'ctl s':>8} {'ctl b':>8} {'KL(j|m)':>9} {'KL(f|m)':>9} {'KL(j|f)':>9}")
    for e in sorted(R, key=float):
        own, ctl = R[e]["own"], {r["step"]: r for r in R[e]["ctl"]}
        for step in A.summary_steps([r["step"] for r in own]):
            r = next(q for q in own if q["step"] == step)
            c = ctl.get(step)
            pos = "n/a" if r["s"] <= S_MIN or math.isnan(r["position"]) else f"{r['position']:+.3f}±{r['position_se']:.3f}"
            cs, cb = (f"{c['s']:+.4f}", f"{c['b']:+.4f}") if c else ("-", "-")
            print(f"{e:>4} {step:>6} {r['s']:+.4f}±{r['s_se']:.4f} {r['b']:+.5f}±{r['b_se']:.5f} {pos:>16} "
                  f"{cs:>8} {cb:>8} {r['kl_j_m']:.2e} {r['kl_f_m']:.2e} {r['kl_j_f']:.2e}")


def plot(path, title):
    """Per eps: the factored signal s and the joint correction b over training (top), and the position b / s (bottom)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, INK, MUTED, LIGHT, GRID = "#257de0", "#191919", "#666666", "#b3b3b3", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "text.color": INK, "lines.linewidth": 2, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "axes.titlelocation": "left"})
    R = json.load(open(path))
    eps = sorted(R, key=float)
    col = lambda rows, k: [r[k] for r in rows]
    ncol = min(len(eps), 5)
    nrow = -(-len(eps) // ncol)
    fig, ax = plt.subplots(2 * nrow, ncol, figsize=(3.1 * ncol, 5.6 * nrow), squeeze=False)
    for i in range(nrow * ncol):
        top, bot = ax[2 * (i // ncol), i % ncol], ax[2 * (i // ncol) + 1, i % ncol]
        if i >= len(eps):
            top.axis("off"), bot.axis("off")
            continue
        e = eps[i]
        own, ctl = [r for r in R[e]["own"] if r["step"] >= 50], [r for r in R[e]["ctl"] if r["step"] >= 50]  # step-0 nets are pure noise
        st = col(own, "step")
        top.plot(st, col(own, "s"), color=MUTED, lw=1.5, ls="--", label="s: factored signal learned\n(joint belief: b would follow this)")
        if ctl:
            top.plot(col(ctl, "step"), col(ctl, "b"), color=LIGHT, lw=1.5, label="b of noise-trained control")
        top.plot(st, col(own, "b"), color=BLUE, label="b: joint correction learned")
        top.axhline(0, color=MUTED, lw=0.8)
        top.set_title(f"ε = {e}")
        if i % ncol == 0:
            top.set_ylabel("share of the signal in the model")
        keep = [r for r in own if r["s"] > S_MIN]
        bot.axhline(1, color=MUTED, lw=0.8, ls="--")
        bot.axhline(0, color=MUTED, lw=0.8, ls="--")
        bot.text(1.0, 1.0, " joint", transform=bot.get_yaxis_transform(), va="center", ha="left", color=MUTED, fontsize=8, clip_on=False)
        bot.text(1.0, 0.0, " factored", transform=bot.get_yaxis_transform(), va="center", ha="left", color=MUTED, fontsize=8, clip_on=False)
        if keep:
            x, p, se = col(keep, "step"), col(keep, "position"), col(keep, "position_se")
            bot.fill_between(x, [v - 2 * s for v, s in zip(p, se)], [v + 2 * s for v, s in zip(p, se)], color=BLUE, alpha=0.2, lw=0)
            bot.plot(x, p, color=BLUE)
        else:
            bot.text(0.5, 0.5, f"never learned\n(s < {S_MIN} at every step)", transform=bot.transAxes, ha="center", va="center", color=MUTED)
        bot.set_ylim(-0.25, 1.25)
        bot.set_xlabel("training step")
        if i % ncol == 0:
            bot.set_ylabel("position b / s  (±2 s.e.)")
        for a in (top, bot):
            a.set_xscale("log")
            a.set_xlim(st[0], st[-1])
    fig.suptitle(f"Is the model's belief factored or joint?  Eq. 33 data, {title}", x=0.01, ha="left", fontweight="bold")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=3, loc="upper right", bbox_to_anchor=(0.99, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.03 / nrow))
    png = path[:-len(".json")] + ".png"
    fig.savefig(png, dpi=160)
    print("wrote", png)
    table(R)


def main():
    global DEV
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", help="sweep folder <process>/runs/<sweep> holding eps_<e>/ runs")
    ap.add_argument("--process", choices=sorted(A.PROCESSES), help="for --selftest without --runs")
    ap.add_argument("--eps", nargs="+", help="only these runs (default: every finished run except the control)")
    ap.add_argument("--control", help="run whose network was trained on pure noise (Eq. 33: eps = (V-1)/V); none by default")
    ap.add_argument("--plot", action="store_true", help="draw the figure and print the table from the saved results; no computation")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--test", action="store_true", help="2,000 sequences on the first run only; nothing is saved")
    ap.add_argument("--device", default=DEV)
    args = ap.parse_args()
    DEV = args.device
    if args.selftest:
        if not (args.runs or args.process):
            ap.error("--selftest needs --runs or --process")
        selftest(A.Theory.of_runs(DEV, args.runs) if args.runs else A.Theory(DEV, name=args.process))
        return
    if not args.runs:
        ap.error("--runs is required")
    name = os.path.basename(os.path.normpath(args.runs))
    out = os.path.join(A.results_dir(args.runs), f"belief_match_{name}.json")
    if args.plot:
        plot(out, A.process_name(A.sweep_spec(args.runs)) + f"/runs/{name}")
        return
    th = A.Theory.of_runs(DEV, args.runs)
    print(f"process {th.name}: {th.n} factors, {th.NV} tokens", flush=True)
    if os.name == "nt":  # keep Windows awake while it runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    runs = A.finished_runs(args.runs)
    control = args.control
    runs = {e: r for e, r in runs.items() if r != control and (not args.eps or e in args.eps)}
    print(f"runs: {list(runs)}; control: {control}", flush=True)
    n, ch = (2000, 500) if args.test else (50_000, 2000)
    model = A.build_model(DEV, th.NV)
    res = json.load(open(out)) if os.path.exists(out) and not args.test else {}
    for e, run in list(runs.items())[:1] if args.test else runs.items():
        if e in res:
            print("have", e)
            continue
        res[e] = run_eps(th, model, float(e), run, control, n, ch)
        table({e: res[e]})
        if not args.test:
            json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
