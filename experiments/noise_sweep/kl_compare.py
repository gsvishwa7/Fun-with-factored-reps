"""Plain KL comparison of the model's prediction with six reference beliefs (Eq. 33 data).

    python kl_compare.py --runs 3Me2Bl/runs/eq33_250k_b5000          # -> 3Me2Bl/results/kl_compare_3Me2Bl_250k_b5000.json
    python kl_compare.py --runs 3Me2Bl/runs/eq33_250k_b5000 --plot   # figure (.png next to the .json) from saved results
    python kl_compare.py --process 3Me --part1                       # only part 1 (no network) -> 3Me/results/kl_references.json

The process is read from the runs' saved Hydra configs (analyze.Theory.of_runs).

References, all compared as next-token distributions on the noisy tokens the model sees:
  joint      exact Bayesian belief under Eq. 33 (the optimum; depends on eps)
  proj       product of the joint belief's per-factor marginals (a projection onto product states; depends on eps)
  adf        filter that re-factorizes after every token: Eq. 33 update of the product belief, then its marginals
             (depends on eps; unlike proj, correlations dropped at one step are lost for all later updates)
  naive      eps-independent factored belief: each factor updated with its own sub-token of the observed token,
             using the noise-free operators, as if no token were ever corrupted (the repo's update rule).
             Its prediction is passed through the Eq. 33 channel (analyze.channel).
  last_token exact prediction from the latest token alone: the initial (stationary) belief updated on that one token
             with the Eq. 33 update (a joint belief, with no memory of earlier tokens)
  uniform    1 / V for every token (V = 432 for 3Me2Bl, 27 for 3Me, 5,184 for 4Me3Bl); also the unigram
             distribution, since every token is equally frequent

Part 1 (no network): how far each reference is from the joint optimum, across eps (a fixed grid plus the runs' eps).
Part 2: KL(model || reference) for every finished run of the sweep, at every saved checkpoint (81 per run for the 250k
sweeps, from step 0; --steps for a subset), plus a network trained on pure noise if one is given with --control.
Positions 1-7 (BOS excluded), computed from the saved checkpoints after training.
"""

import argparse
import json
import os

import torch

import analyze as A

DEV = "cuda"
GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def references(th, x, eps):
    """joint, proj, adf, naive, last_token and uniform next-token predictions [B, L, V] after each observed token."""
    b, L = x.shape
    pj, pf = th.references("eq33", x, eps)
    st = [i.expand(b, -1) for i in th.init]
    naive = []
    for l in range(L):
        st = th.step_factor(st, th.decode(x[:, l]))
        naive.append(A.blur(th.product_out(st), eps))
    pn = torch.stack(naive, 1)
    last = th.references("eq33", x.reshape(-1, 1), eps)[0][:, 0].reshape(b, L, -1)  # each token as a 1-token sequence
    return {"joint": pj, "proj": pf, "adf": th.adf(x, eps), "naive": pn / pn.sum(-1, keepdim=True), "last_token": last,
            "uniform": torch.full_like(pj, 1 / th.NV)}


def kl(p, q):
    return float(A.kl(p, q).mean())


CHUNK = 10 ** 8  # at most this many entries in one [sequences, 7, V] tensor (0.8 GB in float64)


def chunks(n, nv):
    """Sequence ranges [a, b) small enough for CHUNK. One chunk for 3Me and 3Me2Bl (20,000 x 7 x 432 < 10^8), so their
    results are computed exactly as before; about 8 for 4Me3Bl (V = 5,184). A mean over chunks weighs each by its size."""
    size = max(1, min(n, CHUNK // (7 * nv)))
    return [(a, min(a + size, n)) for a in range(0, n, size)]


def part1(th, eps_list, n):
    out = {}
    keys = ("proj", "adf", "naive", "last_token", "uniform")
    for eps in eps_list:
        gen = torch.Generator(device=DEV).manual_seed(3)
        x = th.sample("eq33", n, 7, eps, gen)
        r = out[str(eps)] = {f"kl_joint_{k}": 0.0 for k in keys}
        for a, b in chunks(n, th.NV):
            R = references(th, x[a:b], eps)
            assert all(torch.isfinite(v).all() for v in R.values())
            for k in keys:
                r[f"kl_joint_{k}"] += (b - a) / n * kl(R["joint"], R[k])
            del R
        print(f"eps={eps:<5} KL(joint||proj)={r['kl_joint_proj']:.2e}  KL(joint||adf)={r['kl_joint_adf']:.2e}  "
              f"KL(joint||naive)={r['kl_joint_naive']:.2e}  KL(joint||last_token)={r['kl_joint_last_token']:.2e}  "
              f"KL(joint||uniform)={r['kl_joint_uniform']:.2e}", flush=True)
    return out


def part2(th, runs, control, n, steps=None):
    model = A.build_model(DEV, th.NV)
    ctl_steps = set(A.checkpoint_steps(control)) if control else set()
    out = {}
    for e, run in runs.items():
        eps = float(e)
        gen = torch.Generator(device=DEV).manual_seed(11)
        x = th.sample("eq33", n, 7, eps, gen)

        def pred(r, s, inp):
            model.load_state_dict(torch.load(os.path.join(r, "checkpoints", str(s), "model.pt"), map_location=DEV, weights_only=True))
            with torch.no_grad():
                p = torch.cat([model(c)[:, 1:].double().softmax(-1)[..., :th.NV] for c in inp.split(2000)])
            return p / p.sum(-1, keepdim=True)

        out[e] = {}
        have = A.checkpoint_steps(run)
        todo = [s for s in steps if s in have] if steps else have
        for a, b in chunks(n, th.NV):  # the references once per chunk, then every checkpoint on that chunk
            R = references(th, x[a:b], eps)
            inp = torch.cat([torch.full((b - a, 1), th.NV, device=DEV), x[a:b]], 1)  # BOS = token NV
            for s in todo:
                row = out[e].setdefault(str(s), {})
                for who, r in (("model", run), ("noise_net", control if s in ctl_steps else None)):
                    if r:
                        pm = pred(r, s, inp)
                        for k in R:
                            row[f"{who}_{k}"] = row.get(f"{who}_{k}", 0.0) + (b - a) / n * kl(pm, R[k])
                        del pm
            del R
        for s in todo:
            row = out[e][str(s)]
            ctl = f" | noise net: uniform={row['noise_net_uniform']:.2e}" if "noise_net_uniform" in row else ""
            print(f"eps={e} step={s:6d}  KL(model||·): joint={row['model_joint']:.2e} proj={row['model_proj']:.2e} adf={row['model_adf']:.2e} "
                  f"naive={row['model_naive']:.2e} last_token={row['model_last_token']:.2e} uniform={row['model_uniform']:.2e}{ctl}",
                  flush=True)
    return out


# reference -> (label, colour, marker, line style); the colours follow the entity in every panel
STYLE = {
    "joint": ("joint (the optimum)", "#257de0", "o", "-"),
    "proj": ("proj: product of the joint's marginals", "#f47230", "s", "-"),
    "adf": ("ADF: re-factorized after every token", "#00b894", "^", "-"),
    "naive": ("ε-independent factored", "#f2a600", "D", "-"),
    "last_token": ("last-token predictor (exact)", "#ee7fac", "v", "-"),
    "uniform": ("uniform", "#8c8c8c", "P", "-"),
}


def plot(path, title):
    """(a) each reference's distance from the joint optimum across eps; (b) the model's distance to each reference at the
    last checkpoint; (c) one panel per run: the model's distance to each reference over training (solid), and each
    reference's distance from the optimum, KL(joint || reference), where the solid curve ends if the model is optimal
    (dashed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.edgecolor": "#c2c2c2", "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "text.color": INK, "lines.linewidth": 2, "lines.markersize": 5, "axes.titlesize": 10,
                         "axes.titleweight": "bold", "axes.titlelocation": "left"})
    R = json.load(open(path))
    refs, models = R["references"], R["models"]
    eps = sorted(models, key=float)

    def line(ax, x, y, k, **kw):
        label, c, m, ls = STYLE[k]
        ax.plot(x, y, color=c, marker=m, ls=ls, label=label, markeredgecolor="white", markeredgewidth=0.8, **kw)

    ncol = min(5, max(3, len(eps)))  # 5 columns for a 9-run sweep, 3 for a 2-run one
    nrow = -(-(len(eps) + 1) // ncol)  # one spare cell
    fig = plt.figure(figsize=(16, 3.8 + 3.6 * nrow), layout="constrained")  # 16 x 11 for two rows
    top, bottom = fig.subfigures(2, 1, height_ratios=[3.8, 3.6 * nrow], hspace=0.04)
    a, b = top.subplots(1, 2)

    ge = [e for e in sorted(refs, key=float) if 0 < float(e) < 1]  # at eps = 0 all but uniform are exactly the joint
    have = lambda d, key: all(key in d[x] for x in d)  # results saved before a reference was added lack it
    for k in [k for k in STYLE if k != "joint" and have(refs, f"kl_joint_{k}")]:
        line(a, [float(e) for e in ge], [refs[e][f"kl_joint_{k}"] for e in ge], k, markersize=3.5)
    a.set(yscale="log", xlim=(0, 1), xlabel="ε", ylabel="KL(joint ‖ reference)  (nats per token)",
          title="(a) How far each reference is from the optimum (no network)")

    last = [max(models[e], key=int) for e in eps]
    keys = [k for k in STYLE if all(have(models[e], f"model_{k}") for e in eps)]
    for k in keys:
        line(b, [float(e) for e in eps], [models[e][s][f"model_{k}"] for e, s in zip(eps, last)], k)
    steps = sorted({int(s) for s in last})
    b.set(yscale="log", xlim=(0, 0.8), xlabel="ε (one trained run each)", ylabel="KL(model ‖ reference)  (nats per token)",
          title=f"(b) The model at the last checkpoint (step {', '.join(f'{s:,}' for s in steps)})")
    from matplotlib.lines import Line2D
    handles, labels = b.get_legend_handles_labels()
    handles.append(Line2D([], [], color=MUTED, ls="--", lw=1.2))
    labels.append("dashed, in (c): KL(joint ‖ reference),\nthe value each solid curve reaches\nif the model becomes the optimum")
    top.legend(handles, labels, loc="outside right center", frameon=False, fontsize=9)

    ax = bottom.subplots(nrow, ncol, squeeze=False, sharex=True)
    ref_at = {float(e): v for e, v in refs.items()}  # part 1 includes every run's eps
    for i, cell in enumerate(ax.flat):
        if i >= len(eps):
            cell.axis("off")
            continue
        e = eps[i]
        st = sorted(models[e], key=int)
        x = [max(int(s), 0.5) for s in st]  # step 0 drawn at 0.5 on the log axis, as in geometry.py
        for k in keys:
            cell.plot(x, [models[e][s][f"model_{k}"] for s in st], color=STYLE[k][1], lw=1.6)
            if k != "joint" and f"kl_joint_{k}" in ref_at.get(float(e), {}):  # KL(joint || joint) = 0: no line
                cell.axhline(ref_at[float(e)][f"kl_joint_{k}"], color=STYLE[k][1], ls="--", lw=1.1)
        cell.set(xscale="log", yscale="log", title=f"ε = {e}")
        if i % ncol == 0:
            cell.set_ylabel("KL(model ‖ reference)")
        if i >= len(eps) - ncol:
            cell.set_xlabel("training step")
            cell.xaxis.set_tick_params(labelbottom=True)
    n_ck = max(len(models[e]) for e in eps)
    bottom.suptitle(f"(c) Over training, one panel per run: KL(model ‖ reference) at all {n_ck} saved checkpoints (solid; step 0 "
                    f"drawn at 0.5) and KL(joint ‖ reference) (dashed). Each panel has its own y-axis",
                    x=0.005, ha="left", fontsize=10, fontweight="bold")
    fig.suptitle(f"KL from the model's next-token prediction to each reference belief.  {title}",
                 x=0.005, ha="left", fontweight="bold", fontsize=11)
    png = path[:-len(".json")] + ".png"
    fig.savefig(png, dpi=150)
    print("wrote", png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", help="sweep folder <process>/runs/<sweep> holding eps_<e>/ runs")
    ap.add_argument("--process", choices=sorted(A.PROCESSES), help="with --part1 and no --runs: the process")
    ap.add_argument("--part1", action="store_true", help="only part 1 (no network): the references across eps")
    ap.add_argument("--eps", nargs="+", help="only these runs (default: every finished run except the control)")
    ap.add_argument("--control", help="run whose network was trained on pure noise (Eq. 33: eps = (V-1)/V); none by default")
    ap.add_argument("--steps", type=int, nargs="+", help="checkpoints to compare (default: every saved checkpoint)")
    ap.add_argument("--n", type=int, default=20000, help="sequences per eps")
    ap.add_argument("--plot", action="store_true", help="draw the figure from the saved results; no computation")
    ap.add_argument("--device", default=DEV)
    args = ap.parse_args()
    DEV = args.device
    if args.part1:
        if not (args.runs or args.process):
            ap.error("--part1 needs --runs or --process")
        th = A.Theory.of_runs(DEV, args.runs) if args.runs else A.Theory(DEV, name=args.process)
        out = os.path.join(A.HERE, th.name, "results", "kl_references.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        from sweep import EPS  # the grid plus the sweep's default eps
        json.dump({"references": part1(th, sorted(set(GRID) | {float(e) for e in EPS}), args.n)}, open(out, "w"), indent=1)
        print("wrote", out)
        raise SystemExit
    if not args.runs:
        ap.error("--runs is required")
    name = os.path.basename(os.path.normpath(args.runs))
    short = name.split("_", 1)[1] if name.startswith("eq33_") else name  # e.g. 250k_b5000
    proc = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(args.runs))))  # <process>/runs/<sweep>
    out = os.path.join(A.results_dir(args.runs), f"kl_compare_{proc}_{short}.json")
    if args.plot:
        plot(out, f"{proc}, {short}")
        raise SystemExit
    runs = A.finished_runs(args.runs)
    control = args.control
    runs = {e: r for e, r in runs.items() if r != control and (not args.eps or e in args.eps)}
    print(f"runs: {list(runs)}; control: {control}", flush=True)
    th = A.Theory.of_runs(DEV, args.runs)
    print(f"process {th.name}: {th.n} factors, {th.NV} tokens", flush=True)
    res = {"references": part1(th, sorted(set(GRID) | {float(e) for e in runs}), args.n),
           "models": part2(th, runs, control, args.n, args.steps)}
    json.dump(res, open(out, "w"), indent=1)
