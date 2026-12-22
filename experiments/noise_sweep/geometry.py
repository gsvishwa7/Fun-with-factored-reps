"""Belief geometry over training for runs of the noise sweep, from their saved weight checkpoints: the analogue of
bsg's pca_geometry figure and GIF (Shai et al. 2026, Figs. 2, 3, 12 and 14; App. E-H).

    python geometry.py RUN [RUN ...]             # compute (GPU) and draw, e.g. 3Me2Bl/runs/eq33_250k_b5000/eps_0.5
    python geometry.py RUN --plot                # redraw from RUN/geometry.npz; no computation
    python geometry.py RUN --steps 0 2000 9999   # only these checkpoints (a quick test)
    python geometry.py RUN RUN ... --grid        # CEV panels of several computed runs side by side (Fig. 12 analogue,
                                                 # bsg's pca_cev_grid), into their common folder

At every checkpoint, on the residual stream after the last block and before the final LayerNorm (blocks.3.hook_resid_post,
the paper's L3.resid.post), at positions 1-7 (the BOS position dropped, App. E-F):
  spectrum  eigenvalues of the activation covariance on the evaluation set: CEV(k) and n95 (App. F)
  probe     one affine least-squares map from the activations to all factor beliefs at once (App. G.4), fit on 80% of
            the sequences; held-out R^2 per factor, and held-out predictions for drawing (Fig. 2a)
  vary-one  App. H.1.1, with the settings of the paper's code (figure_generation/orthogonality/vary_one_functions.py):
            per factor, 10 configurations x 200 sequences in which only that factor's clean sub-token sequence varies
            (the other factors' sub-token sequences are fixed within a configuration); BOS dropped; activations
            mean-centred per position within each configuration; one PCA of the pooled rows. n95 pooled, n95 within a
            configuration (median over configurations), and the top 2 PCs as the factor's subspace. R^2: affine map from
            the evaluation-set activations projected onto those 2 PCs to the factor's belief, held out (Fig. 14d).
The evaluation set is 8192 sequences of 7 tokens from the run's own process (eq33: Eq. 33 at the run's eps; repo: the
published channel), sampled once with a fixed seed. Factor beliefs: the exact posterior's marginals (eq33) or the
per-factor beliefs (repo, where they are exact). Theory curves: PCA of the same rows of the exact beliefs, with the factor
marginals concatenated ("factored", direct sum) and the exact joint belief ("joint", tensor product). For eq33 at eps > 0
these are the eps-dependent beliefs, not the eps-independent ones behind the paper's dashed lines.
The process (its factors, vocabulary and BOS token) is read from the run's saved Hydra config: one row of scatter
panels per factor, Mess3 factors in their simplex, Bloch Walk factors in their disc.

Outputs in RUN: geometry.npz (everything computed), geometry.png (last checkpoint), geometry.gif (a frame per checkpoint).
With --grid: cev_grid.png and cev_grid.gif in the runs' common folder (one frame per checkpoint, every run on the same
step; the runs must share their checkpoint steps).
"""

import argparse
import os
import re

import numpy as np
import torch

import analyze as A

DEV = "cuda"
LAYER = "blocks.3.hook_resid_post"
N_EVAL, L = 8192, 7
N_CONF, N_REP = 10, 200
N_PLOT = 3000
RIDGE = 1e-8
COLORS = ["#2c0594", "#8b0aa5", "#db5c68", "#f48849", "#f0c929"]


def factor_colours(nf):
    """COLORS for up to 5 factors; for more (4Me3Bl), nf evenly spaced colours of the same colormap (plasma)."""
    if nf <= len(COLORS):
        return COLORS
    from matplotlib import cm, colors
    return [colors.to_hex(c) for c in cm.plasma(np.linspace(0.05, 0.9, nf))]
THEORY = "#d1495b"
OLD_TYPES = ["hmm"] * 3 + ["ghmm"] * 2  # geometry.npz files written before the process was saved in them are 3Me2Bl
OUT_NPZ, OUT_PNG, OUT_GIF = "geometry.npz", "geometry.png", "geometry.gif"
GRID_PNG, GRID_GIF = "cev_grid.png", "cev_grid.gif"


# ------------------------------------------------------------------------------------------------------------ compute
def run_info(run):
    txt = open(os.path.join(run, ".hydra", "config.yaml"), encoding="utf-8").read()
    eps = float(re.search(r"noise_epsilon:\s*([-+0-9.eE]+)", txt).group(1))
    return eps, ("eq33" if "build_eq33_process_from_spec" in txt else "repo")


def beliefs(th, data, x, eps):
    """Factor beliefs [n, L, sum d] (the factor states concatenated: 15 for 3Me2Bl, 9 for 3Me) and joint beliefs
    [n, L, prod d] (243 or 27) after 1..L tokens."""
    n = len(x)
    onej = th.kron([o[None] for o in th.one])[0]
    st = [i.expand(n, -1) for i in th.init]
    J = th.kron(st)
    fac, jnt = [], []
    for l in range(x.shape[1]):
        ids = th.decode(x[:, l])
        if data == "repo":
            st = th.step_factor(st, ids)
            m, J = st, th.kron(st)
        else:
            new = th.eq33_update(J, th.ops(ids), eps)
            J = new / (new @ onej)[:, None]
            m = th.marginals(J)
        fac.append(torch.cat(m, 1))
        jnt.append(J)
    return torch.stack(fac, 1), torch.stack(jnt, 1)


def sample_factor(th, n, b, length, gen):
    """Clean sub-token sequences [b, length] of factor n alone."""
    st, out = th.init[n].expand(b, -1), []
    for _ in range(length):
        z = torch.multinomial((st @ th.out[n]).clamp_min(0), 1, generator=gen)[:, 0]
        s = torch.einsum("bi,bij->bj", st, th.T[n][z])
        st = s / (s @ th.one[n])[:, None]
        out.append(z)
    return torch.stack(out, 1)


def vary_one_inputs(th, f):
    """Tokens [N_CONF, N_REP, L] in which only factor f's clean sub-token sequence varies within a configuration."""
    xs = []
    for c in range(N_CONF):
        gen = torch.Generator(device=DEV).manual_seed(10_000 + 100 * f + c)
        subs = [sample_factor(th, n, N_REP, L, gen) if n == f else sample_factor(th, n, 1, L, gen).expand(N_REP, -1)
                for n in range(th.n)]
        xs.append(th.encode(subs))
    return torch.stack(xs)


def activations(model, x, bos):
    """Residual stream [n, L, d] after 1..L tokens (BOS position dropped)."""
    inp = torch.cat([torch.full((len(x), 1), bos, device=DEV), x], 1)
    out = []
    with torch.no_grad():
        for c in inp.split(4096):
            _, cache = model.run_with_cache(c, names_filter=LAYER)
            out.append(cache[LAYER][:, 1:].double())
    return torch.cat(out)


def eig(X, centred=False):
    """Eigenvalues (descending) and eigenvectors of the covariance of the rows of X."""
    if not centred:
        X = X - X.mean(0)
    ev, V = torch.linalg.eigh(X.T @ X / len(X))
    return ev.flip(0).clamp_min(0), V.flip(1)


def n95(ev):
    ev = torch.as_tensor(ev)
    return int((ev.cumsum(0) / ev.sum() < 0.95).sum()) + 1


def fit_affine(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    Xc = X - mx
    G = Xc.T @ Xc
    W = torch.linalg.solve(G + RIDGE * G.diagonal().mean() * torch.eye(len(G), device=G.device, dtype=G.dtype), Xc.T @ (Y - my))
    return W, my - mx @ W


def r2(Y, Yh):
    return float(1 - ((Y - Yh) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def vary_centre(a):
    """Mean-centre [N_CONF, N_REP, L, k] per position within each configuration."""
    return a - a.mean(1, keepdim=True)


def compute(run, steps=None):
    eps, data = run_info(run)
    th = A.Theory.of_runs(DEV, run)
    model = A.build_model(DEV, th.NV)
    act = lambda x: activations(model, x, th.NV)  # BOS = token NV
    sl = th.slices
    ck = os.path.join(run, "checkpoints")
    all_steps = sorted(int(s) for s in os.listdir(ck) if s.isdigit())
    steps = all_steps if steps is None else [s for s in all_steps if s in steps]

    gen = torch.Generator(device=DEV).manual_seed(2026)
    x = th.sample(data, N_EVAL, L, eps, gen)
    F, J = beliefs(th, data, x, eps)
    perm = torch.randperm(N_EVAL, generator=gen, device=DEV)
    tr, te = perm[: int(0.8 * N_EVAL)], perm[int(0.8 * N_EVAL):]
    Ftr, Fte = F[tr].flatten(0, 1), F[te].flatten(0, 1)
    plot = torch.randperm(len(Fte), generator=gen, device=DEV)[:N_PLOT]
    th_fac, _ = eig(F.flatten(0, 1))
    th_joint, _ = eig(J.flatten(0, 1))

    xv = [vary_one_inputs(th, f) for f in range(th.n)]
    tv_fac, tv_joint = [], []
    for f in range(th.n):
        Fv, Jv = beliefs(th, data, xv[f].flatten(0, 1), eps)
        tv_fac.append(n95(eig(vary_centre(Fv.reshape(N_CONF, N_REP, L, -1)).flatten(0, 2), True)[0]))
        tv_joint.append(n95(eig(vary_centre(Jv.reshape(N_CONF, N_REP, L, -1)).flatten(0, 2), True)[0]))

    keys = ("eig", "probe_r2", "probe_pred", "vary_n95", "vary_within", "vary_r2", "vary_pred")
    res = {k: [] for k in keys}
    for s in steps:
        model.load_state_dict(torch.load(os.path.join(ck, str(s), "model.pt"), map_location=DEV, weights_only=True))
        a = act(x)
        ev, _ = eig(a.flatten(0, 1))
        atr, ate = a[tr].flatten(0, 1), a[te].flatten(0, 1)
        W, b = fit_affine(atr, Ftr)
        pred = ate @ W + b
        res["eig"].append(ev.cpu().numpy())
        res["probe_r2"].append([r2(Fte[:, sl[f]], pred[:, sl[f]]) for f in range(th.n)])
        res["probe_pred"].append(pred[plot].cpu().numpy().astype(np.float16))
        vn, vw, vr, vp = [], [], [], []
        for f in range(th.n):
            av = vary_centre(act(xv[f].flatten(0, 1)).reshape(N_CONF, N_REP, L, -1))
            evv, V = eig(av.flatten(0, 2), True)
            vn.append(n95(evv))
            vw.append(float(np.median([n95(eig(av[c].flatten(0, 1), True)[0]) for c in range(N_CONF)])))
            P2 = V[:, :2]
            W2, b2 = fit_affine(atr @ P2, Ftr[:, sl[f]])
            p2 = ate @ P2 @ W2 + b2
            vr.append(r2(Fte[:, sl[f]], p2))
            vp.append(p2[plot].cpu().numpy().astype(np.float16))
        res["vary_n95"].append(vn), res["vary_within"].append(vw), res["vary_r2"].append(vr), res["vary_pred"].append(vp)
        print(f"{run} step {s:6d}: n95={n95(ev):3d}  probe R2 " + " ".join(f"{v:.3f}" for v in res["probe_r2"][-1])
              + "  vary-one n95 " + " ".join(map(str, vn)) + "  vary-one R2 " + " ".join(f"{v:.2f}" for v in vr), flush=True)

    out = {k: np.asarray(v) for k, v in res.items()}
    out.update(steps=np.asarray(steps), eps=eps, data=data, process=th.name, types=np.asarray(th.types), true_plot=Fte[plot].cpu().numpy(),
               theory_factored=th_fac.cpu().numpy(), theory_joint=th_joint.cpu().numpy(),
               theory_vary_factored_n95=np.asarray(tv_fac), theory_vary_joint_n95=np.asarray(tv_joint))
    np.savez_compressed(os.path.join(run, OUT_NPZ), **out)
    return out


# --------------------------------------------------------------------------------------------------------------- draw
def types_of(d):
    """Component type of every factor (hmm: Mess3, ghmm: Bloch Walk) of a geometry.npz."""
    return [str(t) for t in d["types"]] if "types" in d else OLD_TYPES


def xy(b, kind):
    """2D drawing coordinates of factor beliefs b [..., 3]: Mess3 (hmm) in its simplex, Bloch Walk (ghmm) as the disc (a, b) / 3."""
    b = np.asarray(b, dtype=np.float64)
    if kind == "hmm":
        return np.stack([b[..., 1] + 0.5 * b[..., 2], np.sqrt(3) / 2 * b[..., 2]], -1)
    return b[..., 1:3]


def cev(ev):
    ev = np.clip(np.asarray(ev, dtype=np.float64), 0, None)
    return np.concatenate([[0], np.cumsum(ev) / ev.sum()])


def step_x(steps):
    """Training steps for log axes (step 0 drawn at 0.5)."""
    return np.where(steps == 0, 0.5, steps).astype(float)


def step_colours(steps):
    from matplotlib import cm, colors as mcolors
    xs = step_x(steps)
    return mcolors.LogNorm(vmin=max(xs.min(), 0.5), vmax=xs.max()), cm.viridis_r


def draw_cev(ax, d, i, norm, cmap, fontsize=9):
    """CEV curves of checkpoints 0..i (i in bold, colour = log step), with the exact factored and joint beliefs dashed."""
    xs = step_x(d["steps"])
    for j in range(i + 1):
        c = cev(d["eig"][j])
        ax.plot(np.arange(len(c)), c, color=cmap(norm(xs[j])), lw=2.4 if j == i else 0.9, zorder=3 if j == i else 2)
    for name, ev in (("Factored", d["theory_factored"]), ("Joint", d["theory_joint"])):
        c = cev(ev)
        ax.plot(np.arange(len(c)), c, "--", color=THEORY, lw=1.4)
        k = n95(torch.as_tensor(ev))
        xmax = cev_xmax(d)
        at = k + 1.5 if name == "Factored" else 0.72 * xmax
        ax.text(at, c[min(int(at), len(c) - 1)] - 0.09, f"{name} ({k})", color=THEORY, fontsize=fontsize)
    ax.set_xlim(0, cev_xmax(d)), ax.set_ylim(0, 1.02)


def cev_xmax(d):
    """Dimensions shown on a CEV axis: 64, or fewer if the joint belief has fewer dimensions (27 for 3Me -> 32)."""
    return min(64, len(d["theory_joint"]) + 5)


def draw(d, run, i, fig=None, label=None):
    """One frame: checkpoint index i (everything up to it on the training-step axes)."""
    import matplotlib.pyplot as plt
    from matplotlib import cm

    steps = d["steps"]
    xs = step_x(steps)
    types = types_of(d)
    nf = len(types)
    colours = factor_colours(nf)
    if fig is None:
        fig = plt.figure(figsize=(17, 2 * max(5, nf)))  # 10 inches high for up to 5 factor rows
    fig.clf()
    gs = fig.add_gridspec(nf, 6, width_ratios=[0.25, 1, 1, 1, 0.12, 4.2], hspace=0.35, wspace=0.08, left=0.02, right=0.98, top=0.9, bottom=0.07)
    true = d["true_plot"]
    for f in range(nf):  # every factor's belief is a 3-vector (Mess3 and Bloch Walk alike), so factor f is columns 3f..3f+2
        t = xy(true[:, 3 * f:3 * f + 3], types[f])
        lo, hi = t.min(0), t.max(0)
        pad = 0.15 * (hi - lo)
        fig.add_subplot(gs[f, 0]).axis("off")
        fig.axes[-1].text(0.5, 0.5, f"$F_{f}$", fontsize=14, ha="center", va="center")
        for col, (pts, note) in enumerate((
                (t, None),
                (xy(d["probe_pred"][i][:, 3 * f:3 * f + 3], types[f]), f"held-out R² {d['probe_r2'][i][f]:.3f}"),
                (xy(d["vary_pred"][i][f], types[f]), f"R² {d['vary_r2'][i][f]:.3f}, vary-one n95 {int(d['vary_n95'][i][f])}"))):
            ax = fig.add_subplot(gs[f, col + 1])
            ax.scatter(pts[:, 0], pts[:, 1], s=0.4, c=colours[f], alpha=0.6, linewidths=0, rasterized=True)
            ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]), ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
            ax.set_aspect("equal"), ax.axis("off")
            if note:
                ax.text(0.5, -0.06, note, transform=ax.transAxes, ha="center", va="top", fontsize=8, color="0.35")
            if f == 0:
                ax.set_title(("Theory", f"Activations\n(step {steps[i]:,})", "2 vary-one PCs\n(App. H.1.1)")[col], fontsize=11)

    right = gs[:, 5].subgridspec(3, 2, height_ratios=[1.15, 1, 1], hspace=0.55, wspace=0.3)
    norm, cmap = step_colours(steps)
    # (b) CEV
    ax = fig.add_subplot(right[0, :])
    draw_cev(ax, d, i, norm, cmap)
    ax.set_xlabel("Dimension"), ax.set_ylabel("Cumulative variance")
    ax.set_title("(b) CEV of the residual stream (after the last block)", loc="left", fontsize=11)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = ax.inset_axes([0.55, 0.12, 0.42, 0.05])
    fig.colorbar(sm, cax=cax, orientation="horizontal")
    cax.set_title("Training step", fontsize=8)
    cax.tick_params(labelsize=7)
    # (c) n95 over training
    ax = fig.add_subplot(right[1, :])
    n = [n95(torch.as_tensor(e)) for e in d["eig"]]
    ax.plot(xs, n, color="0.85", lw=1)
    ax.plot(xs[: i + 1], n[: i + 1], "-o", color="#1d4e89", ms=3, lw=1.6)
    ax.plot(xs[i], n[i], "o", color="#1d4e89", ms=8)
    for name, ev in (("Factored", d["theory_factored"]), ("Joint", d["theory_joint"])):
        k = n95(torch.as_tensor(ev))
        ax.axhline(k, ls="--", color=THEORY, lw=1.2)
        ax.text(xs.min(), k + 2, f"{name} ({k})", color=THEORY, fontsize=9)
    ax.set_xscale("log"), ax.set_ylim(0, max(max(n), n95(torch.as_tensor(d["theory_joint"]))) * 1.12)
    ax.set_xlabel("Training step"), ax.set_ylabel("Dimensions for 95%")
    ax.set_title(f"(c) effective dimension over training: n95 = {n[i]}", loc="left", fontsize=11)
    # (d) vary-one n95, (e) vary-one R2
    for col, (key, title) in enumerate((("vary_n95", "(d) vary-one n95 per factor"), ("vary_r2", "(e) vary-one R² per factor (2 PCs)"))):
        ax = fig.add_subplot(right[2, col])
        for f in range(nf):
            y = d[key][:, f]
            ax.plot(xs, y, color=colours[f], lw=0.6, alpha=0.25)
            ax.plot(xs[: i + 1], y[: i + 1], "-o", color=colours[f], ms=2.5, lw=1.4, label=f"$F_{f}$")
            if key == "vary_n95":
                ax.plot(xs[: i + 1], d["vary_within"][: i + 1, f], "--", color=colours[f], lw=1)
        if key == "vary_n95":
            ax.set_yscale("log"), ax.set_yticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
            ax.axhline(np.median(d["theory_vary_factored_n95"]), ls="--", color=THEORY, lw=1.1)
            ax.text(xs.max(), np.median(d["theory_vary_factored_n95"]) * 1.12, "theory (factor beliefs)", color=THEORY,
                    fontsize=7, ha="right")
            ax.plot([], [], "k-", lw=1.2, label="pooled"), ax.plot([], [], "k--", lw=1, label="within one (median)")
            ax.set_ylabel("Dimensions for 95%"), ax.set_ylim(1.5, 150)
        else:
            ax.set_ylim(-0.02, 1.02), ax.set_ylabel("R² from 2 PCs")
        ax.legend(fontsize=6.5, ncol=3 if key == "vary_n95" else 1, loc="lower left" if key == "vary_n95" else "upper left",
                  frameon=False, columnspacing=0.8, handlelength=1.6)
        ax.set_xscale("log"), ax.set_xlabel("Training step")
        ax.set_title(title, loc="left", fontsize=11)
    fig.suptitle(f"{label or run}: process {process_of(d)}, {d['data']} data, eps = {float(d['eps']):g}", fontsize=13)
    return fig


def process_of(d):
    return str(d["process"]) if "process" in d else "3Me2Bl"


def render(run, label=None, gif=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    z = np.load(os.path.join(run, OUT_NPZ))
    d = {k: z[k] for k in z.files}
    fig = draw(d, run, len(d["steps"]) - 1, label=label)
    fig.savefig(os.path.join(run, OUT_PNG), dpi=110)
    if gif:
        frames = []
        for i in range(len(d["steps"])):
            draw(d, run, i, fig=fig, label=label)
            fig.set_dpi(72)
            fig.canvas.draw()
            frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).quantize(colors=192, method=Image.Quantize.MEDIANCUT))
        durations = [160] * (len(frames) - 1) + [2500]
        frames[0].save(os.path.join(run, OUT_GIF), save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    plt.close(fig)


def draw_grid(ds, i, fig, label):
    """One frame of the CEV grid: every run's panel at checkpoint index i, on one step colour scale."""
    import matplotlib.pyplot as plt

    steps = ds[0]["steps"]
    norm, cmap = step_colours(steps)
    ncols = min(len(ds), 4 if len(ds) > 9 else 3)
    nr = -(-len(ds) // ncols)
    fig.clf()
    gs = fig.add_gridspec(nr, ncols, hspace=0.42, wspace=0.12, left=0.06, right=0.98, top=1 - 0.75 / fig.get_figheight(),
                          bottom=1.2 / fig.get_figheight())
    for k, d in enumerate(ds):
        ax = fig.add_subplot(gs[k // ncols, k % ncols])
        draw_cev(ax, d, i, norm, cmap, fontsize=8)
        ax.set_title(f"ε = {float(d['eps']):g}:  n95 {n95(torch.as_tensor(d['eig'][i]))}", fontsize=10, loc="left")
        if k % ncols == 0:
            ax.set_ylabel("Cumulative variance")
        else:
            ax.tick_params(labelleft=False)
        if k + ncols >= len(ds):
            ax.set_xlabel("Dimension")
        else:
            ax.tick_params(labelbottom=False)
    H = fig.get_figheight()
    cax = fig.add_axes([0.3, 0.35 / H, 0.4, 0.12 / H])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cax.axvline(step_x(steps)[i], color=THEORY, lw=2.5)
    cax.set_title("Training step (same scale in every panel)", fontsize=9)
    fig.suptitle(f"CEV of the residual stream over training, process {process_of(ds[0])}, {label}   step {steps[i]:,}\n"
                 "dashed: exact ε-dependent factored (marginals, concatenated) and joint beliefs", fontsize=11, y=1 - 0.12 / H)


def render_grid(runs, gif=True):
    """Fig. 12 analogue: the CEV panel of every run, from their geometry.npz, into the runs' common folder."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    ds = []
    for run in runs:
        z = np.load(os.path.join(run, OUT_NPZ))
        ds.append({k: z[k] for k in z.files})
    ds.sort(key=lambda d: float(d["eps"]))
    steps = ds[0]["steps"]
    assert all(np.array_equal(d["steps"], steps) for d in ds), "the grid needs runs with the same checkpoints"
    folder = os.path.commonpath(runs) if len(runs) > 1 else os.path.dirname(runs[0])
    label = run_label(folder)
    ncols = min(len(ds), 4 if len(ds) > 9 else 3)
    fig = plt.figure(figsize=(4.4 * ncols, 3.3 * -(-len(ds) // ncols) + 1.95))
    draw_grid(ds, len(steps) - 1, fig, label)
    fig.savefig(os.path.join(folder, GRID_PNG), dpi=110)
    if gif:
        frames = []
        for i in range(len(steps)):
            draw_grid(ds, i, fig, label)
            fig.set_dpi(72)
            fig.canvas.draw()
            frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).quantize(colors=128, method=Image.Quantize.MEDIANCUT))
        durations = [160] * (len(frames) - 1) + [2500]
        frames[0].save(os.path.join(folder, GRID_GIF), save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    plt.close(fig)
    print(f"wrote {os.path.join(folder, GRID_PNG)}" + ("" if not gif else f" and {GRID_GIF}"), flush=True)


def run_label(path):
    """The path below <process>/runs/, for titles."""
    parts = path.replace(os.sep, "/").split("/")
    return "/".join(parts[parts.index("runs") + 1:] if "runs" in parts else parts[-2:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--steps", nargs="+", type=int)
    ap.add_argument("--plot", action="store_true", help="redraw from RUN/geometry.npz; no computation")
    ap.add_argument("--grid", action="store_true", help=f"only draw the CEV grid of the given runs from their geometry.npz "
                                                        f"(Fig. 12 analogue), into their common folder: {GRID_PNG}, {GRID_GIF}")
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()
    runs = [os.path.abspath(r) for r in args.runs]
    if args.grid:
        render_grid(runs, gif=not args.no_gif)
        return
    for run in runs:
        if not args.plot:
            compute(run, args.steps)
        render(run, label=run_label(run), gif=not args.no_gif)
        print(f"wrote {os.path.join(run, OUT_PNG)}" + ("" if args.no_gif else f" and {OUT_GIF}"), flush=True)


if __name__ == "__main__":
    main()
