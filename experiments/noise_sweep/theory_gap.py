"""How far apart are the exact joint belief and the product of its marginals (Eq. 33 data), as a function of epsilon?

    python theory_gap.py --process 3Me2Bl [--n 20000]   # compute (GPU) -> 3Me2Bl/results/theory_gap.json
    python theory_gap.py --process 3Me2Bl --plot        # figure from the saved results -> 3Me2Bl/results/theory_gap.png

No network is involved. For each epsilon, sample noisy sequences, run the exact filter, and at positions 1..7 compute
  belief_tc    S(joint || product of its marginals): relative entropy (paper Eq. 14-16), quantum for the Bloch factors. nats
  belief_info  S(joint || prior) = tc + sum_i S(marginal_i || prior_i): everything the observer knows. nats
  belief_td    trace distance between the two beliefs (0 = identical, 1 = perfectly distinguishable)
  out_gap      KL(next-token joint || next-token from product of marginals): what the loss pays for the correction
  out_info     KL(next-token joint || uniform): everything the loss pays for
  out_local    KL(next-token joint || next-token from independent local filters), a recursion that needs no joint state
A joint state of the Mess3 factors (classical, C states) and k Bloch Walk factors (qubits) is read as C classical blocks
of 2^k x 2^k density matrices; with no Bloch factors (3Me) every block is one probability and all quantities are classical.
"""
import argparse
import json
import math
import os

import torch

import analyze as A

EPS = [0.0, 0.001, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 1.0]
CH, LEN = 1000, 7
D = "cuda"
BASIS = None  # Pauli basis (I, X, Z), set in compute()


def out_path(process):
    return os.path.join(A.HERE, process, "results", "theory_gap.json")


def kinds(th):
    """Indices of the classical (hmm: Mess3) and quantum (ghmm: Bloch Walk) factors; the classical ones must come first."""
    cl = [k for k, t in enumerate(th.types) if t == "hmm"]
    qu = [k for k, t in enumerate(th.types) if t == "ghmm"]
    assert cl + qu == list(range(th.n)), "the classical factors must come before the Bloch factors"
    return cl, qu


def blocks(th, joint, cb):
    """[B, ND] -> [B, C, 2^k, 2^k]: C classical blocks of real density matrices over the k Bloch factors (traces sum to 1)."""
    cl, qu = kinds(th)
    C, k = math.prod(th.d[i] for i in cl), len(qu)
    t = joint.reshape(-1, C, *[3] * k) * cb ** k
    if k == 0:
        return t.reshape(-1, C, 1, 1)
    s, r, c = "ghij"[:k], "mnop"[:k], "qrst"[:k]  # Bloch coordinates, row and column qubit indices
    eq = "bK" + s + "," + ",".join(s[j] + r[j] + c[j] for j in range(k)) + "->bK" + r + c
    return (torch.einsum(eq, t, *[BASIS] * k) / 2 ** k).reshape(-1, C, 2 ** k, 2 ** k)


def sent(ev):
    ev = ev.clamp_min(1e-300)
    return -(ev * ev.log()).flatten(1).sum(1)


def rho1(m, cb):
    return torch.einsum("bi,iac->bac", m * cb, BASIS) / 2


def compute(th, n_total):
    global BASIS
    I2 = torch.eye(2, dtype=torch.float64, device=D)
    X = torch.tensor([[0, 1], [1, 0]], dtype=torch.float64, device=D)
    Z = torch.tensor([[1, 0], [0, -1]], dtype=torch.float64, device=D)
    BASIS = torch.stack([I2, X, Z])  # Bloch Walk states are (c, c x, c z), read as (I + x X + z Z)/2
    cl, qu = kinds(th)
    onej = th.kron([o[None] for o in th.one])[0]
    cb = float(th.one[qu[0]][0]) if qu else 1.0  # normalised Bloch states have s@one=1, so s[0]=1/one[0]
    # checks on the Bloch reading: one-vector on the first coordinate only; initial state = maximally mixed
    print(f"process {th.name}:", "one:", [o.tolist() for o in th.one], "init:", [i.tolist() for i in th.init])
    # belief_info uses S(rho || prior) = log(dim) - S(rho), so the prior must be uniform x maximally mixed
    assert all(torch.allclose(th.init[k], torch.full_like(th.init[k], 1 / th.d[k])) for k in cl)
    assert all(torch.allclose(th.init[k] * cb, torch.tensor([1.0, 0, 0], dtype=th.init[k].dtype, device=D)) for k in qu)
    log_dim = math.log(math.prod(th.d[k] for k in cl) * 2 ** len(qu))
    for n in qu:
        for v in range(4):
            o = th.out[n][:, v] / cb  # POVM element in (1, x, z) coordinates
            print("  factor", n, "symbol", v, "positive on all qubit states:", bool(o[0] + 1e-12 >= o[1:].norm()))
    print("stationary:", [float((i @ m - i).abs().max()) for i, m in zip(th.init, th.net)], flush=True)
    res = {}
    for eps in EPS:
        gen = torch.Generator(device=D).manual_seed(2024)
        blur = lambda p: A.blur(p, eps)
        nz = lambda p: p / p.sum(-1, keepdim=True)
        acc, mn = {}, 1.0
        for _ in range(n_total // CH):
            x = th.sample("eq33", CH, LEN, eps, gen)
            joint = th.kron([i.expand(CH, -1) for i in th.init])
            loc = [i.expand(CH, -1) for i in th.init]
            rows = {k: [] for k in ("belief_tc", "belief_info", "belief_td", "out_gap", "out_info", "out_local")}
            for l in range(LEN):
                ids = th.decode(x[:, l])
                Tk = th.ops(ids)
                new = th.eq33_update(joint, Tk, eps)
                joint = new / (new @ onej)[:, None]
                loc = th.local_update(loc, Tk, eps)
                ms = th.marginals(joint)
                rj = blocks(th, joint, cb)
                ej = torch.linalg.eigvalsh(rj)
                mn = min(mn, float(ej.min()))
                Sj = sent(ej)
                Sm = sum(sent(ms[k][:, None].clamp_min(0)) for k in cl) + sum(sent(torch.linalg.eigvalsh(rho1(ms[k], cb))) for k in qu)
                # S(rho||prior): the prior is uniform over the Mess3 states times maximally mixed qubits, so it is log(dim) - S(rho)
                td = 0.5 * torch.linalg.eigvalsh(rj - blocks(th, th.kron(ms), cb)).abs().flatten(1).sum(1)
                pj, pf, pl = (nz(blur(q)) for q in (th.joint_out(joint), th.product_out(ms), th.product_out(loc)))
                for k, v in (("belief_tc", Sm - Sj), ("belief_info", log_dim - Sj), ("belief_td", td),
                             ("out_gap", A.kl(pj, pf)), ("out_info", A.kl(pj, torch.full_like(pj, 1 / th.NV))), ("out_local", A.kl(pj, pl))):
                    rows[k].append(v)
            for k, v in rows.items():
                acc.setdefault(k, []).append(torch.stack(v, 1))
        r = {"min_eig": mn}
        for k, v in acc.items():
            v = torch.cat(v)
            r[k] = float(v.mean())
            r[k + "_se"] = float(v.mean(1).std() / math.sqrt(len(v)))
            r[k + "_pos"] = v.mean(0).tolist()
        res[str(eps)] = r
        print(f"eps={eps:<5} " + "  ".join(f"{k}={r[k]:.4g}±{r[k + '_se']:.1g}" for k in acc) + f"  tc/info={r['belief_tc'] / max(r['belief_info'], 1e-300):.4f}  gap/info={r['out_gap'] / max(r['out_info'], 1e-300):.4f} min_eig={mn:.1e}", flush=True)
    out = out_path(th.name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"))
    print("wrote", out)


def plot(process):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
                         "lines.linewidth": 2, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left"})
    OUT = out_path(process)
    R = json.load(open(OUT))
    e = sorted(float(k) for k in R)
    g = lambda k: [R[str(x)][k] for x in e]
    inside = [x for x in e if 0 < x < 1]
    gi = lambda k: [R[str(x)][k] for x in inside]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].plot(e, g("belief_tc"), color=BLUE)
    ax[0].set(title="Beliefs: how correlated is the joint?", ylabel="joint vs product of marginals (nats)")
    ax[1].plot(inside, gi("out_info"), color=BLUE)
    ax[1].plot(inside, gi("out_gap"), color=ORANGE)
    ax[1].set_yscale("log")
    ax[1].set_ylim(1e-12, 2)
    ax[1].annotate("all learnable (joint vs uniform)", (0.02, R["0.02"]["out_info"]), xytext=(8, 2), textcoords="offset points", fontsize=8)
    ax[1].annotate("joint vs factored prediction", (0.5, R["0.5"]["out_gap"]), xytext=(-95, -20), textcoords="offset points", fontsize=8)
    ax[1].set(title="Next-token predictions", ylabel="KL per token (nats, log scale)")
    ax[2].plot(inside, [100 * a / b for a, b in zip(gi("belief_tc"), gi("belief_info"))], color=BLUE)
    ax[2].plot(inside, [100 * a / b for a, b in zip(gi("out_gap"), gi("out_info"))], color=ORANGE)
    ax[2].annotate("belief: % of all it knows", (0.75, 100 * R["0.75"]["belief_tc"] / R["0.75"]["belief_info"]), xytext=(-165, 4), textcoords="offset points", fontsize=8)
    ax[2].annotate("prediction: % of all learnable", (0.75, 100 * R["0.75"]["out_gap"] / R["0.75"]["out_info"]), xytext=(-95, 12), textcoords="offset points", fontsize=8)
    ax[2].set(title="Share that only the joint has", ylabel="percent")
    for a in ax:
        a.set_xlabel("ε")
        a.set_xlim(0, 1)
    for a in (ax[0], ax[2]):
        a.set_ylim(0)
    ax[0].text(0.35, 0.04, "0 = exactly factored", transform=ax[0].transAxes, fontsize=8, color=MUTED, va="bottom")
    fig.suptitle(f"Joint vs product of its marginals, process {process} (exact, no network)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    png = OUT[:-len(".json")] + ".png"
    fig.savefig(png, dpi=150)
    print("wrote", png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--process", choices=sorted(A.PROCESSES), required=True)
    ap.add_argument("--n", type=int, default=20000, help="sequences per eps")
    ap.add_argument("--plot", action="store_true", help="draw the figure from the saved results; no computation")
    args = ap.parse_args()
    plot(args.process) if args.plot else compute(A.Theory(D, name=args.process), args.n)
