"""Is the model's belief state the factored one or the joint one?  (Eq. 33 data, every checkpoint, eps 0.5-0.9)

Only the CONTENT of the belief is measured, not how it is stored. The belief is read from the model's next-token
distribution, with no probe: the clean next-token distribution is A b, with A = kron of the five per-factor
state->subtoken maps (each rank 3, so A is injective on the 243-dim joint state space), and the Eq. 33 channel
p = keep A b + spread (analyze.channel) is invertible for keep != 0. Two beliefs are equal iff their predictions are equal, so
comparing predictions compares belief states.

Why raw KL / cosine cannot decide it: the factored and joint predictions differ by KL ~1e-4 nats at eps=0.5 and
~5e-7 at eps=0.9, while a trained model is 2e-4 to 8e-4 nats from BOTH, so KL(j||m) and KL(f||m) agree to 3-4 digits
and cos(m, f) ~ cos(m, j) ~ 1. Both are still reported (kl_j_m, kl_f_m, kl_j_f).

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
Control: the network trained on pure noise (eps = 1.0), evaluated on the same data, is the floor for s and b.
Standard errors: jackknife over chunks of sequences. Results: results/belief_match.json.
"""

import itertools
import json
import os
import sys

import torch

import analyze as A

EPS = ["0.5", "0.6", "0.7", "0.8", "0.9"]
OUT = os.path.join(A.HERE, "results", "belief_match.json")
SHAPE = (3, 3, 3, 4, 4)
SUBSETS = [(k,) for k in range(5)] + list(itertools.combinations(range(5), 2))


def subtoken_preds(p, eps):
    """Per-factor clean sub-token predictions implied by a noisy prediction p [..., 432]."""
    keep, _ = A.channel(eps)
    t = p.reshape(*p.shape[:-1], *SHAPE)
    nd = t.dim()
    # each factor's observed sub-token marginal is keep * clean + (1 - keep) / V_k
    return [(t.sum([nd - 5 + j for j in range(5) if j != k]) - (1 - keep) / SHAPE[k]) / keep for k in range(5)]


def product_pred(qs, eps):
    keep, spread = A.channel(eps)
    out = None
    for q in qs:
        out = q if out is None else torch.einsum("...i,...j->...ij", out, q).flatten(-2)
    return keep * out + spread


class Refs:
    """Everything that depends only on the data: regressors, their Gram matrix, and the s denominator."""

    def __init__(self, pj, pf, eps):
        qs = subtoken_preds(pf, eps)
        cols = [pf.log()]
        for S in SUBSETS:
            cols.append(product_pred([q if k in S else torch.full_like(q, 1 / SHAPE[k]) for k, q in enumerate(qs)], eps).log())
        cols.append(pj.log() - pf.log())
        X = torch.stack(cols, -1)
        self.Xw = (X - (pj[..., None] * X).sum(-2, keepdim=True)) * pj[..., None]
        self.XtX = torch.einsum("blvi,blvj->ij", self.Xw, X)
        self.pj, self.pf, self.g = pj, pf, pf - 1 / A.NV
        self.s_den = float((self.g * self.g / pj).sum())
        self.kl_j_f = float((pj * (pj.log() - pf.log())).sum())
        self.n = pj.shape[0] * pj.shape[1]

    def sums(self, pm):
        lm = pm.clamp_min(1e-300).log()
        kl = lambda p: float((p * (p.log() - lm)).sum())
        return dict(XtX=self.XtX, Xty=torch.einsum("blvi,blv->i", self.Xw, lm), s_num=float(((pm - 1 / A.NV) * self.g / self.pj).sum()),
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
    gen = torch.Generator(device="cuda").manual_seed(5)
    temper = lambda p, t: (p.log() * t).softmax(-1)

    def uneven(p, eps, t):  # product belief, factor k learned to fraction t[k]
        return product_pred([(1 - t[k]) / SHAPE[k] + t[k] * q for k, q in enumerate(subtoken_preds(p, eps))], eps)

    for eps in (0.5, 0.7, 0.9):
        x = th.sample("eq33", 4000, 7, eps, gen)
        pj, pf = th.references("eq33", x, eps)
        u = torch.full_like(pj, 1 / A.NV)
        err = lambda p: (p.log() + 0.01 * torch.randn(p.shape, generator=gen, device="cuda", dtype=p.dtype)).softmax(-1)
        cands = {}
        for name, p in (("factored", pf), ("joint", pj)):
            cands.update({name: p, f"{name} tempered 0.05": temper(p, .05), f"{name} tempered 0.3": temper(p, .3),
                          f"{name} 0.3 mixed with uniform": .3 * p + .7 * u, f"{name} tempered 0.3 + error": err(temper(p, .3))})
        cands.update({"factored uneven (1,1,1,.3,.3)": uneven(pf, eps, [1, 1, 1, .3, .3]), "factored uneven (.9,.5,.2,.7,.05)": uneven(pf, eps, [.9, .5, .2, .7, .05]),
                      "factored uneven, tempered 0.4": temper(uneven(pf, eps, [1, 1, 1, .3, .3]), .4), "uniform": u})
        print(f"eps={eps}")
        for name, pm in cands.items():
            r = estimate([Refs(a, b, eps).sums(c) for c, a, b in zip(pm.split(500), pj.split(500), pf.split(500))])
            print(f"   {name:36s} s={r['s']:+.3f}  b={r['b']:+.4f}  position={r['position']:+.3f}+-{r['position_se']:.3f}")


def run_eps(th, e, model, n, ch):
    eps = float(e)
    sds = {}
    for which, run in (("own", f"eps_{e}"), ("ctl", "eps_1.0")):
        ck = os.path.join(A.HERE, "runs", "eq33", run, "checkpoints")
        for s in sorted(int(q) for q in os.listdir(ck)):
            sds[(which, s)] = torch.load(os.path.join(ck, str(s), "model.pt"), map_location="cuda", weights_only=True)
    acc = {k: [] for k in sds}
    gen = torch.Generator(device="cuda").manual_seed(777)
    for c0 in range(0, n, ch):
        x = th.sample("eq33", ch, 7, eps, gen)
        refs = Refs(*th.references("eq33", x, eps), eps)
        inp = torch.cat([torch.full((ch, 1), A.NV, device="cuda"), x], 1)
        with torch.no_grad():
            for k, sd in sds.items():
                model.load_state_dict(sd)
                p = model(inp)[:, 1:].double().softmax(-1)[..., :A.NV]
                acc[k].append(refs.sums(p / p.sum(-1, keepdim=True)))
        del refs
        print(f"  eps={e} sequences {c0 + ch}/{n}", flush=True)
    res = {"own": [], "ctl": []}
    for (which, s), chunks in sorted(acc.items()):
        res[which].append(dict(step=s, **estimate(chunks)))
    return res


if __name__ == "__main__":
    if os.name == "nt":  # keep Windows awake while it runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    th = A.Theory("cuda")
    if "--selftest" in sys.argv:
        selftest(th)
        raise SystemExit
    test = "--test" in sys.argv
    n, ch = (2000, 500) if test else (50_000, 2000)
    model = A.build_model("cuda")
    res = json.load(open(OUT)) if os.path.exists(OUT) and not test else {}
    for e in EPS[:1] if test else EPS:
        if e in res:
            print("have", e)
            continue
        res[e] = run_eps(th, e, model, n, ch)
        for r in res[e]["own"]:
            if r["step"] in (0, 100, 1000, 2000, 3000, 5000, 7000, 9999):
                print(f"  {e} step {r['step']:5d}  s={r['s']:+.4f}+-{r['s_se']:.4f}  b={r['b']:+.5f}+-{r['b_se']:.5f}  "
                      f"position={r['position']:+.3f}+-{r['position_se']:.3f}", flush=True)
        if not test:
            json.dump(res, open(OUT, "w"))
