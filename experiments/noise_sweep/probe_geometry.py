"""Representation geometry (not beliefs): does the last residual stream hold the direct-sum or the tensor-product of factor states?

Section 2.4 of the paper: a factored representation holds each factor's predictive vector in its own subspace
(direct sum, 10 dims); a joint representation holds the predictive vector of the product space (tensor product, 242 dims).
For a PRODUCT belief these two carry the same information, so no output-level comparison can tell them apart. The
distinguishing mark is whether products of different factors' centred states are LINEARLY readable from the activations
(tensor geometry) or not (direct-sum geometry). Held-out linear-probe R^2 (fit on half of the sequences):
  fac   : each factor's marginal state          -> high for both geometries
  inter : pairwise products of centred marginals -> ~0 for direct sum, high for tensor product
  corr  : pairwise joint-marginal minus product  -> the true cross-factor correlation (eq33 data only)
Calibrated on ideal representations of each kind, and on the untrained network.
"""

import math
import os
import sys

import torch

import analyze as A

N, CHUNK = 10000, 500


def targets(th, data, x, eps):
    """Marginals, pairwise products of centred marginals and correlation parts for contexts of 1..7 tokens."""
    b, L = x.shape
    onej = th.kron([o[None] for o in th.one])[0]
    joint = th.kron([i.expand(b, -1) for i in th.init])
    fac = [i.expand(b, -1) for i in th.init]
    mg, co = [], []
    for l in range(L):
        ids = th.decode(x[:, l])
        if data == "repo":
            fac = th.step_factor(fac, ids)
            m = fac
            joint = th.kron(fac)
        else:
            new = (1 - eps) * th.apply(joint, [th.T[n][ids[n]] for n in range(5)]) + (eps / A.NV) * th.apply(joint, th.net)
            joint = new / (new @ onej)[:, None]
            m = th.marginals(joint)
        mg.append(torch.stack(m, 1))
        s = joint.reshape(b, 3, 3, 3, 3, 3)
        pc = []
        for i in range(5):
            for k in range(i + 1, 5):
                r = s
                for q in reversed(range(5)):
                    if q not in (i, k):
                        r = torch.tensordot(r, th.one[q], dims=([q + 1], [0]))
                pc.append((r - torch.einsum("bi,bk->bik", m[i], m[k])).flatten(1))
        co.append(torch.cat(pc, 1))
    return torch.stack(mg, 1), torch.stack(co, 1)  # [b,L,5,3], [b,L,90]


def r2(X, Y, ntr):
    """Held-out R^2 of a linear probe, pooled over all output columns."""
    Xtr, Xte, Ytr, Yte = X[:ntr], X[ntr:], Y[:ntr], Y[ntr:]
    mu, my = Xtr.mean(0), Ytr.mean(0)
    C = (Xtr - mu).T @ (Xtr - mu)
    C += torch.eye(C.shape[0], device=C.device, dtype=C.dtype) * (1e-8 * C.diagonal().mean())
    W = torch.linalg.solve(C, (Xtr - mu).T @ (Ytr - my))
    res = (Yte - my - (Xte - mu) @ W).pow(2).sum()
    return float(1 - res / (Yte - Yte.mean(0)).pow(2).sum())


def run(th, data, eps, ckpts, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(77)
    x = th.sample(data, N, 7, eps, gen)
    mg, co = zip(*[targets(th, data, c, eps) for c in x.split(CHUNK)])
    mg, co = torch.cat(mg), torch.cat(co)  # [N,7,5,3]
    cen = mg - mg.mean((0, 1), keepdim=True)
    inter = torch.cat([torch.einsum("nli,nlk->nlik", cen[:, :, i], cen[:, :, k]).flatten(2)
                       for i in range(5) for k in range(i + 1, 5)], -1)
    flat = lambda t: t.reshape(N * 7, -1)
    fac, inter, co = flat(mg), flat(inter), flat(co)
    ntr = (N // 2) * 7
    ok = lambda t: float(t.var(0).sum()) > 1e-14
    def report(label, X):
        out = f"  {label:24s} fac R2={r2(X, fac, ntr):.3f}  inter R2={r2(X, inter, ntr):+.3f}"
        if data == "eq33" and ok(co):
            out += f"  corr R2={r2(X, co, ntr):+.3f}"
        print(out, flush=True)
    print(f"\n{data} eps={eps}  (inter/fac variance ratio {float(inter.var(0).sum() / fac.var(0).sum()):.4f})")
    # ideal representations, through a random 120-dim embedding, for calibration
    g = torch.Generator(device=device).manual_seed(1)
    ortho = lambda d: torch.linalg.qr(torch.randn(120, d, generator=g, device=device, dtype=torch.float64))[0].T
    report("ideal direct sum", flat(cen) @ ortho(15))
    J = torch.cat([torch.einsum("nla,nlb,nlc,nld,nle->nlabcde", *[mg[:, s:s + CHUNK, i] if False else mg[s:s + CHUNK, :, i] for i in range(5)]).flatten(2)
                   for s in range(0, N, CHUNK)]).reshape(N * 7, -1)
    J = J - J.mean(0)
    _, V = torch.linalg.eigh(J[:ntr].T @ J[:ntr])
    report("ideal tensor, top 120 PCs", J @ V[:, -120:])
    model = A.build_model(device)
    for s in ckpts:
        d = os.path.join(A.HERE, "runs", data, f"eps_{eps}", "checkpoints", str(s), "model.pt")
        model.load_state_dict(torch.load(d, map_location=device, weights_only=True))
        acts = []
        with torch.no_grad():
            for c in x.split(CHUNK):
                i = torch.cat([torch.full((len(c), 1), A.NV, device=device), c], 1)
                acts.append(model.run_with_cache(i, names_filter="blocks.3.hook_resid_post")[1]["blocks.3.hook_resid_post"][:, 1:].double().flatten(0, 1))
        report(f"network, step {s}", torch.cat(acts))


if __name__ == "__main__":
    th = A.Theory("cuda")
    for data in ("eq33", "repo"):
        for e in ("0.5", "0.7", "0.9"):
            run(th, data, float(e), [0, 1000, 5000, 9999])
