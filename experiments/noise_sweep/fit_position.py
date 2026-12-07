"""Separate "how much has the model learned" from "is it factored or joint" (corrected Eq. 33 data only).

The plain score in analyze.py mixes the two: a half-trained model on the joint path scores below 1, and a model that
has learned nothing scores below 0. Here the model's log-probabilities (centred per context, weighted by the exact
joint prediction) are regressed on two directions,
    log p_model ~ a * (log p_factored) + b * (log p_joint - log p_factored),
so a = how strongly the model follows the factored prediction, b = how much of the cross-factor correction it has.
A model that is a faint copy (temperature) of the joint prediction has a = b; of the factored one, b = 0. b/a is the
position, 0 = factored, 1 = joint.
"""

import json
import os

import numpy as np
import torch

import analyze as A


def moments(pm, pj, pf):
    c = lambda l: l - (pj * l).sum(-1, keepdim=True)
    y, u, d = c(pm.clamp_min(1e-300).log()), c(pf.log()), c(pj.log() - pf.log())
    s = lambda p, q: (pj * p * q).sum(-1).mean(1)
    return torch.stack([s(u, u), s(u, d), s(d, d), s(u, y), s(d, y)], 1)  # [B, 5]


def solve(m):
    uu, ud, dd, uy, dy = m.mean(0).tolist()
    det = uu * dd - ud * ud
    a, b = (uy * dd - dy * ud) / det, (dy * uu - uy * ud) / det
    return a, b


def fit(m, reps=200):
    a, b = solve(m)
    g = torch.Generator().manual_seed(0)
    bs = [solve(m[torch.randint(0, len(m), (len(m),), generator=g)]) for _ in range(reps)]
    return dict(a=a, b=b, ratio=b / a, a_se=float(np.std([x[0] for x in bs])), b_se=float(np.std([x[1] for x in bs])),
                ratio_se=float(np.std([x[1] / x[0] for x in bs])), uu=float(m.mean(0)[0]), dd=float(m.mean(0)[2]),
                corr_ud=float(m.mean(0)[1] / (m.mean(0)[0] * m.mean(0)[2]) ** 0.5))


def selftest(th):
    gen = torch.Generator(device="cuda").manual_seed(5)
    for eps in (0.5, 0.7, 0.8):
        x = th.sample("eq33", 2000, 7, eps, gen)
        pj, pf = th.references("eq33", x, eps)
        cold = lambda p, t: (p.log() * t).softmax(-1)
        for name, pm in (("joint", pj), ("factored", pf), ("half-strength joint", cold(pj, .5)), ("half-strength factored", cold(pf, .5)),
                         ("factored + noise", (pf.log() + 0.05 * torch.randn_like(pf)).softmax(-1))):
            f = fit(moments(pm, pj, pf).cpu(), reps=20)
            print(f"eps={eps} {name:24s} a={f['a']:.3f} b={f['b']:.3f} ratio={f['ratio']:.3f} +- {f['ratio_se']:.3f}  (corr of the two directions {f['corr_ud']:.2f})")


if __name__ == "__main__":
    th = A.Theory("cuda")
    selftest(th)
    out = {}
    n, chunk = 10000, 500
    for e in ("0.5", "0.6", "0.7", "0.8", "0.9"):
        gen = torch.Generator(device="cuda").manual_seed(2024)
        x = th.sample("eq33", n, 7, float(e), gen)
        refs = [tuple(r.cpu() for r in th.references("eq33", c, float(e))) for c in x.split(chunk)]
        inp = torch.cat([torch.full((n, 1), A.NV, device="cuda"), x], 1)
        model = A.build_model("cuda")
        ck = os.path.join(A.HERE, "runs", "eq33", f"eps_{e}", "checkpoints")
        steps = [s for s in sorted(int(s) for s in os.listdir(ck)) if s in (0, 100, 200, 300, 400, 500, 1000, 9999) or s % 1000 == 0]
        rows = []
        for s in steps:
            model.load_state_dict(torch.load(os.path.join(ck, str(s), "model.pt"), map_location="cuda", weights_only=True))
            ms = []
            with torch.no_grad():
                for c, (pj, pf) in zip(inp.split(chunk), refs):
                    p = model(c)[:, 1:].double().softmax(-1)[..., :A.NV]
                    ms.append(moments(p / p.sum(-1, keepdim=True), pj.to("cuda"), pf.to("cuda")).cpu())
            rows.append(dict(step=s, **fit(torch.cat(ms))))
            r = rows[-1]
            print(e, s, f"a={r['a']:.4f}+-{r['a_se']:.4f} b={r['b']:.4f}+-{r['b_se']:.4f} position b/a={r['ratio']:.3f}+-{r['ratio_se']:.3f}", flush=True)
        out[e] = rows
    json.dump(out, open(os.path.join(A.HERE, "results", "position_fit.json"), "w"))
