"""Plain KL comparison of the model's prediction with five reference beliefs (Eq. 33 data).

References, all compared as next-token distributions on the noisy tokens the model sees:
  joint      exact Bayesian belief under Eq. 33 (the optimum; depends on eps)
  proj       product of the joint belief's per-factor marginals (a projection onto product states; depends on eps)
  adf        filter that re-factorizes after every token: Eq. 33 update of the product belief, then its marginals
             (depends on eps; unlike proj, correlations dropped at one step are lost for all later updates)
  naive      eps-independent factored belief: each factor updated with its own sub-token of the observed token,
             using the noise-free operators, as if no token were ever corrupted (the repo's update rule).
             Its prediction is passed through the channel: (1 - eps) * product prediction + eps / V.
  uniform    1 / V for every token

Part 1 (no network): how far each reference is from the joint optimum, across eps.
Part 2: KL(model || reference) for the trained models, at a few checkpoints, plus the eps = 1.0 network.
Positions 1-7 (BOS excluded). Results: results/kl_compare.json.
"""

import json
import os

import torch

import analyze as A

DEV = "cuda"


def references(th, x, eps):
    """joint, proj, naive next-token predictions [B, L, V] after each observed token."""
    b, L = x.shape
    blur = lambda p: (1 - eps) * p.clamp_min(0) + eps / A.NV
    pj, pf = th.references("eq33", x, eps)
    st = [i.expand(b, -1) for i in th.init]
    naive = []
    for l in range(L):
        st = th.step_factor(st, th.decode(x[:, l]))
        naive.append(blur(th.product_out(st)))
    pn = torch.stack(naive, 1)
    return {"joint": pj, "proj": pf, "adf": th.adf(x, eps), "naive": pn / pn.sum(-1, keepdim=True),
            "uniform": torch.full_like(pj, 1 / A.NV)}


def kl(p, q):
    return float((p * (p.clamp_min(1e-300).log() - q.clamp_min(1e-300).log())).sum(-1).mean())


def part1(th, n=20000):
    out = {}
    for eps in (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        gen = torch.Generator(device=DEV).manual_seed(3)
        R = references(th, th.sample("eq33", n, 7, eps, gen), eps)
        assert all(torch.isfinite(v).all() for v in R.values())
        out[str(eps)] = {f"kl_joint_{k}": kl(R["joint"], R[k]) for k in ("proj", "adf", "naive", "uniform")}
        print(f"eps={eps:<5} KL(joint||proj)={out[str(eps)]['kl_joint_proj']:.2e}  KL(joint||adf)={out[str(eps)]['kl_joint_adf']:.2e}  KL(joint||naive)={out[str(eps)]['kl_joint_naive']:.2e}  "
              f"KL(joint||uniform)={out[str(eps)]['kl_joint_uniform']:.2e}", flush=True)
    return out


def part2(th, n=20000, steps=(2000, 5000, 9999)):
    model = A.build_model(DEV)
    out = {}
    for e in ("0.5", "0.6", "0.7", "0.8", "0.9"):
        eps = float(e)
        gen = torch.Generator(device=DEV).manual_seed(11)
        x = th.sample("eq33", n, 7, eps, gen)
        R = references(th, x, eps)
        inp = torch.cat([torch.full((n, 1), A.NV, device=DEV), x], 1)

        def pred(run, s):
            model.load_state_dict(torch.load(os.path.join(A.HERE, "runs", "eq33", run, "checkpoints", str(s), "model.pt"),
                                             map_location=DEV, weights_only=True))
            with torch.no_grad():
                p = torch.cat([model(c)[:, 1:].double().softmax(-1)[..., :A.NV] for c in inp.split(2000)])
            return p / p.sum(-1, keepdim=True)

        out[e] = {}
        for s in steps:
            row = {}
            for who, run in (("model", f"eps_{e}"), ("noise_net", "eps_1.0")):
                pm = pred(run, s)
                row.update({f"{who}_{k}": kl(pm, R[k]) for k in R})
            out[e][str(s)] = row
            print(f"eps={e} step={s:5d}  KL(model||·): joint={row['model_joint']:.2e} proj={row['model_proj']:.2e} adf={row['model_adf']:.2e} "
                  f"naive={row['model_naive']:.2e} uniform={row['model_uniform']:.2e} | noise net: uniform={row['noise_net_uniform']:.2e}", flush=True)
    return out


if __name__ == "__main__":
    th = A.Theory(DEV)
    res = {"references": part1(th), "models": part2(th)}
    json.dump(res, open(os.path.join(A.HERE, "results", "kl_compare.json"), "w"), indent=1)
