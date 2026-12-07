"""How far apart are the exact joint belief and the product of its marginals (Eq. 33 data), as a function of epsilon?

No network is involved. For each epsilon, sample noisy sequences, run the exact filter, and at positions 1..7 compute
  belief_tc    S(joint || product of its marginals): relative entropy (paper Eq. 14-16), quantum for the two Bloch factors. nats
  belief_info  S(joint || prior) = tc + sum_i S(marginal_i || prior_i): everything the observer knows. nats
  belief_td    trace distance between the two beliefs (0 = identical, 1 = perfectly distinguishable)
  out_gap      KL(next-token joint || next-token from product of marginals): what the loss pays for the correction
  out_info     KL(next-token joint || uniform): everything the loss pays for
  out_local    KL(next-token joint || next-token from five independent local filters), a recursion that needs no joint state
"""
import json
import math
import os
import sys

import torch

import analyze as A
import early_phase as E

EPS = [0.0, 0.001, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 1.0]
CH, LEN = 1000, 7
D = "cuda"
I2 = torch.eye(2, dtype=torch.float64, device=D)
X = torch.tensor([[0, 1], [1, 0]], dtype=torch.float64, device=D)
Z = torch.tensor([[1, 0], [0, -1]], dtype=torch.float64, device=D)
BASIS = torch.stack([I2, X, Z])  # Bloch Walk states are (c, c x, c z), read as (I + x X + z Z)/2


def blocks(joint, cb):
    """[B,243] -> 27 classical blocks of 4x4 real density matrices (trace sums to 1)."""
    t = joint.reshape(-1, 27, 3, 3) * cb * cb
    r = torch.einsum("bkij,iac,jef->bkaecf", t, BASIS, BASIS) / 4
    return r.reshape(-1, 27, 4, 4)


def sent(ev):
    ev = ev.clamp_min(1e-300)
    return -(ev * ev.log()).flatten(1).sum(1)


def rho1(m, cb):
    return torch.einsum("bi,iac->bac", m * cb, BASIS) / 2


if __name__ == "__main__":
    th = A.Theory(D)
    onej = th.kron([o[None] for o in th.one])[0]
    cb = float(th.one[3][0])  # normalised states have s@one=1, so s[0]=1/one[0]
    # checks on the Bloch reading: one-vector on the first coordinate only; initial state = maximally mixed
    print("one:", [o.tolist() for o in th.one], "init:", [i.tolist() for i in th.init])
    for n in (3, 4):
        for v in range(4):
            o = th.out[n][:, v] / cb  # POVM element in (1, x, z) coordinates
            print("  factor", n, "symbol", v, "positive on all qubit states:", bool(o[0] + 1e-12 >= o[1:].norm()))
    print("stationary:", [float((i @ m - i).abs().max()) for i, m in zip(th.init, th.net)], flush=True)
    prior = th.init
    n_total = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    res = {}
    for eps in EPS:
        gen = torch.Generator(device=D).manual_seed(2024)
        blur = lambda p: (1 - eps) * p.clamp_min(0) + eps / A.NV
        nz = lambda p: p / p.sum(-1, keepdim=True)
        acc, mn = {}, 1.0
        for _ in range(n_total // CH):
            x = th.sample("eq33", CH, LEN, eps, gen)
            joint = th.kron([i.expand(CH, -1) for i in th.init])
            loc = [i.expand(CH, -1) for i in th.init]
            rows = {k: [] for k in ("belief_tc", "belief_info", "belief_td", "out_gap", "out_info", "out_local")}
            for l in range(LEN):
                ids = th.decode(x[:, l])
                Tk = [th.T[n][ids[n]] for n in range(5)]
                new = (1 - eps) * th.apply(joint, Tk) + (eps / A.NV) * th.apply(joint, th.net)
                joint = new / (new @ onej)[:, None]
                up = []
                for k in range(5):
                    t = (1 - eps) * torch.einsum("bi,bij->bj", loc[k], Tk[k]) + (eps / A.V_SIZES[k]) * (loc[k] @ th.net[k])
                    up.append(t / (t @ th.one[k])[:, None])
                loc = up
                ms = th.marginals(joint)
                rj = blocks(joint, cb)
                ej = torch.linalg.eigvalsh(rj)
                mn = min(mn, float(ej.min()))
                Sj = sent(ej)
                Sm = sum(sent(ms[k][:, None].clamp_min(0)) for k in range(3)) + sum(sent(torch.linalg.eigvalsh(rho1(ms[k], cb))) for k in (3, 4))
                # S(rho||prior): prior is uniform (3 x 3 x 3) times maximally mixed (2 x 2), so it is log(108) - S(rho)
                td = 0.5 * torch.linalg.eigvalsh(rj - blocks(th.kron(ms), cb)).abs().flatten(1).sum(1)
                pj, pf, pl = (nz(blur(q)) for q in (th.joint_out(joint), th.product_out(ms), th.product_out(loc)))
                for k, v in (("belief_tc", Sm - Sj), ("belief_info", math.log(108) - Sj), ("belief_td", td),
                             ("out_gap", A.kl(pj, pf)), ("out_info", A.kl(pj, torch.full_like(pj, 1 / A.NV))), ("out_local", A.kl(pj, pl))):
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
    json.dump(res, open(os.path.join(A.HERE, "results", "theory_gap.json"), "w"))
