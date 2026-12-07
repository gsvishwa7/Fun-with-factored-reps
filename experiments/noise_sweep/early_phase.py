"""Early-phase test: is the first thing the model learns joint-like, factored-like, or generic? (Eq. 33 data, output level)

Same two-direction fit as fit_position.py (a = factored direction, b = joint-minus-factored correction) on 100,000 new sequences
(10x fit_position.py / partition.py, different seed), for every early checkpoint of each run. Standard errors: jackknife over 40
chunks of 2,500 sequences. Nulls: the eps=1.0 network (trained on pure noise) at the same step; 20 random-initialised networks (what
"generic" looks like at this precision); the same model with each context paired with another context's references ("shuffled",
must read ~0 by construction). Explicit predictors, as tempered (faint) copies, give the reference values of b/a:
joint, marginals (factored), local trackers, and last-token-only versions (exact joint / its marginals).
"""

import json
import os
import sys

import torch

import analyze as A
import fit_position as F

N, CH = 100_000, 2500
LIMIT = {"0.5": 1500, "0.6": 2500, "0.7": 5000, "0.8": 9999, "0.9": 9999}
OUT = os.path.join(A.HERE, "results", "early_phase.json")


def marg_product(th, joint):
    return th.product_out(th.marginals(joint))


def references(th, x, eps):
    """pj, pf for all positions, plus extra candidate predictors (joint from the last token only, marginals of it, local trackers)."""
    b, L = x.shape
    blur = lambda p: (1 - eps) * p.clamp_min(0) + eps / A.NV
    onej = th.kron([o[None] for o in th.one])[0]
    init = th.kron([i.expand(b, -1) for i in th.init])
    joint = init
    loc = [i.expand(b, -1) for i in th.init]
    out = {k: [] for k in ("joint", "marginals", "local", "last_joint", "last_marginals")}
    for l in range(L):
        ids = th.decode(x[:, l])
        Tk = [th.T[n][ids[n]] for n in range(5)]
        net = lambda s: (1 - eps) * th.apply(s, Tk) + (eps / A.NV) * th.apply(s, th.net)
        n = net(joint)
        joint = n / (n @ onej)[:, None]
        last = net(init)
        last = last / (last @ onej)[:, None]
        up = []
        for k in range(5):
            t = (1 - eps) * torch.einsum("bi,bij->bj", loc[k], Tk[k]) + (eps / A.V_SIZES[k]) * (loc[k] @ th.net[k])
            up.append(t / (t @ th.one[k])[:, None])
        loc = up
        for k, v in (("joint", th.joint_out(joint)), ("marginals", marg_product(th, joint)), ("local", th.product_out(loc)),
                     ("last_joint", th.joint_out(last)), ("last_marginals", marg_product(th, last))):
            q = blur(v)
            out[k].append(q / q.sum(-1, keepdim=True))
    return {k: torch.stack(v, 1) for k, v in out.items()}


def est(chunks):
    """a, b and jackknife standard errors from per-chunk mean moments [C, 5]."""
    m = torch.stack(chunks)
    f = lambda q: F.solve(q[None])
    full = f(m.mean(0))
    jk = [f(torch.cat([m[:i], m[i + 1:]]).mean(0)) for i in range(len(m))]
    n = len(m)
    se = [((n - 1) / n * sum((j[k] - sum(q[k] for q in jk) / n) ** 2 for j in jk)) ** 0.5 for k in (0, 1)]
    r = {"a": full[0], "b": full[1], "a_se": se[0], "b_se": se[1]}
    r["ba"] = full[1] / full[0] if full[0] else float("nan")
    jb = [j[1] / j[0] for j in jk]
    mb = sum(jb) / n
    r["ba_se"] = ((n - 1) / n * sum((q - mb) ** 2 for q in jb)) ** 0.5
    return r


def make_models(th):
    from transformer_lens import HookedTransformer, HookedTransformerConfig
    mk = lambda seed: HookedTransformer(HookedTransformerConfig(
        d_model=120, d_head=40, n_heads=3, n_layers=4, n_ctx=9, d_mlp=480, d_vocab=433, act_fn="relu",
        normalization_type="LN", device="cuda", seed=seed)).eval()
    return {f"random{i}": mk(100 + i).state_dict() for i in range(20)}


def run_eps(th, e, model, sds_random, n):
    eps = float(e)
    conds = {}
    for which, run in (("own", f"eps_{e}"), ("ctl", "eps_1.0")):
        ck = os.path.join(A.HERE, "runs", "eq33", run, "checkpoints")
        for s in sorted(int(q) for q in os.listdir(ck)):
            if s <= LIMIT[e]:
                conds[f"{which}:{s}"] = torch.load(os.path.join(ck, str(s), "model.pt"), map_location="cuda", weights_only=True)
    for k, sd in sds_random.items():
        conds[f"random:{k}"] = sd
    acc = {}
    gen = torch.Generator(device="cuda").manual_seed(555)
    for c0 in range(0, n, CH):
        x = th.sample("eq33", min(CH, n - c0), 7, eps, gen)
        ref = references(th, x, eps)
        inp = torch.cat([torch.full((len(x), 1), A.NV, device="cuda"), x], 1)
        pj, pf = ref["joint"], ref["marginals"]
        rj, rf = pj.roll(1, 0), pf.roll(1, 0)
        for name, q in ref.items():  # tempered copies: the b/a of a faint version of each explicit predictor
            lq = q.log() * 0.01
            t = lq - lq.logsumexp(-1, keepdim=True)
            acc.setdefault(f"cand:{name}", []).append(F.moments(t.exp(), pj, pf).mean(0))
        with torch.no_grad():
            for name, sd in conds.items():
                model.load_state_dict(sd)
                p = model(inp)[:, 1:].double().softmax(-1)[..., :A.NV]
                p = p / p.sum(-1, keepdim=True)
                acc.setdefault(name, []).append(F.moments(p, pj, pf).mean(0))
                acc.setdefault("shuf|" + name, []).append(F.moments(p, rj, rf).mean(0))
    out = {}
    for k, v in acc.items():
        out[k] = est(v)
    return out


if __name__ == "__main__":
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    test = "--test" in sys.argv
    th = A.Theory("cuda")
    model = A.build_model("cuda")
    sds = make_models(th)
    res = json.load(open(OUT)) if os.path.exists(OUT) and not test else {}
    for e in ["0.5"] if test else list(LIMIT):
        if e in res:
            continue
        r = run_eps(th, e, model, sds, 5000 if test else N)
        res[e] = r
        rd = [v for k, v in r.items() if k.startswith("random:")]
        print(f"eps={e} candidates (b/a of a faint copy): " + "  ".join(f"{k[5:]}={v['ba']:+.2f}" for k, v in r.items() if k.startswith("cand:")), flush=True)
        for q in ("a", "b"):
            vals = [v[q] for v in rd]
            print(f"   random nets {q}: mean {sum(vals) / len(vals):+.5f}  sd {(sum((z - sum(vals) / len(vals)) ** 2 for z in vals) / (len(vals) - 1)) ** 0.5:.5f}", flush=True)
        for s in sorted(int(k.split(":")[1]) for k in r if k.startswith("own:")):
            v, c, sh = r[f"own:{s}"], r[f"ctl:{s}"], r[f"shuf|own:{s}"]
            if s in (0, 10, 50, 100, 200, 300, 500, 700, 1000, 1250, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000, 9999):
                print(f"   step {s:5d} own a={v['a']:+.5f}±{v['a_se']:.5f} b={v['b']:+.5f}±{v['b_se']:.5f} b/a={v['ba']:+.2f}±{v['ba_se']:.2f} | "
                      f"ctl a={c['a']:+.5f} b={c['b']:+.5f}±{c['b_se']:.5f} | shuffled a={sh['a']:+.5f} b={sh['b']:+.5f}", flush=True)
        if not test:
            json.dump(res, open(OUT, "w"))
