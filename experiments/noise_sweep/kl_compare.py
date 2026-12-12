"""Plain KL comparison of the model's prediction with five reference beliefs (Eq. 33 data).

    python kl_compare.py --runs runs/eq33_250k_b5000   # -> results/kl_compare_eq33_250k_b5000.json

References, all compared as next-token distributions on the noisy tokens the model sees:
  joint      exact Bayesian belief under Eq. 33 (the optimum; depends on eps)
  proj       product of the joint belief's per-factor marginals (a projection onto product states; depends on eps)
  adf        filter that re-factorizes after every token: Eq. 33 update of the product belief, then its marginals
             (depends on eps; unlike proj, correlations dropped at one step are lost for all later updates)
  naive      eps-independent factored belief: each factor updated with its own sub-token of the observed token,
             using the noise-free operators, as if no token were ever corrupted (the repo's update rule).
             Its prediction is passed through the Eq. 33 channel (analyze.channel).
  uniform    1 / V for every token

Part 1 (no network): how far each reference is from the joint optimum, across eps (a fixed grid plus the runs' eps).
Part 2: KL(model || reference) for every finished run of the sweep, at the summary checkpoints (analyze.summary_steps:
1, 2, 5 x 10^k from step 1000, and the last), plus the control network (default <runs>/eps_1.0, pure noise in
runs/eq33) if there is one. Positions 1-7 (BOS excluded).
"""

import argparse
import json
import os

import torch

import analyze as A

DEV = "cuda"
GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def references(th, x, eps):
    """joint, proj, adf, naive and uniform next-token predictions [B, L, V] after each observed token."""
    b, L = x.shape
    pj, pf = th.references("eq33", x, eps)
    st = [i.expand(b, -1) for i in th.init]
    naive = []
    for l in range(L):
        st = th.step_factor(st, th.decode(x[:, l]))
        naive.append(A.blur(th.product_out(st), eps))
    pn = torch.stack(naive, 1)
    return {"joint": pj, "proj": pf, "adf": th.adf(x, eps), "naive": pn / pn.sum(-1, keepdim=True),
            "uniform": torch.full_like(pj, 1 / A.NV)}


def kl(p, q):
    return float(A.kl(p, q).mean())


def part1(th, eps_list, n):
    out = {}
    for eps in eps_list:
        gen = torch.Generator(device=DEV).manual_seed(3)
        R = references(th, th.sample("eq33", n, 7, eps, gen), eps)
        assert all(torch.isfinite(v).all() for v in R.values())
        r = out[str(eps)] = {f"kl_joint_{k}": kl(R["joint"], R[k]) for k in ("proj", "adf", "naive", "uniform")}
        print(f"eps={eps:<5} KL(joint||proj)={r['kl_joint_proj']:.2e}  KL(joint||adf)={r['kl_joint_adf']:.2e}  "
              f"KL(joint||naive)={r['kl_joint_naive']:.2e}  KL(joint||uniform)={r['kl_joint_uniform']:.2e}", flush=True)
    return out


def part2(th, runs, control, n, steps=None):
    model = A.build_model(DEV)
    ctl_steps = set(A.checkpoint_steps(control)) if control else set()
    out = {}
    for e, run in runs.items():
        eps = float(e)
        gen = torch.Generator(device=DEV).manual_seed(11)
        x = th.sample("eq33", n, 7, eps, gen)
        R = references(th, x, eps)
        inp = torch.cat([torch.full((n, 1), A.NV, device=DEV), x], 1)

        def pred(r, s):
            model.load_state_dict(torch.load(os.path.join(r, "checkpoints", str(s), "model.pt"), map_location=DEV, weights_only=True))
            with torch.no_grad():
                p = torch.cat([model(c)[:, 1:].double().softmax(-1)[..., :A.NV] for c in inp.split(2000)])
            return p / p.sum(-1, keepdim=True)

        out[e] = {}
        have = A.checkpoint_steps(run)
        for s in [s for s in steps if s in have] if steps else A.summary_steps(have):
            row = {}
            for who, r in (("model", run), ("noise_net", control if s in ctl_steps else None)):
                if r:
                    pm = pred(r, s)
                    row.update({f"{who}_{k}": kl(pm, R[k]) for k in R})
            out[e][str(s)] = row
            ctl = f" | noise net: uniform={row['noise_net_uniform']:.2e}" if "noise_net_uniform" in row else ""
            print(f"eps={e} step={s:6d}  KL(model||·): joint={row['model_joint']:.2e} proj={row['model_proj']:.2e} adf={row['model_adf']:.2e} "
                  f"naive={row['model_naive']:.2e} uniform={row['model_uniform']:.2e}{ctl}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", default=os.path.join(A.HERE, "runs", "eq33_250k_b5000"), help="sweep folder holding eps_<e>/ runs")
    ap.add_argument("--eps", nargs="+", help="only these runs (default: every finished run except the control)")
    ap.add_argument("--control", help="run whose network was trained on pure noise (default: <runs>/eps_1.0 if it exists)")
    ap.add_argument("--steps", type=int, nargs="+", help="checkpoints to compare (default: analyze.summary_steps)")
    ap.add_argument("--n", type=int, default=20000, help="sequences per eps")
    ap.add_argument("--device", default=DEV)
    args = ap.parse_args()
    DEV = args.device
    runs = A.finished_runs(args.runs)
    control = args.control or runs.get("1.0")
    runs = {e: r for e, r in runs.items() if r != control and (not args.eps or e in args.eps)}
    print(f"runs: {list(runs)}; control: {control}", flush=True)
    th = A.Theory(DEV)
    res = {"references": part1(th, sorted(set(GRID) | {float(e) for e in runs}), args.n),
           "models": part2(th, runs, control, args.n, args.steps)}
    name = os.path.basename(os.path.normpath(args.runs))
    json.dump(res, open(os.path.join(A.HERE, "results", f"kl_compare_{name}.json"), "w"), indent=1)
