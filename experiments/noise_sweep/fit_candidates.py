"""Where do explicit candidate predictors land on the (a, b) scale of fit_position.py, and how far is the trained model from each?

Candidates (Eq. 33 data):
  joint        exact Bayes filter over all factors
  marginals    product of the joint posterior's marginals (the paper's "factored" reference)
  adf          filter that re-factorizes after every token (assumed-density filter)
  local        each factor filtered on its own sub-token stream, knowing the channel noise
  local-naive  each factor filtered as if its sub-tokens were noise-free
"""

import os

import torch

import analyze as A
import fit_position as F


def candidates(th, x, eps):
    b, L = x.shape
    blur = lambda p: (1 - eps) * p.clamp_min(0) + eps / A.NV
    onej = th.kron([o[None] for o in th.one])[0]
    joint = th.kron([i.expand(b, -1) for i in th.init])
    adf = [i.expand(b, -1) for i in th.init]
    local = [i.expand(b, -1) for i in th.init]
    naive = [i.expand(b, -1) for i in th.init]
    out = {k: [] for k in ("joint", "marginals", "adf", "local", "local-naive")}
    for l in range(L):
        ids = th.decode(x[:, l])
        Tk = [th.T[n][ids[n]] for n in range(5)]
        new = (1 - eps) * th.apply(joint, Tk) + (eps / A.NV) * th.apply(joint, th.net)
        joint = new / (new @ onej)[:, None]
        p = th.kron(adf)
        p = (1 - eps) * th.apply(p, Tk) + (eps / A.NV) * th.apply(p, th.net)
        adf = th.marginals(p / (p @ onej)[:, None])
        up = []
        for n in range(5):
            t = (1 - eps) * torch.einsum("bi,bij->bj", local[n], Tk[n]) + (eps / A.V_SIZES[n]) * (local[n] @ th.net[n])
            up.append(t / (t @ th.one[n])[:, None])
        local = up
        naive = th.step_factor(naive, ids)
        for k, v in (("joint", th.joint_out(joint)), ("marginals", th.product_out(th.marginals(joint))), ("adf", th.product_out(adf)),
                     ("local", th.product_out(local)), ("local-naive", th.product_out(naive))):
            q = blur(v)
            out[k].append(q / q.sum(-1, keepdim=True))
    return {k: torch.stack(v, 1) for k, v in out.items()}


if __name__ == "__main__":
    th = A.Theory("cuda")
    n, chunk = 4000, 500
    for eps in (0.5, 0.6, 0.7, 0.8):
        gen = torch.Generator(device="cuda").manual_seed(2024)
        x = th.sample("eq33", n, 7, eps, gen)
        model = A.build_model("cuda")
        ck = os.path.join(A.HERE, "runs", "eq33", f"eps_{eps}", "checkpoints")
        steps = [2000, 3000, 5000, 9999]
        acc = {}
        models = {}
        for s in steps:
            model.load_state_dict(torch.load(os.path.join(ck, str(s), "model.pt"), map_location="cuda", weights_only=True))
            models[s] = {k: v.clone() for k, v in model.state_dict().items()}
        for c in x.split(chunk):
            cand = candidates(th, c, eps)
            for k, q in cand.items():
                acc.setdefault(("ab", k), []).append(F.moments(q, cand["joint"], cand["marginals"]).cpu())
                acc.setdefault(("loss", k), []).append(A.kl(cand["joint"], q).mean(1).cpu())
            for s in steps:
                model.load_state_dict(models[s])
                with torch.no_grad():
                    p = model(torch.cat([torch.full((len(c), 1), A.NV, device="cuda"), c], 1))[:, 1:].double().softmax(-1)[..., :A.NV]
                p = p / p.sum(-1, keepdim=True)
                for k, q in cand.items():
                    acc.setdefault(("model", s, k), []).append(A.kl(p, q).mean(1).cpu())
        print(f"\neps={eps}")
        for k in cand:
            f = F.fit(torch.cat(acc[("ab", k)]), reps=20)
            print(f"  {k:12s} a={f['a']:.3f} b={f['b']:+.3f}   excess loss over joint = {float(torch.cat(acc[('loss', k)]).mean()):.2e}")
        for s in steps:
            print(f"  model step {s:5d}: KL(model || candidate): " + "  ".join(
                f"{k}={float(torch.cat(acc[('model', s, k)]).mean()):.2e}" for k in cand))
