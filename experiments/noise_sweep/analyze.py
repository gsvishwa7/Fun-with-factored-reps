"""KL of the model's belief state to the factored and joint beliefs, for every checkpoint of the noise sweep.

Belief states are compared as next-token distributions. For these factors the map from a belief state to the next
clean-token distribution is injective (each factor's state->subtoken map has rank 3, so the joint map has rank 243),
and the channel keep * p + spread (see `channel`) is invertible whenever keep != 0, so nothing about the state is lost
and no probe is fitted.

References (exact, from the noisy tokens each model actually saw):
  eq33 data: joint = exact Bayesian filter of Eq. 33; factored = product of that posterior's marginals (paper Eq. 14-15)
             (Theory.adf gives a third: the filter that re-factorizes after every token)
  repo data: the published process; its exact Bayesian belief IS the factored one, so joint == factored
Averages exclude the BOS position (as the paper does), where every predictor is uniform.
"""

import argparse
import json
import math
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
V_SIZES = [3, 3, 3, 4, 4]
NV = 432


def channel(eps, data="eq33"):
    """The token channel as (keep, spread): the observed-token law is keep * clean + spread, and for eq33 data the
    joint observation operator is T_obs(x) = keep * T(x) + spread * T_net.
      eq33  Eq. 33 as printed: with probability eps the token is replaced by a uniformly random OTHER token,
            T_obs(x) = (1 - eps) T(x) + eps / (V - 1) * sum_{y != x} T(y), so keep = 1 - eps V / (V - 1) and
            spread = eps / (V - 1). Equivalently the token is replaced with probability 1 - keep by a uniform token that
            may be the same one, so each factor's sub-token is replaced with probability 1 - keep by a uniform sub-token.
            Pure noise (keep = 0) is eps = (V - 1) / V = 431/432; at eps = 1 the observed token is never the clean one.
      repo  the published blur matrix (fwh_core noisy_channel.py), (1 - eps) I + eps / V: keep = 1 - eps, spread = eps / V."""
    if data == "eq33":
        return 1 - eps * NV / (NV - 1), eps / (NV - 1)
    return 1 - eps, eps / NV


def blur(p, eps, data="eq33"):
    """Clean next-token distribution(s) p [..., V] -> observed-token distribution(s) under the channel."""
    keep, spread = channel(eps, data)
    return keep * p.clamp_min(0) + spread


def load_ops(device):
    import sys
    sys.path.insert(0, os.path.join(HERE, "..", ".."))
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(os.path.join(HERE, "..", "training", "configs", "generative_process", "3mess3_2tom_quantum.yaml"))
    cfg.instance.device = "cpu"
    cfg.instance.noise_epsilon = 0.0
    p = instantiate(cfg.instance)
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64, device=device)
    T = [t(m[0]) for m in p.transition_matrices]
    one = [torch.ones(3, dtype=torch.float64, device=device) if c == "hmm" else t(n[0])
           for c, n in zip(p.component_types, p.normalizing_eigenvectors)]
    init = [t(s) for s in p.initial_states]
    init = [s / (s @ o) for s, o in zip(init, one)]
    return T, one, init


class Theory:
    def __init__(self, device):
        self.dev = device
        self.T, self.one, self.init = load_ops(device)
        self.net = [m.sum(0) for m in self.T]
        self.out = [torch.einsum("vij,j->iv", m, o) for m, o in zip(self.T, self.one)]

    def decode(self, x):
        ids = []
        for v in reversed(V_SIZES):
            ids.append(x % v)
            x = x // v
        return ids[::-1]

    def kron(self, vs):
        r = vs[0]
        for v in vs[1:]:
            r = torch.einsum("bi,bj->bij", r, v).flatten(1)
        return r

    def apply(self, s, ms):
        b = s.shape[0]
        for n, m in enumerate(ms):
            a = s.reshape(b, 3**n, 3, -1)
            s = torch.einsum("bxiy,bij->bxjy" if m.dim() == 3 else "bxiy,ij->bxjy", a, m).reshape(b, -1)
        return s

    def marginals(self, s):
        s = s.reshape(-1, 3, 3, 3, 3, 3)
        out = []
        for n in range(5):
            r = s
            for m in reversed(range(5)):
                if m != n:
                    r = torch.tensordot(r, self.one[m], dims=([m + 1], [0]))
            out.append(r)
        return out

    def joint_out(self, s):
        b = s.shape[0]
        for n in range(5):
            s = torch.einsum("bxiy,iv->bxvy", s.reshape(b, math.prod(V_SIZES[:n]), 3, -1), self.out[n])
        return s.reshape(b, -1)

    def product_out(self, ms):
        return self.kron([m @ o for m, o in zip(ms, self.out)])

    def step_factor(self, st, ids):
        new = []
        for n in range(5):
            s = torch.einsum("bi,bij->bj", st[n], self.T[n][ids[n]])
            new.append(s / (s @ self.one[n])[:, None])
        return new

    def ops(self, ids):
        """Per-factor operators [B, d, d] of the sub-tokens ids."""
        return [self.T[n][ids[n]] for n in range(5)]

    def eq33_update(self, s, Tk, eps):
        """Unnormalised Eq. 33 update of joint states s [B, 243] on an observed token with per-factor operators Tk."""
        keep, spread = channel(eps)
        return keep * self.apply(s, Tk) + spread * self.apply(s, self.net)

    def local_update(self, st, Tk, eps):
        """Noise-aware per-factor trackers (eq33 data): factor n's sub-token is replaced with probability 1 - keep by a
        uniform sub-token, and the factors are updated separately. Returns the normalised per-factor states."""
        keep, _ = channel(eps)
        new = []
        for n in range(5):
            t = keep * torch.einsum("bi,bij->bj", st[n], Tk[n]) + ((1 - keep) / V_SIZES[n]) * (st[n] @ self.net[n])
            new.append(t / (t @ self.one[n])[:, None])
        return new

    def sample(self, data, b, length, eps, gen):
        st = [i.expand(b, -1) for i in self.init]
        toks = []
        for _ in range(length):
            if data == "repo":
                x = torch.multinomial(blur(self.product_out(st), eps, "repo"), 1, generator=gen)[:, 0]
                st = self.step_factor(st, self.decode(x))
            else:
                ids = [torch.multinomial((st[n] @ self.out[n]).clamp_min(0), 1, generator=gen)[:, 0] for n in range(5)]
                st = self.step_factor(st, ids)
                x = ids[0]
                for n in range(1, 5):
                    x = x * V_SIZES[n] + ids[n]
                # Eq. 33: with probability eps, replace by a uniformly random OTHER token
                flip = torch.rand(b, generator=gen, device=self.dev) < eps
                shift = torch.randint(1, NV, (b,), generator=gen, device=self.dev)
                x = torch.where(flip, (x + shift) % NV, x)
            toks.append(x)
        return torch.stack(toks, 1)

    def references(self, data, x, eps):
        """Next-token distributions after 1..L observed tokens: (joint, factored), each [B, L, V]."""
        b, L = x.shape
        bl = lambda p: blur(p, eps, data)
        joint = self.kron([i.expand(b, -1) for i in self.init])
        fac = [i.expand(b, -1) for i in self.init]
        onej = self.kron([o[None] for o in self.one])[0]
        pj, pf = [], []
        for l in range(L):
            ids = self.decode(x[:, l])
            if data == "repo":
                fac = self.step_factor(fac, ids)
                pf.append(bl(self.product_out(fac)))
                pj.append(pf[-1])
            else:
                new = self.eq33_update(joint, self.ops(ids), eps)
                joint = new / (new @ onej)[:, None]
                pj.append(bl(self.joint_out(joint)))
                pf.append(bl(self.product_out(self.marginals(joint))))
        norm = lambda l: (lambda p: p / p.sum(-1, keepdim=True))(torch.stack(l, 1))
        return norm(pj), norm(pf)

    def adf(self, x, eps):
        """Next-token distributions [B, L, V] of the assumed-density filter (eq33 data): after every token the Eq. 33
        update is applied to the product of the per-factor beliefs, and the result is replaced by the product of its
        marginals before the next token. Unlike `factored` in `references` (the exact posterior's marginals at each
        position), the correlations dropped at one step are lost for all later updates. Same as `adf` in
        fit_candidates.py."""
        b, L = x.shape
        onej = self.kron([o[None] for o in self.one])[0]
        st = [i.expand(b, -1) for i in self.init]
        out = []
        for l in range(L):
            p = self.eq33_update(self.kron(st), self.ops(self.decode(x[:, l])), eps)
            st = self.marginals(p / (p @ onej)[:, None])
            out.append(blur(self.product_out(st), eps))
        p = torch.stack(out, 1)
        return p / p.sum(-1, keepdim=True)


def kl(p, q):
    return (p * (p.clamp_min(1e-300).log() - q.clamp_min(1e-300).log())).sum(-1)


def compare(pm, pj, pf):
    """Per-sequence sums over positions, so means and standard errors can be formed over sequences."""
    lm, lj, lf = pm.clamp_min(1e-300).log(), pj.log(), pf.log()
    d = lj - lf
    r = {
        "kl_m_j": kl(pm, pj), "kl_m_f": kl(pm, pf), "kl_f_j": kl(pf, pj),
        "kl_j_m": kl(pj, pm), "kl_f_m": kl(pf, pm), "kl_j_f": kl(pj, pf),
        "ent_j": -(pj * lj).sum(-1),
        "proj_num": (pj * (lm - lf) * d).sum(-1), "proj_den": (pj * d * d).sum(-1),
    }
    return {k: v.mean(1) for k, v in r.items()}


def build_model(device):
    from transformer_lens import HookedTransformer, HookedTransformerConfig
    return HookedTransformer(HookedTransformerConfig(
        d_model=120, d_head=40, n_heads=3, n_layers=4, n_ctx=9, d_mlp=480, d_vocab=433, act_fn="relu",
        normalization_type="LN", device=device, seed=7)).eval()


def n95(gram, total, count):
    """Dimensions for 95% variance, from the streamed second moment and sum of the activations."""
    cov = gram / count - torch.outer(total / count, total / count)
    ev = torch.linalg.eigvalsh(cov).flip(0).clamp_min(0)
    return int((ev.cumsum(0) / ev.sum() < 0.95).sum()) + 1


def stats(v):
    return float(v.mean()), float(v.std() / math.sqrt(len(v)))


def proj(num, den, reps=200, seed=0):
    """Position on the factored(0) -> joint(1) line, with a bootstrap standard error over sequences."""
    if float(den.mean()) < 1e-18:
        return None, None
    g = torch.Generator(device=num.device).manual_seed(seed)
    boots = []
    for _ in range(reps):
        i = torch.randint(0, len(num), (len(num),), generator=g, device=num.device)
        boots.append(float(num[i].mean() / den[i].mean()))
    return float(num.mean() / den.mean()), float(np.std(boots))


def analyze_run(data, eps, run_dir, theory, n_seq, seed, device, steps=None, chunk=500):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = theory.sample(data, n_seq, 7, eps, gen)  # 7 observed tokens + BOS = the 8 input positions used in training
    refs = [tuple(r.cpu() for r in theory.references(data, c, eps)) for c in x.split(chunk)]  # kept in RAM
    inp = torch.cat([torch.full((n_seq, 1), NV, device=device), x], 1)
    model = build_model(device)
    ck = os.path.join(run_dir, "checkpoints")
    all_steps = sorted(int(s) for s in os.listdir(ck))
    rows = []
    for s in all_steps if steps is None else [s for s in all_steps if s in steps]:
        model.load_state_dict(torch.load(os.path.join(ck, str(s), "model.pt"), map_location=device, weights_only=True))
        parts, bos, gram, total, count = [], 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for c, (pj, pf) in zip(inp.split(chunk), refs):
                logits, cache = model.run_with_cache(c, names_filter="blocks.3.hook_resid_post")
                a = cache["blocks.3.hook_resid_post"][:, 1:].flatten(0, 1).double()
                gram, total, count = gram + a.T @ a, total + a.sum(0), count + len(a)
                p = logits[:, 1:].double().softmax(-1)
                bos += float(p[..., NV].sum())
                pm = p[..., :NV] / p[..., :NV].sum(-1, keepdim=True)
                parts.append({k: v.cpu() for k, v in compare(pm, pj.to(device), pf.to(device)).items()})
        m = {k: torch.cat([q[k] for q in parts]) for k in parts[0]}
        row = {"step": s, "n95": n95(gram, total, count), "bos_mass": bos / (n_seq * 7)}
        for k in ("kl_m_j", "kl_m_f", "kl_f_j", "kl_j_m", "kl_f_m", "kl_j_f"):
            row[k], row[k + "_se"] = stats(m[k])
        row["score"], row["score_se"] = proj(m["proj_num"], m["proj_den"])
        learnable = math.log(NV) - float(m["ent_j"].mean())
        row["learnable"] = learnable
        # share of learnable information the model has: 1 = Bayes optimal, 0 = as good as guessing uniformly
        row["learned_frac"] = None if learnable < 1e-9 else 1 - row["kl_j_m"] / learnable
        rows.append(row)
        print(data, eps, json.dumps({k: (round(v, 8) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    return rows


def selftest(theory, device):
    gen = torch.Generator(device=device).manual_seed(5)
    for data, eps in (("eq33", 0.5), ("eq33", 0.8), ("repo", 0.5)):
        x = theory.sample(data, 4000, 7, eps, gen)
        pj, pf = theory.references(data, x, eps)
        uni = torch.full_like(pj, 1 / NV)
        mid = (0.5 * (pj.log() + pf.log())).softmax(-1)
        for name, pm in (("joint", pj), ("factored", pf), ("geometric mid", mid), ("uniform", uni)):
            m = compare(pm, pj, pf)
            sc = proj(m["proj_num"], m["proj_den"], reps=50)
            print(f"{data} eps={eps} model={name:14s} KL(m|j)={float(m['kl_m_j'].mean()):.3e} KL(m|f)={float(m['kl_m_f'].mean()):.3e} "
                  f"KL(f|j)={float(m['kl_f_j'].mean()):.3e} score={sc[0]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--only", nargs=2, metavar=("DATA", "EPS"))
    ap.add_argument("--steps", type=int, nargs="*")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--allow-unfinished", action="store_true")
    a = ap.parse_args()
    th = Theory(a.device)
    if a.selftest:
        selftest(th, a.device)
        raise SystemExit
    out = os.path.join(HERE, "results")
    os.makedirs(out, exist_ok=True)
    for data in ("eq33", "repo"):
        for e in ("0.5", "0.6", "0.7", "0.8", "0.9", "1.0"):
            if a.only and (data, e) != tuple(a.only):
                continue
            d = os.path.join(HERE, "runs", data, f"eps_{e}")
            if not a.allow_unfinished and not os.path.exists(os.path.join(d, "DONE")):
                print("skip (not finished):", data, e)
                continue
            done = os.path.join(out, f"{data}_eps{e}.json")
            if os.path.exists(done) and not a.allow_unfinished:
                print("have:", data, e, flush=True)
                continue
            rows = analyze_run(data, float(e), d, th, a.n, 2024, a.device, set(a.steps) if a.steps else None)
            if not a.allow_unfinished:
                json.dump(rows, open(os.path.join(out, f"{data}_eps{e}.json"), "w"))
