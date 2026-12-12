"""Shared library for the noise-sweep analyses (imported by kl_compare, belief_match, theory_gap and geometry).

  channel, blur   the token channel: Eq. 33 exactly (eq33 data) or the published blur matrix (repo data)
  Theory          the five factors' operators and the exact filters: sampling, joint posterior, its marginals, ADF,
                  noise-aware local trackers, and the next-token predictions of each
  build_model     the paper's transformer (load a checkpoint's model.pt into it)
  finished_runs, checkpoint_steps, summary_steps   finding runs and checkpoints under runs/

Belief states are compared as next-token distributions. For these factors the map from a belief state to the next
clean-token distribution is injective (each factor's state->subtoken map has rank 3, so the joint map has rank 243),
and the channel keep * p + spread (see `channel`) is invertible whenever keep != 0, so nothing about the state is lost
and no probe is needed.

References (exact, from the noisy tokens each model actually saw):
  eq33 data: joint = exact Bayesian filter of Eq. 33; proj = product of that posterior's marginals (paper Eq. 14-15);
             Theory.adf = the filter that re-factorizes after every token
  repo data: the published process; its exact Bayesian belief IS the factored one, so joint == factored
"""

import math
import os
import re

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
        position), the correlations dropped at one step are lost for all later updates."""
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


def build_model(device):
    from transformer_lens import HookedTransformer, HookedTransformerConfig
    return HookedTransformer(HookedTransformerConfig(
        d_model=120, d_head=40, n_heads=3, n_layers=4, n_ctx=9, d_mlp=480, d_vocab=433, act_fn="relu",
        normalization_type="LN", device=device, seed=7)).eval()


def finished_runs(root):
    """{eps: run dir} for the finished runs (<root>/eps_<eps>/DONE), in order of eps. Half-finished runs that the
    sweep moved aside (eps_<eps>_partial_<time>) are skipped."""
    runs = {}
    for name in os.listdir(root):
        m = re.fullmatch(r"eps_([0-9.]+)", name)
        if m and os.path.exists(os.path.join(root, name, "DONE")):
            runs[m.group(1)] = os.path.join(root, name)
    return dict(sorted(runs.items(), key=lambda kv: float(kv[0])))


def checkpoint_steps(run):
    return sorted(int(s) for s in os.listdir(os.path.join(run, "checkpoints")))


def summary_steps(steps):
    """The checkpoints worth printing in a summary: 1, 2 and 5 x 10^k from step 1000 on, and the last one."""
    keep = [s for s in steps if s >= 1000 and str(s).rstrip("0") in ("1", "2", "5")]
    return keep if steps[-1] in keep else keep + [steps[-1]]
