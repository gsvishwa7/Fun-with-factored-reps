"""Shared library for the noise-sweep analyses (imported by sweep, kl_compare, belief_match, theory_gap and geometry).

  PROCESSES       the factor specs this folder trains on, by name ("3Me2Bl": the paper's three Mess3 and two Bloch Walk
                  factors; "3Me": the three Mess3 factors alone; "4Me3Bl": four Mess3 and three Bloch Walk factors, same
                  parameters), in the format of the repo's generative_process configs
  channel, blur   the token channel: Eq. 33 exactly (eq33 data) or the published blur matrix (repo data)
  Theory          one process's operators and the exact filters: sampling, joint posterior, its marginals, ADF,
                  noise-aware local trackers, and the next-token predictions of each
  build_model     the paper's transformer for a vocabulary (load a checkpoint's model.pt into it)
  run_spec, sweep_spec, results_dir, finished_runs, checkpoint_steps, summary_steps   finding runs, their process and
                  their results folder: <process>/runs/<sweep>/eps_<eps>/ and <process>/results/

Belief states are compared as next-token distributions. For these factors the map from a belief state to the next
clean-token distribution is injective (each factor's state->subtoken map has rank 3 = its state dimension, so the joint
map has full rank on the joint state space), and the channel keep * p + spread (see `channel`) is invertible whenever
keep != 0, so nothing about the state is lost and no probe is needed.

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

# The factors of experiments/training/configs/generative_process/3mess3_2tom_quantum.yaml
MESS3 = {"component_type": "hmm", "variants": [{"process_name": "mess3", "process_params": {"x": 0.15, "a": 0.6}}]}
BLOCH = {"component_type": "ghmm", "variants": [{"process_name": "tom_quantum", "process_params": {"alpha": 1.0, "beta": 3.0}}]}
PROCESSES = {"3Me2Bl": [MESS3] * 3 + [BLOCH] * 2, "3Me": [MESS3] * 3, "4Me3Bl": [MESS3] * 4 + [BLOCH] * 3}
SHORT = {"mess3": "Me", "tom_quantum": "Bl"}


def process_name(spec):
    """Short name of a factor spec, e.g. 3Me2Bl: the number of consecutive factors of each kind."""
    kinds = [SHORT.get(f["variants"][0]["process_name"], f["variants"][0]["process_name"]) for f in spec]
    out, i = "", 0
    while i < len(kinds):
        j = i
        while j < len(kinds) and kinds[j] == kinds[i]:
            j += 1
        out += f"{j - i}{kinds[i]}"
        i = j
    return out


def channel(eps, nv, data="eq33"):
    """The token channel for a vocabulary of nv tokens, as (keep, spread): the observed-token law is keep * clean + spread,
    and for eq33 data the joint observation operator is T_obs(x) = keep * T(x) + spread * T_net.
      eq33  Eq. 33 as printed: with probability eps the token is replaced by a uniformly random OTHER token,
            T_obs(x) = (1 - eps) T(x) + eps / (V - 1) * sum_{y != x} T(y), so keep = 1 - eps V / (V - 1) and
            spread = eps / (V - 1). Equivalently the token is replaced with probability 1 - keep by a uniform token that
            may be the same one, so each factor's sub-token is replaced with probability 1 - keep by a uniform sub-token.
            Pure noise (keep = 0) is eps = (V - 1) / V (431/432 for 3Me2Bl, 26/27 for 3Me); at eps = 1 the observed token
            is never the clean one.
      repo  the published blur matrix (fwh_core noisy_channel.py), (1 - eps) I + eps / V: keep = 1 - eps, spread = eps / V."""
    if data == "eq33":
        return 1 - eps * nv / (nv - 1), eps / (nv - 1)
    return 1 - eps, eps / nv


def blur(p, eps, data="eq33"):
    """Clean next-token distribution(s) p [..., V] -> observed-token distribution(s) under the channel."""
    keep, spread = channel(eps, p.shape[-1], data)
    return keep * p.clamp_min(0) + spread


def load_ops(spec, device):
    """Per-factor operators T [V_n, d_n, d_n], one-vectors, normalised initial states and component types of a spec."""
    import sys
    sys.path.insert(0, os.path.join(HERE, "..", ".."))
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from fwh_core.generative_processes.builder import build_matrices_from_spec
    types, mats, norms, init = build_matrices_from_spec(spec)
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64, device=device)
    T = [t(m[0]) for m in mats]  # variant 0 (independent factors have one variant)
    one = [torch.ones(m.shape[1], dtype=torch.float64, device=device) if c == "hmm" else t(n[0])
           for c, m, n in zip(types, T, norms)]
    init = [t(s[0] if np.asarray(s).ndim == 2 else s) for s in init]
    init = [s / (s @ o) for s, o in zip(init, one)]
    return T, one, init, list(types)


class Theory:
    """The exact theory of one process: factor n has sub-token vocabulary v[n] and state dimension d[n]; a joint token is
    x = ((z_0 v_1 + z_1) v_2 + z_2) ... (factor 0 most significant), and a joint state is the Kronecker product of the
    factor states in the same order."""

    def __init__(self, device, spec=None, name=None):
        self.dev = device
        self.spec = spec if spec is not None else PROCESSES[name or "3Me2Bl"]
        self.name = process_name(self.spec)
        self.T, self.one, self.init, self.types = load_ops(self.spec, device)
        self.n = len(self.T)
        self.v = [m.shape[0] for m in self.T]
        self.d = [m.shape[1] for m in self.T]
        self.NV, self.ND = math.prod(self.v), math.prod(self.d)
        self.slices = [slice(sum(self.d[:k]), sum(self.d[:k + 1])) for k in range(self.n)]  # factor k in concatenated beliefs
        self.net = [m.sum(0) for m in self.T]
        self.out = [torch.einsum("vij,j->iv", m, o) for m, o in zip(self.T, self.one)]

    @classmethod
    def of_runs(cls, device, root):
        """The theory of the process the finished runs under root (or the single run root) were trained on."""
        return cls(device, spec=run_spec(root) if os.path.isdir(os.path.join(root, ".hydra")) else sweep_spec(root))

    def channel(self, eps, data="eq33"):
        return channel(eps, self.NV, data)

    def decode(self, x):
        ids = []
        for v in reversed(self.v):
            ids.append(x % v)
            x = x // v
        return ids[::-1]

    def encode(self, ids):
        x = ids[0]
        for n in range(1, self.n):
            x = x * self.v[n] + ids[n]
        return x

    def kron(self, vs):
        r = vs[0]
        for v in vs[1:]:
            r = torch.einsum("bi,bj->bij", r, v).flatten(1)
        return r

    def apply(self, s, ms):
        """Joint states s [B, ND] times per-factor matrices ms (each [d, d] or [B, d, d])."""
        b = s.shape[0]
        for n, m in enumerate(ms):
            a = s.reshape(b, math.prod(self.d[:n]), self.d[n], -1)
            s = torch.einsum("bxiy,bij->bxjy" if m.dim() == 3 else "bxiy,ij->bxjy", a, m).reshape(b, -1)
        return s

    def marginals(self, s):
        s = s.reshape(-1, *self.d)
        out = []
        for n in range(self.n):
            r = s
            for m in reversed(range(self.n)):
                if m != n:
                    r = torch.tensordot(r, self.one[m], dims=([m + 1], [0]))
            out.append(r)
        return out

    def joint_out(self, s):
        b = s.shape[0]
        for n in range(self.n):
            s = torch.einsum("bxiy,iv->bxvy", s.reshape(b, math.prod(self.v[:n]), self.d[n], -1), self.out[n])
        return s.reshape(b, -1)

    def product_out(self, ms):
        return self.kron([m @ o for m, o in zip(ms, self.out)])

    def step_factor(self, st, ids):
        new = []
        for n in range(self.n):
            s = torch.einsum("bi,bij->bj", st[n], self.T[n][ids[n]])
            new.append(s / (s @ self.one[n])[:, None])
        return new

    def ops(self, ids):
        """Per-factor operators [B, d, d] of the sub-tokens ids."""
        return [self.T[n][ids[n]] for n in range(self.n)]

    def eq33_update(self, s, Tk, eps):
        """Unnormalised Eq. 33 update of joint states s [B, ND] on an observed token with per-factor operators Tk."""
        keep, spread = self.channel(eps)
        return keep * self.apply(s, Tk) + spread * self.apply(s, self.net)

    def local_update(self, st, Tk, eps):
        """Noise-aware per-factor trackers (eq33 data): factor n's sub-token is replaced with probability 1 - keep by a
        uniform sub-token, and the factors are updated separately. Returns the normalised per-factor states."""
        keep, _ = self.channel(eps)
        new = []
        for n in range(self.n):
            t = keep * torch.einsum("bi,bij->bj", st[n], Tk[n]) + ((1 - keep) / self.v[n]) * (st[n] @ self.net[n])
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
                ids = [torch.multinomial((st[n] @ self.out[n]).clamp_min(0), 1, generator=gen)[:, 0] for n in range(self.n)]
                st = self.step_factor(st, ids)
                x = self.encode(ids)
                # Eq. 33: with probability eps, replace by a uniformly random OTHER token
                flip = torch.rand(b, generator=gen, device=self.dev) < eps
                shift = torch.randint(1, self.NV, (b,), generator=gen, device=self.dev)
                x = torch.where(flip, (x + shift) % self.NV, x)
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


def build_model(device, nv):
    """The paper's transformer (transformer_canonical) for nv tokens plus BOS (token nv)."""
    from transformer_lens import HookedTransformer, HookedTransformerConfig
    return HookedTransformer(HookedTransformerConfig(
        d_model=120, d_head=40, n_heads=3, n_layers=4, n_ctx=9, d_mlp=480, d_vocab=nv + 1, act_fn="relu",
        normalization_type="LN", device=device, seed=7)).eval()


def run_spec(run):
    """The factor spec a run was trained on, from its saved Hydra config."""
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(os.path.join(run, ".hydra", "config.yaml"))
    return OmegaConf.to_container(cfg.generative_process.instance.spec, resolve=False)


def sweep_spec(root):
    """The factor spec shared by every finished run under root (an error if they differ)."""
    specs = [run_spec(r) for r in finished_runs(root).values()]
    assert specs, f"no finished runs under {root}"
    assert all(s == specs[0] for s in specs), f"the runs under {root} were trained on different processes"
    return specs[0]


def results_dir(root):
    """<process>/results for a sweep folder <process>/runs/<sweep> (created if missing)."""
    parts = os.path.normpath(os.path.abspath(root)).split(os.sep)
    assert "runs" in parts, f"expected a sweep folder <process>/runs/<sweep>, got {root}"
    out = os.sep.join(parts[:len(parts) - 1 - parts[::-1].index("runs")] + ["results"])
    os.makedirs(out, exist_ok=True)
    return out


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
