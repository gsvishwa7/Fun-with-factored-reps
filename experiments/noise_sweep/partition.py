"""What belief does each checkpoint hold and how is it stored?  (all runs, all checkpoints, every layer)

For every layer: share of activation VARIANCE that is a linear function of, adding blocks in this order (two-fold held out),
   pos : position only                          M  : the factors' marginals of the exact posterior (direct sum)
   Mp  : marginals of per-factor local trackers  T  : product-of-marginals tensor (products of marginals)
   J   : the exact joint posterior (correlations no product belief has)
and, symmetrically, the variance that ONLY T explains (uT, given M, Mp, J) and ONLY J explains (uJ, given M, Mp, T).
Also: overlap of the factors' subspaces (Eq. 43), N95, and the output-level a, b of fit_position.py, KLs.
Repo data: the exact posterior IS the product, so J = T and there are no Mp/J blocks.

Controls, per noise level: ideal representations, optimal-predictor outputs, the same run at step 0, and the eps=1.0 network
(trained on pure noise, so it has nothing to represent) evaluated on this noise level's data and beliefs.
Results: results/partition.json (resumable; keyed "data|eps|run" where run is own or null)."""

import json
import os
import sys
import time

import torch

import analyze as A
import fit_position as F

N, CH, L = 10000, 500, 7
SITES = ["blocks.0.hook_resid_pre"] + [f"blocks.{i}.hook_resid_post" for i in range(4)]
OUT = os.path.join(A.HERE, "results", "partition.json")


def beliefs(th, data, x, eps):
    """Exact posterior (243), its marginals (15) and noise-aware per-factor local trackers (15) after 1..7 tokens."""
    b = len(x)
    onej = th.kron([o[None] for o in th.one])[0]
    J = th.kron([i.expand(b, -1) for i in th.init])
    fac = [i.expand(b, -1) for i in th.init]
    loc = [i.expand(b, -1) for i in th.init]
    js, ms, ls = [], [], []
    for l in range(x.shape[1]):
        ids = th.decode(x[:, l])
        Tk = [th.T[n][ids[n]] for n in range(5)]
        if data == "repo":
            fac = th.step_factor(fac, ids)
            J, m, lo = th.kron(fac), fac, fac
        else:
            new = (1 - eps) * th.apply(J, Tk) + (eps / A.NV) * th.apply(J, th.net)
            J = new / (new @ onej)[:, None]
            m = th.marginals(J)
            up = []
            for n in range(5):
                t = (1 - eps) * torch.einsum("bi,bij->bj", loc[n], Tk[n]) + (eps / A.V_SIZES[n]) * (loc[n] @ th.net[n])
                up.append(t / (t @ th.one[n])[:, None])
            loc = lo = up
        js.append(J), ms.append(torch.cat(m, 1)), ls.append(torch.cat(lo, 1))
    return torch.stack(js, 1), torch.stack(ms, 1), torch.stack(ls, 1)


class Partition:
    """Two-fold held-out nested regressions with the feature Gram matrices factorised once."""

    def __init__(self, blocks, dev):
        self.names = list(blocks)
        n, X = N * L, torch.cat(list(blocks.values()), 1)
        ix, c = {}, 0
        for k, v in blocks.items():
            ix[k] = list(range(c, c + v.shape[1]))
            c += v.shape[1]
        self.ix = ix
        seq = torch.arange(N, device=dev).repeat_interleave(L)
        self.folds = []
        sd = X.std(0)
        live = sd > 1e-9  # Bloch Walk's first coordinate is the constant 1/3: it carries nothing beyond the intercept
        self.Z = torch.where(live, (X - X.mean(0)) / sd.clamp_min(1e-9), torch.zeros_like(X))
        self.Z[:, ix["pos"]] = X[:, ix["pos"]]  # position one-hots carry the constant
        chain, cur = [], []
        for k in self.names:
            cur = cur + ix[k]
            chain.append(list(cur))
        self.sets = {"+".join(self.names[: i + 1]): s for i, s in enumerate(chain)}
        self.keys = list(self.sets)
        if "tok" not in ix:
            for n in range(5):
                self.sets[f"F{n}"] = ix["pos"] + ix["M"][3 * n:3 * n + 3]
        if "J" in ix:
            self.sets["noT"] = [i for k in self.names if k != "T" for i in ix[k]]
            self.sets["noJ"] = [i for k in self.names if k != "J" for i in ix[k]]
        self.masks = [(seq < N // 2).nonzero()[:, 0], (seq >= N // 2).nonzero()[:, 0]]
        for tr, te in ((0, 1), (1, 0)):
            Ztr, Zte = self.Z[self.masks[tr]], self.Z[self.masks[te]]
            Gtr, Gte = Ztr.T @ Ztr, Zte.T @ Zte
            inv = {}
            for k, s in self.sets.items():
                g = Gtr[s][:, s]
                g = g + 1e-8 * g.diagonal().mean() * torch.eye(len(s), device=dev, dtype=g.dtype)
                inv[k] = torch.linalg.cholesky(g)
            self.folds.append((self.masks[tr], self.masks[te], Gte, inv))

    def __call__(self, Y):
        """dict of shares of total variance (test), averaged over the two folds."""
        acc = {}
        for tr, te, Gte, inv in self.folds:
            Ztr, Zte, Ytr, Yte = self.Z[tr], self.Z[te], Y[tr], Y[te]
            tot = (Yte - Yte.mean(0)).pow(2).sum()
            cyt, cye = Ztr.T @ Ytr, Zte.T @ Yte
            yy = Yte.pow(2).sum()
            r = {}
            for k, s in self.sets.items():
                W = torch.cholesky_solve(cyt[s], inv[k])
                rss = yy - 2 * (W * cye[s]).sum() + (W * (Gte[s][:, s] @ W)).sum()
                r[k] = float(1 - rss / tot)
            for k, v in r.items():
                acc.setdefault(k, []).append(v)
        m = {k: sum(v) / 2 for k, v in acc.items()}
        out = {"pos": m["pos"]}
        for a, b in zip(self.keys[:-1], self.keys[1:]):
            out[b.split("+")[-1]] = m[b] - m[a]
        full = m[self.keys[-1]]
        out["unexpl"] = 1 - full
        if "noT" in m:
            out["uT"], out["uJ"] = full - m["noT"], full - m["noJ"]
        else:
            out["uT"] = out.get("T", 0.0)
        for n in range(5):
            if f"F{n}" in m:
                out[f"f{n}"] = m[f"F{n}"] - m["pos"]
        out["folddiff"] = max(abs(v[0] - v[1]) for v in acc.values())
        return out


def overlaps(Y, M, pos):
    """Mean pairwise Eq. 43 overlap of the five factors' 2-dim subspaces, encoding (Y ~ M) and decoding (M ~ Y) regressions."""
    Yc, Mc = Y - Y.mean(0), M - M.mean(0)

    def mean_ov(bases):
        v = [float((bases[i].T @ bases[j]).pow(2).sum() / 2) for i in range(5) for j in range(i + 1, 5)]
        return sum(v) / len(v)

    X = torch.cat([pos, Mc], 1)
    g = X.T @ X
    W = torch.linalg.solve(g + 1e-10 * g.diagonal().mean() * torch.eye(len(g), device=Y.device, dtype=Y.dtype), X.T @ Yc)[pos.shape[1]:]
    enc = [torch.linalg.svd(W[3 * n:3 * n + 3], full_matrices=False)[2][:2].T for n in range(5)]
    G = Yc.T @ Yc
    D = torch.linalg.solve(G + 1e-8 * G.diagonal().mean() * torch.eye(len(G), device=Y.device, dtype=Y.dtype), Yc.T @ Mc)
    dec = [torch.linalg.svd(D[:, 3 * n:3 * n + 3], full_matrices=False)[0][:, :2] for n in range(5)]
    return mean_ov(enc), mean_ov(dec)


def n95(Y):
    C = torch.cov(Y.T)
    e = torch.linalg.eigvalsh(C).flip(0).clamp_min(0)
    return int(((e / e.sum()).cumsum(0) < 0.95).sum()) + 1


def describe(Y, P, M, pos, P2=None):
    d = P(Y)
    if P2 is not None:
        c = P2(Y)
        d.update({f"cond_{k}": c[k] for k in ("tok", "M", "Mp", "T", "J", "uT", "uJ", "unexpl") if k in c})
    d["n95"] = n95(Y)
    d["ov_enc"], d["ov_dec"] = overlaps(Y, M, pos)
    return d


def setup(th, data, eps, dev="cuda"):
    gen = torch.Generator(device=dev).manual_seed(2024)
    x = th.sample(data, N, L, eps, gen)
    js, ms, ls, pj, pf = [], [], [], [], []
    for c in x.split(CH):
        j, m, lo = beliefs(th, data, c, eps)
        a, b = th.references(data, c, eps)
        js.append(j), ms.append(m), ls.append(lo), pj.append(a), pf.append(b)
    J, M, Lo, pj, pf = map(torch.cat, (js, ms, ls, pj, pf))
    J, M, Lo = J.reshape(N * L, 243), M.reshape(N * L, 15), Lo.reshape(N * L, 15)
    T = torch.cat([th.kron(list(q.split(3, 1))) for q in M.split(20000)])
    pos = torch.nn.functional.one_hot(torch.arange(L, device=dev).repeat(N), L).double()
    blocks = {"pos": pos, "M": M, "Mp": Lo, "T": T, "J": J} if data == "eq33" else {"pos": pos, "M": M, "T": T}
    return x, pj, pf, M, T, J, pos, blocks


def pcs(X, k=120):
    C = X - X.mean(0)
    _, V = torch.linalg.eigh(C.T @ C)
    return C @ V[:, -k:]


def ideals(P, M, T, J, Lo, pos, pj, pf, data, P2):
    g = torch.Generator(device="cuda").manual_seed(1)
    q = lambda d: torch.linalg.qr(torch.randn(120, d, generator=g, device="cuda", dtype=torch.float64))[0].T
    lg = lambda p: (lambda z: pcs(z - z.mean(-1, keepdim=True)))(p.reshape(N * L, -1).clamp_min(1e-300).log())
    out = {"direct_sum": describe((M - M.mean(0)) @ q(15), P, M, pos, P2), "tensor_product": describe(pcs(T), P, M, pos, P2)}
    if data == "eq33":
        out["tensor_joint"] = describe(pcs(J), P, M, pos, P2)
        out["direct_sum_local"] = describe((Lo - Lo.mean(0)) @ q(15), P, M, pos, P2)
        out["outputs_factored"] = describe(lg(pf), P, M, pos, P2)
        out["outputs_joint"] = describe(lg(pj), P, M, pos, P2)
    else:
        out["outputs_exact"] = describe(lg(pj), P, M, pos, P2)
    return out


def checkpoint_rows(model, ckdir, steps, x, pj, pf, M, P, pos, P2, dev="cuda"):
    rows = []
    inp = torch.cat([torch.full((N, 1), A.NV, device=dev), x], 1)
    for s in steps:
        model.load_state_dict(torch.load(os.path.join(ckdir, str(s), "model.pt"), map_location=dev, weights_only=True))
        acts = {k: [] for k in SITES}
        mom, kmj, kmf, kfj = [], [], [], []
        with torch.no_grad():
            for i, c in enumerate(inp.split(CH)):
                logits, cache = model.run_with_cache(c, names_filter=SITES)
                for k in SITES:
                    acts[k].append(cache[k][:, 1:].double().flatten(0, 1))
                p = logits[:, 1:].double().softmax(-1)[..., :A.NV]
                p = p / p.sum(-1, keepdim=True)
                q, f = pj[i * CH:(i + 1) * CH], pf[i * CH:(i + 1) * CH]
                mom.append(F.moments(p, q, f).cpu())
                kmj.append(A.kl(p, q).mean(1)), kmf.append(A.kl(p, f).mean(1)), kfj.append(A.kl(f, q).mean(1))
        r = {"step": s, "sites": {}}
        ok = float((pj.log() - pf.log()).abs().max()) > 1e-9
        if ok:
            f_ = F.fit(torch.cat(mom), reps=100)
            r.update({k: f_[k] for k in ("a", "b", "a_se", "b_se")})
        else:  # repo data: factored and joint coincide, only 'a' exists
            m = torch.cat(mom).mean(0)
            r["a"] = float(m[3] / m[0])
        r["kl_m_j"], r["kl_m_f"], r["kl_f_j"] = [float(torch.cat(v).mean()) for v in (kmj, kmf, kfj)]
        for k in SITES:
            r["sites"][k] = describe(torch.cat(acts[k]), P, M, pos, P2)
        rows.append(r)
    return rows


if __name__ == "__main__":
    only_test = "--test" in sys.argv
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # keep Windows awake while this runs
    th = A.Theory("cuda")
    res = json.load(open(OUT)) if os.path.exists(OUT) and not only_test else {}
    model = A.build_model("cuda")
    for data in ("eq33", "repo"):
        for e in ("0.5", "0.6", "0.7", "0.8", "0.9"):
            eps = float(e)
            todo = [r for r in ("ideals", "own", "null") if f"{data}|{e}|{r}" not in res]
            if not todo or (only_test and e not in ("0.5", "0.8")):
                continue
            x, pj, pf, M, T, J, pos, blocks = setup(th, data, eps)
            Lo = blocks.get("Mp")
            P = Partition(blocks, "cuda")
            tok = torch.nn.functional.one_hot(x.reshape(-1), A.NV).double()
            P2 = Partition({"pos": pos, "tok": tok, **{k: v for k, v in blocks.items() if k != "pos"}}, "cuda")
            if "ideals" in todo:
                res[f"{data}|{e}|ideals"] = ideals(P, M, T, J, Lo, pos, pj, pf, data, P2)
                for k, v in res[f"{data}|{e}|ideals"].items():
                    print(data, e, f"{k:18s}", {a: round(b, 3) for a, b in v.items()}, flush=True)
            for which in ("own", "null"):
                if which not in todo:
                    continue
                run = f"eps_{e}" if which == "own" else "eps_1.0"
                ck = os.path.join(A.HERE, "runs", data, run, "checkpoints")
                steps = sorted(int(s) for s in os.listdir(ck))
                steps = [s for s in steps if s in (0, 300, 9999)] if only_test else steps
                t = time.time()
                rows = checkpoint_rows(model, ck, steps, x, pj, pf, M, P, pos, P2)
                res[f"{data}|{e}|{which}"] = rows
                print(f"{data} {e} {which}: {len(steps)} checkpoints in {time.time() - t:.0f}s  final a={rows[-1]['a']:.3f} b={rows[-1].get('b', float('nan')):+.3f} "
                      + " | ".join(f"{k.split('.')[1]}{'pre' if 'pre' in k else ''}: M={v['M']:.2f} T={v['T']:.3f} uJ={v.get('uJ', float('nan')):+.3f} n95={v['n95']}"
                                   for k, v in rows[-1]["sites"].items()), flush=True)
                if not only_test:
                    json.dump(res, open(OUT, "w"))
            del P, P2, tok, blocks, x, pj, pf, M, T, J
            torch.cuda.empty_cache()
