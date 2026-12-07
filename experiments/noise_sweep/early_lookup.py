"""Is the faint early signal a last-token lookup, or does it use the token history?  (Eq. 33 data)

1. table fraction: share of the model's (centred) log-probability variance that is a function of the last token alone
   (and position), over contexts of >= 2 tokens. 1.0 = pure last-token lookup.
2. history coefficient: regress the model's centred log-probs on L = log p(next | last token only) and H = log p(next | full
   history) - L, both from the exact joint. H coefficient ~0 = lookup; ~ L coefficient = full-history joint belief.
Both in the same weighting as fit_position. References: exact predictors tempered to a faint copy, and the noise-trained control."""

import json
import os

import torch

import analyze as A
import early_phase as E

N, CH = 50_000, 2500
STEPS = {"0.5": [100, 300, 500, 800, 1000, 1250, 1500], "0.6": [300, 500, 800, 1000, 1250, 1500, 2000, 2500],
         "0.7": [500, 1000, 1500, 2000, 2500, 3000, 4000, 5000], "0.8": [1000, 2000, 3000, 4000, 5000, 6000, 8000, 9999],
         "0.9": [1000, 3000, 5000, 7000, 9999]}


def wls2(y, L, H, w):
    s = lambda p, q: (w * p * q).sum()
    a11, a12, a22 = s(L, L), s(L, H), s(H, H)
    b1, b2 = s(L, y), s(H, y)
    det = a11 * a22 - a12 ** 2
    return (b1 * a22 - b2 * a12) / det, (b2 * a11 - b1 * a12) / det


def wc(l, w):
    return l - (w * l).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)


if __name__ == "__main__":
    th = A.Theory("cuda")
    model = A.build_model("cuda")
    res = {}
    for e, st in STEPS.items():
        eps = float(e)
        conds = {}
        for s in st:
            for which, run in (("own", f"eps_{e}"), ("ctl", "eps_1.0")):
                p = os.path.join(A.HERE, "runs", "eq33", run, "checkpoints", str(s), "model.pt")
                conds[f"{which}:{s}"] = torch.load(p, map_location="cuda", weights_only=True)
        tab, tot, cnt, coef = {}, {}, {}, {}
        gen = torch.Generator(device="cuda").manual_seed(777)
        names = list(conds) + ["ref:joint", "ref:last_joint", "ref:marginals"]
        sumL = {k: torch.zeros(2, 2 + 3) for k in names}
        for c0 in range(0, N, CH):
            x = th.sample("eq33", CH, 7, eps, gen)
            ref = E.references(th, x, eps)
            inp = torch.cat([torch.full((CH, 1), A.NV, device="cuda"), x], 1)
            pj, lj = ref["joint"], ref["last_joint"]
            sel = slice(1, None)  # contexts of >= 2 tokens, where 'last token' and 'history' differ
            w = pj[:, sel]
            L, H = wc(lj[:, sel].log(), w), wc(pj[:, sel].log(), w) - wc(lj[:, sel].log(), w)
            tk = x[:, sel]  # the last observed token of each context
            for k in names:
                if k.startswith("ref:"):
                    q = (ref[k[4:]].log() * 0.01).softmax(-1)[:, sel]
                else:
                    with torch.no_grad():
                        model.load_state_dict(conds[k])
                        q = model(inp)[:, 1:].double().softmax(-1)[..., :A.NV][:, sel]
                        q = q / q.sum(-1, keepdim=True)
                y = wc(q.log(), w)
                a, h = [], []
                # weighted least squares on L and H, pooled over contexts
                s_ = lambda p1, q1: (w * p1 * q1).sum().item()
                acc = torch.tensor([s_(L, L), s_(L, H), s_(H, H), s_(L, y), s_(H, y)], dtype=torch.float64)
                coef.setdefault(k, []).append(acc)
                yu = q.log() - q.log().mean(-1, keepdim=True)  # unweighted, for the table share
                for pos in range(6):
                    key = (k, pos)
                    t = tab.setdefault(key, torch.zeros(A.NV, A.NV, dtype=torch.float64, device="cuda"))
                    n_ = cnt.setdefault(pos, torch.zeros(A.NV, dtype=torch.float64, device="cuda"))
                    t.index_add_(0, tk[:, pos], yu[:, pos])
                    if k == names[0]:
                        n_.index_add_(0, tk[:, pos], torch.ones(CH, dtype=torch.float64, device="cuda"))
                    tot[key] = tot.get(key, 0.0) + yu[:, pos].pow(2).sum().item()
        out = {}
        for k in names:
            m = torch.stack(coef[k]).sum(0)
            det = m[0] * m[2] - m[1] ** 2
            cL, cH = (m[3] * m[2] - m[4] * m[1]) / det, (m[4] * m[0] - m[3] * m[1]) / det
            frac = []
            for pos in range(6):
                between = float((tab[(k, pos)] ** 2 / cnt[pos].clamp_min(1)[:, None]).sum())
                frac.append(between / tot[(k, pos)])
            out[k] = {"cL": float(cL), "cH": float(cH), "table_frac": sum(frac) / 6}
        res[e] = out
        print(f"eps={e}", flush=True)
        for k in names[-3:]:
            print(f"   {k:16s} L coef={out[k]['cL']:.5f}  H coef={out[k]['cH']:.5f}  table share={out[k]['table_frac']:.3f}")
        for s in st:
            o, c = out[f"own:{s}"], out[f"ctl:{s}"]
            print(f"   step {s:5d} own: L coef={o['cL']:+.5f} H coef={o['cH']:+.5f} (H/L {o['cH'] / o['cL']:+.2f}) table share={o['table_frac']:.3f} | "
                  f"control: L={c['cL']:+.5f} H={c['cH']:+.5f} table={c['table_frac']:.3f}", flush=True)
        del tab, tot, cnt
        torch.cuda.empty_cache()
    json.dump(res, open(os.path.join(A.HERE, "results", "early_lookup.json"), "w"))
