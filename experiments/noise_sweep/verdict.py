"""Apply DECISION_RULE.md to results/partition.json and print, per epsilon (Eq. 33 data), every checkpoint's content call."""

import json
import os

import analyze as A

R = json.load(open(os.path.join(A.HERE, "results", "partition.json")))
EPS = ["0.5", "0.6", "0.7", "0.8", "0.9"]


def content(r):
    a, b, sa, sb = r["a"], r["b"], r["a_se"], r["b_se"]
    if not (a > 0.2 and a > 5 * sa):
        return "not learned"
    ratio, se = b / a, abs(sb / a) + abs(b / a) * (sa / a)
    if abs(ratio) + 2 * se < 0.25:
        return "product"
    if ratio - 2 * se > 0.5:
        return "joint"
    return "undecided"


if __name__ == "__main__":
    for e in EPS:
        rows = R.get(f"eq33|{e}|own")
        if not rows:
            print(f"eps={e}: missing")
            continue
        null = {r["step"]: r for r in R[f"eq33|{e}|null"]}
        calls = [(r["step"], content(r)) for r in rows]
        learned = [c for c in calls if c[1] != "not learned"]
        count = {k: sum(1 for _, c in calls if c == k) for k in ("not learned", "product", "joint", "undecided")}
        print(f"\n=== eps={e}: {count}; first learned step {learned[0][0] if learned else None}")
        for r in rows:
            s = r["step"]
            if s in (0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 9999):
                site = r["sites"]["blocks.2.hook_resid_post"]
                nsite = null[s]["sites"]["blocks.2.hook_resid_post"]
                print(f"  step {s:5d} a={r['a']:+.3f}±{r['a_se']:.3f} b={r['b']:+.3f}±{r['b_se']:.3f} b/a={r['b'] / r['a'] if abs(r['a']) > 1e-6 else float('nan'):+.2f} "
                      f"call={content(r):11s} | L2 own: M={site['M']:.2f} T={site['T']:.3f} cond_uJ={site['cond_uJ']:+.4f} cond_T={site['cond_T']:+.4f} n95={site['n95']:3d} "
                      f"ov={site['ov_enc']:.3f} | control: M={nsite['M']:.2f} T={nsite['T']:.3f} cond_uJ={nsite['cond_uJ']:+.4f} cond_T={nsite['cond_T']:+.4f} "
                      f"| f={[round(site['f%d' % n], 2) for n in range(5)]}")
