# 3Me2Bl: three Mess3 and two Bloch Walk factors

The paper's five-factor process (`experiments/training/configs/generative_process/3mess3_2tom_quantum.yaml`,
`analyze.PROCESSES["3Me2Bl"]`): three Mess3 factors (x = 0.15, a = 0.6; 3 states, 3 sub-tokens each) and two Bloch Walk
factors (α = 1, β = 3; 3-dimensional states, 4 sub-tokens each). 432 joint tokens. Shared code in
[../README.md](../README.md).

## Runs: `runs/eq33_250k_b5000`

`python sweep.py --process 3Me2Bl`: `eq33` data, ε ∈ {0.02, 0.1, 0.2, 0.25, 0.4, 0.5, 0.6, 0.7, 0.75}, 250k steps,
batch 5,000, two runs at a time, 81 checkpoints per run. On an RTX 5080 a pair took about 6.1 hours and the sweep about
32 hours. Checkpoints and logs are git-ignored; the figures and `geometry.npz` are committed with `git add -f`.

## Results: `results/`

| File | From |
|---|---|
| `kl_compare_3Me2Bl_250k_b5000.json`, `.png` | `python kl_compare.py --runs 3Me2Bl/runs/eq33_250k_b5000 [--plot]` |
| `belief_match_eq33_250k_b5000.json`, `.png` | `python belief_match.py --runs 3Me2Bl/runs/eq33_250k_b5000 [--plot]` |
| `theory_gap.json`, `.png` | `python theory_gap.py --process 3Me2Bl [--plot]` |
| `runs/eq33_250k_b5000/eps_<ε>/geometry.*`, `runs/eq33_250k_b5000/cev_grid.*` | `python geometry.py 3Me2Bl/runs/eq33_250k_b5000/eps_* [--grid]` |

## Findings (step 249,999)

| ε | 0.02 | 0.1 | 0.2 | 0.25 | 0.4 | 0.5 | 0.6 | 0.7 | 0.75 |
|---|---|---|---|---|---|---|---|---|---|
| position (0 = proj, 1 = joint) | 0.22 | 0.65 | 0.65 | 0.65 | 0.72 | 0.65 | 0.64 | 0.68 | 0.28 |
| excess loss, model | 2.2e-4 | 2.4e-4 | 2.4e-4 | 1.9e-4 | 1.1e-4 | 6.3e-5 | 4.6e-5 | 2.5e-5 | 2.0e-5 |
| excess loss, proj | 2.3e-5 | 1.3e-4 | 1.9e-4 | 1.9e-4 | 1.5e-4 | 1.0e-4 | 5.8e-5 | 2.4e-5 | 1.3e-5 |
| closest by KL(model ‖ ·) | proj | joint | joint | joint | joint | joint | joint | joint | ADF |
| N95 | 13 | 19 | 38 | 38 | 38 | 32 | 19 | 16 | 12 |

Position from `belief_match.py` (standard errors < 0.002; s = 0.98–1.00). Excess loss = KL(joint ‖ ·), nats per token.
N95 of the exact beliefs: factored 9–10, joint 108–136.

- Position over training: still rising at 250k in every run. At ε = 0.1–0.25 it dips to −0.03 to −0.09 around steps
  1k–5k.
- By KL(model ‖ ·) (all 81 checkpoints), the closest reference is uniform until 450–12,000 steps, then last token until
  1,000–35,000 steps (both later at higher ε), then ADF; the joint from 35k–180k steps on at ε = 0.1–0.7.
- N95 collapses to 3–4 at the end of the plateau, then grows. Linear probes: R² ≥ 0.98 for every factor at every ε.
  Vary-one, 2 PCs: R² ≥ 0.96 at ε ≤ 0.4, 0.48–0.93 at ε ≥ 0.5.
- `belief_match.py` also reads factored predictors with short memory as partly joint (`../belief_metrics.pdf`, metric A).
