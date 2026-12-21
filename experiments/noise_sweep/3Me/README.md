# 3Me: three Mess3 factors

The first three factors of the paper's process alone (`analyze.PROCESSES["3Me"]`): three Mess3 factors (x = 0.15,
a = 0.6; 3 states, 3 sub-tokens each) behind the same Eq. 33 channel. 27 joint tokens. Model, training and analyses as
for [../3Me2Bl](../3Me2Bl/); shared code in [../README.md](../README.md). bsg's `configs/factored_noise.yaml` uses the
same factors and channel.

## Runs: `runs/eq33_250k_b5000`

`python sweep.py --process 3Me`: `eq33` data, ε ∈ {0.02, 0.1, 0.2, 0.25, 0.4, 0.5, 0.6, 0.7, 0.75}, 250k steps, batch
5,000, 81 checkpoints per run. On an RTX 5080 the sweep took 25 hours: three pairs of 5.6 h, then the last three runs
together (`--parallel 3`, 8.2 h). Checkpoints and logs are git-ignored; the figures and `geometry.npz` are committed
with `git add -f`.

## Results: `results/`

| File | From |
|---|---|
| `kl_compare_eq33_250k_b5000.json`, `.png` | `python kl_compare.py --runs 3Me/runs/eq33_250k_b5000 [--plot]` |
| `belief_match_eq33_250k_b5000.json`, `.png` | `python belief_match.py --runs 3Me/runs/eq33_250k_b5000 [--plot]` |
| `kl_references.json` | `python kl_compare.py --process 3Me --part1` |
| `theory_gap.json`, `.png` | `python theory_gap.py --process 3Me [--plot]` |
| `runs/eq33_250k_b5000/eps_<ε>/geometry.*`, `runs/eq33_250k_b5000/cev_grid.*` | `python geometry.py 3Me/runs/eq33_250k_b5000/eps_* [--grid]` |

## Findings (step 249,999)

| ε | 0.02 | 0.1 | 0.2 | 0.25 | 0.4 | 0.5 | 0.6 | 0.7 | 0.75 |
|---|---|---|---|---|---|---|---|---|---|
| position (0 = proj, 1 = joint) | −0.02 | 0.19 | 0.43 | 0.52 | 0.62 | 0.60 | 0.57 | 0.42 | 0.27 |
| excess loss, model | 1.2e-5 | 1.4e-5 | 1.3e-5 | 1.1e-5 | 7.0e-6 | 5.6e-6 | 3.9e-6 | 1.7e-6 | 1.6e-6 |
| excess loss, proj | 1.2e-7 | 2.1e-6 | 5.3e-6 | 6.5e-6 | 6.9e-6 | 5.1e-6 | 2.9e-6 | 1.1e-6 | 5.6e-7 |
| closest by KL(model ‖ ·) | proj | proj | joint | joint | joint | joint | joint | joint | ADF |
| N95 | 7 | 7 | 7 | 7 | 7 | 7 | 8 | 7 | 7 |

Position from `belief_match.py` (standard errors ≤ 0.002; s = 0.98–1.00). Excess loss = KL(joint ‖ ·), nats per token.
N95 of the exact beliefs: factored 6, joint 17–18.

- Position over training (ε ≥ 0.1): about 1 or above in the first ~2k steps, lowest (0.11–0.35) between 30k and 140k
  steps, then rising; still rising at 250k for ε ≥ 0.2. At ε = 0.02 it falls to about 0 by ~35k steps and stays there.
- By KL(model ‖ ·) (all 81 checkpoints): uniform is the closest reference until 70–2,000 steps (later at higher ε), then
  last token for one to three checkpoints. Joint, proj and ADF are within 2% of each other up to 50k steps at every ε.
- N95 reaches 7 between 2k and 16k steps and stays there. Linear probes: R² ≥ 0.997 for every factor at every ε.
  Vary-one, 2 PCs: R² 0.93–0.98 at ε ≤ 0.6, 0.74–0.94 at ε = 0.7–0.75.
- `belief_match.py` also reads factored predictors with short memory as partly joint (`../belief_metrics.pdf`, metric A).

## Exact numbers (no network)

From `results/kl_references.json` and `theory_gap.json`, 20,000 sequences per ε, positions 1–7. KL in nats per token.

| ε | 0.02 | 0.1 | 0.2 | 0.25 | 0.4 | 0.5 | 0.6 | 0.7 | 0.75 |
|---|---|---|---|---|---|---|---|---|---|
| KL(joint ‖ proj) | 1.2e-7 | 2.1e-6 | 5.3e-6 | 6.5e-6 | 6.9e-6 | 5.1e-6 | 2.9e-6 | 1.1e-6 | 5.6e-7 |
| KL(joint ‖ ADF) | 1.8e-7 | 3.0e-6 | 7.1e-6 | 8.4e-6 | 8.3e-6 | 5.9e-6 | 3.2e-6 | 1.2e-6 | 5.8e-7 |
| KL(joint ‖ ε-independent) | 8.4e-6 | 1.8e-4 | 5.7e-4 | 7.8e-4 | 1.3e-3 | 1.4e-3 | 1.3e-3 | 9.6e-4 | 7.4e-4 |
| KL(joint ‖ last token only) | 5.0e-3 | 3.8e-3 | 2.5e-3 | 2.0e-3 | 8.4e-4 | 4.0e-4 | 1.6e-4 | 4.4e-5 | 1.9e-5 |
| KL(joint ‖ uniform) | 2.6e-2 | 1.8e-2 | 1.2e-2 | 8.9e-3 | 3.5e-3 | 1.6e-3 | 6.3e-4 | 1.8e-4 | 7.5e-5 |
| 3Me2Bl: KL(joint ‖ proj) | 2.3e-5 | 1.3e-4 | 1.9e-4 | 1.9e-4 | 1.5e-4 | 1.0e-4 | 5.8e-5 | 2.4e-5 | 1.3e-5 |

## Checks of the code (before training)

- The generalized code reproduces the committed 3Me2Bl results exactly.
- Joint, proj and ADF predictions match bsg's independent implementation (`bsg/processes.py`) to 1e-16, and bsg's
  published per-position KLs within Monte Carlo error.
- The training data's adjacent-token law matches the exact one (χ²/dof ≈ 1).
- `belief_match.py --process 3Me --selftest`: factored variants read 0, joint variants 1.
