# Noise sweep: factored vs joint beliefs at large ε

This folder adds one experiment to the `factored-reps` code from arXiv:2602.02385 ("Transformers learn factored
representations"). It extends the paper's noisy-channel experiment (Section 4.3, Appendix C.4, Eq. 33) to larger noise.
It asks a single question: does the trained transformer hold the **factored** belief or the **joint** belief?

Everything else in the repository is the original code. Nothing outside this folder was changed, apart from
`.gitignore` at the repository root.

## Start here

| File | What it is |
|---|---|
| `discrepancy.pdf` (source: `discrepancy.tex`) | A small, rough note showing that the published code's noisy channel is _not_ the paper's Eq. 33. In the code, the corrupted token also drives the factors, so the exact belief stays a product state (joint = factored) at every ε. In other words, the authors' code in this repo implements the ε-independent update from Appendix A.4 but the paper seems to talk about the ε-dependent noisy update. I plan to make the explanation more pedagogical in the near future.|
| `discussion_2026-12-03_to_12-07.pdf` | Record of the discussion that shaped the later analyses. It covers which "factored" belief to compare against (ε-dependent projection vs ε-independent local update), plain KL comparisons, and what N95 can and cannot show. |

## Two kinds of training data

- **`eq33`**: the channel as written in the paper. The factors evolve with the clean token, and the observer sees a copy that has
  been corrupted with probability ε. Here the joint and factored beliefs genuinely differ. This is what the analyses use.
- **`repo`**: the channel as implemented in the published code (`fwh_core/generative_processes/factored_generative_process.py`).
  Here the joint and factored beliefs are identical, as `discrepancy.pdf` explains.

For `eq33` data, ε follows Eq. 33 exactly (as bsg does): with probability ε the token is replaced by a uniformly random
*other* token, so T_obs(x) = (1 − ε) T(x) + ε/431 · Σ_{y≠x} T(y). The single definition is `analyze.channel`, and the
training generator `eq33.py` matches it. Pure noise is ε = 431/432, and at ε = 1 the observed token is never the clean
one. For `repo` data, ε is the published code's `noise_epsilon`: the replacement is a uniform draw from all 432 tokens,
possibly the same one.

Runs and results produced before this change used the any-token convention for `eq33` as well. A run at ε then equals
Eq. 33 at ε · 431/432. The difference is negligible: the exact predictions differ by KL ≈ 1.5e-7 nats at ε = 0.5, against
joint-vs-factored gaps of about 1e-4.

## Training code

| File | Role |
|---|---|
| `eq33.py` | The Eq. 33 generative process: a subclass of the repo's `FactoredGenerativeProcess`. |
| `launch.py` | Registers `eq33.py` as `fwh_core.generative_processes.eq33`, then runs the unmodified `experiments/training/run.py`. |
| `sweep.py` | Runs a sweep over ε with the paper's config `repro_noise_eps_0.5`, including its LR scheduler. Defaults: `eq33` data, ε ∈ {0.02, 0.1, 0.2, 0.25, 0.4, 0.5, 0.6, 0.7, 0.75}, 250k steps, batch 5,000, two runs at a time, 81 log-spaced checkpoints per run. `--data repo` uses the published channel instead. Finished runs are skipped, so it can be restarted, and `--dry-run` prints the commands. |

Run with the repository's virtual environment, from this folder: `../../.venv/Scripts/python.exe sweep.py`.
On an RTX 5080 a pair of runs takes about 6 hours, so the default sweep takes about 30 hours.

**Raw data: `runs/<sweep>/eps_<ε>/`** (git-ignored). Each run holds the Hydra config (`.hydra/`), `train.log`, a `DONE`
marker and `checkpoints/<step>/model.pt`.

| Sweep | Runs |
|---|---|
| `runs/eq33_250k_b5000` | The default sweep above. Checkpoints at steps 0–10, then 16 per decade, plus step 249,999. |
| `runs/eq33`, `runs/repo` | The first sweep (made by an earlier version of the sweep script): ε ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 1.0}, 10,000 steps, batch 10,000, the any-token channel. Checkpoints every step up to 10, every 10 up to 500, every 50 up to 1,000, then every 250, plus step 9,999. The `eps_1.0` runs are pure noise, so they serve as a control: what a network learns when the data carry no information. |

## Analysis code (outputs go to `results/`)

`analyze.py` is the shared library: the channel, the exact filters and references, the model loader, and helpers that
find runs and checkpoints. The scripts compare the model with references computed exactly from the generative process.
The content analyses read the belief from the model's next-token distribution, so no probe is needed: for ε < 1, two
different beliefs give two different predictions.

`--runs` picks the sweep (default `runs/eq33_250k_b5000`), and `--plot` draws from saved results without recomputing.

| Script | Question | Output |
|---|---|---|
| `kl_compare.py` | KL from the model to five references: joint, projected factored (ε-dependent), ADF, ε-independent factored, uniform. | `kl_compare_<sweep>.json` |
| `belief_match.py` | Where the model sits between factored (0) and joint (1), measured along the joint-only correction, with a jackknife error. Includes a calibration self-test (`--selftest`). | `belief_match_<sweep>.json`, `.png` with `--plot` |
| `theory_gap.py` | How far apart the joint and projected-factored beliefs are, as a function of ε (no network). | `theory_gap.json`, `.png` with `--plot` |
| `geometry.py` | How the belief is stored, over training, for one run: CEV and N95, linear probes onto the factor beliefs (Fig. 2a), and vary-one PCs, N95 and R² per factor (App. H.1.1). A figure and a GIF, like bsg's. | `<run>/geometry.npz`, `.png`, `.gif` |

The saved results for the first sweep are `results/kl_compare_eq33.json` and `results/belief_match_eq33.json`.

## Findings so far (first sweep: 10k-step runs, `eq33` data)

- The model is far from the **ε-independent** factored belief at every ε and checkpoint. At ε ≥ 0.4 that belief predicts
  worse than uniform.
- The **joint** and **projected-factored** beliefs are too close (KL ≈ 1e-4 at ε = 0.5) to be separated by KL at this
  training length. The model's own error is about 8e-4.
- At ε = 0.8–0.9, within 10k steps, the model stays close to uniform. Its departures from uniform are comparable to
  those of the pure-noise control.
- N95 alone cannot separate joint from projected-factored. Written compactly, both need about 10 dimensions at 95% variance;
  they differ only in low-variance directions (see the discussion PDF).
- Next: the 250k-step sweep (`runs/eq33_250k_b5000`), analysed with `kl_compare.py`, `belief_match.py` and `geometry.py`.
  Still to do: a direct test for the cross-factor correlation directions.
