# Noise sweep: factored vs joint beliefs at large ε

This folder adds one experiment to the `factored-reps` code from arXiv:2602.02385 ("Transformers learn factored
representations"). It extends the paper's noisy-channel experiment (Section 4.3, Appendix C.4, Eq. 33) to large noise,
ε = 0.5–1.0. It asks a single question: does the trained transformer hold the **factored** belief or the **joint**
belief?

Everything else in the repository is the original code. Nothing outside this folder was changed, apart from
`.gitignore` at the repository root.

## Start here

| File | What it is |
|---|---|
| `discrepancy.pdf` (source: `discrepancy.tex`) | A small, rough note showing that the published code's noisy channel is _not_ the paper's Eq. 33. In the code, the corrupted token also drives the factors, so the exact belief stays a product state (joint = factored) at every ε. In other words, the authors' code in this repo implements the ε-independent update from Appendix A.4 but the paper seems to talk about the ε-dependent noisy update. I plan to make the explanation more pedagogical in the near future.|
| `discussion_2026-12-03_to_12-07.pdf` | Record of the discussion that shaped the later analyses. It covers which "factored" belief to compare against (ε-dependent projection vs ε-independent local update), plain KL comparisons, and what N95 can and cannot show. |
| `DECISION_RULE.md` | Decision rule written for the earlier `partition.py` analysis, with its known faults listed. It is kept for the record. Later analyses (`belief_match.py`, `kl_compare.py`) replace it. |

## Two kinds of training data

- **`eq33`**: the channel as written in the paper. The factors evolve with the clean token, and the observer sees a copy that has
  been corrupted with probability ε. Here the joint and factored beliefs genuinely differ. This is what most of the
  analyses use.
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
| `run_sweep.py` | Runs the whole sweep: both data types, ε ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 1.0}, 10,000 steps, batch 10,000, paper config `repro_noise_eps_0.5`. Finished runs are skipped, so it can be restarted. |

Run with the repository's virtual environment, from this folder: `../../.venv/Scripts/python.exe run_sweep.py`.
On an RTX 5080 an `eq33` run takes about 16 minutes and a `repo` run about 43 minutes.

**Raw data: `runs/<data>/eps_<ε>/`** (git-ignored, about 330 MB per run, 12 runs). Each run holds the Hydra config
(`.hydra/`), `train.log`, a `DONE` marker and `checkpoints/<step>/model.pt`. Checkpoints are saved every step up to 10,
every 10 up to 500, every 50 up to 1,000, then every 250, plus step 9,999. The `eps_1.0` runs are pure noise, so they
serve as a control: what a network learns when the data carry no information.

## Analysis code (outputs go to `results/`)

All of these compare the model's next-token distribution with reference distributions computed exactly from the
generative process. No probe is needed, because for ε < 1 two different beliefs give two different predictions.

| Script | Question | Output |
|---|---|---|
| `kl_compare.py` | **Simplest and most recent.** KL from the model to four references: joint, projected factored (ε-dependent), ε-independent factored, uniform. | `kl_compare.json` |
| `belief_match.py` + `plot_belief_match.py` | Where the model sits between factored (0) and joint (1), measured along the joint-only correction, with a jackknife error. Includes a calibration self-test (`--selftest`). | `belief_match.json`, `belief_match.png` |
| `theory_gap.py` + `plot_gap.py` | How far apart the joint and projected-factored beliefs are, as a function of ε (no network). | `theory_gap.json`, `theory_gap.png` |
| `analyze.py` + `plot.py` | First pass: KL to factored and joint at every checkpoint, both data types. | `<data>_eps<ε>.json`, `kl_eq33.png`, `kl_repo.png`, `n95.png`, `position_eq33.png` |
| `fit_position.py`, `fit_candidates.py` | Earlier factored-vs-joint scale (a, b). It is biased for unevenly learned beliefs and replaced by `belief_match.py`. | `position_fit.json` |
| `early_phase.py`, `early_lookup.py` | What the model learns first: joint-like, factored-like, or a last-token lookup. | `early_phase.json`, `early_lookup.json` |
| `partition.py` + `plot_partition.py`, `verdict.py`, `probe_geometry.py` | Earlier analyses of how the belief is stored (direct sum vs tensor product). Out of scope for the current question; kept for the record. | `partition.json`, `partition_*.png` |

## Findings so far (10k-step runs, `eq33` data)

- The model is far from the **ε-independent** factored belief at every ε and checkpoint. At ε ≥ 0.4 that belief predicts
  worse than uniform.
- The **joint** and **projected-factored** beliefs are too close (KL ≈ 1e-4 at ε = 0.5) to be separated by KL at this
  training length. The model's own error is about 8e-4.
- At ε = 0.8–0.9, within 10k steps, the model stays close to uniform. Its departures from uniform are comparable to
  those of the pure-noise control.
- N95 alone cannot separate joint from projected-factored. Written compactly, both need about 10 dimensions at 95% variance;
  they differ only in low-variance directions (see the discussion PDF).
- Proposed next step (not yet run): 100k-step runs at ε ∈ {0.005, 0.02, 0.1, 0.2, 0.5}, plus a direct test for the cross-factor
  correlation directions.
