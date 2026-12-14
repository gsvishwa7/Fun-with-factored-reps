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

`results/theory_gap.json` was computed before this change, with the any-token convention for `eq33` as well, which equals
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
marker and `checkpoints/<step>/model.pt`. The one sweep so far is `runs/eq33_250k_b5000`, the default sweep above:
checkpoints at steps 0–9, then 16 per decade, plus step 249,999. Its figures (`eps_<ε>/geometry.png`, `.gif` and
`cev_grid.png`, `.gif`) and the numbers they are drawn from (`eps_<ε>/geometry.npz`, so `geometry.py --plot` and `--grid`
work without the checkpoints) are committed with `git add -f`; the checkpoints and logs are not.

An earlier, shorter sweep (ε 0.5–1.0, 10,000 steps, the any-token channel) has been deleted, together with its results.

## Analysis code (outputs go to `results/`)

`analyze.py` is the shared library: the channel, the exact filters and references, the model loader, and helpers that
find runs and checkpoints. The scripts compare the model with references computed exactly from the generative process.
The content analyses read the belief from the model's next-token distribution, so no probe is needed: for ε < 1, two
different beliefs give two different predictions.

`--runs` picks the sweep (default `runs/eq33_250k_b5000`), and `--plot` draws from saved results without recomputing.

| Script | Question | Output |
|---|---|---|
| `kl_compare.py` | KL from the model to five references: joint, projected factored (ε-dependent), ADF, ε-independent factored, uniform. | `kl_compare_<sweep>.json`, `.png` with `--plot` |
| `belief_match.py` | Where the model sits between factored (0) and joint (1), measured along the joint-only correction, with a jackknife error. Includes a calibration self-test (`--selftest`). | `belief_match_<sweep>.json`, `.png` with `--plot` |
| `theory_gap.py` | How far apart the joint and projected-factored beliefs are, as a function of ε (no network). | `theory_gap.json`, `.png` with `--plot` |
| `geometry.py` | How the belief is stored, over training, for one run: CEV and N95, linear probes onto the factor beliefs (Fig. 2a), and vary-one PCs, N95 and R² per factor (App. H.1.1). A figure and a GIF, like bsg's. `--grid` puts the CEV panels of all runs of a sweep side by side (Fig. 12 analogue). | `<run>/geometry.npz`, `.png`, `.gif`; `<sweep>/cev_grid.png`, `.gif` |

## Findings (`runs/eq33_250k_b5000`, at the last checkpoint, step 249,999)

**Belief content** (`belief_match.py`): where the model sits between the projected-factored belief (0) and the joint (1).
Standard errors are below 0.002.

| ε | 0.02 | 0.1 | 0.2 | 0.25 | 0.4 | 0.5 | 0.6 | 0.7 | 0.75 |
|---|---|---|---|---|---|---|---|---|---|
| position | 0.22 | 0.65 | 0.65 | 0.65 | 0.73 | 0.65 | 0.64 | 0.68 | 0.28 |

- At ε = 0.1–0.7 the model carries most of the joint belief's cross-factor correction. It also has nearly all of the
  factored signal (s = 0.98–1.0). In every run the position is still rising at 250k steps.
- The two ends are low for different reasons. At ε = 0.02 the correction is a small part of what is left to learn; at
  ε = 0.75 everything is learned later (s reaches 0.5 only around step 10k).
- The position is a conservative number. Part of the model's movement along the correction is taken up by the
  partial-factor regressors, so by KL the model is closer still to the joint: KL(m‖joint) − KL(m‖proj) implies about
  0.85 at ε = 0.5.
- At ε = 0.1–0.25 the position dips slightly below 0 (−0.03 to −0.09) around steps 1k–5k before it rises. Not explained yet.

**Loss**: excess loss over the optimum, KL(joint ‖ predictor), nats per token.

| ε | 0.02 | 0.1 | 0.25 | 0.4 | 0.5 | 0.6 | 0.7 | 0.75 |
|---|---|---|---|---|---|---|---|---|
| model | 2.2e-4 | 2.4e-4 | 1.9e-4 | 1.1e-4 | 6.3e-5 | 4.6e-5 | 2.5e-5 | 2.0e-5 |
| projected factored | 2.3e-5 | 1.3e-4 | 1.9e-4 | 1.5e-4 | 1.0e-4 | 5.8e-5 | 2.4e-5 | 1.3e-5 |

- At ε = 0.4–0.6 the model predicts better than the projected-factored belief, the best product belief among the
  references (ADF and the ε-independent factored belief are always further from the joint). So no factored reference we
  have explains its predictions. This does not show that no product belief at all could do as well.
- By KL(model ‖ reference) (`kl_compare.py`) the closest reference is the joint at ε = 0.1–0.7, proj at ε = 0.02 and ADF
  at ε = 0.75. The **ε-independent** factored belief is far from the model at every ε; at ε ≥ 0.4 it predicts worse than
  uniform.

**Storage** (`geometry.py`). These measure how the belief is stored, not what it contains.

| ε | 0.02 | 0.1 | 0.2 | 0.25 | 0.4 | 0.5 | 0.6 | 0.7 | 0.75 |
|---|---|---|---|---|---|---|---|---|---|
| final N95 | 13 | 19 | 38 | 38 | 38 | 32 | 19 | 16 | 12 |

- The theoretical values are 9–10 dimensions for the factored belief and 108–136 for the joint.
- As in the paper's Fig. 12, every run collapses to 3–4 dimensions at the end of its plateau, and N95 then grows for
  the rest of training.
- Within a run, N95 grows as the position grows (ε = 0.5: about 10 at step 10k and 32 at the end). Across ε it does
  not follow the position (ε = 0.7: position 0.68 with N95 16; ε = 0.2: 0.65 with 38).
- At the last checkpoint, linear probes read every factor's belief at every ε (R² ≥ 0.98).
- Vary-one (App. H.1.1), at the last checkpoint: at ε ≤ 0.4 two PCs per factor give R² ≥ 0.96; at ε = 0.5–0.75 they give
  0.48–0.93, mostly 0.5–0.7. At ε = 0.5–0.6 R² was higher around step 10k (0.66–0.93) and has fallen since; at
  ε = 0.7–0.75 it is still rising. Vary-one N95 per factor ends at 7–24 for ε = 0.1–0.5 and 4–12 for ε ≥ 0.6. Like the
  paper, vary-one uses clean sequences, which are rare inputs at high ε, so the low R² is not yet evidence either way.

Still to do: a direct test for the cross-factor correlation directions; longer training, since the position has not
levelled off.
