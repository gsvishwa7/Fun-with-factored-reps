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
| `belief_metrics.pdf` (source: `belief_metrics.tex`) | Three ways (A, B, C) to tell a factored belief from a joint one using the model's predictions, with tests on artificial predictors and the 3Me2Bl readings. A is the current `belief_match.py`; B and C are prototypes, not yet in the code. |

## Processes

The code in this folder is shared. Everything specific to one generative process (its runs, results, figures and
findings) lives in a subfolder named after its factors, with its own README:

| Folder | Factors | Joint tokens | Status |
|---|---|---|---|
| [`3Me2Bl/`](3Me2Bl/) | the paper's process: three Mess3 (x = 0.15, a = 0.6) and two Bloch Walks (α = 1, β = 3) | 432 | 250k-step sweep done, analysed |
| [`3Me/`](3Me/) | the same three Mess3 factors alone | 27 | 250k-step sweep done, analysed |
| [`4Me3Bl/`](4Me3Bl/) | four Mess3 and three Bloch Walks, same parameters | 5,184 | 500k-step runs at ε = 0.02, 0.5 training |

The factor specs are `analyze.PROCESSES`. Each run saves the spec it was trained on in its Hydra config
(`.hydra/config.yaml`), and the analyses read it from there (`analyze.Theory.of_runs`), so they work for either process.

Layout of a process folder: `runs/<sweep>/eps_<ε>/` (raw runs, git-ignored apart from the geometry figures and their
`.npz` files), `results/` (the analyses' outputs), `README.md` (the findings).

## Two kinds of training data

- **`eq33`**: the channel as written in the paper. The factors evolve with the clean token, and the observer sees a copy that has
  been corrupted with probability ε. Here the joint and factored beliefs genuinely differ. This is what the analyses use.
- **`repo`**: the channel as implemented in the published code (`fwh_core/generative_processes/factored_generative_process.py`).
  Here the joint and factored beliefs are identical, as `discrepancy.pdf` explains.

For `eq33` data, ε follows Eq. 33 exactly (as bsg does): with probability ε the token is replaced by a uniformly random
*other* token, so T_obs(x) = (1 − ε) T(x) + ε/(V − 1) · Σ_{y≠x} T(y), with V the number of joint tokens. The single
definition is `analyze.channel`, and the training generator `eq33.py` matches it. Pure noise is ε = (V − 1)/V, and at
ε = 1 the observed token is never the clean one. For `repo` data, ε is the published code's `noise_epsilon`: the
replacement is a uniform draw from all V tokens, possibly the same one.

## Training code

| File | Role |
|---|---|
| `eq33.py` | The Eq. 33 generative process for any number of independent factors: a subclass of the repo's `FactoredGenerativeProcess`. |
| `launch.py` | Registers `eq33.py` as `fwh_core.generative_processes.eq33`, then runs the unmodified `experiments/training/run.py`. |
| `sweep.py` | Runs a sweep over ε for one process (`--process 3Me2Bl` or `3Me`), with the paper's config `repro_noise_eps_0.5` (model, optimiser, LR scheduler) and the process's factor spec on the command line. Defaults: `eq33` data, ε ∈ {0.02, 0.1, 0.2, 0.25, 0.4, 0.5, 0.6, 0.7, 0.75}, 250k steps, batch 5,000, two runs at a time, 81 log-spaced checkpoints per run, output in `<process>/runs/eq33_250k_b5000`. `--data repo` uses the published channel instead. Finished runs are skipped, so it can be restarted, and `--dry-run` prints the commands. |

Run with the repository's virtual environment, from this folder, e.g. `../../.venv/Scripts/python.exe sweep.py --process 3Me`.
Durations on an RTX 5080 are in each process's README.

## Analysis code

`analyze.py` is the shared library: the processes, the channel, the exact filters and references (`Theory`), the model
loader, and helpers that find runs, checkpoints and a sweep's results folder. The scripts compare the model with
references computed exactly from the generative process. The content analyses read the belief from the model's
next-token distribution, so no probe is needed: for ε < (V − 1)/V, two different beliefs give two different predictions.

`--runs <process>/runs/<sweep>` picks the sweep; results go to `<process>/results/`. `--plot` draws from saved results
without recomputing.

| Script | Question | Output (in `<process>/`) |
|---|---|---|
| `kl_compare.py` | KL from the model to six references, at every saved checkpoint from step 0: joint, projected factored (ε-dependent), ADF, ε-independent factored, last token only (the exact prediction from the latest token alone, as bsg's `last_token`), uniform. `--process P --part1` computes only the references, with no network. | `results/kl_compare_<sweep>.json`, `.png` with `--plot`; `results/kl_references.json` |
| `belief_match.py` | Where the model sits between factored (0) and joint (1), measured along the joint-only correction, with a jackknife error. Includes a calibration self-test (`--process P --selftest`). | `results/belief_match_<sweep>.json`, `.png` with `--plot` |
| `theory_gap.py` | How far apart the joint and projected-factored beliefs are, as a function of ε (`--process P`, no network). | `results/theory_gap.json`, `.png` with `--plot` |
| `geometry.py` | How the belief is stored, over training, for one run: CEV and N95, linear probes onto the factor beliefs (Fig. 2a), and vary-one PCs, N95 and R² per factor (App. H.1.1). A figure and a GIF, like bsg's. `--grid` puts the CEV panels of all runs of a sweep side by side (Fig. 12 analogue). | `runs/<sweep>/eps_<ε>/geometry.npz`, `.png`, `.gif`; `runs/<sweep>/cev_grid.png`, `.gif` |
