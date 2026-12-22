# 4Me3Bl: four Mess3 and three Bloch Walk factors

Four Mess3 factors (x = 0.15, a = 0.6) and three Bloch Walk factors (α = 1, β = 3), the paper's parameters
(`analyze.PROCESSES["4Me3Bl"]`), behind the Eq. 33 channel. 5,184 joint tokens. Model, training and analyses as for
[../3Me2Bl](../3Me2Bl/); shared code in [../README.md](../README.md).

## Runs: `runs/eq33_500k_b5000`

`python sweep.py --process 4Me3Bl --eps 0.02 0.5 --steps 500000`: `eq33` data, 500k steps, batch 5,000, two runs at a
time, 86 checkpoints per run. Started 2026-12-22 00:07 on an RTX 5080; about 8.3 steps/s per run, so about 17 hours.
Peak GPU memory in a 3,000-step test pair: 14.4 GB of 16.3 (including other programs).

## Exact numbers (no network)

| | ε = 0.02 | ε = 0.5 |
|---|---|---|
| KL(joint ‖ proj), nats per token (1,200 sequences) | 6.6e-5 | 2.5e-4 |
| N95 of the exact beliefs: factored, joint | 13, 965 | 13, 752 |
