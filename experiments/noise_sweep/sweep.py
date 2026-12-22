"""Training sweep over eps: 250k steps at batch 5000, log-spaced checkpoints, two runs at a time.

    python sweep.py --process 3Me --dry-run      # print the runs, the commands and the checkpoint steps
    python sweep.py --process 3Me                # run the sweep; finished runs (DONE file) are skipped
    python sweep.py --process 3Me --eps 0.5 --steps 2000 --out <dir> --parallel 1    # e.g. a short test
    python sweep.py --process 3Me2Bl --data repo ...   # the published code's channel instead of Eq. 33

--process picks the factors (analyze.PROCESSES): 3Me2Bl, the paper's three Mess3 and two Bloch Walk factors; 3Me, the
three Mess3 factors alone; or 4Me3Bl, four Mess3 and three Bloch Walk factors. Run with the repo's .venv python.
Each run is the unmodified experiments/training/run.py (config repro_noise_eps_0.5: the paper's model and training code,
including its windowed-plateau LR scheduler unless --constant-lr), started through launch.py, with the factor spec
overridden on the command line (so the run's saved config holds the spec it was trained on, which the analyses read), on
eq33 data (Eq. 33 exactly, see eq33.py) or repo data (the published FactoredGenerativeProcess). The vocabulary (432, 27
or 5184 tokens, plus BOS) follows from the spec.
Output (default <process>/runs/<data>_<steps>_b<batch>, e.g. 3Me/runs/eq33_250k_b5000):
<out>/eps_<e>/checkpoints/<step>/model.pt, train.log, and DONE when the last checkpoint exists. A half-finished run is
moved aside, not deleted, and restarted from step 0.

Checkpoints: steps 0-9, then 16 per decade (5 in [1, 2) x 10^k, 6 in [2, 5) x 10^k, 5 in [5, 10) x 10^k), then the final
step: 81 checkpoints for 250k steps (~3 MB each). Everything in the planned geometry GIFs is computed afterwards from
these weights, so their density sets the number of frames.
"""

import argparse
import ctypes
import os
import subprocess
import sys
import time

import analyze as A

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.normpath(os.path.join(HERE, "..", "training"))
EPS = ["0.02", "0.1", "0.2", "0.25", "0.4", "0.5", "0.6", "0.7", "0.75"]
TARGETS = {
    "eq33": "fwh_core.generative_processes.eq33.build_eq33_process_from_spec",
    "repo": "fwh_core.generative_processes.builder.build_factored_process_from_spec",
}


def log_schedule(steps):
    """[start, end, interval] ranges for run.py's checkpoint_schedule (first matching range decides)."""
    rows, d = [[0, 10, 1]], 10
    while d < steps:
        for a, b, k in ((1, 2, d // 5), (2, 5, d // 2), (5, 10, d)):
            start, end = a * d, min(b * d, steps - 1)
            if start < end:
                rows.append([start, end, k])
        d *= 10
    rows.append([steps - 1, steps, steps - 1])  # the final step
    return rows


def hydra_value(v):
    """A Python value (dicts, lists, strings, numbers) in Hydra's command-line override grammar."""
    if isinstance(v, dict):
        return "{" + ",".join(f"{k}:{hydra_value(x)}" for k, x in v.items()) + "}"
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(hydra_value(x) for x in v) + "]"
    return repr(v) if isinstance(v, float) else str(v)


def checkpoint_steps(steps, schedule):
    out = []
    for s in range(steps):
        for start, end, k in schedule:
            if start <= s < end:
                if s % k == 0:
                    out.append(s)
                break
    return out


def command(e, out, args, schedule):
    sched = "[" + ",".join(f"[{a},{b},{c}]" for a, b, c in schedule) + "]"
    cmd = [
        sys.executable, os.path.join(HERE, "launch.py"), "--config-name=repro_noise_eps_0.5",
        f"run_name={args.process}_{args.data}_eps_{e}",
        f"generative_process.instance._target_={TARGETS[args.data]}",
        f"generative_process.instance.spec={hydra_value(A.PROCESSES[args.process])}",
        f"generative_process.instance.noise_epsilon={e}",
        f"training.num_steps={args.steps}", f"training.batch_size={args.batch}",
        "training.evaluate_every=1000", "training.log_activations_every=10000",  # the paper's training defaults
        f"training.checkpoint_schedule={sched}",
        f"hydra.run.dir={out.replace(os.sep, '/')}",
    ]
    if args.constant_lr:
        cmd.append("lr_scheduler.instance.patience=100000000")  # the plateau scheduler never fires
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--process", choices=sorted(A.PROCESSES), required=True, help="the factors: 3Me2Bl or 3Me")
    ap.add_argument("--data", choices=sorted(TARGETS), default="eq33")
    ap.add_argument("--eps", nargs="+", default=EPS)
    ap.add_argument("--steps", type=int, default=250_000)
    ap.add_argument("--batch", type=int, default=5_000)
    ap.add_argument("--out", help="default <process>/runs/<data>_<steps>_b<batch>")
    # measured on the RTX 5080 (3000-step runs), 250k steps x 9 runs:
    #   batch 10000: 1 run 792k tokens/s, peak 11.7 GB (~63 h); 2 runs 2 x 421k (+6%), peak 15.0 GB of 16.3 GB (~59 h)
    #   batch  5000: 1 run 696k tokens/s, peak  9.3 GB (~36 h); 2 runs 2 x 422k (+21%), peak 11.7 GB (~30 h)
    # So --parallel 2 is worth it at batch 5000, and 1 at a time at batch 10000.
    # 3Me2Bl at batch 5000, 2 at a time, took 6.1 h per pair over 250k steps (the ninth run alone 3.6 h). 3Me trains at
    # 12.5 steps/s per run against 11.7 for 3Me2Bl (2 x 3000-step runs each): ~5.7 h per pair, ~26 h for the sweep.
    # Measured for 3Me over 250k steps: 5.6 h per pair (12.4 steps/s per run); the last three runs, 3 at a time, 8.2 h
    # (8.45 steps/s per run, 2% more throughput than a pair, ~9.2 GB of 16.3 in use). The sweep took 25 h.
    # 3 at a time pays off only for the odd ninth run, which would otherwise train alone after a pair (~5.6 h + ~3.3 h).
    ap.add_argument("--parallel", type=int, default=2, help="runs at the same time on the GPU (3 fit for 3Me, see above)")
    ap.add_argument("--constant-lr", action="store_true", help="disable the paper's windowed-plateau LR reductions")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.out is None:
        args.out = os.path.join(HERE, args.process, "runs", f"{args.data}_{args.steps / 1000:g}k_b{args.batch}")
    args.out = os.path.abspath(args.out)  # the runs start in experiments/training, so a relative path would land there

    schedule = log_schedule(args.steps)
    steps = checkpoint_steps(args.steps, schedule)
    todo = [e for e in args.eps if not os.path.exists(os.path.join(args.out, f"eps_{e}", "DONE"))]
    print(f"{len(steps)} checkpoints per run: {steps}", flush=True)
    print(f"runs to do ({len(todo)} of {len(args.eps)}): {todo}; {args.parallel} at a time", flush=True)
    if args.dry_run:
        for e in todo:
            print(" ".join(command(e, os.path.join(args.out, f"eps_{e}"), args, schedule)))
        return
    if os.name == "nt":  # stop Windows sleeping while this process is alive (nothing persistent is changed)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    running, failed = {}, []
    while todo or running:
        while todo and len(running) < args.parallel:
            e = todo.pop(0)
            out = os.path.join(args.out, f"eps_{e}")
            if os.path.exists(out):
                os.rename(out, out + f"_partial_{int(time.time())}")
            os.makedirs(out)
            log = open(os.path.join(out, "train.log"), "w", encoding="utf-8")
            proc = subprocess.Popen(command(e, out, args, schedule), cwd=TRAIN, stdout=log, stderr=subprocess.STDOUT)
            running[e] = (proc, log, out, time.time())
            print(f"{time.strftime('%H:%M:%S')} start eps={e}", flush=True)
        time.sleep(10)
        for e, (proc, log, out, t0) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            log.close()
            ok = rc == 0 and os.path.exists(os.path.join(out, "checkpoints", str(steps[-1]), "model.pt"))
            if ok:
                open(os.path.join(out, "DONE"), "w").write(f"{time.time() - t0:.0f} s\n")
            else:
                failed.append(e)
            print(f"{time.strftime('%H:%M:%S')} {'done' if ok else 'FAILED'} eps={e} rc={rc} {(time.time() - t0) / 60:.1f} min", flush=True)
            del running[e]
    print(f"SWEEP FINISHED{'; failed: ' + str(failed) if failed else ''}", flush=True)


if __name__ == "__main__":
    main()
