"""Noise sweep: eps in {0.5..1.0}, corrected Eq. 33 data and repo-as-published data, 10000 steps, batch 10000.

Run with the repo's .venv python. Finished runs (runs/<data>/eps_<e>/DONE) are skipped, so it can be restarted;
a half-finished run is moved aside, not deleted, and restarted from step 0.
"""

import ctypes
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.normpath(os.path.join(HERE, "..", "training"))
EPS = ["0.5", "0.6", "0.7", "0.8", "0.9", "1.0"]
TARGETS = {
    "eq33": "fwh_core.generative_processes.eq33.build_eq33_process_from_spec",
    "repo": "fwh_core.generative_processes.builder.build_factored_process_from_spec",
}
STEPS, BATCH = 10000, 10000
# every step to 10, every 10 to 500, every 50 to 1000, every 250 after, plus the final step
SCHEDULE = "[[0,10,1],[10,500,10],[500,1000,50],[1000,9999,250],[9999,10000,9999]]"


def main():
    if os.name == "nt":  # stop Windows sleeping while this process is alive (nothing persistent is changed)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    for data, target in TARGETS.items():
        for e in EPS:
            out = os.path.join(HERE, "runs", data, f"eps_{e}")
            if os.path.exists(os.path.join(out, "DONE")):
                continue
            if os.path.exists(out):
                os.rename(out, out + f"_partial_{int(time.time())}")
            os.makedirs(out)
            cmd = [
                sys.executable, os.path.join(HERE, "launch.py"), "--config-name=repro_noise_eps_0.5",
                f"run_name={data}_eps_{e}",
                f"generative_process.instance._target_={target}",
                f"generative_process.instance.noise_epsilon={e}",
                f"training.num_steps={STEPS}", f"training.batch_size={BATCH}",
                "training.evaluate_every=200", "training.log_activations_every=1000",
                f"training.checkpoint_schedule={SCHEDULE}",
                f"hydra.run.dir={out.replace(os.sep, '/')}",
            ]
            t0 = time.time()
            print(f"{time.strftime('%H:%M:%S')} start {data} eps={e}", flush=True)
            with open(os.path.join(out, "train.log"), "w", encoding="utf-8") as log:
                rc = subprocess.call(cmd, cwd=TRAIN, stdout=log, stderr=subprocess.STDOUT)
            last = os.path.join(out, "checkpoints", str(STEPS - 1), "model.pt")
            ok = rc == 0 and os.path.exists(last)
            if ok:
                open(os.path.join(out, "DONE"), "w").write(f"{time.time() - t0:.0f} s\n")
            print(f"{time.strftime('%H:%M:%S')} {'done' if ok else 'FAILED'} {data} eps={e} rc={rc} "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    print("SWEEP FINISHED", flush=True)


if __name__ == "__main__":
    main()
