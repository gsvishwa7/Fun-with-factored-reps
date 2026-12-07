"""Register eq33.py as fwh_core.generative_processes.eq33, then run the unmodified experiments/training/run.py."""

import importlib.util
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.normpath(os.path.join(HERE, "..", "training"))
sys.path[0] = TRAIN
spec = importlib.util.spec_from_file_location("fwh_core.generative_processes.eq33", os.path.join(HERE, "eq33.py"))
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

import fwh_core.generative_processes as gp  # noqa: E402

gp.eq33 = mod
sys.argv[0] = os.path.join(TRAIN, "run.py")
runpy.run_path(sys.argv[0], run_name="__main__")
