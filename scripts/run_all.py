"""Orchestrator. Runs the core pipeline in dependency order.

    python scripts/run_all.py --stage core       # days 1-10 worth of results
    python scripts/run_all.py --stage mechanism  # days 12-18
    python scripts/run_all.py --stage all

Each step is a subprocess so a crash in one experiment does not lose the others.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

STAGES = {
    "data": [
        ["scripts/make_synth.py", "--config", "configs/synth.yaml"],
        ["scripts/cache_activations.py"],
    ],
    "core": [
        ["experiments/exp01_baseline.py"],
        ["experiments/exp15_controls.py"],          # controls BEFORE main results
        ["experiments/exp04_rho_surface.py", "--config", "configs/exp04_rho_surface.yaml"],
    ],
    "mechanism": [
        ["experiments/exp06_purity.py"],
        ["experiments/exp07_single_ablation.py"],
        ["experiments/exp08_redundancy.py"],
        ["experiments/exp18_prediction.py"],
    ],
    "comparison": [
        ["experiments/exp13_baselines.py", "--config", "configs/exp13_baselines.yaml"],
        ["experiments/exp14_eat.py", "--config", "configs/exp14_eat.yaml"],
        ["experiments/exp12_seed_stability.py"],
    ],
    "robustness": [
        ["experiments/exp17_ablation_mode.py"],
        ["experiments/exp09_layers.py"],
    ],
    "figures": [
        ["scripts/make_figures.py"],
    ],
}
ORDER = ["data", "core", "mechanism", "comparison", "robustness", "figures"]


def run(cmd, extra):
    full = [sys.executable] + cmd + extra
    print(f"\n=== {' '.join(cmd)} ===", flush=True)
    start = time.time()
    result = subprocess.run(full, cwd=REPO_ROOT)
    status = "ok" if result.returncode == 0 else f"FAILED ({result.returncode})"
    print(f"--- {cmd[0]}: {status} in {time.time() - start:.0f}s", flush=True)
    return result.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=ORDER + ["all"])
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--stop-on-error", action="store_true")
    args = parser.parse_args()

    extra = []
    for override in args.overrides:
        extra += ["--set", override]

    stages = ORDER if args.stage == "all" else [args.stage]
    failures = []
    for stage in stages:
        for cmd in STAGES[stage]:
            code = run(cmd, extra)
            if code != 0:
                failures.append(cmd[0])
                if args.stop_on_error:
                    sys.exit(code)
    print("\nfailures:", failures or "none")


if __name__ == "__main__":
    main()
