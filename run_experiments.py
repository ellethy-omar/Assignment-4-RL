"""Run the training jobs as parallel subprocesses. Resumable: a run whose summary.json exists is skipped.

    Phase 1: literature defaults on seeds 0,1,2 + the gamma x lr grid on seed 0.
    Phase 2: the best grid configuration per (env, algorithm) (rule in selection.py) on seeds 1,2.

    python run_experiments.py                                   # everything, all CPU cores
    python run_experiments.py --env CartPole-v1 --algo SAC      # a subset (one Kaggle notebook)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from configs import (ALGORITHMS, EXTENSION_GAMMAS, REQUIRED_GAMMAS, SEEDS, TOTAL_ENV_STEPS, get_config,
                     phase1_jobs, run_name)
from selection import select_best

ROOT = Path(__file__).parent
COST = {"SAC": 6, "PPO": 1, "A2C": 1}               # relative run time, longest first
ENV_COST = {"CartPole-v1": 1, "Acrobot-v1": 1, "MountainCar-v0": 2}


def is_done(name: str) -> bool:
    return (ROOT / "results" / "runs" / name / "summary.json").exists()


def run_jobs(jobs, workers: int, no_wandb: bool, label: str) -> list[str]:
    todo = []
    for env, algo, g, lr, seed in jobs:
        name = run_name(get_config(env, algo, g, lr), seed)
        if not is_done(name):
            todo.append((env, algo, g, lr, seed, name))
    todo.sort(key=lambda j: -COST[j[1]] * ENV_COST[j[0]])
    print(f"{label}: {len(jobs)} runs, {len(jobs) - len(todo)} already finished, {len(todo)} to run "
          f"on {workers} parallel workers", flush=True)
    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)

    def run(job):
        env, algo, g, lr, seed, name = job
        cmd = [sys.executable, str(ROOT / "train.py"), "--env", env, "--algo", algo, "--seed", str(seed)]
        if g is not None:
            cmd += ["--gamma", str(g), "--lr", str(lr)]
        if no_wandb:
            cmd.append("--no-wandb")
        with open(ROOT / "results" / "logs" / f"{name}.log", "w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        return name, rc

    t0, done, failed = time.time(), 0, []
    with ThreadPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(run, j) for j in todo]):
            name, rc = fut.result()
            done += 1
            if rc != 0:
                failed.append(name)
            print(f"  [{done}/{len(todo)} | {(time.time() - t0) / 60:.1f} min] {'OK  ' if rc == 0 else 'FAIL'} {name}",
                  flush=True)
    return failed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--env", nargs="*", default=list(TOTAL_ENV_STEPS))
    p.add_argument("--algo", nargs="*", default=ALGORITHMS)
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()

    jobs = [j for j in phase1_jobs() if j[0] in a.env and j[1] in a.algo]
    failed = run_jobs(jobs, a.workers, a.no_wandb, "Phase 1 (defaults x 3 seeds, grid x seed 0)")
    if failed:
        sys.exit(f"Phase 1: {len(failed)} runs failed (see results/logs/): {failed}. Re-run to retry them.")

    phase2 = []
    for env in a.env:
        for algo in a.algo:
            best = select_best(env, algo, REQUIRED_GAMMAS + EXTENSION_GAMMAS)
            print(f"best grid configuration (seed 0): {best['configuration']}  "
                  f"test mean return {best['test_mean_return']:.1f}", flush=True)
            phase2 += [(env, algo, best["gamma"], best["learning_rate"], s) for s in SEEDS if s != 0]
    failed = run_jobs(phase2, a.workers, a.no_wandb, "Phase 2 (best grid configuration x seeds 1, 2)")
    if failed:
        sys.exit(f"Phase 2: {len(failed)} runs failed (see results/logs/): {failed}. Re-run to retry them.")
    print("all runs finished", flush=True)


if __name__ == "__main__":
    main()
