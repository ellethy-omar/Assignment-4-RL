"""Best-configuration rule, shared by run_experiments.py (to launch the extra seeds) and analyze.py.

The grid is run on seed 0 only. Per (env, algorithm), among grid configurations:
    1. highest seed-0 mean test return (100 test episodes),
    2. tie (difference < 0.5 return): highest seed-0 mean training return over all training episodes
       (area under the learning curve: rewards learning progress even when every test episode fails),
    3. still tied: the larger gamma, then the larger learning rate (deterministic).
The selected configuration is then re-trained on seeds 1 and 2, and is reported with all 3 seeds.
Picking on one seed and reporting three avoids reporting a lucky seed as the result.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).parent
RUNS = ROOT / "results" / "runs"
TIE = 0.5
SELECTION_SEED = 0


def grid_results(env: str, algo: str, gammas: list[float]) -> list[dict]:
    rows = []
    for d in RUNS.glob("*"):
        if not (d / "summary.json").exists():
            continue
        c = json.loads((d / "config.json").read_text())
        if (c["env_id"], c["algorithm"], c["hyperparameter_source"], c["seed"]) != (env, algo, "grid_search", SELECTION_SEED):
            continue
        if c["gamma"] not in gammas:
            continue
        s = json.loads((d / "summary.json").read_text())
        rows.append({"gamma": c["gamma"], "learning_rate": c["learning_rate"], "configuration": c["configuration"],
                     "test_mean_return": s["test/mean_return"],
                     "train_mean_return": s["training/mean_return_all_episodes"] or float("-inf")})
    return rows


def select_best(env: str, algo: str, gammas: list[float]) -> dict | None:
    rows = grid_results(env, algo, gammas)
    if not rows:
        return None
    top = max(r["test_mean_return"] for r in rows)
    tied = [r for r in rows if r["test_mean_return"] >= top - TIE]
    return max(tied, key=lambda r: (r["train_mean_return"], r["gamma"], r["learning_rate"]))
