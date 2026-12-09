"""Gymnasium run script: train one agent, test it on 100 episodes, log everything to W&B.

    python train.py --env CartPole-v1 --algo PPO --seed 0                      # literature defaults
    python train.py --env Acrobot-v1 --algo SAC --gamma 0.9 --lr 1e-4 --seed 1 # one grid point

Weights & Biases metric names (every name states its unit; nothing uses W&B's own "Step"):
  x-axes
    env_steps_taken                      environment transitions collected so far in training
    test_episode_number                  1..100, index of the test episode
  training (x = env_steps_taken)
    training/episode_return              return of each finished training episode (stochastic policy)
    training/episode_length_steps        its length in environment steps
    training/elapsed_wall_clock_seconds  real time since training started
    training/<loss or diagnostic>        algorithm internals (losses, entropy in nats, ...)
  test, trained agent, deterministic policy (x = test_episode_number)
    test/episode_length_steps            length of each test episode in environment steps
    test/episode_return
  run summary (one number per run)
    test/mean_episode_length_steps, test/std_episode_length_steps, test/min_..., test/max_...
    test/mean_return, test/std_return, test/goal_reached_fraction
    training/total_wall_clock_seconds, training/env_steps_per_wall_clock_second
    training/env_steps_until_threshold   first env step at which the mean return of the last
                                         20 training episodes reached Gymnasium's reward threshold
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from dotenv import load_dotenv

from common import GOAL_DESCRIPTION, run_test_episode, set_seed
from configs import TEST_SEED_BASE, config_label, get_config, run_name
from onpolicy import OnPolicyAgent
from sac import SACDiscreteAgent

ROOT = Path(__file__).parent
WANDB_PROJECT = "cmps458-assignment4-actor-critic"


def make_agent(env_id: str, cfg: dict):
    env = gym.make(env_id)
    obs_dim, n_actions = env.observation_space.shape[0], int(env.action_space.n)
    env.close()
    if cfg["algorithm"] == "SAC":
        return SACDiscreteAgent(env_id, obs_dim, n_actions, cfg)
    return OnPolicyAgent(cfg["algorithm"], env_id, obs_dim, n_actions, cfg)


def write_csv(path: Path, rows: list[dict]):
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


class Logger:
    """Collects training episodes/losses into CSV rows and forwards them to W&B."""

    def __init__(self, wandb_run, reward_threshold: float):
        self.run, self.threshold = wandb_run, reward_threshold
        self.t0 = time.perf_counter()
        self.episodes, self.recent = [], deque(maxlen=20)
        self.steps_until_threshold = self.seconds_until_threshold = None

    def training_episode(self, env_steps, ep_return, ep_length, terminated, truncated):
        elapsed = time.perf_counter() - self.t0
        self.recent.append(ep_return)
        if (self.steps_until_threshold is None and len(self.recent) == self.recent.maxlen
                and np.mean(self.recent) >= self.threshold):
            self.steps_until_threshold, self.seconds_until_threshold = env_steps, elapsed
        row = {"env_steps_taken": int(env_steps), "training/episode_return": float(ep_return),
               "training/episode_length_steps": int(ep_length), "training/elapsed_wall_clock_seconds": elapsed}
        self.episodes.append({**row, "terminated": terminated, "truncated": truncated})
        if self.run:
            self.run.log(row)

    def training_losses(self, env_steps, stats: dict):
        if self.run:
            self.run.log({"env_steps_taken": int(env_steps), **{f"training/{k}": v for k, v in stats.items()}})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True, choices=["CartPole-v1", "Acrobot-v1", "MountainCar-v0"])
    p.add_argument("--algo", required=True, choices=["PPO", "SAC", "A2C"])
    p.add_argument("--gamma", type=float, help="omit (with --lr) for the literature default")
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", type=int, help="override the budget (smoke tests only)")
    p.add_argument("--out", default="runs", help="sub-folder of results/")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="diagnostics only: override another config entry, e.g. --set target_entropy_fraction=0.5")
    a = p.parse_args()

    cfg = get_config(a.env, a.algo, a.gamma, a.lr)
    if a.total_steps:
        cfg["total_env_steps_budget"] = a.total_steps
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = type(cfg[k])(float(v))
    if a.set:
        cfg["hyperparameter_source"] = "diagnostic"
    name = run_name(cfg, a.seed) + "".join(f"-{kv}" for kv in a.set)
    out_dir = ROOT / "results" / a.out / name
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(a.seed)
    torch.set_num_threads(1)  # tiny MLPs: 1 thread per run, many runs in parallel
    spec = gym.spec(a.env)
    cfg.update(seed=a.seed, reward_threshold=spec.reward_threshold, max_episode_steps=spec.max_episode_steps,
               goal_definition=GOAL_DESCRIPTION[a.env], configuration=config_label(cfg))
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    run = None
    if not a.no_wandb:
        import wandb
        load_dotenv(ROOT / ".env")
        key = os.environ.get("WEIGHTS_BIASES_API_KEY")
        if not key:
            raise SystemExit("WEIGHTS_BIASES_API_KEY is not set (put it in .env)")
        wandb.login(key=key, verify=False)
        run = wandb.init(project=WANDB_PROJECT, name=name, group=config_label(cfg), job_type=a.algo,
                         tags=[a.env, a.algo, cfg["hyperparameter_source"]], config=cfg, reinit="finish_previous")
        run.define_metric("env_steps_taken")
        run.define_metric("training/*", step_metric="env_steps_taken")
        run.define_metric("test_episode_number")
        run.define_metric("test/*", step_metric="test_episode_number")
        # Per-episode series must not leave their *last* value in the run summary, where it would
        # look like a run-level result; run-level numbers are written explicitly at the end.
        for k in ("training/episode_return", "training/episode_length_steps",
                  "test/episode_length_steps", "test/episode_return"):
            run.define_metric(k, step_metric="test_episode_number" if k.startswith("test") else "env_steps_taken",
                              summary="none")

    agent = make_agent(a.env, cfg)
    logger = Logger(run, spec.reward_threshold)
    t0 = time.perf_counter()
    steps_done = agent.learn(a.env, a.seed, cfg["total_env_steps_budget"], logger)
    train_seconds = time.perf_counter() - t0
    agent.save(out_dir / "final.pt")
    write_csv(out_dir / "train_episodes.csv", logger.episodes)

    # ---- test the trained (final) agent: 100 deterministic episodes on unseen seeds ----
    env = gym.make(a.env)
    tests = []
    for i in range(cfg["test_episodes"]):
        r = run_test_episode(agent.act_deterministic, env, a.env, TEST_SEED_BASE + i)
        tests.append({"test_episode_number": i + 1, "reset_seed": TEST_SEED_BASE + i, **r})
        if run:
            run.log({"test_episode_number": i + 1, "test/episode_length_steps": r["episode_length_steps"],
                     "test/episode_return": r["episode_return"]})
    env.close()
    write_csv(out_dir / "test_episodes.csv", tests)

    L = np.array([t["episode_length_steps"] for t in tests])
    R = np.array([t["episode_return"] for t in tests])
    train_returns = np.array([e["training/episode_return"] for e in logger.episodes])
    summary = {
        "test/mean_episode_length_steps": float(L.mean()), "test/std_episode_length_steps": float(L.std()),
        "test/min_episode_length_steps": int(L.min()), "test/max_episode_length_steps": int(L.max()),
        "test/median_episode_length_steps": float(np.median(L)),
        "test/mean_return": float(R.mean()), "test/std_return": float(R.std()),
        "test/goal_reached_fraction": float(np.mean([t["goal_reached"] for t in tests])),
        "test/solved_by_gymnasium_threshold": bool(R.mean() >= spec.reward_threshold),
        "training/total_wall_clock_seconds": train_seconds,
        "training/env_steps_taken_total": int(steps_done),
        "training/env_steps_per_wall_clock_second": steps_done / train_seconds,
        "training/episodes_completed": len(logger.episodes),
        "training/mean_return_all_episodes": float(train_returns.mean()) if len(train_returns) else None,
        "training/mean_return_last_10_percent_of_episodes":
            float(train_returns[-max(1, len(train_returns) // 10):].mean()) if len(train_returns) else None,
        "training/env_steps_until_threshold": logger.steps_until_threshold,
        "training/wall_clock_seconds_until_threshold": logger.seconds_until_threshold,
    }
    if run:
        import wandb
        run.log({"test/episode_length_steps_histogram": wandb.Histogram(L)})
        run.summary.update({k: v for k, v in summary.items() if v is not None})
        run.finish()
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(name, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in summary.items()}), flush=True)


if __name__ == "__main__":
    main()
