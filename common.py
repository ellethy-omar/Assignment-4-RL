"""Shared pieces: environment facts, observation scaling, a simple multi-env pool,
seeding, and the deterministic test-episode runner used by every algorithm.

Units used everywhere in this project
    * "episode length" / "duration"  = number of environment steps (actions taken) in one
      episode. It is never wall-clock time. Wall-clock time is always named "..._seconds".
    * "env steps taken" = number of environment transitions collected so far during training,
      summed over all parallel environments.
"""
from __future__ import annotations

import math
import random

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

ENV_IDS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]

# Fixed affine input scaling (obs - center) / half_range -> roughly [-1, 1].
# Bounds come from each environment's documented observation space; CartPole's two
# velocities are unbounded in the spec, so typical magnitudes are used instead.
# MountainCar needs this most: velocity lives in [-0.07, 0.07], position in [-1.2, 0.6].
OBS_SCALING = {
    "CartPole-v1": ([0.0, 0.0, 0.0, 0.0], [2.4, 3.0, 0.2095, 3.5]),
    "Acrobot-v1": ([0.0] * 6, [1.0, 1.0, 1.0, 1.0, 4 * math.pi, 9 * math.pi]),
    "MountainCar-v0": ([-0.3, 0.0], [0.9, 0.07]),
}

# What "the agent reached the goal" means in each environment (per episode).
GOAL_DESCRIPTION = {
    "CartPole-v1": "pole kept upright for the whole 500-step time limit (episode truncated, not terminated)",
    "Acrobot-v1": "tip swung above the bar before the 500-step time limit (episode terminated)",
    "MountainCar-v0": "car reached the flag at position >= 0.5 before the 200-step time limit (episode terminated)",
}


def goal_reached(env_id: str, terminated: bool, truncated: bool) -> bool:
    if env_id == "CartPole-v1":
        return truncated and not terminated
    return terminated


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ObsScale(nn.Module):
    """First layer of every network: fixed (non-learned) input scaling, saved in checkpoints."""

    def __init__(self, env_id: str):
        super().__init__()
        c, h = OBS_SCALING[env_id]
        self.register_buffer("center", torch.tensor(c, dtype=torch.float32))
        self.register_buffer("half_range", torch.tensor(h, dtype=torch.float32))

    def forward(self, x):
        return (x - self.center) / self.half_range


def mlp(sizes: list[int], act=nn.Tanh, out_gain: float = 1.0, orthogonal: bool = True) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        if orthogonal:
            last = i == len(sizes) - 2
            nn.init.orthogonal_(lin.weight, out_gain if last else math.sqrt(2))
            nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class EnvPool:
    """N independent copies of one environment, stepped in lock-step (no gymnasium VectorEnv,
    so the autoreset rules are explicit): when a copy finishes, its final observation is
    returned separately and the copy is reset immediately."""

    def __init__(self, env_id: str, n: int, seed: int):
        self.envs = [gym.make(env_id) for _ in range(n)]
        self.obs = np.stack([e.reset(seed=seed * 1000 + i)[0] for i, e in enumerate(self.envs)]).astype(np.float32)
        self.ep_return = np.zeros(n)
        self.ep_length = np.zeros(n, dtype=int)

    def step(self, actions):
        n = len(self.envs)
        next_obs = np.empty_like(self.obs)
        rewards = np.zeros(n, dtype=np.float32)
        terminated = np.zeros(n, dtype=bool)
        truncated = np.zeros(n, dtype=bool)
        final_obs = [None] * n
        finished = []  # (return, length, terminated, truncated) of episodes that ended now
        for i, (env, a) in enumerate(zip(self.envs, actions)):
            o, r, term, trunc, _ = env.step(int(a))
            rewards[i], terminated[i], truncated[i] = r, term, trunc
            self.ep_return[i] += r
            self.ep_length[i] += 1
            if term or trunc:
                final_obs[i] = np.asarray(o, dtype=np.float32)
                finished.append((self.ep_return[i], int(self.ep_length[i]), bool(term), bool(trunc)))
                self.ep_return[i], self.ep_length[i] = 0.0, 0
                o, _ = env.reset()
            next_obs[i] = o
        self.obs = next_obs
        return next_obs, rewards, terminated, truncated, final_obs, finished

    def close(self):
        for e in self.envs:
            e.close()


def episode_diagnostics(env_id: str, observations: np.ndarray) -> dict:
    """Behaviour descriptors of one episode, used to check that a video shows what the
    numbers say (e.g. a MountainCar agent that rocks in the valley vs. one that climbs)."""
    o = observations
    if env_id == "CartPole-v1":
        return {"max_abs_cart_position": float(np.abs(o[:, 0]).max()),
                "max_abs_pole_angle_degrees": float(np.degrees(np.abs(o[:, 2]).max()))}
    if env_id == "Acrobot-v1":
        c1, s1, c2, s2 = o[:, 0], o[:, 1], o[:, 2], o[:, 3]
        tip_height = -c1 - (c1 * c2 - s1 * s2)  # goal: tip_height > 1.0 (range -2..2)
        return {"max_tip_height": float(tip_height.max())}
    if env_id == "MountainCar-v0":
        pos, vel = o[:, 0], o[:, 1]
        signs = np.sign(vel[np.abs(vel) > 1e-6])
        return {"min_car_position": float(pos.min()), "max_car_position": float(pos.max()),
                "velocity_direction_changes": int((signs[1:] != signs[:-1]).sum()) if len(signs) > 1 else 0}
    return {}


def run_test_episode(act_fn, env: gym.Env, env_id: str, seed: int) -> dict:
    """One deterministic (greedy / most-probable action) episode from a fixed seed."""
    obs, _ = env.reset(seed=seed)
    observations = [obs]
    done, length, ret, term, trunc = False, 0, 0.0, False, False
    while not done:
        obs, r, term, trunc, _ = env.step(act_fn(obs))
        observations.append(obs)
        done = term or trunc
        length += 1
        ret += r
    return {"episode_length_steps": length, "episode_return": ret, "terminated": term, "truncated": trunc,
            "goal_reached": goal_reached(env_id, term, trunc),
            **episode_diagnostics(env_id, np.asarray(observations))}
