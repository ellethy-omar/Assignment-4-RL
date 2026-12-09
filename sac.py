"""Soft Actor-Critic for discrete action spaces (Christodoulou 2019, "SAC for Discrete Action Settings").

All three environments have discrete actions, so the continuous-action SAC (Haarnoja et al. 2018)
cannot be used as is. The discrete version keeps every SAC ingredient - off-policy replay, twin
Q critics with Polyak-averaged targets, maximum-entropy objective, automatic temperature (alpha)
tuning - but, because the action set is small, it computes expectations over actions exactly
instead of with the reparameterisation trick:

    soft state value      V(s')  = sum_a pi(a|s') * [ min_j Q_targ_j(s',a) - alpha * log pi(a|s') ]
    critic target         y      = r + gamma * (1 - terminated) * V(s')
    actor loss            J_pi   = E_s sum_a pi(a|s) * [ alpha * log pi(a|s) - min_j Q_j(s,a) ]
    temperature loss      J_alpha= E_s sum_a pi(a|s) * [ -alpha * (log pi(a|s) + target_entropy) ]

Only `terminated` (not time-limit truncation) zeroes the bootstrap.
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import ObsScale, mlp


class Net(nn.Module):
    def __init__(self, env_id, obs_dim, n_actions, hidden):
        super().__init__()
        self.scale = ObsScale(env_id)
        self.body = mlp([obs_dim, hidden, hidden, n_actions], nn.ReLU, orthogonal=False)

    def forward(self, obs):
        return self.body(self.scale(obs))


class ReplayBuffer:
    def __init__(self, size, obs_dim):
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.next_obs = np.zeros((size, obs_dim), np.float32)
        self.act = np.zeros(size, np.int64)
        self.rew = np.zeros(size, np.float32)
        self.term = np.zeros(size, np.float32)
        self.size, self.ptr, self.full = size, 0, False

    def add(self, o, a, r, o2, term):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.term[i] = o, a, r, o2, term
        self.ptr = (i + 1) % self.size
        self.full = self.full or self.ptr == 0

    def sample(self, n, rng):
        idx = rng.integers(0, self.size if self.full else self.ptr, n)
        t = lambda x: torch.as_tensor(x[idx])  # noqa: E731
        return t(self.obs), t(self.act), t(self.rew), t(self.next_obs), t(self.term)


class SACDiscreteAgent:
    def __init__(self, env_id: str, obs_dim: int, n_actions: int, cfg: dict):
        self.cfg = cfg
        h = cfg["hidden"]
        self.actor = Net(env_id, obs_dim, n_actions, h)
        self.q1, self.q2 = Net(env_id, obs_dim, n_actions, h), Net(env_id, obs_dim, n_actions, h)
        self.q1_targ, self.q2_targ = Net(env_id, obs_dim, n_actions, h), Net(env_id, obs_dim, n_actions, h)
        self.q1_targ.load_state_dict(self.q1.state_dict())
        self.q2_targ.load_state_dict(self.q2.state_dict())
        for p in list(self.q1_targ.parameters()) + list(self.q2_targ.parameters()):
            p.requires_grad_(False)
        lr = cfg["learning_rate"]
        # fused Adam = same maths, fewer kernel launches (~20% faster on CPU); not in very old torch.
        try:
            self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr, fused=True)
            self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr, fused=True)
        except (RuntimeError, TypeError):
            self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
            self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        # Target entropy: a fraction of the maximum possible entropy log|A| (CleanRL uses 0.89).
        self.target_entropy = cfg["target_entropy_fraction"] * math.log(n_actions)
        self.log_alpha = torch.zeros(1, requires_grad=True)
        # alpha is a single scalar, not a neural network: its step size is fixed so that the
        # learning-rate grid only changes the actor and critic networks.
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg["alpha_learning_rate"])

    @torch.no_grad()
    def act_deterministic(self, obs) -> int:
        return int(self.actor(torch.as_tensor(obs, dtype=torch.float32)).argmax())

    @torch.no_grad()
    def act_stochastic(self, obs, rng) -> int:
        logits = self.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy().astype(np.float64)
        probs = np.exp(logits - logits.max())
        return int(rng.choice(len(probs), p=probs / probs.sum()))

    def update(self, batch) -> dict:
        cfg = self.cfg
        o, a, r, o2, term = batch
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            logits2 = self.actor(o2)
            p2, logp2 = F.softmax(logits2, -1), F.log_softmax(logits2, -1)
            q_targ = torch.min(self.q1_targ(o2), self.q2_targ(o2))
            v2 = (p2 * (q_targ - alpha * logp2)).sum(-1)
            y = r + cfg["gamma"] * (1.0 - term) * v2
        q1 = self.q1(o).gather(1, a[:, None]).squeeze(1)
        q2 = self.q2(o).gather(1, a[:, None]).squeeze(1)
        q_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.q_opt.zero_grad()
        q_loss.backward()
        self.q_opt.step()

        logits = self.actor(o)
        p, logp = F.softmax(logits, -1), F.log_softmax(logits, -1)
        with torch.no_grad():
            q_min = torch.min(self.q1(o), self.q2(o))
        actor_loss = (p * (alpha * logp - q_min)).sum(-1).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        entropy = -(p.detach() * logp.detach()).sum(-1)
        alpha_loss = (-self.log_alpha.exp() * (self.target_entropy - entropy)).mean()
        # d/d(alpha) = entropy - target: alpha grows when entropy < target, shrinks otherwise.
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        tau = cfg["tau"]
        with torch.no_grad():
            for net, targ in ((self.q1, self.q1_targ), (self.q2, self.q2_targ)):
                for p_, pt in zip(net.parameters(), targ.parameters()):
                    pt.mul_(1 - tau).add_(tau * p_)
        return {"critic_loss": q_loss.item() / 2, "actor_loss": actor_loss.item(),
                "policy_entropy_nats": entropy.mean().item(), "entropy_temperature_alpha": alpha.item(),
                "mean_q_value": q1.mean().item()}

    def learn(self, env_id: str, seed: int, total_steps: int, logger):
        cfg = self.cfg
        env = gym.make(env_id)
        obs, _ = env.reset(seed=seed * 1000)
        env.action_space.seed(seed)
        rng = np.random.default_rng(seed)
        buf = ReplayBuffer(cfg["buffer_size"], obs.shape[0])
        ep_ret, ep_len = 0.0, 0
        stats = None
        for step in range(1, total_steps + 1):
            if step <= cfg["learning_starts"]:
                a = env.action_space.sample()  # uniform random warm-up fills the buffer
            else:
                a = self.act_stochastic(obs, rng)
            o2, r, term, trunc, _ = env.step(a)
            buf.add(obs, a, r, o2, float(term))
            obs = o2
            ep_ret += r
            ep_len += 1
            if term or trunc:
                logger.training_episode(step, ep_ret, ep_len, term, trunc)
                obs, _ = env.reset()
                ep_ret, ep_len = 0.0, 0
            if step > cfg["learning_starts"] and step % cfg["train_freq"] == 0:
                stats = self.update(buf.sample(cfg["batch_size"], rng))
                if step % 1000 == 0:  # 1000 is a multiple of train_freq (4)
                    logger.training_losses(step, stats)
        env.close()
        return total_steps

    def save(self, path):
        torch.save({"actor": self.actor.state_dict(), "q1": self.q1.state_dict(), "q2": self.q2.state_dict(),
                    "log_alpha": self.log_alpha.detach()}, path)

    def load(self, path):
        sd = torch.load(path, weights_only=True)
        self.actor.load_state_dict(sd["actor"])
        self.q1.load_state_dict(sd["q1"])
        self.q2.load_state_dict(sd["q2"])
