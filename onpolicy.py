"""On-policy actor-critic agents: A2C and PPO.

Both collect `n_steps` transitions from each of `n_envs` parallel environments with the current
stochastic policy, compute advantages with GAE(lambda), and update an actor (policy) and a critic
(state-value function V). They differ only in the update:

    A2C : one gradient step on  -log pi(a|s) * A  + vf_coef * (V - R)^2 - ent_coef * H
          (lambda = 1 -> plain n-step returns, small rollouts, RMSprop as in Mnih et al. 2016)
    PPO : n_epochs passes of minibatch steps on the clipped surrogate
          -min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)   (Schulman et al. 2017)

Time-limit truncation (CartPole 500, Acrobot 500, MountainCar 200 steps) is not a real terminal
state, so on truncation the reward is augmented with gamma * V(final observation) (bootstrap),
which is the standard SB3 / CleanRL treatment.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from common import EnvPool, ObsScale, mlp


class ActorCritic(nn.Module):
    def __init__(self, env_id: str, obs_dim: int, n_actions: int, hidden: int):
        super().__init__()
        self.scale = ObsScale(env_id)
        self.actor = mlp([obs_dim, hidden, hidden, n_actions], nn.Tanh, out_gain=0.01)
        self.critic = mlp([obs_dim, hidden, hidden, 1], nn.Tanh, out_gain=1.0)

    def dist(self, obs):
        return Categorical(logits=self.actor(self.scale(obs)))

    def value(self, obs):
        return self.critic(self.scale(obs)).squeeze(-1)


class OnPolicyAgent:
    def __init__(self, algo: str, env_id: str, obs_dim: int, n_actions: int, cfg: dict):
        assert algo in ("PPO", "A2C")
        self.algo, self.cfg = algo, cfg
        self.net = ActorCritic(env_id, obs_dim, n_actions, cfg["hidden"])
        if algo == "A2C":
            self.opt = torch.optim.RMSprop(self.net.parameters(), lr=cfg["learning_rate"], alpha=0.99, eps=1e-5)
        else:
            self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg["learning_rate"], eps=1e-5)

    # ---------------------------------------------------------------- acting
    @torch.no_grad()
    def act_deterministic(self, obs) -> int:
        """Most probable action; used for the 100 test episodes and the videos."""
        logits = self.net.actor(self.net.scale(torch.as_tensor(obs, dtype=torch.float32)))
        return int(logits.argmax())

    # ---------------------------------------------------------------- training
    def learn(self, env_id: str, seed: int, total_steps: int, logger):
        cfg = self.cfg
        n_envs, n_steps, gamma, lam = cfg["n_envs"], cfg["n_steps"], cfg["gamma"], cfg["gae_lambda"]
        pool = EnvPool(env_id, n_envs, seed)
        obs_dim = pool.obs.shape[1]
        steps_per_rollout = n_envs * n_steps
        n_rollouts = -(-total_steps // steps_per_rollout)  # ceil
        env_steps = 0

        for _ in range(n_rollouts):
            b_obs = torch.zeros(n_steps, n_envs, obs_dim)
            b_act = torch.zeros(n_steps, n_envs, dtype=torch.long)
            b_logp = torch.zeros(n_steps, n_envs)
            b_val = torch.zeros(n_steps, n_envs)
            b_rew = torch.zeros(n_steps, n_envs)
            b_done = torch.zeros(n_steps, n_envs)

            for t in range(n_steps):
                obs_t = torch.as_tensor(pool.obs)
                with torch.no_grad():
                    d = self.net.dist(obs_t)
                    a = d.sample()
                    b_logp[t] = d.log_prob(a)
                    b_val[t] = self.net.value(obs_t)
                _, r, term, trunc, final_obs, finished = pool.step(a.numpy())
                r = torch.as_tensor(r)
                for i in np.flatnonzero(trunc & ~term):  # time limit: bootstrap from V(final obs)
                    with torch.no_grad():
                        r[i] += gamma * self.net.value(torch.as_tensor(final_obs[i]))
                b_obs[t], b_act[t], b_rew[t] = obs_t, a, r
                b_done[t] = torch.as_tensor(term | trunc, dtype=torch.float32)
                env_steps += n_envs
                for ep_ret, ep_len, ep_term, ep_trunc in finished:
                    logger.training_episode(env_steps, ep_ret, ep_len, ep_term, ep_trunc)

            # GAE(lambda). b_done[t] = episode ended after step t (next obs belongs to a new episode).
            with torch.no_grad():
                next_value = self.net.value(torch.as_tensor(pool.obs))
            adv = torch.zeros(n_steps, n_envs)
            last = torch.zeros(n_envs)
            for t in reversed(range(n_steps)):
                nv = next_value if t == n_steps - 1 else b_val[t + 1]
                nonterminal = 1.0 - b_done[t]
                delta = b_rew[t] + gamma * nv * nonterminal - b_val[t]
                last = delta + gamma * lam * nonterminal * last
                adv[t] = last
            ret = adv + b_val

            flat = lambda x: x.reshape(n_steps * n_envs, *x.shape[2:])  # noqa: E731
            stats = self._update(flat(b_obs), flat(b_act), flat(b_logp), flat(adv), flat(ret))
            logger.training_losses(env_steps, stats)

        pool.close()
        return env_steps

    def _update(self, obs, act, old_logp, adv, ret) -> dict:
        cfg = self.cfg
        if self.algo == "A2C":
            d = self.net.dist(obs)
            logp, entropy = d.log_prob(act), d.entropy().mean()
            policy_loss = -(logp * adv).mean()
            value_loss = ((self.net.value(obs) - ret) ** 2).mean()
            loss = policy_loss + cfg["vf_coef"] * value_loss - cfg["ent_coef"] * entropy
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), cfg["max_grad_norm"])
            self.opt.step()
            return {"policy_loss": policy_loss.item(), "value_loss": value_loss.item(),
                    "policy_entropy_nats": entropy.item()}

        n = obs.shape[0]
        mb = cfg["minibatch_size"]
        pl_sum = vl_sum = ent_sum = kl_sum = clip_sum = 0.0
        count = 0
        for _ in range(cfg["n_epochs"]):
            perm = torch.randperm(n)
            for start in range(0, n, mb):
                idx = perm[start:start + mb]
                d = self.net.dist(obs[idx])
                logp = d.log_prob(act[idx])
                log_ratio = logp - old_logp[idx]
                ratio = log_ratio.exp()
                a = adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                policy_loss = -torch.min(ratio * a, ratio.clamp(1 - cfg["clip_range"], 1 + cfg["clip_range"]) * a).mean()
                value_loss = ((self.net.value(obs[idx]) - ret[idx]) ** 2).mean()
                entropy = d.entropy().mean()
                loss = policy_loss + cfg["vf_coef"] * value_loss - cfg["ent_coef"] * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg["max_grad_norm"])
                self.opt.step()
                with torch.no_grad():
                    kl_sum += ((ratio - 1) - log_ratio).mean().item()  # unbiased KL estimator (Schulman)
                    clip_sum += ((ratio - 1).abs() > cfg["clip_range"]).float().mean().item()
                pl_sum += policy_loss.item()
                vl_sum += value_loss.item()
                ent_sum += entropy.item()
                count += 1
        return {"policy_loss": pl_sum / count, "value_loss": vl_sum / count, "policy_entropy_nats": ent_sum / count,
                "approx_kl_old_to_new_policy": kl_sum / count, "fraction_of_ratios_clipped": clip_sum / count}

    def save(self, path):
        torch.save(self.net.state_dict(), path)

    def load(self, path):
        self.net.load_state_dict(torch.load(path, weights_only=True))
