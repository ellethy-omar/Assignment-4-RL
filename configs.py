"""Hyper-parameters.

Two kinds of runs per (environment, algorithm):
  * "literature_default": the algorithm's published / library default settings
    (gamma = 0.99 and the usual learning rate). This is the reference point ("baseline").
  * "grid_search": discount factor x learning rate grid from the assignment, all other settings
    identical to the literature default.

The assignment's grid is gamma in {0.5, 0.7, 0.9} and lr in {1e-3, 1e-4, 1e-5}. gamma = 0.99 is
added as an extension, because Assignment 3's best DDQN settings used gamma = 0.99 / 0.98 and the
question "does tuning match the previous assignment" cannot be answered if 0.99 is never tried.
Reports always show the required grid and the extension separately.
"""
from __future__ import annotations

REQUIRED_GAMMAS = [0.5, 0.7, 0.9]
EXTENSION_GAMMAS = [0.99]
LEARNING_RATES = [1e-3, 1e-4, 1e-5]
SEEDS = [0, 1, 2]
TEST_EPISODES = 100
TEST_SEED_BASE = 2_000_000  # test episodes use reset seeds never used in training

# Same env-step budget for every algorithm within an environment (fair comparison).
TOTAL_ENV_STEPS = {"CartPole-v1": 150_000, "Acrobot-v1": 150_000, "MountainCar-v0": 300_000}

ALGORITHMS = ["PPO", "SAC", "A2C"]

LITERATURE_DEFAULTS = {
    # Schulman et al. 2017 / Stable-Baselines3 / CleanRL classic-control defaults.
    "PPO": dict(gamma=0.99, learning_rate=3e-4, n_envs=8, n_steps=128, minibatch_size=256, n_epochs=10,
                gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, hidden=64),
    # Mnih et al. 2016 / Stable-Baselines3 defaults (RMSprop, 5-step returns, lambda = 1).
    "A2C": dict(gamma=0.99, learning_rate=7e-4, n_envs=8, n_steps=5, gae_lambda=1.0,
                ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, hidden=64),
    # Haarnoja et al. 2018 + Christodoulou 2019 (discrete); batch 64, one gradient step every 4 env
    # steps and target-entropy fraction 0.89 follow CleanRL's discrete-SAC reference (sac_atari.py).
    "SAC": dict(gamma=0.99, learning_rate=3e-4, alpha_learning_rate=3e-4, buffer_size=100_000, batch_size=64,
                learning_starts=5_000, train_freq=4, tau=0.005, target_entropy_fraction=0.89, hidden=256),
}


def get_config(env_id: str, algo: str, gamma: float | None = None, learning_rate: float | None = None) -> dict:
    cfg = dict(LITERATURE_DEFAULTS[algo])
    source = "literature_default"
    if gamma is not None or learning_rate is not None:
        source = "grid_search"
        cfg["gamma"] = gamma if gamma is not None else cfg["gamma"]
        cfg["learning_rate"] = learning_rate if learning_rate is not None else cfg["learning_rate"]
    cfg.update(env_id=env_id, algorithm=algo, hyperparameter_source=source,
               total_env_steps_budget=TOTAL_ENV_STEPS[env_id], test_episodes=TEST_EPISODES)
    return cfg


def fmt_lr(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-")  # 0.0003 -> 3e-4


def config_label(cfg: dict) -> str:
    """Human-readable configuration name, also used as the W&B group (seeds are aggregated)."""
    tag = "literature default" if cfg["hyperparameter_source"] == "literature_default" else "grid"
    return f"{cfg['env_id']} | {cfg['algorithm']} | gamma={cfg['gamma']} lr={fmt_lr(cfg['learning_rate'])} ({tag})"


def run_name(cfg: dict, seed: int) -> str:
    src = "default" if cfg["hyperparameter_source"] == "literature_default" else "grid"
    return f"{cfg['env_id'].split('-')[0]}-{cfg['algorithm']}-{src}-gamma{cfg['gamma']}-lr{fmt_lr(cfg['learning_rate'])}-seed{seed}"


def phase1_jobs() -> list[tuple[str, str, float | None, float | None, int]]:
    """(env, algo, gamma, lr, seed). gamma/lr None = literature default (3 seeds); grid = seed 0 only.
    Phase 2 (seeds 1 and 2 of the selected best grid configuration) is decided by selection.py."""
    jobs = []
    for env in TOTAL_ENV_STEPS:
        for algo in ALGORITHMS:
            for seed in SEEDS:
                jobs.append((env, algo, None, None, seed))
            for g in REQUIRED_GAMMAS + EXTENSION_GAMMAS:
                for lr in LEARNING_RATES:
                    jobs.append((env, algo, g, lr, 0))
    return jobs
