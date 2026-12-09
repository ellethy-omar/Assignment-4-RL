"""Aggregate all finished runs (results/runs/*) -> tables, best configurations and figures.

    python analyze.py

Writes
    results/aggregated_configs.csv   one row per (env, algorithm, gamma, lr): means over seeds
    results/best_configs.json        selected best grid configuration per (env, algorithm)
    results/tables.md                every number the report quotes
    figures/*.png

Seeds: literature defaults and the selected best grid configuration have 3 seeds; the rest of the
grid has seed 0 only. Grid tables and heat-maps therefore show seed 0 for every grid point, and the
best configuration is chosen on seed 0 (rule in selection.py) and then reported with 3 seeds.
Two selections are reported: over the assignment's required grid (gamma 0.5/0.7/0.9) and over the
full grid including the gamma = 0.99 extension. Videos and the W&B "best" tag use the full grid.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from configs import ALGORITHMS, EXTENSION_GAMMAS, LEARNING_RATES, REQUIRED_GAMMAS, fmt_lr  # noqa: E402
from common import ENV_IDS  # noqa: E402
from selection import SELECTION_SEED, select_best  # noqa: E402

ROOT = Path(__file__).parent
RUNS = ROOT / "results" / "runs"
FIG = ROOT / "figures"
# Categorical slots 1-3 of the validated palette (fixed order, never cycled).
COLOR = {"PPO": "#257de0", "SAC": "#f47230", "A2C": "#00b894"}
MAX_STEPS = {"CartPole-v1": 500, "Acrobot-v1": 500, "MountainCar-v0": 200}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#9c9c9c", "axes.titlesize": 10, "legend.frameon": False})


def load_runs() -> pd.DataFrame:
    rows = []
    for d in sorted(RUNS.iterdir()):
        if not (d / "summary.json").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())
        s = json.loads((d / "summary.json").read_text())
        rows.append({"run": d.name, "env_id": cfg["env_id"], "algorithm": cfg["algorithm"],
                     "source": cfg["hyperparameter_source"], "gamma": cfg["gamma"], "lr": cfg["learning_rate"],
                     "seed": cfg["seed"], "configuration": cfg["configuration"], **s})
    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["env_id", "algorithm", "source", "gamma", "lr", "configuration"])
    out = g.agg(
        n_seeds=("seed", "count"),
        test_mean_return=("test/mean_return", "mean"),
        test_mean_return_seed_std=("test/mean_return", "std"),
        test_mean_return_worst_seed=("test/mean_return", "min"),
        test_mean_return_best_seed=("test/mean_return", "max"),
        test_mean_length_steps=("test/mean_episode_length_steps", "mean"),
        test_within_seed_std_length_steps=("test/std_episode_length_steps", "mean"),
        test_goal_reached_fraction=("test/goal_reached_fraction", "mean"),
        train_wall_clock_seconds=("training/total_wall_clock_seconds", "mean"),
        train_env_steps_per_second=("training/env_steps_per_wall_clock_second", "mean"),
        train_mean_return_all_episodes=("training/mean_return_all_episodes", "mean"),
        train_mean_return_last_10pct=("training/mean_return_last_10_percent_of_episodes", "mean"),
        seeds_reaching_threshold_in_training=("training/env_steps_until_threshold", lambda x: int(x.notna().sum())),
        mean_env_steps_until_threshold=("training/env_steps_until_threshold", "mean"),
        mean_seconds_until_threshold=("training/wall_clock_seconds_until_threshold", "mean"),
    ).reset_index()
    return out




def test_lengths(run: str) -> np.ndarray:
    return pd.read_csv(RUNS / run / "test_episodes.csv")["episode_length_steps"].to_numpy()


def binned_curve(run: str, budget: int, n_bins: int = 60):
    """Mean training-episode return per env-step bin (bins without a finished episode carry forward)."""
    e = pd.read_csv(RUNS / run / "train_episodes.csv")
    edges = np.linspace(0, budget, n_bins + 1)
    idx = np.clip(np.digitize(e["env_steps_taken"], edges) - 1, 0, n_bins - 1)
    vals = pd.Series(e["training/episode_return"].to_numpy()).groupby(idx).mean().reindex(range(n_bins)).ffill()
    return (edges[:-1] + edges[1:]) / 2, vals.to_numpy()


# ----------------------------------------------------------------------------- figures
def fig_grid_heatmaps(agg, env):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    gammas = REQUIRED_GAMMAS + EXTENSION_GAMMAS
    sub = agg[(agg.env_id == env) & (agg.source == "grid_search")]
    lo, hi = sub.test_mean_return.min(), sub.test_mean_return.max()
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    for ax, algo in zip(axes, ALGORITHMS):
        m = np.full((len(gammas), len(LEARNING_RATES)), np.nan)
        for i, g in enumerate(gammas):
            for j, lr in enumerate(LEARNING_RATES):
                r = sub[(sub.algorithm == algo) & (sub.gamma == g) & (sub.lr == lr)]
                if len(r):
                    m[i, j] = r.test_mean_return.iloc[0]
        im = ax.imshow(m, cmap="Blues", vmin=lo, vmax=hi, aspect="auto")
        ax.grid(False)
        for i in range(len(gammas)):
            for j in range(len(LEARNING_RATES)):
                if not np.isnan(m[i, j]):
                    dark = (m[i, j] - lo) / (hi - lo) > 0.55
                    ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=9,
                            color="white" if dark else "#1f1f1f")
        ax.axhline(len(REQUIRED_GAMMAS) - 0.5, color="#1f1f1f", lw=1.2, ls="--")
        ax.set_xticks(range(len(LEARNING_RATES)), [fmt_lr(x) for x in LEARNING_RATES])
        ax.set_yticks(range(len(gammas)), [f"{g}" + (" (ext.)" if g in EXTENSION_GAMMAS else "") for g in gammas])
        ax.set_xlabel("learning rate")
        ax.set_ylabel("discount factor gamma")
        ax.set_title(algo)
    fig.colorbar(im, ax=axes, shrink=0.85, label="mean test return (100 episodes, seed 0)")
    fig.suptitle(f"{env}: grid search, mean test return per (gamma, learning rate). Below dashed line = gamma 0.99 extension",
                 fontsize=10)
    fig.savefig(FIG / f"grid_search_test_return_{env}.png", dpi=150)
    plt.close(fig)


def fig_test_lengths(df, agg, best, env):
    """Q2: per-episode test durations (in steps) of the trained agents, every seed shown."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharey=True, constrained_layout=True)
    styles = ["-", "--", ":"]
    for col, algo in enumerate(ALGORITHMS):
        base = agg[(agg.env_id == env) & (agg.algorithm == algo) & (agg.source == "literature_default")]
        rows = [("literature-default", base.iloc[0] if len(base) else None),
                ("best grid", best.get((env, algo, "full_grid")))]
        for row, (label, conf) in enumerate(rows):
            ax = axes[row, col]
            if conf is None:
                continue
            runs = df[(df.configuration == conf["configuration"])].sort_values("seed")
            for k, (_, r) in enumerate(runs.iterrows()):
                L = test_lengths(r["run"])
                ax.plot(np.arange(1, len(L) + 1), L, color=COLOR[algo], lw=1.2, ls=styles[k % 3],
                        label=f"seed {r['seed']}: mean {L.mean():.0f}, std {L.std():.0f}")
            ax.axhline(MAX_STEPS[env], color="#9c9c9c", lw=0.8, ls="-.")
            ax.text(1, MAX_STEPS[env], "time limit", ha="left", va="bottom", fontsize=7, color="#6b6b6b")
            ax.set_title(f"{algo}, {label}: gamma={conf['gamma']} lr={fmt_lr(conf['lr'])}")
            ax.set_xlabel("test episode number")
            if col == 0:
                ax.set_ylabel("test episode length (env steps)")
            ax.set_ylim(0, MAX_STEPS[env] * 1.12)
            ax.legend(fontsize=7, loc="best", framealpha=0.9, frameon=True, edgecolor="none")
    fig.suptitle(f"{env}: duration of each of the 100 test episodes of the trained agent "
                 f"(deterministic policy, final network)", fontsize=10)
    fig.savefig(FIG / f"test_episode_lengths_{env}.png", dpi=150)
    plt.close(fig)


def fig_learning_curves(df, agg, best, env):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True, constrained_layout=True)
    for ax, (label, key) in zip(axes, [("literature-default hyper-parameters", "base"), ("best grid configuration", "best")]):
        for algo in ALGORITHMS:
            if key == "base":
                c = agg[(agg.env_id == env) & (agg.algorithm == algo) & (agg.source == "literature_default")]
                conf = c.iloc[0] if len(c) else None
            else:
                conf = best.get((env, algo, "full_grid"))
            if conf is None:
                continue
            runs = df[df.configuration == conf["configuration"]]
            budget = int(runs["training/env_steps_taken_total"].max())
            curves = [binned_curve(r, budget) for r in runs.run]
            x = curves[0][0]
            Y = np.vstack([c[1] for c in curves])
            ax.plot(x, np.nanmean(Y, 0), color=COLOR[algo], lw=2,
                    label=f"{algo} (gamma={conf['gamma']}, lr={fmt_lr(conf['lr'])})")
            ax.fill_between(x, np.nanmin(Y, 0), np.nanmax(Y, 0), color=COLOR[algo], alpha=0.15, lw=0)
        ax.set_title(label)
        ax.set_xlabel("environment steps taken in training")
        ax.set_ylabel("training episode return")
        ax.legend(fontsize=8)
    fig.suptitle(f"{env}: training return (stochastic policy), mean over 3 seeds, band = min..max seed", fontsize=10)
    fig.savefig(FIG / f"learning_curves_{env}.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- tables
def md_table(df: pd.DataFrame, cols: dict) -> str:
    head = "| " + " | ".join(cols.values()) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for _, r in df.iterrows():
        cells = []
        for k in cols:
            v = r[k]
            if isinstance(v, float):
                v = "" if np.isnan(v) else (fmt_lr(v) if k == "lr" else f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}")
            cells.append(str(v))
        body += "| " + " | ".join(cells) + " |\n"
    return head + body


def main():
    FIG.mkdir(exist_ok=True)
    df = load_runs()
    agg = aggregate(df)  # every configuration, all the seeds it has
    agg.to_csv(ROOT / "results" / "aggregated_configs.csv", index=False)
    grid0 = aggregate(df[(df.source == "grid_search") & (df.seed == SELECTION_SEED)])  # grid, seed 0 only

    best, best_json = {}, []
    for env in ENV_IDS:
        for algo in ALGORITHMS:
            for key, gammas in (("required_grid", REQUIRED_GAMMAS), ("full_grid", REQUIRED_GAMMAS + EXTENSION_GAMMAS)):
                sel = select_best(env, algo, gammas)
                if sel is None:
                    continue
                b = agg[agg.configuration == sel["configuration"]].iloc[0]  # reported with all its seeds
                best[(env, algo, key)] = b
                best_json.append({"env_id": env, "algorithm": algo, "selection": key, "n_seeds": int(b.n_seeds),
                                  "seed0_test_mean_return": sel["test_mean_return"], "gamma": b.gamma,
                                  "learning_rate": b.lr, "configuration": b.configuration,
                                  "test_mean_return": b.test_mean_return,
                                  "test_mean_length_steps": b.test_mean_length_steps,
                                  "test_goal_reached_fraction": b.test_goal_reached_fraction})
    (ROOT / "results" / "best_configs.json").write_text(json.dumps(best_json, indent=2))

    cols = {"algorithm": "algorithm", "gamma": "gamma", "lr": "lr", "n_seeds": "seeds",
            "test_mean_return": "test mean return", "test_mean_return_seed_std": "std across seeds",
            "test_mean_return_worst_seed": "worst seed", "test_mean_length_steps": "test mean length (steps)",
            "test_within_seed_std_length_steps": "test length std within a seed (steps)",
            "test_goal_reached_fraction": "goal reached (fraction of test episodes)",
            "train_wall_clock_seconds": "training wall-clock (s)",
            "seeds_reaching_threshold_in_training": "seeds reaching threshold",
            "mean_env_steps_until_threshold": "env steps until threshold (mean of seeds that reached it)",
            "mean_seconds_until_threshold": "seconds until threshold"}
    md = ["# Results tables\n",
          "All test numbers: final network, deterministic (most probable) action, 100 test episodes per seed on unseen "
          "reset seeds, averaged over 3 training seeds. Lengths are in environment steps. 'Threshold' = Gymnasium "
          "reward_threshold reached by the mean of the last 20 training episodes. Wall-clock: one CPU core per run, "
          "several runs in parallel per machine (wall-clock compares algorithms run on the same machine).\n\n"
          "Seeds: literature defaults and best configurations = 3 seeds (std across seeds shown); grid = seed 0 "
          "only (the best grid point was chosen on seed 0, then re-trained on seeds 1-2).\n"]
    for env in ENV_IDS:
        e = agg[agg.env_id == env]
        if not len(e):
            continue
        md.append(f"\n## {env}\n\n### Literature-default hyper-parameters\n")
        md.append(md_table(e[e.source == "literature_default"].sort_values("algorithm"), cols))
        md.append("\n### Best grid configuration per algorithm\n")
        rows = []
        for algo in ALGORITHMS:
            for key in ("required_grid", "full_grid"):
                b = best.get((env, algo, key))
                if b is not None:
                    rows.append({**b.to_dict(), "selection": "required (0.5/0.7/0.9)" if key == "required_grid"
                                 else "incl. 0.99 extension"})
        if rows:
            md.append(md_table(pd.DataFrame(rows), {"selection": "selected from", **cols}))
        md.append("\n### Full grid (seed 0)\n")
        md.append(md_table(grid0[grid0.env_id == env].sort_values(["algorithm", "gamma", "lr"]), cols))
        fig_grid_heatmaps(grid0, env)
        fig_test_lengths(df, agg, best, env)
        fig_learning_curves(df, agg, best, env)
    (ROOT / "results" / "tables.md").write_text("".join(md), encoding="utf-8")
    print(f"{len(df)} runs, {len(agg)} configurations -> results/tables.md, results/best_configs.json, figures/")


if __name__ == "__main__":
    main()
