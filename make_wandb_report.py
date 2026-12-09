"""Tag the selected runs in W&B, upload the analysis figures, and build the W&B Report.

    python make_wandb_report.py          (after analyze.py and record_videos.py)

Tags added to runs (used by the report's filters):
    best_grid_config   all seeds of the best full-grid configuration per (env, algorithm)
    video_filmed       the run whose test episode is shown in a video
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import wandb
import wandb_workspaces.reports.v2 as wr
from dotenv import load_dotenv

from common import ENV_IDS, GOAL_DESCRIPTION
from configs import ALGORITHMS, TOTAL_ENV_STEPS
from report_text import ENV_FINDINGS, GLANCE, HOW_TO_READ, METHOD, Q1, Q2, Q3, Q4, Q5, SUMMARY, VIDEO_INTRO
from train import WANDB_PROJECT

ROOT = Path(__file__).parent
ANALYSIS_RUN_NAME = "analysis-figures (not a training run)"


def login():
    load_dotenv(ROOT / ".env")
    wandb.login(key=os.environ["WEIGHTS_BIASES_API_KEY"], verify=False)
    api = wandb.Api()
    return api, api.default_entity


def tag_runs(api, entity):
    best = [b for b in json.loads((ROOT / "results" / "best_configs.json").read_text()) if b["selection"] == "full_grid"]
    best_confs = {b["configuration"] for b in best}
    filmed = {v["run"] for v in json.loads((ROOT / "results" / "video_verification.json").read_text())}
    n = 0
    for run in api.runs(f"{entity}/{WANDB_PROJECT}"):
        tags = set(run.tags) - {"best_grid_config", "video_filmed"}
        if run.config.get("configuration") in best_confs:
            tags.add("best_grid_config")
        if run.name in filmed:
            tags.add("video_filmed")
        if tags != set(run.tags):
            run.tags = sorted(tags)
            run.update()
            n += 1
    print(f"re-tagged {n} runs")


def upload_figures(api, entity):
    for r in api.runs(f"{entity}/{WANDB_PROJECT}", filters={"display_name": ANALYSIS_RUN_NAME}):
        r.delete()
    run = wandb.init(project=WANDB_PROJECT, name=ANALYSIS_RUN_NAME, job_type="analysis",
                     config={"purpose": "analysis_figures"}, tags=["analysis_figures"])
    for png in sorted((ROOT / "figures").glob("*.png")):
        run.log({f"figure/{png.stem}": wandb.Image(str(png), caption=png.stem)})
    run.finish()
    wandb.teardown()  # stop the background service so the report's API calls do not time out behind it


def runset(entity, name, filters, group_by_algorithm=True):
    return wr.Runset(entity=entity, project=WANDB_PROJECT, name=name, filters=filters,
                     groupby=["config.algorithm"] if group_by_algorithm else [])


def video_expectations(env: str) -> str:
    """The expected-behaviour table for one environment, taken verbatim from videos/README.md
    (written before recording), so the report and the repository can never disagree."""
    lines = (ROOT / "videos" / "README.md").read_text(encoding="utf-8").splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(f"## {env}"))
    out = []
    for l in lines[i + 1:]:
        if l.startswith("## ") or l.strip() == "---":
            break
        out.append(l)
    return "\n".join(out).strip()


def figures_panel(entity, title, keys, h=16):
    return wr.PanelGrid(
        runsets=[wr.Runset(entity=entity, project=WANDB_PROJECT, name="analysis figures (one helper run, not training)",
                           filters="Config('purpose') == 'analysis_figures'")],
        panels=[wr.MediaBrowser(title=title, num_columns=1, media_keys=keys, layout=wr.Layout(x=0, y=0, w=24, h=h))])


def env_section(entity, env):
    f_env = f"Config('env_id') == '{env}' and State == 'finished'"
    default = f"{f_env} and Config('hyperparameter_source') == 'literature_default'"
    best = f"{f_env} and Tags() in ['best_grid_config']"
    max_len = {"CartPole-v1": 500, "Acrobot-v1": 500, "MountainCar-v0": 200}[env]
    blocks = [
        wr.H1(text=env),
        wr.MarkdownBlock(text=f"**Goal per episode:** {GOAL_DESCRIPTION[env]}. **Training budget:** "
                              f"{TOTAL_ENV_STEPS[env]:,} environment steps for every algorithm. **Episode time limit:** "
                              f"{max_len} steps.\n\n{ENV_FINDINGS[env]}"),
    ]
    for label, filt in (("literature-default hyper-parameters (gamma 0.99), 3 seeds", default),
                        ("best grid configuration (chosen on seed 0, shown with 3 seeds)", best)):
        rs = runset(entity, f"{env}: {label}, grouped by algorithm", filt)
        blocks += [
            wr.H2(text=f"{env}: {label}"),
            wr.PanelGrid(runsets=[rs], panels=[
                wr.LinePlot(title=f"{env}: training episode return vs environment steps taken",
                            x="env_steps_taken", y=["training/episode_return"],
                            title_x="environment steps taken in training", title_y="training episode return",
                            smoothing_factor=0.8, smoothing_type="exponential", groupby_aggfunc="mean",
                            groupby_rangefunc="minmax", layout=wr.Layout(x=0, y=0, w=12, h=8)),
                wr.LinePlot(title=f"{env}: length of each of the 100 test episodes (trained agent, deterministic policy)",
                            x="test_episode_number", y=["test/episode_length_steps"],
                            title_x="test episode number (1-100)", title_y="test episode length (environment steps)",
                            range_y=(0, max_len * 1.05), groupby_aggfunc="mean", groupby_rangefunc="minmax",
                            layout=wr.Layout(x=12, y=0, w=12, h=8)),
                wr.BarPlot(title="mean test episode length (environment steps), mean of 3 seeds",
                           metrics=["test/mean_episode_length_steps"], groupby_aggfunc="mean",
                           groupby_rangefunc="minmax", orientation="h", layout=wr.Layout(x=0, y=8, w=8, h=6)),
                wr.BarPlot(title="fraction of test episodes where the goal was reached",
                           metrics=["test/goal_reached_fraction"], groupby_aggfunc="mean",
                           groupby_rangefunc="minmax", orientation="h", layout=wr.Layout(x=8, y=8, w=8, h=6)),
                wr.BarPlot(title="training wall-clock time (seconds, 1 CPU core per run)",
                           metrics=["training/total_wall_clock_seconds"], groupby_aggfunc="mean",
                           groupby_rangefunc="minmax", orientation="h", layout=wr.Layout(x=16, y=8, w=8, h=6)),
            ]),
        ]
    blocks.append(wr.H2(text=f"{env}: hyper-parameter grid search (gamma x learning rate, seed 0)"))
    for algo in ALGORITHMS:
        rs = wr.Runset(entity=entity, project=WANDB_PROJECT,
                       name=f"{env}: {algo} grid-search runs, seed 0 (one run per configuration)",
                       filters=f"{f_env} and Config('algorithm') == '{algo}' and "
                               f"Config('hyperparameter_source') == 'grid_search' and Config('seed') == 0",
                       groupby=["group"])
        blocks.append(wr.PanelGrid(runsets=[rs], panels=[
            wr.BarPlot(title=f"{env} / {algo}: mean test return (100 episodes) per (gamma, learning rate), seed 0",
                       metrics=["test/mean_return"], groupby_aggfunc="mean", groupby_rangefunc="minmax",
                       orientation="h", max_bars_to_show=12, layout=wr.Layout(x=0, y=0, w=12, h=9)),
            wr.BarPlot(title=f"{env} / {algo}: mean test episode length (environment steps) per (gamma, learning rate), seed 0",
                       metrics=["test/mean_episode_length_steps"], groupby_aggfunc="mean", groupby_rangefunc="minmax",
                       orientation="h", max_bars_to_show=12, layout=wr.Layout(x=12, y=0, w=12, h=9)),
        ]))
    blocks.append(wr.P(text="Static versions of the charts above: grid heat-map (all algorithms side by side), every test "
                            "episode of every seed, and learning curves."))
    blocks.append(figures_panel(entity, f"{env}: grid heat-map, test-episode lengths, learning curves",
                                [f"figure/grid_search_test_return_{env}", f"figure/test_episode_lengths_{env}",
                                 f"figure/learning_curves_{env}"]))
    blocks.append(wr.H2(text=f"{env}: videos of the trained agents"))
    blocks.append(wr.MarkdownBlock(text=VIDEO_INTRO + "\n**Expected behaviour (written before recording):**\n\n"
                                        + video_expectations(env)))
    blocks.append(wr.PanelGrid(
        runsets=[runset(entity, f"{env}: filmed runs", f"{f_env} and Tags() in ['video_filmed']", False)],
        panels=[wr.MediaBrowser(title=f"{env}: representative test episode of each filmed run (run name = algorithm, "
                                      f"configuration, seed)", num_columns=3,
                                media_keys=["video/representative_test_episode"],
                                layout=wr.Layout(x=0, y=0, w=24, h=12))]))
    return blocks


def questions_section(entity):
    all_default = wr.Runset(entity=entity, project=WANDB_PROJECT,
                            name="all literature-default runs (3 envs x 3 algorithms x 3 seeds)",
                            filters="Config('hyperparameter_source') == 'literature_default' and State == 'finished'",
                            groupby=["config.env_id", "config.algorithm"])
    return [
        wr.H1(text="Answers to the assignment questions"),
        wr.H2(text="Q1. Difference between the models in training time and performance"),
        wr.MarkdownBlock(text=Q1),
        wr.PanelGrid(runsets=[all_default], panels=[
            wr.BarPlot(title="environment steps processed per wall-clock second (literature defaults, mean of 3 seeds)",
                       metrics=["training/env_steps_per_wall_clock_second"], groupby_aggfunc="mean",
                       groupby_rangefunc="minmax", orientation="h", layout=wr.Layout(x=0, y=0, w=12, h=9)),
            wr.BarPlot(title="training wall-clock time in seconds (literature defaults, mean of 3 seeds)",
                       metrics=["training/total_wall_clock_seconds"], groupby_aggfunc="mean",
                       groupby_rangefunc="minmax", orientation="h", layout=wr.Layout(x=12, y=0, w=12, h=9)),
        ]),
        wr.H2(text="Q2. How stable are the trained agents? (test episode durations, in environment steps)"),
        wr.MarkdownBlock(text=Q2),
        figures_panel(entity, "every test episode of every seed: literature default (top row) vs best grid (bottom row)",
                      [f"figure/test_episode_lengths_{e}" for e in ENV_IDS], h=20),
        wr.H2(text="Q3. How well-suited is Policy Gradient to each problem?"),
        wr.MarkdownBlock(text=Q3),
        wr.H2(text="Q4. Comparison with DDQN (Assignment 3)"),
        wr.MarkdownBlock(text=Q4),
        wr.H2(text="Q5. Do the tuning results match the best hyper-parameters of Assignment 3?"),
        wr.MarkdownBlock(text=Q5),
        figures_panel(entity, "grid search heat-maps (seed 0): mean test return per (gamma, learning rate)",
                      [f"figure/grid_search_test_return_{e}" for e in ENV_IDS], h=14),
        wr.H1(text="Method details"),
        wr.MarkdownBlock(text=METHOD),
    ]


def build_report(entity):
    # wandb_workspaces opens (and authenticates) a new wandb.Api() for every run set; with ~40 run sets this
    # overloads W&B's local service ("service process is busy"). Reuse one connection instead.
    import functools
    from wandb_workspaces.reports.v2 import interface
    interface._get_api = functools.lru_cache(maxsize=1)(lambda: wandb.Api(timeout=60))
    blocks = [wr.MarkdownBlock(text=SUMMARY), wr.MarkdownBlock(text=HOW_TO_READ), wr.MarkdownBlock(text=GLANCE)]
    for env in ENV_IDS:
        blocks += env_section(entity, env)
    blocks += questions_section(entity)
    title = "CMPS458 Assignment 4: PPO, SAC (discrete) and A2C on CartPole, Acrobot, MountainCar"
    description = ("Assignment report: results, test durations (in environment steps), gamma x lr tuning, videos, "
                   "and answers to Q1-Q5.")
    url_file = ROOT / "results" / "wandb_report_url.txt"
    if url_file.exists():  # update the existing report in place: same link
        report = wr.Report.from_url(url_file.read_text().strip())
        report.title, report.description, report.blocks, report.width = title, description, blocks, "fluid"
    else:
        report = wr.Report(project=WANDB_PROJECT, entity=entity, title=title, description=description,
                           blocks=blocks, width="fluid")
    for attempt in range(4):  # W&B's local service can be briefly busy; retry instead of failing
        try:
            report.save()
            break
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                raise
            print(f"report save failed ({type(e).__name__}); retrying in 30 s", flush=True)
            time.sleep(30)
    print("report:", report.url)
    url_file.write_text(report.url + "\n")


def main():
    api, entity = login()
    tag_runs(api, entity)
    upload_figures(api, entity)
    build_report(entity)


if __name__ == "__main__":
    main()
