"""Record the trained agents with gymnasium's RecordVideo wrapper - honestly.

Two phases, so that the expected behaviour is written down BEFORE anything is recorded:

    python record_videos.py plan     # choose the episode to film, write results/video_plan.json
    (write the expected behaviour of every planned video in videos/README.md)
    python record_videos.py record   # film it, check the film matches the test data, log to W&B

Which episode is filmed (no cherry-picking):
  * configurations: literature defaults and the best full-grid configuration, per env x algorithm;
  * seed: the training seed whose 100-episode mean test return is the median of the 3 seeds;
  * episode: of that seed's 100 test episodes, the one whose length is closest to the seed's median
    length (lowest episode number on ties). So the video shows a typical episode of a typical seed.

The replay uses the same network, the same deterministic action rule and the same reset seed as the
test episode, so it must reproduce it exactly. `record` asserts that length, return and the behaviour
descriptors (e.g. MountainCar's furthest position and number of direction changes) are identical,
and saves three frames (first, middle, last) of every video for visual inspection.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium.wrappers import RecordVideo

from common import run_test_episode
from configs import get_config

ROOT = Path(__file__).parent
RUNS = ROOT / "results" / "runs"
VIDEOS = ROOT / "videos"
PLAN = ROOT / "results" / "video_plan.json"


def plan():
    agg = pd.read_csv(ROOT / "results" / "aggregated_configs.csv")
    best = [b for b in json.loads((ROOT / "results" / "best_configs.json").read_text()) if b["selection"] == "full_grid"]
    targets = [(r.env_id, r.algorithm, "literature_default", r.configuration)
               for r in agg[agg.source == "literature_default"].itertuples()]
    targets += [(b["env_id"], b["algorithm"], "best_grid", b["configuration"]) for b in best]
    items = []
    for env, algo, kind, conf in sorted(targets):
        seeds = []
        for d in RUNS.iterdir():
            c = json.loads((d / "config.json").read_text())
            if c["configuration"] == conf and (d / "summary.json").exists():
                s = json.loads((d / "summary.json").read_text())
                seeds.append((s["test/mean_return"], c["seed"], d.name))
        seeds.sort()
        _, seed, run = seeds[len(seeds) // 2]  # median of 3 seeds
        t = pd.read_csv(RUNS / run / "test_episodes.csv")
        med = t.episode_length_steps.median()
        row = t.iloc[(t.episode_length_steps - med).abs().argsort(kind="stable").iloc[0]]
        items.append({"env_id": env, "algorithm": algo, "configuration_kind": kind, "configuration": conf,
                      "run": run, "seed": int(seed),
                      "seed_test_mean_return": float(t.episode_return.mean()),
                      "seed_test_mean_length_steps": float(t.episode_length_steps.mean()),
                      "seed_test_goal_reached_fraction": float(t.goal_reached.mean()),
                      "filmed_test_episode_number": int(row.test_episode_number), "reset_seed": int(row.reset_seed),
                      "expected": {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()
                                   if k not in ("test_episode_number", "reset_seed")}})
    PLAN.write_text(json.dumps(items, indent=2))
    for it in items:
        print(f"{it['env_id']:15s} {it['algorithm']} {it['configuration_kind']:18s} {it['run']} ep#{it['filmed_test_episode_number']} "
              f"-> {json.dumps(it['expected'])}")


def record():
    import imageio.v2 as iio

    from train import make_agent
    items = json.loads(PLAN.read_text())
    VIDEOS.mkdir(exist_ok=True)
    (VIDEOS / "frames").mkdir(exist_ok=True)
    results = []
    for it in items:
        cfg = json.loads((RUNS / it["run"] / "config.json").read_text())
        agent = make_agent(it["env_id"], get_config(it["env_id"], it["algorithm"], cfg["gamma"], cfg["learning_rate"]))
        agent.load(RUNS / it["run"] / "final.pt")
        prefix = f"{it['env_id']}-{it['algorithm']}-{it['configuration_kind']}"
        for old in VIDEOS.glob(prefix + "*.mp4"):
            old.unlink()
        env = RecordVideo(gym.make(it["env_id"], render_mode="rgb_array"), video_folder=str(VIDEOS),
                          name_prefix=prefix, episode_trigger=lambda ep: ep == 0, disable_logger=True)
        got = run_test_episode(agent.act_deterministic, env, it["env_id"], it["reset_seed"])
        env.close()  # writes the mp4
        mp4 = VIDEOS / f"{prefix}-episode-0.mp4"
        final = VIDEOS / f"{prefix}.mp4"
        mp4.replace(final)
        exp = it["expected"]
        mismatch = {k: (exp[k], got[k]) for k in exp if k in got and
                    (abs(exp[k] - got[k]) > 1e-6 if isinstance(exp[k], (int, float)) and not isinstance(exp[k], bool)
                     else exp[k] != got[k])}
        with iio.get_reader(final) as reader:
            frames = [f for f in reader]
        n_frames = len(frames)
        for tag, idx in (("first", 0), ("middle", n_frames // 2), ("last", n_frames - 1)):
            iio.imwrite(VIDEOS / "frames" / f"{prefix}-{tag}.png", frames[idx])
        ok = not mismatch and n_frames == got["episode_length_steps"] + 1
        results.append({**it, "video_file": final.name, "video_frames": n_frames, "replay": got,
                        "replay_matches_test_episode": ok, "mismatches": mismatch})
        print(("OK  " if ok else "MISMATCH ") + f"{final.name}: {n_frames} frames (= {got['episode_length_steps']} steps + "
              f"initial frame), replay {json.dumps(got)} {mismatch or ''}", flush=True)
    (ROOT / "results" / "video_verification.json").write_text(json.dumps(results, indent=2))
    if not all(r["replay_matches_test_episode"] for r in results):
        sys.exit("some videos do not reproduce their test episode")
    log_to_wandb(results)


def log_to_wandb(results):
    """Attach each video to the W&B run it was filmed from (key: video/representative_test_episode)."""
    import wandb
    from dotenv import load_dotenv

    from train import WANDB_PROJECT
    load_dotenv(ROOT / ".env")
    wandb.login(key=os.environ["WEIGHTS_BIASES_API_KEY"], verify=False)
    api = wandb.Api()
    path = f"{api.default_entity}/{WANDB_PROJECT}"
    for r in results:
        runs = api.runs(path, filters={"display_name": r["run"]})
        if len(runs) != 1:
            print(f"WARNING: {len(runs)} W&B runs named {r['run']}; video not attached")
            continue
        run = wandb.init(project=WANDB_PROJECT, id=runs[0].id, resume="must")
        caption = (f"test episode {r['filmed_test_episode_number']} of 100 (reset seed {r['reset_seed']}): "
                   f"{r['replay']['episode_length_steps']} steps, return {r['replay']['episode_return']:.0f}, "
                   f"goal reached: {r['replay']['goal_reached']}")
        run.log({"video/representative_test_episode": wandb.Video(str(VIDEOS / r["video_file"]), format="mp4",
                                                                 caption=caption)})
        run.summary["video/filmed_test_episode_number"] = r["filmed_test_episode_number"]
        run.finish()


if __name__ == "__main__":
    {"plan": plan, "record": record}[sys.argv[1]]()
