# CMPS458 Assignment 4 – PPO / SAC (discrete) / A2C + W&B

## Layout
- `common.py` – env facts (obs scaling, goal definition), EnvPool, deterministic test-episode runner + behaviour diagnostics
- `onpolicy.py` – ActorCritic net, OnPolicyAgent (PPO and A2C; shared rollout + GAE, different update)
- `sac.py` – discrete SAC (twin Q, Polyak targets, auto-alpha), replay buffer
- `configs.py` – literature defaults per algo, gamma x lr grid (+0.99 extension), budgets, run/config naming
- `train.py` – one run: train → 100 test episodes → results/runs/<run>/ + W&B (metric names documented in its docstring)
- `selection.py` – best-grid-config rule (seed 0), shared by run_experiments and analyze
- `run_experiments.py` – phase 1 (defaults×3 seeds + grid×seed 0) then phase 2 (best×seeds 1,2); parallel, resumable
- `build_notebooks.py` → `notebooks/A4_*.ipynb` – Kaggle training notebooks (train only; analysis/videos/report run locally)
- `kaggle_upload/` – Kaggle result zips + staging/ (git-ignored); merged into results/runs
- `results/diagnostics/` – SAC Acrobot target-entropy diagnostic (0.2 solves, 0.5 fails), cited in REPORT Q3
- `analyze.py` – aggregate over seeds → results/tables.md, aggregated_configs.csv, best_configs.json, figures/
- `record_videos.py` – `plan` (pick median seed / median episode) then `record` (RecordVideo + replay verification + W&B)
- `make_wandb_report.py` – tags best/filmed runs, uploads figures, builds/updates the W&B Report in place (URL in results/wandb_report_url.txt); the report IS the assignment report
- `videos/README.md` – expected behaviour per video, written before recording
- `report_text.py` – all prose of the W&B Report (summary, Q1–Q5, method); numbers must match results/tables.md
- `results/a3_dqn_ddqn_reference.json` – Assignment 3 DQN/DDQN numbers pulled from W&B

## Conventions
- W&B key: env var `WEIGHTS_BIASES_API_KEY` from `.env`; never print it. Project `cmps458-assignment4-actor-critic`.
- Metric names carry units (`..._steps`, `..._seconds`); x-axes `env_steps_taken`, `test_episode_number`. Never W&B Step.
- Run name `<Env>-<ALGO>-<default|grid>-gamma<g>-lr<lr>-seed<s>`; W&B group = configuration label (seeds aggregated).
- Windows: prefix pip with `PYTHONIOENCODING=utf-8` (Arabic path breaks pip's console output).
- After editing any .py used on Kaggle, re-run `python build_notebooks.py`.
