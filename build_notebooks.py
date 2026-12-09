"""Generate the Kaggle training notebooks in notebooks/ from the .py sources.

The .py files stay the single source of truth: each notebook embeds them with %%writefile cells.
Kaggle only trains; analysis, videos and the W&B report run locally on the downloaded results
(so that the expected behaviour of every video can be written down before it is recorded).

    python build_notebooks.py      # re-run after editing any .py file
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "notebooks"
SOURCES = ["common.py", "configs.py", "onpolicy.py", "sac.py", "selection.py", "train.py", "run_experiments.py"]

NOTEBOOKS = {
    "A4_1_SAC_CartPole": (["CartPole-v1"], ["SAC"], "17 SAC runs, ~1 h"),
    "A4_2_SAC_Acrobot": (["Acrobot-v1"], ["SAC"], "17 SAC runs, ~1 h"),
    "A4_3_PPO_A2C_all_envs": (["CartPole-v1", "Acrobot-v1", "MountainCar-v0"], ["PPO", "A2C"], "102 short runs, ~1 h"),
    "A4_4_SAC_MountainCar": (["MountainCar-v0"], ["SAC"],
                             "17 SAC runs, ~2 h from scratch; 3 runs (~30 min) if the finished runs are attached"),
}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def notebook(cells):
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


SETUP = '''
import os, sys, shutil, subprocess
from pathlib import Path

def sh(*args):
    """Run a project script with this kernel's Python, streaming its output live; stop on failure."""
    p = subprocess.Popen([sys.executable, *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
    for line in p.stdout:
        print(line, end="")
    if p.wait():
        raise RuntimeError(f"{args[0]} failed (exit code {p.returncode}); re-running resumes (finished runs are skipped)")

WORK = "/kaggle/working" if Path("/kaggle/working").is_dir() else os.getcwd()
os.chdir(WORK)

if USE_WANDB:
    try:  # Kaggle Secret -> environment variable (never hard-coded)
        from kaggle_secrets import UserSecretsClient
        os.environ["WEIGHTS_BIASES_API_KEY"] = UserSecretsClient().get_secret("WEIGHTS_BIASES_API_KEY")
    except ImportError:
        pass  # local run: train.py reads .env
    except Exception as e:
        raise RuntimeError("Add a Kaggle Secret named WEIGHTS_BIASES_API_KEY (Add-ons -> Secrets) and tick it") from e

# Optional: reuse finished runs from an attached input (dataset or earlier notebook version).
n = 0
for summary in Path("/kaggle/input").rglob("runs/*/summary.json") if Path("/kaggle/input").is_dir() else []:
    dst = Path("results/runs") / summary.parent.name
    if not dst.exists():
        shutil.copytree(summary.parent, dst)
        n += 1
print("CPU cores:", os.cpu_count(), "| reused finished runs from inputs:", n)
'''

CHECK = '''
from importlib.metadata import version
print({p: version(p) for p in ("gymnasium", "torch", "wandb", "numpy")})
sh("train.py", "--env", "CartPole-v1", "--algo", "PPO", "--total-steps", "2048", "--out", "smoke", "--no-wandb")
shutil.rmtree("results/smoke")
print("smoke test OK")
'''

ZIP = '''
# One archive with everything the local analysis needs (runs incl. final.pt checkpoints, and logs).
shutil.make_archive(f"{NOTEBOOK}_results", "zip", ".", "results")
print("download:", f"{NOTEBOOK}_results.zip", round(Path(f"{NOTEBOOK}_results.zip").stat().st_size / 1e6, 1), "MB")
'''


def build(name, envs, algos, cost):
    cells = [
        md(f"""
# CMPS458 Assignment 4: training notebook `{name}`
Trains **{', '.join(algos)}** on **{', '.join(envs)}** ({cost} on Kaggle's 4 CPU cores) and logs every run to
Weights & Biases (project `cmps458-assignment4-actor-critic`).

Phase 1: literature-default hyper-parameters on seeds 0, 1, 2 and the gamma x learning-rate grid
(gamma 0.5 / 0.7 / 0.9 + 0.99 extension, lr 1e-3 / 1e-4 / 1e-5) on seed 0.
Phase 2: the best grid configuration per environment and algorithm on seeds 1 and 2.

**Before running**
1. *Settings -> Internet -> On*.  2. *Accelerator -> None* (CPU; the networks are tiny, a GPU is slower).
3. *Add-ons -> Secrets*: `WEIGHTS_BIASES_API_KEY`, ticked for this notebook.
4. *Save Version -> Save & Run All (Commit)* so it keeps running after the tab is closed.
5. When finished: *Output* -> download `{name}_results.zip`.
"""),
        code(f'''
NOTEBOOK = "{name}"
ENVS = {envs!r}
ALGOS = {algos!r}
USE_WANDB = True
'''),
        code('!pip install -q -U "gymnasium[classic-control]>=1.0" wandb python-dotenv'),
        code(SETUP),
        md("## Source code (identical to the repository files)"),
        *[code(f"%%writefile {f}\n" + (ROOT / f).read_text(encoding="utf-8")) for f in SOURCES],
        md("## Smoke test (fails fast, before hours of training)"),
        code(CHECK),
        md("## Train (phase 1, then phase 2). Re-running this cell resumes; finished runs are skipped."),
        code('sh("run_experiments.py", "--workers", os.cpu_count(), "--env", *ENVS, "--algo", *ALGOS, '
             '*([] if USE_WANDB else ["--no-wandb"]))'),
        md("## Package the results"),
        code(ZIP),
    ]
    return notebook(cells)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, (envs, algos, cost) in NOTEBOOKS.items():
        (OUT / f"{name}.ipynb").write_text(json.dumps(build(name, envs, algos, cost), indent=1), encoding="utf-8")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
