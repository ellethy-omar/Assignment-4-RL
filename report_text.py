"""Text of the W&B Report (the assignment report lives in W&B; make_wandb_report.py places these blocks
next to the charts they refer to). Every number here was checked against results/ - keep them in sync
with results/tables.md when re-running experiments."""

SUMMARY = """**CMPS458 Assignment 4: Actor-Critic methods with hyper-parameter tuning.** PPO, Soft Actor-Critic for
discrete actions (SAC) and A2C (bonus) were implemented in PyTorch from scratch. Each was trained on `CartPole-v1`,
`Acrobot-v1` and `MountainCar-v0`, tuned over discount factor × learning rate, and tested on 100 episodes.
Representative episodes were recorded with `RecordVideo`.

**Key findings**
* **PPO is the only algorithm that solves all three environments on every seed** with its best configuration
  (γ 0.99, lr 1e-3): CartPole 500/500 steps, Acrobot 84 steps, MountainCar 118 steps (100 % of test episodes
  reach the goal).
* **Discrete SAC solves CartPole perfectly but fails Acrobot and MountainCar in all 26 of their grid
  configurations.** Its standard entropy target keeps the policy almost random, so it never experiences the goal.
  With a lower entropy target the same code solves Acrobot (diagnostic below), so this is not an implementation bug.
* **A2C works only after tuning** (smaller γ, lr 1e-4), and even then it is the least reliable across seeds.
* **Tuning vs. Assignment 3:** with γ = 0.99 available, PPO picks γ 0.99 / lr 1e-3 everywhere, the same as
  Assignment 3's best DDQN for CartPole and Acrobot. Within the required grid (γ ≤ 0.9), the largest γ wins.
"""

HOW_TO_READ = """**How to read this report.** Every metric name states its unit. Nothing is plotted against W&B's own *Step*.

* **Test episode duration = number of environment steps** (actions) in one test episode. It is **not seconds**.
  Metric: `test/episode_length_steps`. CartPole: longer is better (500 = time limit = perfect). Acrobot and
  MountainCar: shorter is better (500 / 200 = time limit = failure).
* **`env_steps_taken`** (x-axis of all training charts) = environment transitions collected so far in training,
  summed over the parallel environments. Assignment 3 called this `global_step`. W&B's built-in *Step* only
  counts `wandb.log` calls and has no physical meaning, so it is never used here.
* **`test_episode_number`** (x-axis of test charts) = 1…100.
* **`training/episode_return`** comes from the *stochastic* training policy. Test metrics use the **final network**
  and its **most probable action**, on reset seeds never used in training. The two can differ a lot (see Q2).
* **`training/total_wall_clock_seconds`** = real training time in seconds, one CPU core per run.

**Run sets used by the charts (filters are shown in each panel's run-set tab).**
* *Literature default* = the algorithm's standard published settings (γ 0.99; lr 3e-4 for PPO and SAC, 7e-4 for A2C), **3 seeds**.
* *Grid search* = γ ∈ {0.5, 0.7, 0.9} (required) **+ 0.99 (extension**, needed to answer Q5) × lr ∈ {1e-3, 1e-4, 1e-5}, **seed 0**.
* *Best grid configuration* = highest seed-0 mean test return (ties → higher mean training return → larger γ → larger lr),
  then re-trained on seeds 1 and 2, so every "best" chart shows **3 seeds**. Choosing on one seed and reporting
  three avoids reporting a lucky seed.
* Lines = mean over seeds; shaded band / bar range = min…max seed.
"""

GLANCE = """**Results at a glance**: test mean episode length in **environment steps** (± std across 3 seeds), and
the % of the 300 test episodes that reached the goal.

| Environment | Configuration | PPO | SAC | A2C |
|---|---|---|---|---|
| CartPole (↑ better) | literature default | **500 ± 0**, 100 % | **500 ± 0**, 100 % | 168 ± 12, 0 % |
| | best grid | **500 ± 0**, 100 % (γ .99, lr 1e-3) | **500 ± 0**, 100 % (γ .99, lr 1e-3) | 475 ± 34, 75 % (γ .5, lr 1e-4) |
| Acrobot (↓ better) | literature default | 302 ± 183, 76 % | 500 ± 0, 0 % | 374 ± 218, 33 % |
| | best grid | **84 ± 4**, 100 % (γ .99, lr 1e-3) | 500 ± 0, 0 % (γ .5, lr 1e-3)\\* | 255 ± 212, 67 % (γ .9, lr 1e-4) |
| MountainCar (↓ better) | literature default | 125 ± 21, 96 % | 200 ± 0, 0 % | 200 ± 0, 0 % |
| | best grid | **118 ± 7**, 100 % (γ .99, lr 1e-3) | 200 ± 0, 0 % (γ .99, lr 1e-3)\\* | **115 ± 6**, 100 % (γ .9, lr 1e-4) |

\\* Every SAC grid point failed in Acrobot and MountainCar. This "best" is only the tie-break, not a success.
"""

ENV_FINDINGS = {
    "CartPole-v1": """**What happens here.** PPO and SAC are perfect: every one of the 300 test episodes lasts the full 500 steps,
with both default and tuned settings. A2C with defaults learns to ~320 training return, then degrades to ~140,
and its trained agents last only 168 steps: the cart slides off the track while the pole is still upright.
Tuned A2C (γ 0.5, lr 1e-4) reaches 475. In the training curves below, the stochastic training return of SAC
(~250-300) and tuned A2C (~150) stays far below their deterministic test score. The most probable action is a
good controller even while sampled actions are noisy.""",
    "Acrobot-v1": """**What happens here.** The clearest stability contrast. Default PPO solves on seed 0 (92 steps) but
seeds 1 and 2 average 389 and 425 steps. Their episodes jump between ~120 and the 500-step limit. With
lr 1e-3, PPO is reliable: 82-89 steps on all three seeds. Tuned A2C (γ 0.9, lr 1e-4) solves on two seeds
(129-137 steps) and never on the third. SAC never swings up in any configuration (all 500 steps).""",
    "MountainCar-v0": """**What happens here.** A sparse-reward task (−1 every step until the flag). PPO reaches the flag
with defaults (125 steps, 96 %) and with γ 0.99 / lr 1e-3 (118 steps, 100 %). A2C fails with defaults (200 = time
limit on every episode) but solves after tuning (γ 0.9, lr 1e-4: 115 steps, 100 %). SAC fails all 13 configurations.
The videos show the difference: the solvers back up the left hill and then drive to the flag, while SAC rocks back
and forth in the valley until the time limit.""",
}

VIDEO_INTRO = """**How each video was chosen and checked.**
* **Which episode:** one video per algorithm × {literature default, best grid}. Each shows a typical episode of a
  typical seed: the seed whose mean test return is the median of 3, and that seed's test episode whose length is
  closest to its median. There is no cherry-picking.
* **Written beforehand:** the expected behaviour below was written **before recording**, from the test data and
  the reasoning about the algorithm.
* **Replay check:** every video replays its test episode with the same network, deterministic action and reset
  seed. It was checked to reproduce it exactly (same length, return and behaviour numbers; frames = steps + 1).
"""

Q1 = """**Training time (wall-clock).** The ranking is the same in every environment: A2C is fastest, PPO is close,
and SAC processes 5-10× fewer environment steps per second.

| Environment | env steps / second (literature default): PPO · SAC · A2C | training time in seconds: PPO · SAC · A2C |
|---|---|---|
| CartPole | 1,908 · 247 · 2,413 | 79 · 607 · 62 |
| Acrobot | 1,329 · 271 · 1,601 | 113 · 553 · 94 |
| MountainCar | 1,929 · 225 · 2,475 | 156 · 1,526 · 121 |

Why: A2C makes one small gradient step per 40 env steps. PPO makes 40 minibatch steps per 1,024 env steps.
SAC updates three 256-unit networks (actor and twin critics, plus target networks) every 4 env steps. Off-policy
replay re-uses data but costs far more compute per env step. (Runs were spread over Kaggle and a laptop, so seconds
compare algorithms rather than machines. The steps-per-second ratio is consistent everywhere.)

**Sample efficiency.** Best configurations, measured as env steps until the mean of the last 20 *training*
episodes reaches Gymnasium's threshold. PPO gets there on 3/3 seeds in every environment: CartPole 68.6k env
steps (35 s), Acrobot 78.2k (57 s), MountainCar 167.7k (89 s). SAC and A2C never reach it in training, even where
their test agents solve the task, because their training returns come from a deliberately random policy.

**Performance** (see *Results at a glance*). CartPole: PPO = SAC (perfect) > tuned A2C. Acrobot: PPO (84 steps)
≫ A2C (2 of 3 seeds) ≫ SAC (never). MountainCar: A2C-tuned ≈ PPO (115 vs 118 steps, both 100 %) ≫ SAC (never).
"""

Q2 = """Stability is judged on the 100 **deterministic test episodes** per seed, in two ways: *within a seed* (are all
100 episodes alike?) and *across seeds* (does training reliably produce such an agent?). The figures above plot
every test episode of every seed. Each environment section above also has the interactive version.

* **CartPole.** PPO and SAC: every episode of every seed lasts 500 steps (std 0 within and across seeds), so they
  are completely stable. Tuned A2C: 475 ± 34 across seeds, 75 % of episodes reach 500, worst seed 436. The
  *training* curves are less calm: default PPO's training return dips repeatedly (≈430 → 250) before recovering,
  and default A2C peaks at ~320 and then decays to ~140.
* **Acrobot.** Default PPO is unstable across seeds: 92, 389 and 425 steps on average, with episodes jumping
  between ~120 and 500. Tuned PPO (lr 1e-3) is stable: 82-89 steps on all seeds, within-seed std 13-21.
  Tuned A2C is stable within a seed (std 16-18) but bimodal across seeds (two solve, one never does). SAC is
  "stable" only in the sense of failing on every episode.
* **MountainCar.** Tuned PPO: 114-125 steps on every seed, 100 % success, within-seed std ≈ 16. The occasional
  ~160-step episodes are start positions that need an extra swing. Default PPO is less consistent (one seed
  149 ± 34 with some 200-step failures). Tuned A2C: 108-120 steps, 100 %. SAC and default A2C: exactly 200 steps
  on every episode (deterministic failure).

The deterministic test and the stochastic training policy can tell different stories. Tuned A2C on CartPole has a
training return of only ~150 but a test score of 475.
"""

Q3 = """* **CartPole: well suited.** The state has only 4 numbers, the reward is a dense +1 per step, and the solution is
  a simple feedback controller. PPO solves it on every seed in ~70k env steps. Even a 2-step horizon works:
  A2C with γ 0.5 reaches 475, because "push toward the side the pole is falling" is a short-horizon rule.
* **Acrobot: suited, but sensitive.** The reward is −1 per step until the swing-up, and the agent must learn to pump
  energy over many swings. On-policy PG with a good learning rate (PPO, lr 1e-3) does this reliably. A2C's single
  small update per 40 steps is noisy and seed-dependent. **Maximum-entropy PG (SAC) is badly suited:** its standard
  target entropy (0.89 × log 3 nats, close to uniform) keeps the training policy almost random. A random policy
  practically never swings up, so the replay buffer contains no success and the critic learns nothing useful.
  *Diagnostic:* the same SAC with target entropy 0.2 × log 3 solved Acrobot in 97 steps, and with 0.5 × log 3 it
  still failed (seed 0, separate runs, not part of the grid). So the failure comes from the entropy target, not
  from a bug.
* **MountainCar: suited only with good exploration.** Sparse reward makes this the classic hard-exploration task.
  PPO succeeds because 8 parallel stochastic explorers find the flag. We also measured *what* the policies
  learned. Over a 35 × 28 grid of (position, velocity) states, the solving PPO/A2C agents **push in the direction
  the car is moving in 97-98 % of states**, the classic energy-pumping solution. The failing agents do so in only
  6-38 %. SAC (6 %) mostly **pushes against** its own motion, i.e. it brakes. That is exactly what its video shows:
  rocking in the valley (position −0.54 to −0.33) until the 200-step limit.

**Overall:** policy-gradient methods work on all three tasks when the policy explores *coherently* and the
updates are not too noisy (PPO). Their weaknesses are sample inefficiency (on-policy data is used once) and
sensitivity to how much randomness the policy keeps, which matters most in sparse-reward tasks.
"""

Q4 = """Assignment 3 numbers come from the A3 W&B project (`cmps458-assignment3-dqn`, mean of 3 seeds).
**Differences in protocol:** A3 trained for fewer env steps (60k / 100k / 120k vs 150k / 150k / 300k here). A3
also reported the **best checkpoint** from periodic evaluation (its final network is listed too), while here the
**final network** is tested, which is the stricter test.

| Environment | DDQN best-checkpoint test return | DDQN final-network test return | Best policy-gradient result here (final network) |
|---|---|---|---|
| CartPole | 485.7 (baseline) | 368.5 | **500.0**: PPO and SAC, all seeds |
| Acrobot | −76.4 (best setup) / −77.6 (baseline) | −77.8 / −80.6 | −83.5 (PPO, tuned) |
| MountainCar | −105.3 (best setup, lr 1e-2) / −119.1 (baseline) | −163.7 / −129.2 | −114.7 (A2C, tuned), −117.9 (PPO, tuned) |

* **CartPole:** PG wins on reliability. DDQN's final network dropped to 368 (DQN's known "solve then collapse"),
  so A3 needed best-checkpoint selection. PPO's and SAC's final networks score 500 on every episode.
* **Acrobot:** DDQN is slightly better (≈ −77 vs −83.5) with fewer env steps. Replay re-uses each transition many
  times.
* **MountainCar:** DDQN's *best checkpoint* (−105) beats PG, but its final network (−164) is much worse than PG's
  final networks (−115 to −118, 100 % success on every seed). PG gives a usable agent at the end of training
  without checkpoint selection.
* **Cost:** DDQN needs fewer env steps. PPO/A2C process 1,300-2,500 env steps per second per CPU core, so they
  are cheap in wall-clock time. Discrete SAC has both the compute cost of replay-based learning and an exploration
  weakness that DDQN's ε-greedy does not have. By the end of training ε-greedy takes the greedy action 93-99 % of
  the time (ε_end 0.07 / 0.01), which plausibly is what lets DDQN pump energy in MountainCar and Acrobot
  *(our interpretation, not measured)*.
"""

Q5 = """Assignment 3's best DDQN settings: CartPole γ 0.99 / lr 1e-3, Acrobot γ 0.99 / lr 1e-3, MountainCar γ 0.98 / lr 1e-2.

**Within the required grid only (γ ≤ 0.9), seed 0:** PPO prefers the largest available γ = 0.9 in every
environment (CartPole 0.9 / 1e-5: 435 steps; Acrobot 0.9 / 1e-3: 88; MountainCar 0.9 / 1e-3: 138), and so does SAC
on CartPole (0.9 / 1e-3: 500). Nothing can match A3 exactly, because 0.99 is not in that grid, but the trend
agrees: the larger the discount factor, the better. That is why γ = 0.99 was added.

**With the γ = 0.99 extension:**
* **PPO picks γ 0.99, lr 1e-3 in all three environments.** That is the **same as A3's DDQN** for CartPole and
  Acrobot. For MountainCar, A3 chose γ 0.98 / lr 1e-2. 1e-2 is not in this grid, but the direction agrees: the
  largest learning rate tried wins.
* **SAC** also picks 0.99 / 1e-3 on CartPole (a match). In Acrobot and MountainCar every configuration failed, so
  its tuning carries no information.
* **A2C does not match:** γ 0.5 (CartPole) and 0.9 (Acrobot, MountainCar) with lr 1e-4.

**Interpretation**
1. **Discount factor.** γ sets how far ahead the critic looks. Tasks that need long manoeuvres (swing-up,
   building momentum) want γ close to 1. A3 saw the same: DDQN with γ 0.9 dropped to 378 on CartPole and −313 on
   Acrobot. A2C is the exception. With γ 0.99 its value targets are around −100, and its single, unnormalised
   update per 40 steps is too noisy to learn them. A smaller γ shrinks the values (≈ −10) and makes the critic
   learnable. That is a stability trade-off, not a preference for short-sighted planning. *(The detailed
   mechanism, the critic's gradient crowding out the actor's under one global gradient-norm clip, is a hypothesis
   we did not measure.)*
2. **Learning rate.** lr 1e-5 is too slow for every algorithm within the budget: training returns stay at the
   random level (CartPole ≈ 22-58). On CartPole it still scores 116-498 at test (seed 0), because the most
   probable action of a barely-trained network can already push the right way. PPO and SAC want 1e-3, like A3's
   DDQN. A2C prefers 1e-4, again for stability.
3. **A surprise.** In MountainCar, PPO and A2C with γ 0.5-0.7 (an effective horizon of only 2-3 steps) still reach
   the flag at test (115-169 steps on average, seed 0). They learned the same "push in the direction of motion"
   reflex (79-97 % of states, measured). Because the reflex depends only on the current velocity, a short horizon
   near the flag is enough to reinforce it, and the network generalises it to all states. *(Plausible
   explanation, not proven.)*
4. **Limitations.** The grid used one seed. A2C varies strongly across seeds: its seed-0 Acrobot score (−136)
   became −255 averaged over 3 seeds, so its selected configuration is the least certain one.
"""

METHOD = """* **Algorithms** (PyTorch, from scratch).
  * **PPO:** clipped surrogate (ε 0.2), GAE λ 0.95, 8 parallel envs × 128 steps, 10 epochs of 256-sample
    minibatches, Adam, separate 64-unit actor and critic.
  * **SAC (discrete, Christodoulou 2019):** twin Q critics with Polyak targets (τ 0.005), exact expectation over
    actions, automatic temperature with target entropy 0.89 × log|A| (CleanRL), replay 100k, batch 64, one
    update every 4 env steps, 256-unit networks.
  * **A2C:** 8 envs × 5 steps, λ = 1, RMSprop, one update per rollout.
* **Shared choices.**
  * Fixed input scaling to about [−1, 1] (most important for MountainCar, whose velocity is in ±0.07).
  * Time-limit truncation is not treated as a terminal state (bootstrap from V or Q of the final observation).
  * Same env-step budget for every algorithm: CartPole 150k, Acrobot 150k, MountainCar 300k.
* **Runs.** 164 finished runs: literature defaults × 3 seeds, the 12-point grid × seed 0, the best grid point ×
  seeds 1-2, plus 11 extra MountainCar-SAC seeds from an earlier interrupted attempt. The grid charts are filtered
  to seed 0, so those extra seeds do not bias them.
* **Code and videos:** GitHub repository (`train.py`, `onpolicy.py`, `sac.py`, `run_experiments.py`, `videos/`).
"""
