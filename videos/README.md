# Videos: what each one should show (written before recording)

**How the filmed episode is chosen (no cherry-picking).** For each environment × algorithm × {literature-default,
best grid configuration}: take the training seed whose mean test return is the **median of its 3 seeds**, then
take that seed's test episode whose **length is closest to its median length** (lowest number on ties). The video
replays that exact test episode: same final network, same deterministic (most probable) action, same reset seed.
`record_videos.py record` checks that the replay reproduces the test episode exactly (length, return and the
behaviour numbers below) and fails otherwise.

**Behaviour numbers** come from the test episode itself, before filming. CartPole: largest |cart position| (track
edge = 2.4) and |pole angle| (limit = 12°). Acrobot: highest tip height (−2 = hanging straight down, goal > 1.0).
MountainCar: lowest/highest car position (valley bottom ≈ −0.52, left wall −1.2, flag 0.5) and the number of
times the velocity changes sign.

---

## CartPole-v1 (goal: survive the full 500 steps)

| Video | Filmed episode | Expected on screen | Why |
|---|---|---|---|
| PPO, literature default (γ 0.99, lr 3e-4) | seed 1, ep 1: 500 steps | Pole stays upright for all 500 steps, but the **cart drifts far** (up to x = 1.98, close to the edge at 2.4). | PPO's reward is only +1 per step. Nothing rewards staying centred, so the learned controller balances the pole but lets the cart wander. It survives because the drift stops before 2.4. |
| PPO, best grid (γ 0.99, lr 1e-3) | seed 1, ep 1: 500 steps | Upright for 500 steps with a small drift (x ≤ 0.46, angle ≤ 1.9°). | A higher learning rate gave a sharper controller in the same budget: 500/500 on all 3 seeds. |
| SAC, literature default (γ 0.99, lr 3e-4) | seed 1, ep 1: 500 steps | Almost perfectly still: cart ≤ 0.19, pole ≤ 0.64°. | The policy keeps the cart near the centre as well as the pole upright. *(Before recording I also predicted a SAC-specific left/right jitter. Measured after recording: every CartPole agent switches action on 61–76 % of steps, because bang-bang control is how CartPole is balanced. So the jitter is not SAC-specific and that part of the prediction was wrong. What separates the agents is the cart drift: 0.04–0.46 here vs 1.98 for default PPO.)* |
| SAC, best grid (γ 0.99, lr 1e-3) | seed 1, ep 1: 500 steps | Same: still (cart ≤ 0.19), pole ≤ 0.56°. | Same as the default SAC row. |
| A2C, literature default (γ 0.99, lr 7e-4) | seed 2, ep 13: **161 steps, fails** | The pole stays fairly upright (≤ 6.9°), but the **cart slides off the edge of the track** (x reaches 2.43 > 2.4) and the episode ends at step 161. The pole does **not** fall over. | A2C (single noisy update per 40 steps) reached ~300 training return, then degraded. Its controller balances the angle but drifts steadily sideways, which is the CartPole failure mode that is *not* a falling pole. |
| A2C, best grid (γ 0.5, lr 1e-4) | seed 2, ep 1: 500 steps | Survives 500 steps, nearly motionless (cart ≤ 0.04, pole ≤ 0.35°). | With γ = 0.5 the critic only looks ~2 steps ahead, which is enough in CartPole: "push toward the side the pole is falling" is a short-horizon rule. Its training return looked poor (~150) because the *sampled* actions are noisy; the *most probable* action is a good controller. |

## Acrobot-v1 (goal: swing the tip above the bar; shorter is better, 500 = failure)

| Video | Filmed episode | Expected on screen | Why |
|---|---|---|---|
| PPO, literature default (γ 0.99, lr 3e-4) | seed 1, ep 1: **500 steps, fails** | The two links **hang straight down and barely move** for the whole episode (highest tip −1.93; −2 is hanging). | Default PPO is unstable here: seed 0 solves (92 steps), seeds 1 and 2 mostly fail (mean 389 and 425). The median seed is a failing one. The deterministic policy picks an action that cancels the swing instead of pumping energy. This is the honest typical outcome of these settings. |
| PPO, best grid (γ 0.99, lr 1e-3) | seed 2, ep 2: 78 steps | A few growing back-and-forth swings (energy pumping), then the tip goes above the line at step 78 (tip 1.17). | All 3 seeds solve (82–89 steps on average). The larger learning rate learns the swing-up within the 150k-step budget. |
| SAC, literature default (γ 0.99, lr 3e-4) | seed 1, ep 1: **500 steps, fails** | Links hang down almost motionless (tip −1.95) for 500 steps. | SAC's target entropy (0.89 × log 3) keeps the *training* policy near uniform-random. A random policy almost never swings up, so the replay buffer contains no success, Q is flat, and the argmax is an arbitrary fixed choice. (Diagnostic: with target entropy 0.2 × log 3 the same SAC solves Acrobot in 97 steps.) |
| SAC, best grid (γ 0.5, lr 1e-3) | seed 1, ep 1: **500 steps, fails** | Some swinging (tip reaches −0.94, i.e. the lower link swings up to about horizontal) but never close to the goal. | Every SAC grid point failed (all −500). This configuration was selected only by the tie-break, not by success. |
| A2C, literature default (γ 0.99, lr 7e-4) | seed 2, ep 1: **500 steps, fails** | Links hang down nearly motionless (tip −1.88). | Seeds 1 and 2 never learned (500 every episode). *Hypothesis (not measured):* with −1 per step and γ 0.99 the values are around −100. One global gradient-norm clip over actor + critic then lets the large critic gradient crowd out the actor's update. This fits the grid: smaller γ (smaller values) is what made A2C work. |
| A2C, best grid (γ 0.9, lr 1e-4) | seed 0, ep 10: 135 steps | Several pumping swings, tip above the line at step 135 (tip 1.37). | γ 0.9 shrinks the value scale (≈ −10), which makes the critic easy to fit. 2 of 3 seeds solve. The middle seed (seed 0, mean 137) is a solving one. |

## MountainCar-v0 (goal: reach the flag at 0.5; shorter is better, 200 = failure)

| Video | Filmed episode | Expected on screen | Why |
|---|---|---|---|
| PPO, literature default (γ 0.99, lr 3e-4) | seed 0, ep 9: 112 steps | The car **first drives left up the back hill all the way to the left wall** (−1.2), then accelerates right and climbs over the right hill to the flag in 112 steps. Only 2 direction changes. | The learned strategy is "back up for momentum, then full throttle". PPO found the flag in training through 8 parallel stochastic explorers plus input scaling (velocity ±0.07 scaled to ±1). |
| PPO, best grid (γ 0.99, lr 1e-3) | seed 2, ep 2: 115 steps | Same strategy: left to −1.06, then right to the flag in 115 steps. | Same mechanism. |
| SAC, literature default (γ 0.99, lr 3e-4) | seed 1, ep 1: **200 steps, fails** | The car **rocks back and forth near the valley bottom** (between −0.54 and −0.33, 5 direction changes) and never builds enough momentum. After 200 steps the time limit ends it. | Same exploration problem as Acrobot: a near-uniform policy almost never reaches the flag, so every return is −200, Q is flat, and the argmax produces no coherent momentum strategy. All 13 SAC configurations failed. |
| SAC, best grid (γ 0.99, lr 1e-3) | seed 1, ep 1: **200 steps, fails** | Same: small rocking in the valley (−0.54 to −0.35, 4 direction changes) until the time limit. | Chosen only by the tie-break (all configurations −200). |
| A2C, literature default (γ 0.99, lr 7e-4) | seed 1, ep 1: **200 steps, fails** | The car **barely moves**: it stays within −0.544 to −0.503 around the valley bottom (tiny oscillation, 5 direction changes) for 200 steps. | All 3 default seeds fail. The policy collapsed to an action that does not build momentum. |
| A2C, best grid (γ 0.9, lr 1e-4) | seed 2, ep 9: 114 steps | Left to the wall (−1.2), then right to the flag in 114 steps. | *Hypothesis (not measured):* the smaller learning rate keeps the policy random for longer, so it stumbles on the flag before the policy collapses. γ 0.9 is enough because, once the car has momentum, the climb is a short committed manoeuvre. All 3 seeds solve (108–120 steps on average). |

**Cross-check built into the data:** the PPO-default and A2C-best MountainCar episodes start from the same reset
seed (test episode 9) and both reach exactly the same highest position (0.5368578). The explanation: hitting the
left wall sets the velocity to 0, so from that moment both agents run the same deterministic "push right" trajectory.
They differ only in how long they took to reach the wall (112 vs 114 steps). The video should show identical climbs.

---

## Result of the recording (checked after filming)

All 18 replays reproduced their test episode exactly: same length, return and behaviour numbers, and the video has
length + 1 frames (`results/video_verification.json`). The first, middle and last frames (`videos/frames/`) show
what was predicted:
- **MountainCar:** PPO and A2C-best end at the flag. Both SAC videos rock near the valley bottom. A2C-default never
  leaves the bottom.
- **Acrobot:** PPO-best and A2C-best end with the tip above the line. The failing agents hang down, and SAC-best
  swings the lower link to about horizontal.
- **CartPole:** A2C-default ends with the cart past the right edge of the screen while the pole is still upright.
  PPO-default drifts far right.

The one prediction that did not hold (SAC-specific jitter) is corrected in its row above.
