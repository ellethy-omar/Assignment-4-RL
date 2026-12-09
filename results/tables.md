# Results tables
All test numbers: final network, deterministic (most probable) action, 100 test episodes per seed on unseen reset seeds, averaged over 3 training seeds. Lengths are in environment steps. 'Threshold' = Gymnasium reward_threshold reached by the mean of the last 20 training episodes. Wall-clock: one CPU core per run, several runs in parallel per machine (wall-clock compares algorithms run on the same machine).

Seeds: literature defaults and best configurations = 3 seeds (std across seeds shown); grid = seed 0 only (the best grid point was chosen on seed 0, then re-trained on seeds 1-2).

## CartPole-v1

### Literature-default hyper-parameters
| algorithm | gamma | lr | seeds | test mean return | std across seeds | worst seed | test mean length (steps) | test length std within a seed (steps) | goal reached (fraction of test episodes) | training wall-clock (s) | seeds reaching threshold | env steps until threshold (mean of seeds that reached it) | seconds until threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A2C | 0.99 | 7e-4 | 3 | 167.6 | 12.1 | 160.1 | 167.6 | 6.81 | 0.00 | 62.2 | 0 |  |  |
| PPO | 0.99 | 3e-4 | 3 | 500.0 | 0.00 | 500.0 | 500.0 | 0.00 | 1.00 | 78.9 | 1 | 141656.0 | 74.1 |
| SAC | 0.99 | 3e-4 | 3 | 500.0 | 0.00 | 500.0 | 500.0 | 0.00 | 1.00 | 607.3 | 0 |  |  |

### Best grid configuration per algorithm
| selected from | algorithm | gamma | lr | seeds | test mean return | std across seeds | worst seed | test mean length (steps) | test length std within a seed (steps) | goal reached (fraction of test episodes) | training wall-clock (s) | seeds reaching threshold | env steps until threshold (mean of seeds that reached it) | seconds until threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| required (0.5/0.7/0.9) | PPO | 0.90 | 1e-5 | 1 | 435.3 |  | 435.3 | 435.3 | 56.9 | 0.28 | 83.1 | 0 |  |  |
| incl. 0.99 extension | PPO | 0.99 | 1e-3 | 3 | 500.0 | 0.00 | 500.0 | 500.0 | 0.00 | 1.00 | 77.4 | 3 | 68605.3 | 35.2 |
| required (0.5/0.7/0.9) | SAC | 0.90 | 1e-3 | 1 | 500.0 |  | 500.0 | 500.0 | 0.00 | 1.00 | 680.1 | 0 |  |  |
| incl. 0.99 extension | SAC | 0.99 | 1e-3 | 3 | 500.0 | 0.00 | 500.0 | 500.0 | 0.00 | 1.00 | 505.8 | 0 |  |  |
| required (0.5/0.7/0.9) | A2C | 0.50 | 1e-4 | 3 | 475.0 | 34.0 | 436.1 | 475.0 | 34.8 | 0.75 | 64.8 | 0 |  |  |
| incl. 0.99 extension | A2C | 0.50 | 1e-4 | 3 | 475.0 | 34.0 | 436.1 | 475.0 | 34.8 | 0.75 | 64.8 | 0 |  |  |

### Full grid (seed 0)
| algorithm | gamma | lr | seeds | test mean return | std across seeds | worst seed | test mean length (steps) | test length std within a seed (steps) | goal reached (fraction of test episodes) | training wall-clock (s) | seeds reaching threshold | env steps until threshold (mean of seeds that reached it) | seconds until threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A2C | 0.50 | 1e-5 | 1 | 159.3 |  | 159.3 | 159.3 | 34.2 | 0.00 | 70.9 | 0 |  |  |
| A2C | 0.50 | 1e-4 | 1 | 499.1 |  | 499.1 | 499.1 | 8.56 | 0.99 | 65.6 | 0 |  |  |
| A2C | 0.50 | 1e-3 | 1 | 249.6 |  | 249.6 | 249.6 | 22.5 | 0.00 | 62.1 | 0 |  |  |
| A2C | 0.70 | 1e-5 | 1 | 116.1 |  | 116.1 | 116.1 | 41.0 | 0.00 | 70.3 | 0 |  |  |
| A2C | 0.70 | 1e-4 | 1 | 336.6 |  | 336.6 | 336.6 | 63.4 | 0.02 | 63.0 | 0 |  |  |
| A2C | 0.70 | 1e-3 | 1 | 304.6 |  | 304.6 | 304.6 | 14.8 | 0.00 | 61.9 | 0 |  |  |
| A2C | 0.90 | 1e-5 | 1 | 225.3 |  | 225.3 | 225.3 | 10.8 | 0.00 | 69.4 | 0 |  |  |
| A2C | 0.90 | 1e-4 | 1 | 432.1 |  | 432.1 | 432.1 | 77.1 | 0.46 | 63.7 | 0 |  |  |
| A2C | 0.90 | 1e-3 | 1 | 144.6 |  | 144.6 | 144.6 | 6.43 | 0.00 | 62.0 | 1 | 113808.0 | 47.5 |
| A2C | 0.99 | 1e-5 | 1 | 204.6 |  | 204.6 | 204.6 | 9.36 | 0.00 | 70.9 | 0 |  |  |
| A2C | 0.99 | 1e-4 | 1 | 236.4 |  | 236.4 | 236.4 | 19.4 | 0.00 | 63.5 | 0 |  |  |
| A2C | 0.99 | 1e-3 | 1 | 112.9 |  | 112.9 | 112.9 | 3.44 | 0.00 | 63.1 | 1 | 40000.0 | 16.9 |
| PPO | 0.50 | 1e-5 | 1 | 352.4 |  | 352.4 | 352.4 | 52.3 | 0.03 | 83.5 | 0 |  |  |
| PPO | 0.50 | 1e-4 | 1 | 169.9 |  | 169.9 | 169.9 | 12.0 | 0.00 | 79.1 | 0 |  |  |
| PPO | 0.50 | 1e-3 | 1 | 164.0 |  | 164.0 | 164.0 | 10.9 | 0.00 | 78.5 | 0 |  |  |
| PPO | 0.70 | 1e-5 | 1 | 361.7 |  | 361.7 | 361.7 | 60.8 | 0.06 | 83.8 | 0 |  |  |
| PPO | 0.70 | 1e-4 | 1 | 197.6 |  | 197.6 | 197.6 | 13.7 | 0.00 | 78.0 | 0 |  |  |
| PPO | 0.70 | 1e-3 | 1 | 321.3 |  | 321.3 | 321.3 | 91.6 | 0.09 | 79.5 | 0 |  |  |
| PPO | 0.90 | 1e-5 | 1 | 435.3 |  | 435.3 | 435.3 | 56.9 | 0.28 | 83.1 | 0 |  |  |
| PPO | 0.90 | 1e-4 | 1 | 279.2 |  | 279.2 | 279.2 | 32.4 | 0.00 | 77.5 | 0 |  |  |
| PPO | 0.90 | 1e-3 | 1 | 292.9 |  | 292.9 | 292.9 | 86.7 | 0.06 | 78.1 | 0 |  |  |
| PPO | 0.99 | 1e-5 | 1 | 439.5 |  | 439.5 | 439.5 | 54.3 | 0.29 | 84.0 | 0 |  |  |
| PPO | 0.99 | 1e-4 | 1 | 269.4 |  | 269.4 | 269.4 | 27.9 | 0.00 | 77.6 | 0 |  |  |
| PPO | 0.99 | 1e-3 | 1 | 500.0 |  | 500.0 | 500.0 | 0.00 | 1.00 | 77.3 | 1 | 50088.0 | 26.1 |
| SAC | 0.50 | 1e-5 | 1 | 193.5 |  | 193.5 | 193.5 | 48.3 | 0.00 | 562.0 | 0 |  |  |
| SAC | 0.50 | 1e-4 | 1 | 172.7 |  | 172.7 | 172.7 | 8.88 | 0.00 | 596.0 | 0 |  |  |
| SAC | 0.50 | 1e-3 | 1 | 272.7 |  | 272.7 | 272.7 | 29.1 | 0.00 | 648.7 | 0 |  |  |
| SAC | 0.70 | 1e-5 | 1 | 209.1 |  | 209.1 | 209.1 | 42.4 | 0.01 | 582.8 | 0 |  |  |
| SAC | 0.70 | 1e-4 | 1 | 357.7 |  | 357.7 | 357.7 | 77.3 | 0.12 | 575.3 | 0 |  |  |
| SAC | 0.70 | 1e-3 | 1 | 487.7 |  | 487.7 | 487.7 | 36.3 | 0.88 | 645.6 | 0 |  |  |
| SAC | 0.90 | 1e-5 | 1 | 497.9 |  | 497.9 | 497.9 | 6.97 | 0.89 | 586.8 | 0 |  |  |
| SAC | 0.90 | 1e-4 | 1 | 499.3 |  | 499.3 | 499.3 | 3.78 | 0.96 | 606.4 | 0 |  |  |
| SAC | 0.90 | 1e-3 | 1 | 500.0 |  | 500.0 | 500.0 | 0.00 | 1.00 | 680.1 | 0 |  |  |
| SAC | 0.99 | 1e-5 | 1 | 284.9 |  | 284.9 | 284.9 | 50.1 | 0.00 | 489.8 | 0 |  |  |
| SAC | 0.99 | 1e-4 | 1 | 500.0 |  | 500.0 | 500.0 | 0.00 | 1.00 | 505.7 | 0 |  |  |
| SAC | 0.99 | 1e-3 | 1 | 500.0 |  | 500.0 | 500.0 | 0.00 | 1.00 | 595.8 | 0 |  |  |

## Acrobot-v1

### Literature-default hyper-parameters
| algorithm | gamma | lr | seeds | test mean return | std across seeds | worst seed | test mean length (steps) | test length std within a seed (steps) | goal reached (fraction of test episodes) | training wall-clock (s) | seeds reaching threshold | env steps until threshold (mean of seeds that reached it) | seconds until threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A2C | 0.99 | 7e-4 | 3 | -373.9 | 218.5 | -500.0 | 374.2 | 9.35 | 0.33 | 93.7 | 0 |  |  |
| PPO | 0.99 | 3e-4 | 3 | -301.4 | 182.9 | -424.1 | 302.2 | 76.2 | 0.76 | 113.3 | 1 | 128456.0 | 96.7 |
| SAC | 0.99 | 3e-4 | 3 | -500.0 | 0.00 | -500.0 | 500.0 | 0.00 | 0.00 | 553.5 | 0 |  |  |

### Best grid configuration per algorithm
| selected from | algorithm | gamma | lr | seeds | test mean return | std across seeds | worst seed | test mean length (steps) | test length std within a seed (steps) | goal reached (fraction of test episodes) | training wall-clock (s) | seeds reaching threshold | env steps until threshold (mean of seeds that reached it) | seconds until threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| required (0.5/0.7/0.9) | PPO | 0.90 | 1e-3 | 1 | -88.3 |  | -88.3 | 89.3 | 18.7 | 1.00 | 114.0 | 1 | 73304.0 | 54.7 |
| incl. 0.99 extension | PPO | 0.99 | 1e-3 | 3 | -83.5 | 3.60 | -87.6 | 84.5 | 15.4 | 1.00 | 112.7 | 3 | 78232.0 | 57.1 |
| required (0.5/0.7/0.9) | SAC | 0.50 | 1e-3 | 3 | -500.0 | 0.00 | -500.0 | 500.0 | 0.00 | 0.00 | 465.6 | 0 |  |  |
| incl. 0.99 extension | SAC | 0.50 | 1e-3 | 3 | -500.0 | 0.00 | -500.0 | 500.0 | 0.00 | 0.00 | 465.6 | 0 |  |  |
| required (0.5/0.7/0.9) | A2C | 0.90 | 1e-4 | 3 | -254.7 | 212.4 | -500.0 | 255.4 | 11.3 | 0.67 | 94.7 | 0 |  |  |
| incl. 0.99 extension | A2C | 0.90 | 1e-4 | 3 | -254.7 | 212.4 | -500.0 | 255.4 | 11.3 | 0.67 | 94.7 | 0 |  |  |

### Full grid (seed 0)
| algorithm | gamma | lr | seeds | test mean return | std across seeds | worst seed | test mean length (steps) | test length std within a seed (steps) | goal reached (fraction of test episodes) | training wall-clock (s) | seeds reaching threshold | env steps until threshold (mean of seeds that reached it) | seconds until threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A2C | 0.50 | 1e-5 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 94.0 | 0 |  |  |
| A2C | 0.50 | 1e-4 | 1 | -450.1 |  | -450.1 | 450.8 | 48.5 | 0.68 | 95.2 | 0 |  |  |
| A2C | 0.50 | 1e-3 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 94.3 | 0 |  |  |
| A2C | 0.70 | 1e-5 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 94.9 | 0 |  |  |
| A2C | 0.70 | 1e-4 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 96.0 | 0 |  |  |
| A2C | 0.70 | 1e-3 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 94.1 | 0 |  |  |
| A2C | 0.90 | 1e-5 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 95.9 | 0 |  |  |
| A2C | 0.90 | 1e-4 | 1 | -136.3 |  | -136.3 | 137.3 | 18.2 | 1.00 | 94.3 | 0 |  |  |
| A2C | 0.90 | 1e-3 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 94.4 | 0 |  |  |
| A2C | 0.99 | 1e-5 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 67.6 | 0 |  |  |
| A2C | 0.99 | 1e-4 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 66.9 | 0 |  |  |
| A2C | 0.99 | 1e-3 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 93.6 | 0 |  |  |
| PPO | 0.50 | 1e-5 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 113.1 | 0 |  |  |
| PPO | 0.50 | 1e-4 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 109.9 | 0 |  |  |
| PPO | 0.50 | 1e-3 | 1 | -314.8 |  | -314.8 | 315.7 | 70.9 | 0.95 | 114.4 | 0 |  |  |
| PPO | 0.70 | 1e-5 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 111.2 | 0 |  |  |
| PPO | 0.70 | 1e-4 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 112.9 | 0 |  |  |
| PPO | 0.70 | 1e-3 | 1 | -495.9 |  | -495.9 | 495.9 | 37.3 | 0.02 | 112.9 | 0 |  |  |
| PPO | 0.90 | 1e-5 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 112.3 | 0 |  |  |
| PPO | 0.90 | 1e-4 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 111.9 | 0 |  |  |
| PPO | 0.90 | 1e-3 | 1 | -88.3 |  | -88.3 | 89.3 | 18.7 | 1.00 | 114.0 | 1 | 73304.0 | 54.7 |
| PPO | 0.99 | 1e-5 | 1 | -238.3 |  | -238.3 | 239.3 | 51.2 | 0.98 | 110.2 | 0 |  |  |
| PPO | 0.99 | 1e-4 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 112.3 | 0 |  |  |
| PPO | 0.99 | 1e-3 | 1 | -87.6 |  | -87.6 | 88.6 | 20.5 | 1.00 | 112.0 | 1 | 91040.0 | 66.8 |
| SAC | 0.50 | 1e-5 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 494.3 | 0 |  |  |
| SAC | 0.50 | 1e-4 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 528.8 | 0 |  |  |
| SAC | 0.50 | 1e-3 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 584.5 | 0 |  |  |
| SAC | 0.70 | 1e-5 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 496.8 | 0 |  |  |
| SAC | 0.70 | 1e-4 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 523.6 | 0 |  |  |
| SAC | 0.70 | 1e-3 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 594.0 | 0 |  |  |
| SAC | 0.90 | 1e-5 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 500.4 | 0 |  |  |
| SAC | 0.90 | 1e-4 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 521.4 | 0 |  |  |
| SAC | 0.90 | 1e-3 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 594.6 | 0 |  |  |
| SAC | 0.99 | 1e-5 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 410.2 | 0 |  |  |
| SAC | 0.99 | 1e-4 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 467.7 | 0 |  |  |
| SAC | 0.99 | 1e-3 | 1 | -500.0 |  | -500.0 | 500.0 | 0.00 | 0.00 | 527.5 | 0 |  |  |

## MountainCar-v0

### Literature-default hyper-parameters
| algorithm | gamma | lr | seeds | test mean return | std across seeds | worst seed | test mean length (steps) | test length std within a seed (steps) | goal reached (fraction of test episodes) | training wall-clock (s) | seeds reaching threshold | env steps until threshold (mean of seeds that reached it) | seconds until threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A2C | 0.99 | 7e-4 | 3 | -200.0 | 0.00 | -200.0 | 200.0 | 0.00 | 0.00 | 121.2 | 0 |  |  |
| PPO | 0.99 | 3e-4 | 3 | -124.9 | 21.3 | -148.8 | 124.9 | 24.2 | 0.96 | 155.5 | 2 | 271872.0 | 140.9 |
| SAC | 0.99 | 3e-4 | 3 | -200.0 | 0.00 | -200.0 | 200.0 | 0.00 | 0.00 | 1526.1 | 0 |  |  |

### Best grid configuration per algorithm
| selected from | algorithm | gamma | lr | seeds | test mean return | std across seeds | worst seed | test mean length (steps) | test length std within a seed (steps) | goal reached (fraction of test episodes) | training wall-clock (s) | seeds reaching threshold | env steps until threshold (mean of seeds that reached it) | seconds until threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| required (0.5/0.7/0.9) | PPO | 0.90 | 1e-3 | 1 | -137.6 |  | -137.6 | 137.6 | 17.4 | 1.00 | 156.5 | 0 |  |  |
| incl. 0.99 extension | PPO | 0.99 | 1e-3 | 3 | -117.9 | 6.53 | -125.4 | 117.9 | 15.8 | 1.00 | 157.2 | 3 | 167704.0 | 88.6 |
| required (0.5/0.7/0.9) | SAC | 0.90 | 1e-3 | 2 | -200.0 | 0.00 | -200.0 | 200.0 | 0.00 | 0.00 | 1821.3 | 0 |  |  |
| incl. 0.99 extension | SAC | 0.99 | 1e-3 | 3 | -200.0 | 0.00 | -200.0 | 200.0 | 0.00 | 0.00 | 1216.5 | 0 |  |  |
| required (0.5/0.7/0.9) | A2C | 0.90 | 1e-4 | 3 | -114.7 | 6.15 | -119.7 | 114.7 | 21.6 | 1.00 | 125.4 | 0 |  |  |
| incl. 0.99 extension | A2C | 0.90 | 1e-4 | 3 | -114.7 | 6.15 | -119.7 | 114.7 | 21.6 | 1.00 | 125.4 | 0 |  |  |

### Full grid (seed 0)
| algorithm | gamma | lr | seeds | test mean return | std across seeds | worst seed | test mean length (steps) | test length std within a seed (steps) | goal reached (fraction of test episodes) | training wall-clock (s) | seeds reaching threshold | env steps until threshold (mean of seeds that reached it) | seconds until threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A2C | 0.50 | 1e-5 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 126.6 | 0 |  |  |
| A2C | 0.50 | 1e-4 | 1 | -160.8 |  | -160.8 | 160.8 | 38.2 | 0.81 | 124.2 | 0 |  |  |
| A2C | 0.50 | 1e-3 | 1 | -167.5 |  | -167.5 | 167.5 | 35.2 | 0.46 | 123.7 | 0 |  |  |
| A2C | 0.70 | 1e-5 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 126.5 | 0 |  |  |
| A2C | 0.70 | 1e-4 | 1 | -114.7 |  | -114.7 | 114.7 | 5.91 | 1.00 | 126.8 | 0 |  |  |
| A2C | 0.70 | 1e-3 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 125.8 | 0 |  |  |
| A2C | 0.90 | 1e-5 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 126.9 | 0 |  |  |
| A2C | 0.90 | 1e-4 | 1 | -107.8 |  | -107.8 | 107.8 | 11.9 | 1.00 | 126.2 | 0 |  |  |
| A2C | 0.90 | 1e-3 | 1 | -177.0 |  | -177.0 | 177.0 | 32.1 | 0.34 | 125.3 | 0 |  |  |
| A2C | 0.99 | 1e-5 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 123.7 | 0 |  |  |
| A2C | 0.99 | 1e-4 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 125.3 | 0 |  |  |
| A2C | 0.99 | 1e-3 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 126.8 | 0 |  |  |
| PPO | 0.50 | 1e-5 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 155.7 | 0 |  |  |
| PPO | 0.50 | 1e-4 | 1 | -157.0 |  | -157.0 | 157.0 | 28.6 | 0.76 | 155.8 | 0 |  |  |
| PPO | 0.50 | 1e-3 | 1 | -155.0 |  | -155.0 | 155.0 | 4.31 | 1.00 | 155.6 | 0 |  |  |
| PPO | 0.70 | 1e-5 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 154.3 | 0 |  |  |
| PPO | 0.70 | 1e-4 | 1 | -141.8 |  | -141.8 | 141.8 | 31.7 | 0.99 | 155.3 | 0 |  |  |
| PPO | 0.70 | 1e-3 | 1 | -168.6 |  | -168.6 | 168.6 | 25.3 | 0.68 | 154.4 | 0 |  |  |
| PPO | 0.90 | 1e-5 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 154.9 | 0 |  |  |
| PPO | 0.90 | 1e-4 | 1 | -155.4 |  | -155.4 | 155.4 | 35.1 | 0.62 | 157.3 | 0 |  |  |
| PPO | 0.90 | 1e-3 | 1 | -137.6 |  | -137.6 | 137.6 | 17.4 | 1.00 | 156.5 | 0 |  |  |
| PPO | 0.99 | 1e-5 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 153.0 | 0 |  |  |
| PPO | 0.99 | 1e-4 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 153.0 | 0 |  |  |
| PPO | 0.99 | 1e-3 | 1 | -113.8 |  | -113.8 | 113.8 | 21.9 | 1.00 | 155.8 | 1 | 144168.0 | 74.5 |
| SAC | 0.50 | 1e-5 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 1771.4 | 0 |  |  |
| SAC | 0.50 | 1e-4 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 1809.5 | 0 |  |  |
| SAC | 0.50 | 1e-3 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 1911.8 | 0 |  |  |
| SAC | 0.70 | 1e-5 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 1767.9 | 0 |  |  |
| SAC | 0.70 | 1e-4 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 1806.2 | 0 |  |  |
| SAC | 0.70 | 1e-3 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 1889.7 | 0 |  |  |
| SAC | 0.90 | 1e-5 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 1782.7 | 0 |  |  |
| SAC | 0.90 | 1e-4 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 1814.7 | 0 |  |  |
| SAC | 0.90 | 1e-3 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 1905.9 | 0 |  |  |
| SAC | 0.99 | 1e-5 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 1782.3 | 0 |  |  |
| SAC | 0.99 | 1e-4 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 1825.9 | 0 |  |  |
| SAC | 0.99 | 1e-3 | 1 | -200.0 |  | -200.0 | 200.0 | 0.00 | 0.00 | 1908.7 | 0 |  |  |
