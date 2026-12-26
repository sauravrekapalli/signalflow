# Lab notebook

## 2026-12-16, Milestone 1

The runnable path is `./scripts/setup.sh`, then `uv run pytest`, `uv run signalflow-inspect`, and `uv run signalflow-fixed-time`. SUMO prints `Eclipse SUMO sumo 1.29.0`.

The fixed-time controller is the static program in the network. Green is 30 s, yellow is 4 s, both roads get the same green, and every signal has offset 0. Nothing in Python changes the light. The command below is one held-out seed, `900000000`, for one simulated hour. Departures stop at 3300 s. This is not a tuned baseline and it is not a multi-seed study.

```bash
uv run signalflow-fixed-time
```

Delay is mean `timeLoss` in seconds over arrived trips. The 95th percentile is nearest rank, defined in DESIGN.md. Throughput is arrived trips. Unfinished, teleports, and other removals are all zero, which is the completeness check.

| Scenario | Throughput | Mean delay (s) | p95 delay (s) | Config hash |
| --- | ---: | ---: | ---: | --- |
| single-balanced | 1029 | 12.704 | 36.750 | `d04e67eb4367ca8a` |
| single-rush_ew | 1559 | 14.684 | 36.750 | `6eda929043adfd48` |
| grid_2x2-balanced | 2053 | 19.279 | 37.750 | `c3e23459bf229e8b` |
| grid_2x2-rush_ew | 3099 | 25.941 | 47.050 | `d187e7e551870621` |

The printed values are rounded to three decimals. `tests/test_simulation.py` locks those rounded values, the throughput, and the config hashes against a fresh SUMO run. `git_commit` in the command output is `git rev-parse HEAD` at the moment you run it. It is not part of the config hash. Re-run the command on a clean checkout to see the commit that produced the table.

Departure counts for this seed, summed by direction of travel. The expectation for one road is `probability * 3300`. Balanced is 264 per road. Rush east-west is 660 per eastbound or westbound road and 132 per northbound or southbound road. The grid has two roads in each direction.

| Scenario | North | South | East | West |
| --- | ---: | ---: | ---: | ---: |
| single-balanced | 260 | 275 | 248 | 246 |
| single-rush_ew | 132 | 148 | 657 | 622 |
| grid_2x2-balanced | 521 | 506 | 508 | 518 |
| grid_2x2-rush_ew | 264 | 243 | 1288 | 1304 |

### What showed up in the runs

`signalflow-inspect` reports 8 road lanes and traffic light `A0` on the single intersection, and 24 road lanes and lights `A0`, `A1`, `B0`, `B1` on the grid. Each light has 12 links and 4 controlled lanes. The same seed produced identical parsed trips. SUMO writes a timestamp into the tripinfo file, so the raw XML is not byte-identical. The route files we write are byte-identical, because they contain no timestamp.

A 30 s green is still the state at t = 30 s. Yellow is the state at t = 31 s. East-west green is the state at t = 35 s. That is SUMO applying the phase change on the step that leaves time `D`, so the new state is visible at `D + 1`.

Rush-hour east-west demand raises mean delay under equal greens: 12.704 s to 14.684 s on one intersection, and 19.279 s to 25.941 s on the grid. On the single intersection the 95th percentile stays 36.750 s. On the grid it moves from 37.750 s to 47.050 s. `timeLoss` is lost time, not travel time, so the higher grid number is not explained by the longer path alone. Offset 0 is a plausible contributor, because a vehicle can leave one green and arrive at the next signal on red. That is not an ablation. The offset experiment is later.

A 15 s episode on the single intersection leaves every departed vehicle unfinished. Free-flow travel is about 28 s. `evaluate_fixed_time` raises `IncompleteEpisode` instead of returning a mean. SUMO labels those vehicles `vaporized="end"`. The parser counts `end` as unfinished, and `teleport` as a teleport.

### What is not claimed

These four rows do not show that a learned controller helps, and they do not show that coordination helps. The fixed plan was not tuned. One seed has no confidence interval.

## 2026-12-16, Milestone 2

Tuned fixed-time, max-pressure, and a seeded random controller, plus a single-intersection Gymnasium environment. No policy was trained. The command is:

```bash
uv run signalflow-baselines
```

Held-out seeds are 900000000, 900000001, 900000002, 900000003, and 900000004. The plans were chosen on train seeds 0, 1, and 2 only. Delay is the mean of the per-seed mean `timeLoss`. `std` is the sample standard deviation of those five means. The interval is a two-sided 95% Student-t interval on that mean. `tests/test_baselines.py` reruns the 80 episodes and locks the rounded values.

Every episode finished every vehicle. Unfinished trips, teleports, and other removals are 0. Throughput is therefore the same for every controller in a scenario. Its deviation is the deviation of the demand across seeds, not a difference in who got served.

| Scenario | Controller | Mean delay (s) | std | 95% CI | Mean p95 (s) | std p95 | Mean throughput | std throughput |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| single-balanced | fixed_time | 12.577 | 0.292 | 12.214 to 12.940 | 36.458 | 0.443 | 1057.2 | 32.081 |
| single-balanced | fixed_tuned | 7.525 | 0.256 | 7.207 to 7.842 | 18.150 | 0.548 | 1057.2 | 32.081 |
| single-balanced | max_pressure | 7.427 | 0.094 | 7.311 to 7.543 | 17.750 | 0.000 | 1057.2 | 32.081 |
| single-balanced | random | 7.857 | 0.150 | 7.671 to 8.043 | 18.858 | 0.241 | 1057.2 | 32.081 |
| single-rush_ew | fixed_time | 15.473 | 0.571 | 14.764 to 16.182 | 36.966 | 0.440 | 1582.4 | 35.508 |
| single-rush_ew | fixed_tuned | 7.675 | 0.234 | 7.384 to 7.966 | 20.658 | 1.146 | 1582.4 | 35.508 |
| single-rush_ew | max_pressure | 9.923 | 0.523 | 9.275 to 10.572 | 23.830 | 1.298 | 1582.4 | 35.508 |
| single-rush_ew | random | 16.717 | 1.818 | 14.460 to 18.974 | 41.906 | 9.119 | 1582.4 | 35.508 |
| grid_2x2-balanced | fixed_time | 19.672 | 0.321 | 19.273 to 20.071 | 37.614 | 0.188 | 2114.0 | 51.730 |
| grid_2x2-balanced | fixed_tuned | 19.672 | 0.321 | 19.273 to 20.071 | 37.614 | 0.188 | 2114.0 | 51.730 |
| grid_2x2-balanced | max_pressure | 14.661 | 0.230 | 14.375 to 14.946 | 31.182 | 0.550 | 2114.0 | 51.730 |
| grid_2x2-balanced | random | 16.644 | 1.044 | 15.348 to 17.940 | 33.350 | 0.707 | 2114.0 | 51.730 |
| grid_2x2-rush_ew | fixed_time | 26.875 | 0.660 | 26.056 to 27.694 | 49.234 | 1.371 | 3170.2 | 53.378 |
| grid_2x2-rush_ew | fixed_tuned | 12.631 | 0.173 | 12.416 to 12.846 | 34.322 | 1.132 | 3170.2 | 53.378 |
| grid_2x2-rush_ew | max_pressure | 21.616 | 2.061 | 19.058 to 24.174 | 45.598 | 4.587 | 3170.2 | 53.378 |
| grid_2x2-rush_ew | random | 35.282 | 8.587 | 24.621 to 45.943 | 77.446 | 19.011 | 3170.2 | 53.378 |

The one-seed Milestone 1 number for single-balanced on seed 900000000 is still 12.704 s. The 12.577 s above is the mean of five seeds. Those are different summaries of the same controller.

### Plans the search kept

Train means below are the objective, on seeds 0, 1, and 2. They are not the held-out numbers.

| Scenario | Plan | Train mean (s) | Notes |
| --- | --- | ---: | --- |
| single-balanced | 10 s / 10 s | 7.506 | Shorter cycles won down to the 10 s minimum. 30/30 was 13.339. |
| single-rush_ew | 10 s north-south, 22 s east-west | 7.613 | 21 s and 23 s of east-west green were worse. 30/30 was 16.585. |
| grid_2x2-balanced | 30 s / 30 s, offset 0 | 20.025 | Every tried offset was worse by about 3 s. |
| grid_2x2-rush_ew | 10 s / 30 s, north-south offset 17 s | 12.830 | Offset 0 on that split was 16.940. 30/30 was 27.377. East-west offset stayed 0. |

On the balanced grid, `fixed_tuned` is that 30/30 offset-0 plan applied through TraCI. The parsed trips match `fixed_time` on all five held-out seeds.

### What the held-out intervals support

On both rush scenarios the tuned plan's interval sits below max-pressure, and max-pressure sits below the static program. On the rush grid, random sits above the static program, with a wide interval (std 8.587 s).

On single-balanced, the static 30/30 program is the one that is worse. The tuned 10/10 plan, max-pressure, and random all land near 7.4 to 7.9 s, and those three intervals overlap. Min green is 10 s, so random cannot switch faster than the tuned cycle. That is why it is not a floor on this scenario.

On the balanced grid, max-pressure's interval (14.375 to 14.946) sits below the static program (19.273 to 20.071). Random is between them and overlaps neither.

### Environment checks

`SignalEnv` with `control=False` on single-balanced, seed 900000000, one hour: throughput 1029, mean 12.704 s, 95th percentile 36.750 s. That is the Milestone 1 row. A 200 s episode matches `run_episode` trip for trip. `check_env` passes. A real SUMO episode shows 10 s of the current green before yellow, four seconds of yellow that a contrary action does not cancel, and a forced switch at 60 s.

### What is not claimed

No learned policy was trained. The environment does not yet pass neighbor queues to an agent. The tuned plan is a fixed schedule per scenario, not an online policy, and it was fit on three seeds. Five held-out seeds is a small sample. Where intervals overlap, this notebook does not call a winner.

## 2026-12-16, Milestone 3

The harness and the PPO trainer are in the tree. The held-out comparison from the M2 Pro run is `results/heldout.md`. On single-balanced, PPO and `fixed_tuned` are the same number on every training seed. DESIGN.md records why: the policy is the 10/10 cycle. Those scores were not used to pick a new reward.

The frozen settings are 150,000 steps, algorithm seeds 0, 1, and 2, the delta reward, and four environments. DESIGN.md records the train-seed comparison that kept the delta reward and stopped at 150,000 steps.

## 2026-12-16, Milestone 3.5

The balanced checkpoints request the other phase on every decision, so every green is 10 s. The observation they trained on did not include how long the current green had already been showing, and the action that ends the green is chosen while the min-green flag is still false. Rush seeds 0, 1, and 2 learned different east-west holds. The sample spread across those three seeds is larger than the spread across the five demand seeds inside one checkpoint.

The observation now includes elapsed green over 60 s. The reward, the step budget, and the 5 s decision are unchanged. `scripts/run_m3_5_mac.sh` retrains both scenarios and rewrites `results/heldout.md`. This notebook does not fill that table ahead of the run.

The M2 Pro run is the table now in `results/heldout.md`. Balanced PPO is still 7.525 s on every training seed, the same as `fixed_tuned`. Rush seeds are 9.237, 8.445, and 8.262, so the headline is 8.648 s (sample standard deviation 0.518) against `fixed_tuned` at 7.675 s. Mean p95 is 19.669 s against 20.658 s. No rush seed beat `fixed_tuned` on the mean.

## 2026-12-16, Milestone 4

PPO is reimplemented in `ppo_scratch.py`. The hyperparameters are the Milestone 3 ones. On CartPole-v1, seed 0, 80,896 environment steps, the mean return over 20 deterministic episodes is 490.6. The training curve in `results/figures/cartpole-ppo-scratch.png` is the sampled return and is lower at the end than that evaluation. `scripts/run_m4_mac.sh` is the traffic run. `results/heldout.md` is that run: balanced `ppo_scratch` is 7.525 s on every training seed, the same as `fixed_tuned` and the Stable-Baselines3 policy. Rush seeds are 8.343, 8.363, and 8.890, so the headline is 8.532 s (sample standard deviation 0.310) against `fixed_tuned` at 7.675 s. Mean p95 is 19.418 s against 20.658 s. No rush seed beat `fixed_tuned` on the mean.

## 2026-12-16, Milestone 5

The 2x2 environment controls all four lights. Each agent is paid the time loss on the lanes it owns. The first training used the waiting delta on the incoming lanes only. Independent PPO trains four policies. Shared PPO trains one policy on the four agents' transitions in one update. The neighbor arm is that shared policy plus each neighbor's queue, and nothing else. The step budget is 49,152 on every arm, from a Linux timing of one rollout, so the eighteen seeds fit the Mac. `results/heldout.md` stays the single-intersection table.

`results/heldout_grid.md` is the waiting-reward retrain: 153,600 steps, seeds 0 through 4, `wall_seconds=5964`. On balanced, every seed of every arm is 20.423 s (p95 31.458 s, std 0). That is the 10 s plan. The waiting delta prefers it. A 30 s green has lower tripinfo timeLoss and much higher waiting.

The grid reward is now the time loss on every lane the junction owns, including the junction interior and the exits. On held-out seed 900000000 the 10 s plan scores reward sum -41524.243 against a tripinfo sum of 41491.550. The 30 s plan scores -39653.067 against 39622.720. The 30 s plan is better on both, and the two sums differ by about 0.08%.

`results/heldout_grid_timeloss.md` is the retrain on that reward: 153,600 steps, seeds 0 through 4, `wall_seconds=8289`. On balanced, every seed of every arm is still 20.423 s (p95 31.458 s, std 0). Shared seed 0 switched on every decision of held-out seed 900000000. On rush, independent is 20.852 s on every seed (p95 110.706 s). Shared is 13.787 s (std 0.446) and neighbors is 15.010 s (std 1.337). Neighbor queues did not beat the shared policy. No arm's mean beat `fixed_tuned` at 12.631 s. The waiting-reward rush policies were better on the mean and on the p95.

The waiting-reward rush numbers, for the comparison, are independent 13.025 s (std 0.371), shared 13.190 s (std 0.248), and neighbors 13.531 s (std 0.290). Mean p95 is 29.328 s, 29.500 s, and 30.096 s. Those weight files are not in the tree. The records store their sha256 and `total_timesteps` 153600. The unnormalized time-loss weights are in the tree.

The value head on that run is a constant (-475.76, std 0) and the explained variance is about 0. Training now divides the grid reward by the running std of the discounted return. A shared smoke of 65,536 steps, seed 0, on held-out seed 900000000 switched on 0.717 of balanced decisions and scored 9.641 s mean (p95 21.35 s) against the 10 s plan's 20.210 s on that seed. `scripts/run_m5_norm_mac.sh` is the full retrain. It has not been scored.

## Milestone 7

`NetworkLayout` carries `grid_size` and `is_grid`. `GRID_3X3` is an official layout (`A0`..`C2`). `GridEnv` and grid PPO accept any `layout.is_grid` scenario. Shared and neighbor checkpoints remount onto another grid size for zero-shot eval (`--allow-transfer`). `scripts/run_m7_3x3_mac.sh` runs baselines, 2x2→3x3 zero-shot, 3x3 training (102400 steps, seeds 0–2), and held-out scoring into `results/heldout_grid_3x3.md`. Linux smoke: 3x3 decision steps were about 1.84×–2.38× a 2x2 step; the Mac script sizes the budget for roughly 2–2.5 hours on an M2 Pro. Full training is local only.

The Mac run took `wall_seconds=8032`. It scored the 3x3 with fixed plans copied from the 2x2. The balanced copy was the 30/30 program, so `fixed_tuned` equalled `fixed_time` at 50.067 s, and rush was 25.002 s. Against those rows every learned arm looked like a win.

The 3x3 plans are now tuned on training seeds 0, 1, and 2. Balanced is 11/11 with offset 15 on both axes. Rush is 10/14 with offset 16 on both axes. `results/tuning/grid_3x3.md` lists every plan scored. The four baselines were re-scored on the held-out seeds. Fixed time, max-pressure, and random reproduced their old numbers. `fixed_tuned` is 7.917 s balanced (p95 18.786 s) and 10.923 s rush (p95 22.360 s).

That reverses the comparison. The best learned balanced policy is the transferred 2x2 neighbors policy at 10.299 s. The best on rush is the 3x3 neighbors policy at 15.065 s. No learned policy beats `fixed_tuned` on either scenario, on the mean or the p95. No policy was retrained.

The 2x2 plan has the same gap. Its search picked the split at offset 0 and only then tried offsets, so it never scored a short cycle with a half-cycle offset. On training seeds 0, 1, and 2, 10/10 with offset 14 on both axes scores 7.660 s against 20.025 s for the frozen balanced plan. 10/14 with offset 16 scores 9.714 s against 12.830 s on rush.

## Improving the grid policy

The 2x2 plans are retuned with the joint search. Balanced is 10/10 with offset 14 on both axes and scores 7.671 s on the held-out seeds (p95 18.166 s). Rush is 10/14 with offset 16 and scores 9.336 s (p95 20.008 s). The old plans scored 19.672 s and 12.631 s. The best learned 2x2 arms, 8.724 s and 10.673 s, no longer beat fixed timing. `results/heldout_grid_timeloss_norm.md` has the new row. The two older 2x2 tables keep the plans they were scored with.
