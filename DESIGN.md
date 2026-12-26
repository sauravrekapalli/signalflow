# Design

SignalFlow asks whether intersections that see their neighbors beat intersections that act alone, and whether either one beats a tuned baseline. The score is per-vehicle delay in SUMO. Milestone 3 trains a PPO policy on one intersection and scores it with the same held-out seeds as the baselines. It does not answer the coordination question. The 2x2 agents are still later.

## Architecture

A recorded baseline is stepped by the episode runner. A recorded PPO episode is stepped by `SignalEnv`. Both read tripinfo with the same parser, and both refuse a training seed before SUMO starts. A controller maps the current second to the green it wants next. It does not emit a phase string. `signals.advance` turns that request into a legal light, including yellow. The policy's action is the same kind of request, applied every decision instead of every second.

The untuned fixed-time baseline is still not a Python controller. `run_episode` never calls `traci.trafficlight.setRedYellowGreenState`. SUMO keeps the static program written into the network. Controlled episodes set that string every second. Setting it once is not enough: the built-in program would take the light back at the next phase boundary.

```mermaid
flowchart TD
  cfg["Scenario and seed"]
  scn["Scenario builder"]
  runner["Episode runner"]
  sumo["SUMO via TraCI"]
  machine["signals.advance"]
  ctrl["Fixed plan, max-pressure, random, PPO"]
  env["SignalEnv, one intersection"]
  train["SB3 PPO"]
  evalRun["Held-out harness"]
  records["JSON records"]
  metrics["Metrics from tripinfo"]
  viz["Learning curves"]
  cfg --> scn
  scn --> runner
  runner --> sumo
  ctrl -->|"requested green"| machine
  machine -->|"legal phase string"| runner
  env -->|"same machine"| machine
  train -->|"rollouts"| env
  evalRun --> runner
  evalRun --> env
  sumo -->|"tripinfo"| metrics
  metrics --> records
  records --> viz
```

`signalflow-fixed-time` is the static program on one seed. `signalflow-baselines` is all four controllers on the five held-out seeds. `signalflow-eval` writes one JSON record for one controller and one scenario on those same seeds. `signalflow-train` is the PPO run. `signalflow-report` prints the table from the records.

## Domain types

The types live in `src/signalflow/domain.py`. Constructors are the only place that reject illegal values. Code that already holds one of these values does not check it again.

`TrainSeed` is an int in `[0, 1_000_000)`. `EvalSeed` is an int greater than or equal to `900_000_000`. Integers from `1_000_000` inclusive to `900_000_000` exclusive are neither split, so a typo there fails both constructors. `evaluate_fixed_time` also requires `type(seed) is EvalSeed` before it starts SUMO. A `NewType` would document the split for a type checker and then disappear at runtime. These are real classes, because the test run does not depend on mypy.

`Scenario` is a layout (`single` or `grid_2x2`), a demand name (`balanced` or `rush_ew`), a horizon in whole seconds, and the last second at which a vehicle may depart. The depart window cannot extend past the horizon.

`TripEnding` is one of `arrived`, `unfinished`, `teleported`, or `removed`. A trip is exactly one of those. `EpisodeResult` can be built only when every trip arrived, throughput is positive, and the seed is an `EvalSeed`. An unfinished run raises `IncompleteEpisode` instead of becoming a row in the table.

`GreenPhase` is `ns` or `ew`. `Serving` is a green and how many seconds of it have already been shown. `Changing` is a yellow from one green to the other, with the yellow seconds still left. A yellow from a phase to itself cannot be constructed. `advance` is the only function that turns a request into the next second, so a caller cannot skip yellow by picking a different action.

`SeedScore` is one held-out episode. The mean and the 95th percentile are present only when every trip arrived. An unfinished seed stays in the table as counts. It does not contribute a delay.

## Decisions

### Own the simulator loop

SUMO-RL 1.4.5 calls `pettingzoo.utils.agent_selector` as a function. On PettingZoo 1.28.0 that name is a module, so `sumo_rl.env()` and `sumo_rl.parallel_env()` raise `TypeError`. The class `SumoEnvironment` still runs. We do not wrap it. The later environment has to make the observation, the reward, and the yellow interval explicit, and those should be code in this repository.

The alternative was to pin an older PettingZoo and call SUMO-RL. That keeps a dependency whose multi-agent entry points already broke, and the code an interviewer will ask about would be theirs.

### Generate the networks

SUMO-RL is MIT, copyright 2018 Lucas Alegre, so its own single-intersection and 2x2 files could be copied if that notice traveled with them. The maps under `sumo_rl/nets/RESCO` are not covered by that grant alone. The folder says each environment keeps its original license. `arterial4x4` and `grid4x4` ship a CC BY-NC-ND 4.0 notice. Ingolstadt ships GPL-3. Those files stay out.

`scenarios.build_network` calls `netgenerate` from the locked SUMO wheel. A single intersection is a 1 by 1 grid. The 2x2 is a 2 by 2 grid. Junction spacing and the fringe streets are 200 m. Each road has one lane. Junctions `A0` on the single intersection, and `A0`, `A1`, `B0`, `B1` on the grid, get a static program: 30 s green and 4 s yellow. Dead-end nodes are not signalized. Turnarounds are off.

The generated lane is shorter than 200 m because the junction occupies the ends. In SUMO 1.29.0 the approach lane is 192.80 m. The parameter you should defend is 200 m between junction centers.

### Score finished trips

The primary number is the mean of SUMO's `timeLoss` over trips that arrived. `timeLoss` is the time the vehicle spent below its ideal speed. It is not waiting time, and it is not a snapshot of whoever is still queued.

The plan's 15 December 2026 probe is the reason for that choice. On a 2x2 run, SUMO-RL's `system_mean_waiting_time` ranked a random controller ahead of fixed-time. Per-vehicle `timeLoss` on the single intersection ranked fixed-time ahead of random. This milestone does not repeat that probe. It refuses the snapshot metric so a later comparison cannot use it by accident.

Throughput is the number of arrived trips and is stored next to the mean. A controller cannot look good on delay by serving fewer cars unless the unfinished count is also on the page. For a recorded result that count has to be zero.

### Keep unfinished trips out of the average, and fail the run

`summarize` counts unfinished trips, teleports, and other removals. It does not drop those trips, and it does not put their partial `timeLoss` into the mean or the 95th percentile. A partial loss is a censored trip. Mixing it with completed trips needs a penalty we would have to invent.

`EpisodeResult` then requires the counts to be zero. The official scenarios are built so the fixed-time runs meet that bar. A horizon that cuts trips off raises `IncompleteEpisode`. `tests/test_simulation.py` checks that case on a 15 s episode, which is shorter than the free-flow travel time.

SUMO marks a vehicle that is still running at the end with `arrival="-1"` and `vaporized="end"` when `--tripinfo-output.write-unfinished` is true. `end` means the clock stopped. It is not a teleport. A teleport is `vaporized="teleport"`. Any other vaporized reason, such as `collision`, is `removed` and also fails the run.

Teleporting is disabled with `--time-to-teleport -1`. The alternative is SUMO's default, which moves a jammed vehicle after a timeout and can hide a gridlock inside a finished-looking trip.

### Use nearest-rank p95

Sort the arrived losses and take index `ceil(0.95 * n) - 1`. For the five losses 10, 20, 30, 40, and 100, the index is 4 and the 95th percentile is 100. The mean is 40. `tests/test_metrics.py` computes that by hand and checks the parser.

The alternative is linear interpolation, which is what `numpy.percentile` does by default. Nearest rank returns a loss a vehicle actually had, and it does not need NumPy. With a large `n` the two definitions are close. With a handful of trips they are not, so the definition has to be the one in the test.

### Separate the demand seed from SUMO's clock

Departures are explicit `<vehicle>` rows, not a SUMO `<flow probability="...">`. A flow file is identical for every seed, and the seed would only show up inside SUMO. Here the same scenario and seed write the same route bytes. A different seed writes different bytes. The route file has no timestamp and no absolute path.

One `random.Random` stream serves every corridor. Corridor order is `(direction name, entry edge id)`. Each corridor draws one Bernoulli trial per second from `0` inclusive to `insert_end_s` exclusive, then the next corridor draws. That order is the reproducibility contract. CPython 3.12's `random.Random` is the generator. The lockfile pins the interpreter generation we test.

Expected count for one road is `probability * insert_end_s`. For balanced demand that is `0.08 * 3300 = 264`. One seed will not hit 264 exactly. The test locks the counts for seed `900000000` so a change in stream order fails even when the mean delay happens to look similar.

Vehicles use SUMO's usual passenger acceleration, deceleration, length, and gap. `sigma` is 0 and `speedDev` is 0, so driver noise is not a second random source. `maxSpeed` is 13.89 m/s, which matches the lane speed `netgenerate` writes. The runner still passes `--seed` into SUMO for anything left that reads SUMO's RNG.

The alternative was `speedDev` 0.1 with a fixed SUMO seed. That is deterministic too. Delay would then mix the signal with a random driver draw. Driver noise can come back in a later experiment that varies drivers. It is off while the question is the signal.

Demand is straight through only. Each fringe entrance is paired with the exit on the same road. The single intersection has four corridors of two edges. The grid has eight corridors of three edges. The signal program still has permissive left turns, and these scenarios never use them. Turn ratios are the alternative. They matter once a phase choice depends on turning traffic. They make the vehicle-count check harder to explain, so they are a separate scenario, described under Turning traffic below.

### Run a fixed program that is not tuned

Every signal uses the same static plan. Offset is 0. Green is 30 s and yellow is 4 s, so the cycle is 68 s. North-south and east-west get the same green. This is the `fixed_time` row. The searched plan is a different controller, `fixed_tuned`. Do not quote the static numbers as a win over the tuned plan. The comparison is in PROGRESS.md.

The phase state is 12 characters. Each approach contributes right, straight, and left, in that order. On every junction in both networks, SUMO's connection list orders the approaches southbound, westbound, northbound, then eastbound.

| Characters | Meaning |
| --- | --- |
| `G` | Protected green |
| `g` | Permissive green. The left turn yields |
| `y` | Yellow |
| `r` | Red |

Phase 0, `GGgrrrGGgrrr`, is north-south green. Phase 2, `rrrGGgrrrGGg`, is east-west green. Phases 1 and 3 are the yellow intervals.

SUMO still reports a phase of duration `D` at simulation time `D`, when the state is read before the step. The next step applies the change. Yellow after the 30 s green is first visible at time 31. `inspect_network` records times 0, 30, 31, and 35, and the test checks those strings. `signalflow-inspect` prints them.

### Keep the reward away from the metric

The reward is a training signal. The table is still filled from tripinfo after the episode. Grading a policy on the quantity it was optimized to increase is the failure this split is meant to prevent.

The reward is the negative change in accumulated waiting time on the intersection's incoming lanes: `r = -(W_t - W_{t-1})`, with `W` from `traci.lane.getWaitingTime`. A step that drains the queue is positive. `W` is not `timeLoss`. `delay_reward` in `observe.py` is that formula. The environment sets `W` at reset, so the first step is the change during that step and not the level of `W` itself.

### Pin SUMO in the lockfile

`eclipse-sumo` 1.29.0 is the wheel. It was the current 1.29 release when this was installed, and `uv.lock` holds that exact version. The wheel's `sumo` package does not put `traci` on the default import path. `sumo_home.py` sets `SUMO_HOME` to that wheel and inserts `SUMO_HOME/tools` on `sys.path`. It overwrites `SUMO_HOME` even if the shell already has one, so a different SUMO on the machine cannot change a run.

Gymnasium 1.4.0 is the environment API. Stable-Baselines3 2.9.2 trains PPO and supplies the network. On Linux, PyTorch is pinned to the CPU wheel so CI does not download CUDA, and `device="cpu"` is set in the trainer so a Mac run does not silently switch to MPS. PettingZoo is still not a dependency.

### Stamp each recorded row

`config_hash` is the first 16 hex characters of the SHA-256 of a canonical JSON object: controller name, layout, demand, horizon, insert end, per-direction probabilities, seed, and the SUMO version string. `git_commit` is `git rev-parse HEAD` at runtime, or `unknown` if that command fails. The hash does not include the commit. Two commits with the same scenario settings share a hash, and the commit field tells them apart.

Tripinfo XML from SUMO contains a `generated on` timestamp, so two identical runs are not byte-identical files. The tests compare parsed trips.

## Scenario parameters

| Name | Layout | Probability per second on each incoming road |
| --- | --- | --- |
| `single-balanced` | 1 signal | 0.08 in every direction |
| `single-rush_ew` | 1 signal | 0.20 east and west, 0.04 north and south |
| `grid_2x2-balanced` | 4 signals | 0.08 in every direction |
| `grid_2x2-rush_ew` | 4 signals | 0.20 east and west, 0.04 north and south |

The horizon is 3600 s. Departures stop at 3300 s. The last 300 s are there so the vehicles that departed at the end can finish. A textbook saturation flow of about 1800 vehicles per hour per lane, times a green ratio of 30/68, is about 790 vehicles per hour. The balanced arrival rate is 0.08 vehicles per second, or 288 vehicles per hour during the insertion window. Over 3300 s the expected count is `0.08 * 3300 = 264` vehicles per road. Rush east-west is 0.20 vehicles per second, or 720 per hour during insertion, and 660 expected vehicles per road. Both rates sit under the 790 estimate. Rush east-west is closer to the point where a queue can reach the upstream signal on the grid. The estimate is not a SUMO measurement. The measurement is that the four fixed-time runs finished every vehicle and teleported none. Those numbers are in PROGRESS.md.

The grid has two incoming roads in each direction, so it generates about twice as many vehicles as the single intersection at the same probability.

## Baselines

Four controllers are scored on every official scenario. The demand, the horizon, and the tripinfo metric are the ones from Milestone 1.

| Controller | What it does |
| --- | --- |
| `fixed_time` | The static 30 s / 4 s program. Python does not set the light. |
| `fixed_tuned` | A green split, and on the grid a two-axis offset, chosen on train seeds. |
| `max_pressure` | The green with the higher pressure. A tie keeps the current green. |
| `random` | A seeded draw every second. Min green still holds, so it cannot flash. |

`random` is a floor. It is not a proposal for a real signal. On the single intersection with balanced demand it is close to the short tuned cycle, because min green is 10 s and that is already the cycle the search picked. On rush demand, and on the rush grid, it is the worst of the four. The held-out table is the place to see that. It is not assumed.

### Why max-pressure, not actuated

An actuated controller needs detectors and a different signal type than the static program these networks are generated with. Max-pressure does not. It reads the same halting counts a later agent can see, and it is the standard strong baseline in this literature (Varaiya 2013, and the PressLight, MPLight, and RESCO comparisons). Actuated control can be added later behind the same `request` method. It is not required to have a baseline that is allowed to look at the queues.

Pressure for a phase is the sum, over that phase's through movements, of upstream halting vehicles minus downstream halting vehicles. Right and left are not added. On this network they share the incoming lane, so counting them would triple one queue. `junctions.through_movements` builds the list from the network file. A through connection is north-south or east-west from the direction the approach travels. The normalized queue in the observation is a different number. Max-pressure uses the integer difference.

The state machine still applies min green, max green, and yellow. Max-pressure can request a switch every second. It gets one only when the request is legal.

### How the fixed plans were tuned

The objective is the mean, across train seeds 0, 1, and 2, of each seed's mean `timeLoss`. A plan that leaves a vehicle unfinished is discarded. Eval seeds are rejected before a network is written. `tests/test_tune_boundary.py` checks that refusal. The search is `python -m signalflow.tune`. The test run does not repeat it. The winners are frozen in `tuned_plans.py`.

Yellow stays 4 s, the same as the generated program. Each green has to lie in `[10, 60]`, which is also what the environment will enforce, so a tuned plan is a legal action sequence.

The first grid was coarse. Where the winner sat on the edge of that grid, the grid was extended and the neighbors of the new winner were scored. The published plan is a local minimum of that search, not the first point that was tried.

Single intersection, balanced. Greens in `{20, 30, 40, 50}` picked 20/20. Greens of 10, 12, and 15 were then scored. Delay fell as the cycle got shorter, on every train seed. 10/10 is the minimum the safety rule allows, so the search stops there. Train mean 7.506 s, against 13.339 s for 30/30.

Single intersection, rush east-west. North-south greens in `{10, 20, 30}` and east-west greens in `{20, 30, 40, 50, 60}` picked 10/30. A finer pass over east-west greens 21 through 26 picked 10/22. 21 s and 23 s were both worse. Train mean 7.613 s, against 16.585 s for 30/30. North-south stays at the 10 s floor. Giving the light street more than 22 s started to cost more than it saved on these three seeds.

The first 2x2 search picked the split at offset 0 and then searched offsets on that split. It froze 30/30 with offset 0 on balanced (train mean 20.025 s) and 10/30 with a north-south offset of 17 s on rush (12.830 s). It scored 10/10 only at offset 0 (20.609 s), so it never tried a short cycle with an offset. That order was the mistake. The tables from Milestone 2 through the first Milestone 5 runs use those plans.

2x2 grid. Splits and offsets are now scored together, the same family as the 3x3 below. Balanced picked 10/10 with offset 14 on both axes (train mean 7.660 s). Rush picked 10/14 with offset 16 (9.714 s).

3x3 grid. Splits and offsets were scored together, because at offset 0 a short cycle stops the same platoon at every junction. Equal greens of 10/10 at offset 0 scored 34.333 s on seed 0, and the same greens half a cycle apart scored 8.385 s. Half a cycle on both axes serves both directions of a street, since plus and minus half a cycle are the same offset. Plans were screened on seed 0 and the finalists were scored on seeds 0, 1, and 2. Balanced picked 11/11 with offset 15 (train mean 7.864 s, against 50.162 s for 30/30). Rush picked 10/14 with offset 16 (11.043 s, against 25.217 s for the 2x2 winner). `python -m signalflow.tune --scenario grid_3x3-balanced` scores the half-cycle family and returns the frozen plan.

The offset parameterization is one number per axis, not four free offsets. Column B adds the east-west offset. Row 1 adds the north-south offset. `B1` adds both. A positive offset moves that junction's clock ahead, so its green starts earlier. A negative east-west offset delays column B, which is the direction an eastbound vehicle travels. The search tried both signs.

### The second version: greens from 7 s

The grid scenarios exist twice. In the first version a green lasts at least 10 s. In the second it may end after 7 s, and the scenario names end in `-green7`. Everything else is the same. The first version stays the main one, and its results, plans, and hashes do not change.

The minimum matters because the lights are 14 to 15 s of driving apart, so a green wave in both directions needs a cycle of about 30 s. Two yellows and a 10 s green for the light street leave 12 s for the busy one. The minimum belongs to the scenario (`Scenario.min_green_s`), and the state machine and the min-green flag of the observation both read it from there.

A score from one version says nothing about the other. In rush the shorter minimum helps a fixed plan as much as a learned policy, so each version is compared only with plans tuned for it. The plans of the second version are a `GridPlan`, one cycle with a split and an offset for every junction, because in balanced demand on the 3x3 the best plan with one split for all junctions is about 5% slower.

### The single-intersection environment

`SignalEnv` is a Gymnasium environment for the one-signal network. It rejects the 2x2. The grid controllers already run one request per junction id inside `control.py`. A later multi-agent environment can keep a `Serving` or `Changing` per junction, call `observation_vector` per junction, and append the neighbor queues. Those neighbor features are not in the vector yet. Building that wrapper now would be the coordination experiment, which is a later milestone.

`control=False` does not set the light. The static program runs, lane reads and all. On seed 900000000 for one hour, that mode reproduces the Milestone 1 single-balanced result: throughput 1029, mean 12.704 s, 95th percentile 36.750 s. `tests/test_env.py` locks those numbers and, on a shorter episode, locks the parsed trips against `run_episode`.

`control=True` is the learning interface. Action 0 requests north-south. Action 1 requests east-west. The environment calls `advance`, so the action is a wish, not a phase string. Yellow is inserted. A switch during the first 9 s of a green is ignored. At 60 s the other green is forced. A request during yellow does not abort the yellow. `tests/test_env.py` checks those sequences against the strings SUMO actually showed.

A step is `decision_interval_s` simulated seconds, default 5. The machine still advances every second, so min green is counted in seconds and not in agent steps. The episode ends because the horizon is reached: `truncated` is true and `terminated` is false. The info dict then carries the trips `metrics.parse_tripinfo` read from the file SUMO wrote.

The observation is 12 floats in `[0, 1]`, in this order:

| Index | Value |
| --- | --- |
| 0, 1 | One-hot of the green. During yellow this is the green that just ended. |
| 2 | 1 when a request to leave the green would be honored. During yellow this stays 1, and index 3 says the request waits. |
| 3 | 1 during yellow. |
| 4 to 7 | Vehicles on each incoming lane, divided by how many stopped cars fit, clipped to 1. Lane order is sorted lane id. |
| 8 to 11 | Halting vehicles on those lanes, same scale. |

Capacity is lane length divided by 7.5 m, the vehicle length plus the minimum gap from the route file. The four lanes on `A0` are `bottom0A0_0`, `left0A0_0`, `right0A0_0`, `top0A0_0`.

`gymnasium.utils.env_checker.check_env` is run in the tests, with the render check skipped because the environment has no render mode. The Gymnasium seed only seeds `np_random`. The demand seed is `options["demand_seed"]`, a `TrainSeed` or an `EvalSeed`. When that option is absent, including when the checker calls `reset`, the demand seed is `TrainSeed(0)`.

### Spread across seeds

The held-out seeds are 900000000 through 900000004. For each controller and scenario the table reports the mean of the per-seed mean delay, the sample standard deviation of those five means (divisor n-1), and a two-sided 95% Student-t interval on that mean. The critical values are tabulated in `scoring.py` for n from 2 to 10, so the interval does not depend on SciPy. The same mean and sample deviation are reported for the per-seed 95th percentile and for throughput.

The interval is across seeds. It is not a confidence interval for vehicles inside one run. Five seeds is a small sample. Where two intervals overlap, the table does not say one controller won.

Throughput is the same for every controller inside a scenario. Every one of the 80 episodes finished every vehicle, so the count is the demand, and the throughput deviation is the deviation across seeds of that demand. Delay is where the controllers differ.

## PPO

The first learned controller is Stable-Baselines3 PPO, because Unit 7 asks for it and because the library is already tested. If a run fails, the failure is in this environment or in the reward, not in a from-scratch advantage estimator. A discrete action could also be DQN. That is not this milestone. Re-implementing PPO is a later unit, and it needs this run as the thing it has to match.

### Why the update is clipped

PPO changes the policy with a surrogate. For an action that was taken, let `r` be the probability under the new policy divided by the probability under the policy that collected the rollout. The advantage of that action is multiplied by `r`. The objective then clips `r` into `[1 - ε, 1 + ε]` with `ε = 0.2`, and takes the worse of the clipped and unclipped products.

The clip is there because the advantage was computed for the old policy. A large jump in probability makes that advantage a bad estimate of the new policy. Clipping throws away the part of the update that would have moved the probability by more than 20%. The step stays in a neighborhood where the sample is still informative. It is not a trust region with a hard constraint. It is a penalty that stops paying for a bigger step.

The predicted curve, before training, was a noisy rise in episode return over the first few dozen episodes and then a flatten. Two actions and a min-green hold do not need a long climb if the signal is visible. A flat line from the first episode would mean the return is not telling the two phases apart.

### What each hyperparameter does

The published values live in `ppo_config.py`. A smoke test may pass a shorter budget. It does not change that file.

| Name | Value | Role |
| --- | --- | --- |
| `learning_rate` | 3e-4 | Adam step size on the clipped objective and the value loss. |
| `n_steps` | 1024 | Steps collected in each environment before an update. |
| `n_envs` | 4 | Parallel SUMO processes. One update sees `n_steps * n_envs` transitions. |
| `batch_size` | 256 | Minibatch size. It divides the rollout so no batch is truncated. |
| `n_epochs` | 10 | Passes over the same rollout. |
| `gamma` | 0.99 | Discount per decision. A decision is 5 s, so a minute is about `0.99^12 ≈ 0.89`. |
| `gae_lambda` | 0.95 | How far generalized advantage estimation looks. `1 / (1 - 0.95) = 20` decisions, about 100 s. |
| `clip_range` | 0.2 | The `ε` above. |
| `ent_coef` | 0.01 | Entropy bonus. SB3's default is 0, and a two-action policy can collapse to one phase. |
| `vf_coef` | 0.5 | Weight on the value-function error. |
| `max_grad_norm` | 0.5 | Gradient clip. |
| `net_arch` | 64, 64 | Two hidden layers for both the policy and the value head. The Milestone 3 observation was 12 floats. It is 13 after the elapsed-green feature below. |
| `normalize_advantage` | true | Advantages in a minibatch are scaled to unit variance. SB3's default. |

`total_timesteps` is 150,000 environment steps, about 200 episodes of one simulated hour. On rush hour the mean waiting time was still falling at 50,000 steps and had flattened by 150,000, judged on train seeds only. The rollout length does not divide 150,000, so Stable-Baselines3 finishes the last rollout and the sidecar records the actual step count.

A second reward, `r = -W_t`, was trained for 100,000 steps on rush hour with algorithm seed 0. It pays for a queue on every decision, so the return does not telescope. On train seeds 0, 1, and 2 the means were 8.736 s, 9.079 s, and 8.741 s. The delta reward at 150,000 steps, same algorithm seed, scored 8.851 s, 9.150 s, and 8.481 s. The level reward's 95th percentile was 48.290 s, 52.290 s, and 47.910 s, against about 20 s for the delta run. The level reward was not kept. The published reward is the delta.

### Reward

The reward is still `r = -(W_t - W_{t-1})` on each decision, with `W` the sum of `traci.lane.getWaitingTime` on the four incoming lanes. A step that drains waiting time is positive. `W` is not `timeLoss`. The held-out table is still tripinfo.

The undiscounted sum of this reward over an episode is `-(W_T - W_0)`. Departures stop at 3300 s and the horizon is 3600 s, so a policy that clears the intersection finishes with `W_T` near 0, and so does a worse policy that cleared it late. The undiscounted return is then about 0 for both. The learning signal is the discounted, bootstrapped advantage. GAE looks about 100 s ahead, and the one-step reward is the change in `W` over those 5 s. That is a local queue signal. It is not a sum of `timeLoss`.

`tests/test_observe.py` checks the telescope on a hand-written waiting series, so the property stays visible.

The episode return is that telescoping sum, so a learning curve of the return sits on zero whenever the intersection starts and ends empty. That flat line is not evidence that the policy stood still. The curve that is plotted is the mean of `W` over the decision steps of the episode, logged as `waiting_mean`. It is still waiting time, not `timeLoss`. The held-out table is the comparison.

### Observations and actions

Action 0 requests north-south, action 1 requests east-west. The environment inserts yellow and enforces 10 s minimum green and 60 s maximum green. A decision is every 5 s. The state machine still advances every simulated second, so the 10 s hold is five seconds of real green plus the seconds already shown, not five agent steps.

Max-pressure may request a switch every second. PPO requests every 5 s. Shortening the decision to 1 s would multiply the step count by five for the same hour of traffic. The Milestone 3.5 diagnosis did not do that. A 22 s green is already reachable on the 5 s grid, and one of the rush checkpoints produced one.

### Why the balanced policy matched tuned fixed-time exactly

`results/heldout.md` on commit `219d8df` scores the three balanced checkpoints at 7.525 s mean delay and 18.150 s p95, each seed, the same figures as `fixed_tuned` down to the per-seed standard deviation. `fixed_tuned` on that scenario is 10 s / 10 s, not 60 s / 60 s. Max-pressure on the same seeds is 7.427 s. The match is not a rounding accident: the standard deviation of the PPO headline is 0.

On held-out seed 900000000, each balanced checkpoint was rolled out for the full hour with `deterministic=True`. Every north-south green was 10 s (129 of them). Every completed east-west green was 10 s (128 of them), plus a 2 s fragment when the hour ended. Swapping the north-south and east-west queue features flipped the action on 0 of the decisions where min green was already open. A probe that keeps the phase bit and sets every queue feature to 0 or to 0.8 still requests the other phase, with probability 0.93 to 0.98. Mean action entropy on the rollout was 0.149, 0.165, and 0.219 for seeds 0, 1, and 2. The mode is a switch. There is no action mask. The environment will keep a green until 60 s if the action says so.

That switch policy is the 10/10 plan. The episode starts in north-south green, which is also where `fixed_tuned` starts. Min green is 10 s and yellow is 4 s, so "request the other phase on every decision" shows 10 s of green, 4 s of yellow, and then the other road. The tripinfo matches because the lights match.

The observation those checkpoints saw had no elapsed-green feature. The decision that ends a 10 s green is taken when 5 s are already showing. At that moment the min-green flag is still 0, because the flag is true only for the next second, and the action is then held for the rest of the 5 s window. The observation at 0 s of green and at 5 s of green therefore shared the phase bit and the flag. Only the lane features differed. On this rollout those queue features peaked at 0.117 and averaged 0.041 at the decisions where min green was open, against a phase bit of 1. The network ignored them.

The logged episode return does not explain the collapse. All 208 episodes of each of the six curves have return exactly 0. That is the telescope `-(W_T - W_0)` with both ends empty. The per-step reward on the balanced rollout had absolute mean 8.5 s and still summed to 0. Waiting time on the curves fell from about 16 s to about 9 s. The agent learned. On balanced, the thing it learned is the shortest legal cycle, which the train-seed search had already found.

### Why the rush seeds disagree

The same hour on seed 900000000, rush checkpoints:

- Seed 0: north-south greens are all 10 s. East-west greens average 17.2 s, with lengths 10, 12, 17, 22, 27, 32, 37, and 52. Swapping the two approaches' queues flipped 20 of 206 actions. Its held-out mean is 7.030 s.
- Seed 1: east-west is 12 s on 107 greens and 17 s on 11. Held-out mean 10.311 s.
- Seed 2: east-west is 12 s on 99 greens, with a few of 17, 22, and 27. Held-out mean 9.260 s.

The headline 8.867 s is the mean of 7.030, 10.311, and 9.260. The sample standard deviation across those three training seeds is 1.676 s. Inside each training seed, the five demand seeds move the mean by 0.18 to 0.33 s. The training-seed spread is larger than that demand noise, so the three numbers are three policies. Seed 0 holds east-west. Seeds 1 and 2 mostly cut it at 12 s. The tuned plan, chosen on train seeds, is 10 s / 22 s and scores 7.675 s held-out. Twelve seconds of east-west green is short of that plan. The curves still fall: rush waiting means go from 62, 57, and 78 s at the start to tail means 18.4, 19.8, and 18.5 s. Similar waiting curves, different phase lengths.

Extending a green, with no clock in the observation, requires the lane features to flip the action between two decisions that otherwise look alike. Those features are small. Three seeds do not find the same threshold. The reward was not retuned from this table. The level reward `r = -W_t` was already worse on the train-seed 95th percentile, and these held-out seeds were not used to pick a replacement.

### The change

The observation gains one feature, `elapsed_s / 60` while a green is showing, and 0 during yellow. It is `GREEN_ELAPSED` in `observe.py`. A decision at 0 s of green and a decision at 5 s of green no longer share a vector. The harness refuses a checkpoint whose sidecar `observation_dim` is not this length. The Milestone 3 zips are that older length. `scripts/run_m3_5_mac.sh` retrains them.

The reward stays the delta. The budget stays 150,000 steps. The decision stays 5 s. The entropy coefficient stays 0.01. None of those were chosen by looking at seeds 900000000 through 900000004.

`tests/test_phase_duration.py` is the check that would have shown the balanced failure. A policy that reads only the phase bit produces 10 s greens on balanced demand and on rush demand. A policy that reads approach density and the elapsed feature holds the heavier approach: on train seed 0, over 600 s, the rush gap between east-west and north-south green is several seconds and the balanced gap is smaller. If the elapsed feature is stuck at 0, that second policy never releases a green.

### Which seeds a training run may see

Each reset draws a demand seed uniformly from `TrainSeed(0)` through `TrainSeed(19)`, using the Gymnasium generator Stable-Baselines3 seeds. Algorithm seeds are `TrainSeed(0)`, `TrainSeed(1)`, and `TrainSeed(2)`. Those two uses of the word seed are different generators: one picks the departure file, the other seeds the network and the action samples.

An explicit `options["demand_seed"]` overrides the pool. Evaluation uses that to pin an `EvalSeed`. The training function rejects an `EvalSeed` before it builds an environment. The harness rejects a `TrainSeed` before it creates a directory. `tests/test_harness.py` checks both refusals.

The checkpoint that is scored is the network at the end of the budget. It is not the iteration with the best training reward, and it is not chosen by looking at held-out delay. If two settings are compared, the comparison is mean `timeLoss` on train seeds 0, 1, and 2, through `train_seed_mean_delay`, which itself rejects an `EvalSeed`.

### How a held-out row is produced

`signalflow-eval` scores one controller on seeds 900000000 through 900000004 and writes one JSON record. Baselines use the Milestone 2 episode functions. PPO loads the zip checkpoint, steps `SignalEnv`, and reads the same tripinfo parser. Evaluation actions are the mode of the categorical (`deterministic=True`), not a sample. The record stores the per-seed mean, the 95th percentile, throughput, the sample standard deviation, and the 95% Student-t interval from `scoring.spread`.

For a baseline the interval is across the five demand seeds. For PPO the headline interval is across the three training seeds. Each of those three numbers is itself the mean over the same five demand seeds, and that inner interval is in the record too. The two headline intervals are not the same kind of uncertainty. The notebook does not treat an overlap between them as a statistical test that mixes both sources. It says whether the three training seeds sit on one side of a baseline.

`signalflow-report` prints the markdown table from the JSON files. `scripts/run_m3_5_mac.sh` saves that printout as `results/heldout.md` and writes the figures under `results/figures/`. The table currently in the repository is the Milestone 3 run, diagnosed below. The train-seed scores above chose the frozen budget and the delta reward. They are not a held-out result.

The config hash is the first 16 hex characters of the SHA-256 of the experiment identity: scenario, seeds, controller settings, SUMO version, and for PPO the SHA-256 of each checkpoint. The hash does not include the measured delay or the git commit. `git_commit` is `git rev-parse HEAD` when the record is written.

### Why the records are local JSON

Trackio would ship the curves to a Hugging Face Space. This repo has to regenerate the table and the figures with no token, including in CI. The curve JSON next to each checkpoint is what `curves.plot_scenario` draws. The PNG in `results/figures/` is that plot. A second CSV copy would be another source of the same numbers, so there is not one.

## PPO from scratch

`src/signalflow/ppo_scratch.py` is the same algorithm as the Stable-Baselines3 run, written so each equation is one function. Nothing in that file imports `stable_baselines3`. The harness calls it as the controller `ppo_scratch`. The published traffic budget, reward, decision interval, and hyperparameters are the ones in `ppo_config.py`. This section did not change them, and it did not look at seeds 900000000 through 900000004.

### Two networks, not one trunk

Stable-Baselines3 treats a list `net_arch` of `(64, 64)` as two networks: one for the policy and one for the value, each with those widths. A shared trunk would be a different model, so the comparison with the Milestone 3 checkpoints would not be the same function. `ActorCritic.__init__` builds both at lines 172–175. Each hidden linear layer is orthogonally initialized with gain √2 and then a tanh (`_mlp`, lines 781–790). The policy head uses gain 0.01 and the value head uses gain 1 (lines 176–177), which is the Stable-Baselines3 scheme. A small policy head starts near a uniform categorical, so the first updates are not a random one-hot.

The action distribution is a categorical over the two phases. `act` (lines 182–188) samples during collection and returns `log π(a|s)` and `V(s)`. `evaluate` (lines 190–196) recomputes those for the actions already in the buffer, which is what the ratio needs.

### What a rollout stores

`_collect` (line 493) steps `n_envs` environments for `n_steps` and stores, for each time and each environment, the observation, the sampled action, its log probability, the reward, and `V(s_t)`.

Gymnasium's default autoreset throws away the action on the step after an episode ends. These vector environments use `AutoresetMode.SAME_STEP` (`_signal_vector`, lines 716–724). The step that ends the episode returns the real reward, and `info["final_obs"]` is the state the episode ended in. The observation returned for the next step is already the next episode. The bootstrap must use `final_obs`, not that reset observation.

`SignalEnv` sets `terminated` only for a true end and `truncated` for the time limit. On this environment the hour is a truncation, so `terminated` is false and `truncated` is true. CartPole falls over, which is a termination.

The buffer distinguishes the two with two arrays:

- `continues[t] = 0` when the episode ended, whether it terminated or hit the time limit (line 527). The next row is a new episode, so the advantage must not carry across.
- `bootstrap[t]` is the value of the state after the transition. A true terminal writes 0 (lines 530–531). A truncation writes `V(s_T)` from `final_obs` (lines 532–536). A step that continues is filled with `V(s_{t+1})`, which is the value already stored for the next row (lines 556–558), except the last row of the rollout, which needs one extra forward pass (lines 549–555).

Stable-Baselines3 does the same thing by adding `γ V(s_T)` into the last reward and then treating the step as done. The arrays here are the same numbers, and a unit test can see the truncation case without a vector environment.

### Generalized advantage

For one environment, with `c_t = continues[t]`:

```
δ_t = r_t + γ * bootstrap_t − V_t
A_t = δ_t + γ λ c_t A_{t+1}
G_t = A_t + V_t
```

`A_{T}` is `δ_T` because `c_T` is 0. `generalized_advantage` walks backward and implements those three lines at lines 83–87. `γ` is 0.99 and `λ` is 0.95, from `ppo_config.py`.

`tests/test_ppo_math.py` checks a three-step hand example with `γ = λ = 0.5`. The true-terminal advantages are 0.96875, 0.875, and 0.5. Replacing the last bootstrap with `V(s_T) = 2` moves them to 1.03125, 1.125, and 1.5. Two one-step episodes that both terminate stay at advantage 1; a carry that leaked across the boundary would have made the first one 1.25.

The return `G_t` is the regression target for the value. It is not the undiscounted episode return.

### The update

`_update` (line 571) flattens the rollout and takes `K = 10` passes of minibatches of 256. The rollout length is `n_steps * n_envs = 4096`, which 256 divides. A smaller smoke budget has to divide too (`_check_budget`, lines 810–819).

On each minibatch the advantages are centered and divided by their sample standard deviation plus `1e-8` (lines 612–613). `torch.std` is the unbiased standard deviation, which is what Stable-Baselines3 uses. The normalization is per minibatch, not once for the whole rollout.

Let `r = π_new(a|s) / π_old(a|s) = exp(log π_new − log π_old)` (line 615). The clipped surrogate, as a loss to minimize, is

```
L_π = −mean( min(r A, clip(r, 1−ε, 1+ε) A) )
```

with `ε = 0.2`. That is `policy_loss`, lines 105–108. The clip fraction, line 109, is the share of ratios outside `[1−ε, 1+ε]`. The unit test builds four ratios. A ratio of 2 with a positive advantage is cut to 1.2. A ratio of 2 with a negative advantage is left at 2, because the unclipped term is already the worse one and the minimum does not pick the clip. The mean of those four minima is −0.275, so the loss is 0.275.

The value loss is mean squared error against `G_t` (`value_loss`, line 134). Stable-Baselines3 can also clip the value toward the rollout prediction. Its default `clip_range_vf` is `None`, so this run passes `clip=None` (line 620). The function still implements the clip, at line 133, and the unit test checks it: a prediction that jumps from 0 to 10 with a clip of 0.2 is scored as if it had moved only to 0.2.

The entropy bonus is the mean categorical entropy. The loss that is differentiated (line 621) is

```
L = L_π − c_ent * mean(H) + c_v * L_V
```

with `c_ent = 0.01` and `c_v = 0.5`. Subtracting the entropy is the bonus. Stable-Baselines3 stores `entropy_loss = −mean(H)` and adds `c_ent * entropy_loss`, which is the same gradient. The curve logs the positive entropy (line 634), not that negated quantity.

Gradients are clipped to a global norm of 0.5 (line 624) and the optimizer is Adam with learning rate `3e-4` and `eps = 1e-5` (line 408). The learning rate is a constant. Stable-Baselines3 anneals only when the learning rate is a schedule; the Milestone 3 config passes a float, so this run does not anneal either. There is no `target_kl` early stop. That default is off there too.

### What gets logged

Each update records:

| Name | Where | Definition |
| --- | --- | --- |
| `policy_loss` | line 636 | Mean of `L_π` over the minibatches. |
| `value_loss` | line 637 | Mean of `L_V`. |
| `entropy` | line 634 | Mean of `mean(H)`. Positive. |
| `approx_kl` | lines 148–152, called at 630 | `mean(r − 1 − log r)`, Schulman's approximation of the reverse KL. |
| `clip_fraction` | line 633 | Mean of the clip fraction. |
| `explained_variance` | lines 137–145, called at 635 | `1 − Var(G − V) / Var(G)`, using the values from the rollout, not the values after the update. If `Var(G)` is 0 the function returns 0, so the JSON stays valid. Stable-Baselines3 would report NaN in that case. |

### Where this copy differs from the library

The minimized loss, the clip, the advantage normalization, the optimizer, the network sizes, and the hyperparameters match. These do not:

- The checkpoint is `seed-N.pt` plus `seed-N.json`, not a zip. `ScratchPolicy.load` does not call `PPO.load`.
- The logged entropy is positive. The library's `entropy_loss` is the negation of that.
- Explained variance is 0 when every return in the rollout is equal. The library returns NaN.
- Value clipping exists in `value_loss` and is off, which is the library default. The sidecar records `value_clip: null` and `learning_rate_schedule: "constant"`.
- Truncation bootstrapping is an explicit value array instead of a reward rewrite. The GAE numbers are the same.

### CartPole, then the traffic script

CartPole-v1 is the check that the loop can solve a known discrete problem. The run used the same learning rate, epochs, clip, entropy coefficient, value coefficient, gradient clip, discount, GAE λ, and 64×64 networks. The rollout is shorter because a CartPole episode is at most 500 steps: 8 environments, 128 steps, minibatches of 256. The request was 80,000 steps. A rollout finishes, so the file records 80,896. After training, 20 deterministic episodes (argmax, not a sample) averaged 490.6. The solve line people quote is about 475. The figure `results/figures/cartpole-ppo-scratch.png` is the stochastic training return, smoothed. It climbs through the budget and the last training episodes are shorter than the peak. That plot is not the 490.6. The 490.6 is `results/cartpole/summary.json`.

The traffic agent is the same loop on `SignalEnv`: 13-float observation, delta reward, a decision every 5 s, 150,000 steps, algorithm seeds 0, 1, and 2, scenarios `single-balanced` and `single-rush_ew`. This machine ran a 128-step smoke (`tests/test_ppo_scratch_smoke.py`), not that budget. `scripts/run_m4_mac.sh` trains both scenarios at once (4 environments each, 8 SUMO processes), scores the baselines, the existing Stable-Baselines3 checkpoints, and `ppo_scratch` on the five held-out seeds, and rewrites `results/heldout.md` plus the overlay figures. `results/heldout.md` is that table. Do not retype it.

## What this milestone does not do

It does not build the multi-agent 2x2 environment or feed neighbor queues into the observation. It does not re-implement PPO. It does not claim that coordination helps. The tuned plan is still a fixed schedule per scenario. Incident scenarios are still out of scope. A result in which PPO loses to tuned fixed-time or to max-pressure is a result. Say so from `results/heldout.md`. Do not fill that table from memory.

## Multi-agent and coordination

The 2x2 has four traffic lights. Each one sees its own intersection and chooses its own next green. A light cannot see a queue on the other side of the grid unless we hand it that queue. That is partial observability: the thing that will arrive in ten seconds is a number at the neighbor, and the local 13 floats do not contain it.

While one light is learning, the other three are learning too. The next observation depends on a policy that is changing. That is the non-stationarity. Independent PPO makes it worse in one way and cleaner in another: each light has its own weights, so the other three are three moving functions. Shared PPO uses one weight vector at all four lights, so the other lights are the same function of their own observations. They still change, because that one vector is being updated, but they cannot drift into four unrelated rules.

**Reward.** Each agent is paid the time loss on the lanes it owns, during the decision window (`GridEnv.step`, `src/signalflow/grid_env.py` lines 177-183, through `time_loss_reward` in `src/signalflow/observe.py` lines 168-184).

```
r_i = -(sum of dt * (1 - speed / allowed_speed) on lanes owned by i)
```

`dt` is one sim second. A stopped vehicle contributes the whole second. A vehicle at the allowed speed contributes nothing. `lane_owners` (`src/signalflow/junctions.py` lines 144-193) gives every lane to exactly one junction: its incoming approaches, its internal lanes (`:<junction>_*`), and the outgoing lanes that leave the network there. A lane from A0 to A1 is A1's approach. The check runs once, the first time that network is written, not on every step. The four rewards in a window sum to minus the time loss on the whole network. The sum over the episode is minus the sum of tripinfo `timeLoss` when every trip finishes. It is not a difference of two levels, so it does not telescope to zero. The unit is seconds. The environment returns those seconds with no extra scale. The grid trainer divides them by the running return std before the update. The single-intersection environment still uses the waiting delta. All three grid arms use this reward. The neighbor arm is still one change: extra observation, same reward.

**Observation.** The single-intersection vector lists lanes in sorted lane-id order. On the grid that order is a different compass direction in slot 0 at each corner (A0 south, A1 north, B0 east, B1 east). A shared policy would then be asked to treat "slot 0" as four different movements. `compass_approaches` (`src/signalflow/junctions.py` lines 89-112) lists lanes as north, east, south, west, the travel direction of the incoming approach, so slot 0 is the same movement at every corner. The single-intersection environment keeps sorted ids. Its checkpoints were trained that way.

There is no agent-id feature. An id would let the shared net memorize a different rule per corner. That is a second change on top of tying the weights, and it would also sit under the neighbor comparison. The rush is the same compass direction at every junction, so the local queues already show it.

**Neighbors.** `neighbor_map` (`src/signalflow/junctions.py` lines 115-141) records which light sits on each outgoing edge. A0's north neighbor is A1 and its east neighbor is B0. Its south and west sides are the edge of the grid, so those slots are zeros. `neighbor_observation` (`src/signalflow/observe.py` lines 110-137) appends each neighbor's four queue occupancies, in the same compass order, after the unchanged local 13. Four neighbors times four queues is 16, so the vector is 29. Queues only. Not the neighbor's phase and not its density. `GridEnv._observations` (`src/signalflow/grid_env.py` lines 266-282) builds that vector when `neighbors=True` and returns the local 13 otherwise.

**Two ways to use the same PPO.** `ppo_scratch._update` is the update. The grid trainer does not rewrite the loss.

`agent_columns` (`src/signalflow/ppo_grid.py` lines 166-177) takes a rollout shaped `(T, n_envs, n_agents, ...)` and moves the agent in front of the environment, so agent 0 occupies the first `n_envs` columns, agent 1 the next, and so on. Advantage runs down a column. It cannot cross from A0 into A1, because those are different columns. `agent_block` (lines 180-187) cuts one agent's columns back out.

`_learn` (lines 483-499) is the only fork:

- Shared: one `ActorCritic`, one Adam, one call to `_update` on all of the columns. The minibatch mixes transitions from all four lights. Advantage is normalized inside that minibatch, so a queue at A0 and a queue at B1 share one mean and one standard deviation. That is what "batched into one update" means. The same weights are the policy at every light (`_make_policy`, lines 357-359: one module, four names).
- Independent: four modules, built in agent order after `torch.manual_seed` so the four inits differ and stay reproducible. Each update sees only that light's columns. The logged KL, clip fraction, and losses are the mean of the four updates.

A step in the budget is one 5 s decision of all four lights. Shared and independent collect the same transitions. Shared consumes them in one update. Independent consumes them in four. The shared net sees four times as many samples per update, and it is constrained to one function. Both are the point of sharing. The neighbor arm is the shared policy with the 29-float observation. There is no independent-plus-neighbors arm.

**What the ablation holds still.** Same reward, same compass order, same hyperparameters (`ppo_config.py`: learning rate 3e-4, clip 0.2, gamma 0.99, GAE lambda 0.95, entropy 0.01, value coefficient 0.5, gradient clip 0.5, ten epochs, 1024 steps, batch 256, network (64, 64)), same demand pool 0 through 19, same start (every light shows north-south with elapsed green 0). The retrain uses algorithm seeds 0 through 4 and 153,600 steps on every arm (`GRID_TOTAL_TIMESTEPS`, `src/signalflow/ppo_grid.py` line 68), with five environments so two trainings fill the ten cores. The only difference between independent and shared is whether the weights are tied. The only difference between shared and neighbors is the extra 16 queue features.

**Why every balanced policy was the same number.** The first Mac run used 49,152 steps and seeds 0, 1, and 2. On `grid_2x2-balanced` all nine checkpoints scored 20.423 s mean and 31.458 s p95, with standard deviation 0 across seeds. Rolling the saved weights out on held-out seed 900000000, every agent requested the other phase on all 720 decisions. The green clock at decision time only took the values 0 through 9, so every green was the 10 s minimum. The same three arms on that one demand seed each scored 20.210 s. The rush shared policy, through the same evaluation function, held greens out to 36 s and scored 13.390 s on that seed, so evaluation is reading the checkpoint.

The weights are not identical, and they are not blind. With empty queues, P(switch) stays between about 0.88 and 0.94 from elapsed 0 s through 55 s. A synthetic queue occupancy of 1.0 moves that probability, sometimes below one half. The live balanced rollout never gets there: the mean of the four queue features is 0.08 and the maximum is 0.22. Deterministic argmax therefore switches on every real observation. The per-step reward is not noise. The sum of the four local rewards has mean absolute value about 47, and the episode sum is 0 because the delta telescopes when the hour starts and ends empty.

The flag that was supposed to mark "this request can leave the green" is computed one second ahead (`elapsed + 1 >= 10`). The action is held for 5 s. At elapsed 5, which is the decision that ends a minimum green during the next window, the flag is still 0, the same as at elapsed 0. Elapsed itself is 5/60 = 0.083. The phase bit is the feature with a large value, and the learned mode is "request the other phase." `min_green_open` (`src/signalflow/signals.py` lines 154-172) now takes the decision horizon. The grid observation passes 5 (`GridEnv._local`). At elapsed 0 the flag stays 0. At elapsed 5 it is 1. The single-intersection call keeps the one-second default, so the Milestone 4 checkpoints still match the observation they trained on. The three arms stayed on one reward. That reward was still the waiting delta.

The retrain used that flag, 153,600 steps, and seeds 0 through 4. On balanced, all fifteen checkpoints still score 20.423 s mean and 31.458 s p95, standard deviation 0. The per-demand means match the 10 s plan to the recorded digits (held-out seed 900000000 is 20.210 s). The records store a `checkpoint_sha256` and `total_timesteps` 153600. Those waiting-reward weight files are not in the git tree. The time-loss retrain replaced the 49,152-step checkpoints that were.

A scripted comparison on held-out seed 900000000 separates the table metric from the waiting reward. Always requesting the other phase gives timeLoss 20.210 s and mean waiting 10.920 s. Holding each green for 30 s gives timeLoss 19.300 s and waiting 34.882 s. The waiting delta pays the waiting, so it prefers the 10 s plan. The 30 s plan has the lower timeLoss.

Counting time loss only on the approaches still preferred the 10 s plan. The approach sums were 37800.340 s (10 s greens) and 38244.311 s (30 s greens). Tripinfo sums on the same episodes were 41491.550 s and 39622.720 s. The missing seconds were inside the junction and on the exits, which is where a short green pays for start-up. The reward now includes those lanes. On the same seed the episode reward sums are -41524.243 (10 s) and -39653.067 (30 s). The 30 s plan is better on the reward and on tripinfo. The absolute gap against the tripinfo sum is 32.693 s and 30.347 s, about 0.08% of the sum. `results/heldout_grid.md` stays the waiting-reward table. `scripts/run_m5_reward_mac.sh` retrained on the time-loss reward and wrote `results/heldout_grid_timeloss.md`. `results/m5_reward.done` records `wall_seconds=8289`. The checkpoints are in the tree. Each sidecar has `"reward": "time_loss"` and `total_timesteps` 153600.

On balanced, all fifteen seeds are still 20.423 s mean and 31.458 s p95, standard deviation 0. That is the 10 s plan again. Shared seed 0, rolled out on held-out seed 900000000, requested the other phase on all 2,880 decisions. The green clock at decision time only took the values 0 through 9. The sampled training return did move. Across the fifteen balanced seeds the first logged episode is between -41496 and -35607, and the last is between -35922 and -29723. Deterministic evaluation is the 10 s plan. It is still behind fixed time (19.672 s), random (16.644 s), and max-pressure (14.661 s) on the mean.

On rush, independent is 20.852 s on every seed (std 0) and the mean p95 is 110.706 s. Seed 0 held greens out to the 60 s cap and switched on 18% of decisions. Shared is 13.787 s (std 0.446; seeds 14.033, 13.504, 14.317, 13.896, 13.184) with mean p95 66.142 s. Neighbors is 15.010 s (std 1.337; seeds 14.856, 13.500, 16.786, 14.035, 15.873) with mean p95 76.155 s. Neighbor queues did not beat sharing. No arm's mean beat `fixed_tuned` at 12.631 s. The waiting-reward rush policies were better on the mean and on the p95.

**Reward scale.** That checkpoint's value head is a constant. Shared balanced seed 0, on held-out seed 900000000, predicted -475.76 at every decision (std 0). The last update had explained variance 1.0e-7 and value loss 16940. A decision's reward was about -14 (std 9). Entropy fell from 0.684 to 0.344, and the mode probability stayed between 0.81 and 0.93, so the logits were not saturated. Advantages were already normalized inside each minibatch. The value head starts near zero and shares a gradient clip of 0.5 with the policy, and a return of hundreds of seconds pins it to one number. `ReturnScale` (`ppo_grid.py`) divides the training reward by the running std of the discounted return, clips at 10, and does not subtract the mean. One shared policy uses one std. Independent policies keep one each. The environment still pays seconds. The single-intersection trainer is unchanged. The moments are stored on the checkpoint.

A shared smoke of 65,536 steps, algorithm seed 0, took 625 s for both scenarios. On held-out seed 900000000 the balanced policy switched on 0.717 of decisions. 146 of 993 greens were still showing past 10 s, and the longest decision clock was 33 s. Mean timeLoss was 9.641 s and p95 was 21.35 s, with 2053 arrivals and a complete episode. The 10 s plan on that same seed is 20.210 s. The five-seed headline of that plan is 20.423 s. The last update had explained variance 0.630 and value loss 0.043. Rush on the same budget switched on 0.316 of decisions, mean 10.503 s, p95 36.35 s. That is one seed and about two fifths of the Mac budget. `scripts/run_m5_norm_mac.sh` is the full retrain. It writes `results/heldout_grid_timeloss_norm.md` and does not rewrite the two earlier tables. That table is not in the repo yet.

**Why 153,600.** The single intersection requested 150,000 steps. This budget is 30 rollouts of 5 environments by 1,024 steps, just above that, on every arm. On this Linux machine one 4,096-step rollout with four environments took 16.4 s shared and 18.2 s independent. At that per-step rate a five-environment rollout is about 20 s, a seed is about 10 minutes, and three waves of two trainings (five seeds each) are about 2.5 hours, plus the held-out episodes. The number was not chosen by looking at held-out delay.

**Bootstrap.** The hour is a truncation, the same as the single intersection: `terminated` is false and `truncated` is true (`grid_env.py` lines 197-198). `bootstrap_targets` (`ppo_grid.py` lines 190-211) returns 0 on a true terminal and `V(s_T)` on a truncation. `_collect` (lines 636-641) evaluates that `V` on the observation the truncated step returned, before the reset. A step that continues is filled from `V(s_{t+1})` (lines 656-662): the last step uses the observation left after the rollout, and earlier steps use the value already stored for the next row. The worker resets with `seed=None` after the first reset, so the demand generator keeps walking the pool. The first reset of worker `rank` uses `seed + rank`.

**What the Mac run reports.** `scripts/run_m5_mac.sh` is the 49,152-step run. `scripts/run_m5_fix_mac.sh` is the waiting-reward retrain, and `results/heldout_grid.md` is that table. `results/m5_fix.done` records `wall_seconds=5964`. `scripts/run_m5_reward_mac.sh` is the time-loss retrain, and `results/heldout_grid_timeloss.md` is that table. `results/m5_reward.done` records `wall_seconds=8289`. `scripts/run_m5_norm_mac.sh` is the same budget with the return-std scale. It writes `results/heldout_grid_timeloss_norm.md` and does not rewrite either earlier table. `results/heldout.md` stays the single-intersection table. The headline for a learned controller is the mean across the training seeds, and the spread is the sample standard deviation of those seeds. Each of those is itself a mean over the five demand seeds. Do not pick the best seed.

The paragraphs below are the waiting-reward table. The time-loss numbers are in the reward section above.

The baselines match the Milestone 2 means: balanced fixed 19.672, tuned 19.672, max-pressure 14.661, random 16.644; rush 26.875, 12.631, 21.616, 35.282.

On balanced, every training seed of every arm is still 20.423 s mean and 31.458 s p95. The sample standard deviation across the five seeds is 0. That is the 10 s plan. It is worse than fixed time (19.672 s), random (16.644 s), and max-pressure (14.661 s) on the mean. The p95 is better than fixed time (37.614 s).

On rush, the longer run pulls independent down to the other two arms. Independent is 13.025 s (std 0.371; seeds 13.154, 13.137, 13.521, 12.608, 12.707). Shared is 13.190 s (std 0.248; seeds 13.139, 13.454, 13.279, 13.287, 12.793). Neighbors is 13.531 s (std 0.290; seeds 13.319, 13.795, 13.141, 13.776, 13.625). Neighbor queues did not beat sharing. Mean p95 is 29.328 s, 29.500 s, and 30.096 s, against `fixed_tuned` at 34.322 s. No arm's mean beat `fixed_tuned` at 12.631 s. Independent seed 3 is 12.608 s. The headline is the mean across the five seeds.

The 49,152-step rush numbers, for the record, were independent 16.023 s (std 1.317), shared 12.829 s (std 0.212), and neighbors 13.332 s (std 0.609).

## Turning traffic

`turning.turning_departures` takes the cars of `departures` and lets each one turn left with probability 0.1 and right with probability 0.1 at every light. The same seed still gives the same cars on the same roads at the same seconds. The turn draws have their own stream, so shares of zero give back the straight scenario.

Every road has one lane. A car that waits for a gap to turn left holds up all cars behind it, and in rush the gap does not come. A controller made for straight traffic then jams the main street, however good its timing is.

### Count every car

`metrics.summarize` averages finished trips and lets an unfinished run fail. A jam would then have no score at all. `turning.score_hour` averages over every scheduled car: `timeLoss` up to the end of the hour plus `departDelay`, the time the car waited before it could enter. SUMO writes both when `write-unfinished` and `write-undeparted` are on. A mean over arrived cars would look better the more cars are stuck.

### Six greens

`approach_lights` adds four greens to north-south and east-west: one road alone. When the facing road turns red a few seconds early, the waiting left turn is free and the lane behind it moves. The rules of `signals.advance` hold for each road: 10 s to 60 s of green, then 4 s of yellow. A road that keeps its green through a change shows no yellow. A test drives both state machines with the same two-green requests and compares the strings.

A light may also go from one road alone to both roads. The left turn of the first road then changes from protected to permissive without a yellow of its own, and the facing road starts at once. Real signals show a yellow arrow there. SUMO's cars handle it: a car inside the junction still yields.

### What a light sees

`approach_policy.StreetMap.observe` describes every road that ends at a light with the same 265 numbers. Cars are counted in cells of 13.89 m, one second of driving, up to 400 m back. There are four counts per cell: all cars, how slow they are, those that turn left next, and those that turn right next. The rest is the roads that feed this one, the next two lights ahead with their cars, the light behind, how far each light is into its green, the space left on the roads a car can turn into, and the lengths of the streets.

A real light would need cameras or connected cars for this. It would see the turn from the blinker.

### One score for each green

`ApproachNet` encodes each road once, with the same weights for all roads. A green's score depends on the roads it serves, on the facing road when that one stays red, and on the crossing roads. A light takes the allowed green with the highest score, every second. Nothing in the network knows the size of the grid, the side a road comes from, or the position of a light, so one file of weights runs on any grid of one-lane streets. The test for this turns the inputs by 90 degrees and expects the turned choice.

## Any street layout

`street_policy` has one network for straight traffic on grids whose streets have different lengths. The lights keep the two greens and the limits of `signals.advance`, so its scores compare directly with fixed plans.

### What it sees

Every light reads its four approaches with the same weights, 247 numbers each. Cars are counted in the 13.89 m cells of the turning network, up to 400 m back. `Corridors` reads the distances once from the network file and follows each road through the grid. Four things are there because of the streets:

- the distances to the lights before and after, and the lights two junctions away,
- the cars that still have to pass another light first, apart from the others,
- the average inflow of the last three minutes,
- how long the last greens lasted, here and at the lights around.

The last two are what `Memory` keeps between seconds. On long streets a good rhythm is slow in rush and fast in balanced traffic, and a picture of one second does not tell which of the two it is. Without them the network stayed about 20% behind the fixed plans in balanced traffic on 400 m streets.

### Street lengths

`build_street_grid` writes straight rows and columns. `streets_m` gives a single street another length than the map shows, through SUMO's edge attribute, so every street can have its own. `corridors` follows the straight connection at each light. It used to ask for the shortest path to the exit, which is the same road on an even grid, but turns off it where one street is much longer than its parallel.
