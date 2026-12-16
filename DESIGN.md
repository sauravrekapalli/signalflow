# Design

SignalFlow asks whether intersections that see their neighbors beat intersections that act alone. The score is per-vehicle delay in SUMO. Milestone 1 does not answer that question. It builds the part you have to trust before any learning result: the same demand for every controller, and a delay number that comes from finished trips.

## Architecture

Training and figures come later. The runner is the only thing that steps the simulator. A controller, when one exists, only maps observations to phase choices. The fixed-time program in this milestone is not a Python controller. The runner never calls `traci.trafficlight.setRedYellowGreenState`. SUMO keeps the static program written into the network.

```mermaid
flowchart TD
  cfg["Scenario and seed"]
  scn["Scenario builder"]
  runner["Episode runner"]
  sumo["SUMO via TraCI"]
  ctrl["Controllers, later"]
  env["SignalEnv, later"]
  train["Trainer, later"]
  evalRun["Evaluation"]
  metrics["Metrics from tripinfo"]
  viz["Figures, later"]
  cfg --> scn
  cfg --> train
  scn --> runner
  runner --> sumo
  ctrl -->|"actions, later"| runner
  runner -->|"sim state, later"| env
  env -->|"observations, later"| ctrl
  train -->|"rollouts, later"| env
  train -->|"checkpoints, later"| evalRun
  evalRun --> runner
  sumo -->|"tripinfo"| metrics
  metrics --> viz
```

Milestone 1 is the path from scenario and seed, through the runner and SUMO, to tripinfo metrics. Evaluation here means `signalflow-fixed-time`. It refuses a training seed, runs the static program, and records an `EpisodeResult`.

## Domain types

The types live in `src/signalflow/domain.py`. Constructors are the only place that reject illegal values. Code that already holds one of these values does not check it again.

`TrainSeed` is an int in `[0, 1_000_000)`. `EvalSeed` is an int greater than or equal to `900_000_000`. Integers from `1_000_000` inclusive to `900_000_000` exclusive are neither split, so a typo there fails both constructors. `evaluate_fixed_time` also requires `type(seed) is EvalSeed` before it starts SUMO. A `NewType` would document the split for a type checker and then disappear at runtime. These are real classes, because the test run does not depend on mypy.

`Scenario` is a layout (`single` or `grid_2x2`), a demand name (`balanced` or `rush_ew`), a horizon in whole seconds, and the last second at which a vehicle may depart. The depart window cannot extend past the horizon.

`TripEnding` is one of `arrived`, `unfinished`, `teleported`, or `removed`. A trip is exactly one of those. `EpisodeResult` can be built only when every trip arrived, throughput is positive, and the seed is an `EvalSeed`. An unfinished run raises `IncompleteEpisode` instead of becoming a row in the table.

`SignalState` as a green-or-yellow union is specified for the later environment. It is not in this milestone, because nothing reads it yet. Putting an unused union in the package would not stop an illegal phase.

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

Demand is straight through only. Each fringe entrance is paired with the exit on the same road. The single intersection has four corridors of two edges. The grid has eight corridors of three edges. The signal program still has permissive left turns, and these scenarios never use them. Turn ratios are the alternative. They matter once a phase choice depends on turning traffic. They make the vehicle-count check harder to explain, so they wait.

### Run a fixed program that is not tuned

Every signal uses the same static plan. Offset is 0. Green is 30 s and yellow is 4 s, so the cycle is 68 s. North-south and east-west get the same green. Tuning the split and the offset is a later milestone. An untuned plan is a weak baseline on purpose until that work exists. Do not quote these delay numbers as a win over a tuned controller.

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

There is no reward in this milestone. When a reward exists, it will be the training signal only. The table will still be filled from tripinfo after the episode. Grading a policy on the quantity it was optimized to increase is the failure this split is meant to prevent.

### Pin SUMO in the lockfile

`eclipse-sumo` 1.29.0 is the wheel. It was the current 1.29 release when this was installed, and `uv.lock` holds that exact version. The wheel's `sumo` package does not put `traci` on the default import path. `sumo_home.py` sets `SUMO_HOME` to that wheel and inserts `SUMO_HOME/tools` on `sys.path`. It overwrites `SUMO_HOME` even if the shell already has one, so a different SUMO on the machine cannot change a run.

Gymnasium, PettingZoo, and Stable-Baselines3 are not dependencies. Nothing in this milestone calls them.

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

## What this milestone does not do

It does not tune the green split or the offset. It does not implement actuated control or max-pressure. It does not build the Gymnasium environment, a reward, or PPO. It does not claim that coordination helps. Incident scenarios are out of scope until the later stretch goal.
