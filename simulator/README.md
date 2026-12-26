# Fast simulator and training code

A fast copy of the parts of SUMO 1.29 that this project uses, written in C, and the code that trained the networks in `checkpoints/comparisons` on it.

## License

Everything in this folder is under the [Eclipse Public License 2.0](LICENSE), not under the MIT license of the rest of the repository.

The reason is SUMO. Five files translate or contain code of [Eclipse SUMO](https://eclipse.dev/sumo): `straight/fastsim2.c`, `streets/sim.c`, `turning/turnsim.c`, `turning/turnsim.h` and `turning/dump_patch.py`. The other code is our own, but it is compiled together with these files or only works with them. SUMO's notice:

> Eclipse SUMO, Simulation of Urban MObility; see https://eclipse.dev/sumo
> Copyright (C) 2001-2026 German Aerospace Center (DLR) and others.
> This program and the accompanying materials are made available under the terms of the Eclipse Public License 2.0 which is available at https://www.eclipse.org/legal/epl-2.0/
> This Source Code may also be made available under the following Secondary Licenses when the conditions for such availability set forth in the Eclipse Public License 2.0 are satisfied: GNU General Public License, version 2 or later which is available at https://www.gnu.org/licenses/old-licenses/gpl-2.0-standalone.html
> SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

What was changed from SUMO 1.29.0:

- The C++ of the car-following model, insertion, junction rules and traffic lights was rewritten in C with fixed arrays.
- Only what these scenarios need was kept: one lane per road, one kind of car, one-second steps, traffic lights at every inner junction. There is no lane changing, no teleporting and no routing.
- `turning/dump_patch.py` adds a function to SUMO's `MSLink.cpp` that writes the network as the simulation sees it.

This project is not part of Eclipse SUMO and is not endorsed by it.

## What is here

| Folder | Traffic | Networks it trained |
| --- | --- | --- |
| `straight/` | 200 m grids, no turning cars | `green10`, and `green7` with `GREEN=7` |
| `streets/` | any street lengths, no turning cars | `streets` |
| `turning/` | grids and other layouts with turning cars | `turning` |

It needs `gcc` on 64-bit Linux with an Intel or AMD processor. The rest comes with `uv sync`. Commands marked with `--with libsumo==1.29.0` also need that package.

## Check it against SUMO

`tests/test_fast_simulator.py` runs a short version of the first and the last check.

```bash
sh simulator/straight/build.sh && uv run python simulator/straight/check.py
sh simulator/streets/build.sh && uv run --with libsumo==1.29.0 python simulator/streets/replay.py 8 4 600
sh simulator/turning/build.sh && uv run python simulator/turning/pipcheck.py 6
```

- `straight/check.py` runs the project's environment and the copy side by side. Inputs, network answers and rewards agree up to rounding.
- `streets/replay.py` compares every car in every second, also with imperfect drivers: 0 of 747,653 differ.
- `turning/pipcheck.py` compares the delay of every trip: 13 of 18,952 differ by more than 0.02 s.

## Train

Each script takes a training seed, builds and checks the simulator, trains on 4 cores and writes a network in the format of `checkpoints/comparisons` to its `runs` folder. A finished stage is skipped when the script runs again.

```bash
uv run bash simulator/straight/train.sh 0
uv run --with libsumo==1.29.0 bash simulator/streets/train.sh 0    # starts from the network of the line above
uv run bash simulator/turning/train.sh 0
```

The first takes about 2 hours, the second 75 minutes and the third 2 hours 30 minutes. All three start with PPO and continue with simulated comparisons: at a light that may change, both choices are simulated from the same moment with the same cars, and the network learns which one cost less time.

They can also run on GitHub's machines, one for each seed, which is free while the repository is public. On the Actions page choose Train, then "Run workflow", and pick the networks and the seeds. The networks and logs are at the bottom of the run's page when it ends. `streets` trains `green10` first.

The full trainings were not run again from this folder. The scripts were tried with very short runs, and the export steps reproduce the committed networks exactly from the original training files. The results reported for the networks are from SUMO, see [results/networks](../results/networks/README.md).

## Lookahead

In turning traffic a light can also use the simulator while it runs. When the network finds two choices close, the light rebuilds the traffic around it from what SUMO shows, simulates both and takes the better one. Mean delay in SUMO, one network (seed 4):

| Case | Network | With lookahead | Change |
| --- | ---: | ---: | ---: |
| 2x2, turning, imperfect drivers | 20.59 | 19.08 | -7% |
| 3x3, turning, imperfect drivers | 32.38 | 29.39 | -9% |
| 2x2 and 3x3, turning, perfect drivers | 16.58 | 15.08 | -9% |
| 2x2 and 3x3, no turning cars | 10.96 | 10.44 | -5% |
| Twelve other layouts, turning | 26.29 | 23.60 | -10% |

These are geometric means over the demands, in seconds. The first two rows use four traffic hours per demand, the next two use two, and the last row uses one hour for each layout, demand and kind of driver. All are validation hours, not the held-out ones. One simulated hour takes 26 to 47 s of computing for the lookahead on 2x2 and 197 to 342 s on 3x3. To score it:

```bash
sh simulator/turning/build.sh; net=checkpoints/comparisons/turning/seed-4.pt
DRV=0.5,0.1 GRIDS=2 uv run --with libsumo==1.29.0 python simulator/turning/sumo_eval.py turns "range(100,104)" $net "ahead=16,0,0.4@$net"
```
