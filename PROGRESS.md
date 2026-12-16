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
