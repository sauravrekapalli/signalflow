| Scenario | Controller | Mean delay (s) | std | 95% CI | Mean p95 (s) | std p95 | Mean throughput | std throughput | Spread across |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| single-balanced | fixed_time | 12.577 | 0.292 | 12.214 to 12.940 | 36.458 | 0.443 | 1057.200 | 32.081 | 5 demand seeds |
| single-balanced | fixed_tuned | 7.525 | 0.256 | 7.207 to 7.842 | 18.150 | 0.548 | 1057.200 | 32.081 | 5 demand seeds |
| single-balanced | max_pressure | 7.427 | 0.094 | 7.311 to 7.543 | 17.750 | 0.000 | 1057.200 | 32.081 | 5 demand seeds |
| single-balanced | random | 7.857 | 0.150 | 7.671 to 8.043 | 18.858 | 0.241 | 1057.200 | 32.081 | 5 demand seeds |
| single-balanced | ppo | 7.525 | 0.000 | 7.525 to 7.525 | 18.150 | 0.000 | 1057.200 | 0.000 | 3 training seeds |
| single-balanced | ppo_scratch | 7.525 | 0.000 | 7.525 to 7.525 | 18.150 | 0.000 | 1057.200 | 0.000 | 3 training seeds |
| single-rush_ew | fixed_time | 15.473 | 0.571 | 14.764 to 16.182 | 36.966 | 0.440 | 1582.400 | 35.508 | 5 demand seeds |
| single-rush_ew | fixed_tuned | 7.675 | 0.234 | 7.384 to 7.966 | 20.658 | 1.146 | 1582.400 | 35.508 | 5 demand seeds |
| single-rush_ew | max_pressure | 9.923 | 0.523 | 9.275 to 10.572 | 23.830 | 1.298 | 1582.400 | 35.508 | 5 demand seeds |
| single-rush_ew | random | 16.717 | 1.818 | 14.460 to 18.974 | 41.906 | 9.119 | 1582.400 | 35.508 | 5 demand seeds |
| single-rush_ew | ppo | 8.648 | 0.518 | 7.361 to 9.935 | 19.669 | 0.779 | 1582.400 | 0.000 | 3 training seeds |
| single-rush_ew | ppo_scratch | 8.532 | 0.310 | 7.761 to 9.303 | 19.418 | 0.419 | 1582.400 | 0.000 | 3 training seeds |

| Scenario | Controller | Training seed | Mean delay (s) | std | 95% CI | Mean p95 (s) | Mean throughput |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| single-balanced | ppo | 0 | 7.525 | 0.256 | 7.207 to 7.842 | 18.150 | 1057.200 |
| single-balanced | ppo | 1 | 7.525 | 0.256 | 7.207 to 7.842 | 18.150 | 1057.200 |
| single-balanced | ppo | 2 | 7.525 | 0.256 | 7.207 to 7.842 | 18.150 | 1057.200 |
| single-balanced | ppo_scratch | 0 | 7.525 | 0.256 | 7.207 to 7.842 | 18.150 | 1057.200 |
| single-balanced | ppo_scratch | 1 | 7.525 | 0.256 | 7.207 to 7.842 | 18.150 | 1057.200 |
| single-balanced | ppo_scratch | 2 | 7.525 | 0.256 | 7.207 to 7.842 | 18.150 | 1057.200 |
| single-rush_ew | ppo | 0 | 9.237 | 0.345 | 8.809 to 9.665 | 20.566 | 1582.400 |
| single-rush_ew | ppo | 1 | 8.445 | 0.262 | 8.120 to 8.770 | 19.166 | 1582.400 |
| single-rush_ew | ppo | 2 | 8.262 | 0.330 | 7.852 to 8.672 | 19.274 | 1582.400 |
| single-rush_ew | ppo_scratch | 0 | 8.343 | 0.301 | 7.969 to 8.717 | 19.274 | 1582.400 |
| single-rush_ew | ppo_scratch | 1 | 8.363 | 0.302 | 7.989 to 8.738 | 19.090 | 1582.400 |
| single-rush_ew | ppo_scratch | 2 | 8.890 | 0.119 | 8.743 to 9.038 | 19.890 | 1582.400 |
wrote results/figures/learning-single-balanced.png
wrote results/figures/learning-single-rush_ew.png
