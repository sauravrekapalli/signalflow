| Scenario | Controller | Mean delay (s) | std | 95% CI | Mean p95 (s) | std p95 | Mean throughput | std throughput | Spread across |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| single-balanced | fixed_time | 12.577 | 0.292 | 12.214 to 12.940 | 36.458 | 0.443 | 1057.200 | 32.081 | 5 demand seeds |
| single-balanced | fixed_tuned | 7.525 | 0.256 | 7.207 to 7.842 | 18.150 | 0.548 | 1057.200 | 32.081 | 5 demand seeds |
| single-balanced | max_pressure | 7.427 | 0.094 | 7.311 to 7.543 | 17.750 | 0.000 | 1057.200 | 32.081 | 5 demand seeds |
| single-balanced | random | 7.857 | 0.150 | 7.671 to 8.043 | 18.858 | 0.241 | 1057.200 | 32.081 | 5 demand seeds |
| single-balanced | ppo | 7.525 | 0.000 | 7.525 to 7.525 | 18.150 | 0.000 | 1057.200 | 0.000 | 3 training seeds |
| single-rush_ew | fixed_time | 15.473 | 0.571 | 14.764 to 16.182 | 36.966 | 0.440 | 1582.400 | 35.508 | 5 demand seeds |
| single-rush_ew | fixed_tuned | 7.675 | 0.234 | 7.384 to 7.966 | 20.658 | 1.146 | 1582.400 | 35.508 | 5 demand seeds |
| single-rush_ew | max_pressure | 9.923 | 0.523 | 9.275 to 10.572 | 23.830 | 1.298 | 1582.400 | 35.508 | 5 demand seeds |
| single-rush_ew | random | 16.717 | 1.818 | 14.460 to 18.974 | 41.906 | 9.119 | 1582.400 | 35.508 | 5 demand seeds |
| single-rush_ew | ppo | 8.867 | 1.676 | 4.704 to 13.029 | 20.715 | 2.027 | 1582.400 | 0.000 | 3 training seeds |

| Scenario | Training seed | Mean delay (s) | std | 95% CI | Mean p95 (s) | Mean throughput |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| single-balanced | 0 | 7.525 | 0.256 | 7.207 to 7.842 | 18.150 | 1057.200 |
| single-balanced | 1 | 7.525 | 0.256 | 7.207 to 7.842 | 18.150 | 1057.200 |
| single-balanced | 2 | 7.525 | 0.256 | 7.207 to 7.842 | 18.150 | 1057.200 |
| single-rush_ew | 0 | 7.030 | 0.201 | 6.780 to 7.279 | 18.750 | 1582.400 |
| single-rush_ew | 1 | 10.311 | 0.327 | 9.905 to 10.716 | 22.798 | 1582.400 |
| single-rush_ew | 2 | 9.260 | 0.183 | 9.033 to 9.487 | 20.598 | 1582.400 |
wrote results/figures/learning-single-balanced.png
wrote results/figures/learning-single-rush_ew.png
